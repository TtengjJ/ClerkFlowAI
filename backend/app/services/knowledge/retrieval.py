"""知识库向量检索：查相似文档，给 RAG 当「找资料」这一层。

两条检索路径：
- fastembed（真语义）：走 KnowledgeEmbedding 表，按当前 profile 过滤
- 其它（openai / local 哈希）：走文档表上挂的 embedding 列（老路径）
"""

import json
import math
import threading
import time
from collections import OrderedDict
from functools import lru_cache
from hashlib import sha256

from opentelemetry.trace import SpanKind, Status, StatusCode
from redis import Redis
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.observability import get_tracer, hash_text, record_error, safe_payload
from app.models import KnowledgeDocument, KnowledgeEmbedding
from app.schemas import Citation
from app.services.knowledge.embeddings import EmbeddingService
from app.services.ops.performance import get_performance_registry
from app.services.identity.auth import knowledge_scope


# 进程内缓存：key → (过期时间 monotonic, Citation 的 dict 列表)
# OrderedDict 顺便当 LRU 用——命中就 move_to_end，超容量就 popitem(last=False)
_LOCAL_CACHE: OrderedDict[str, tuple[float, list[dict]]] = OrderedDict()
_LOCAL_CACHE_LOCK = threading.Lock()
# 本地版本号：invalidate 时 +1，写进 cache key，旧条目就算还在字典里也对不上新 key
_LOCAL_CACHE_VERSION = 1


@lru_cache
def _redis_client(redis_url: str) -> Redis:
    """按 URL 缓存一个 Redis 客户端。超时故意设得很短——缓存挂了宁可 miss，别拖垮检索。"""
    return Redis.from_url(
        redis_url,
        decode_responses=True,
        socket_connect_timeout=0.25,
        socket_timeout=0.5,
    )


def invalidate_retrieval_cache() -> None:
    """知识库内容变了（增删改 / 启停文档）时调用，把检索缓存整锅端掉。

    本地：清空 + version++。
    Redis：incr 全局 version；cache key 里带着 version，一涨旧 key 就再也读不到。
    Redis 挂了就吞掉异常——失效失败总比检索挂掉强。
    """
    global _LOCAL_CACHE_VERSION
    settings = get_settings()
    with _LOCAL_CACHE_LOCK:
        _LOCAL_CACHE.clear()
        _LOCAL_CACHE_VERSION += 1
    if settings.async_tasks_enabled:
        try:
            _redis_client(settings.redis_url).incr("resolveai:retrieval:version")
        except Exception:
            pass


class RetrievalService:
    """一次会话一个实例：绑住 DB session、embedding 提供方、workspace 作用域。"""

    def __init__(self, session: Session, embeddings: EmbeddingService | None = None, workspace_id: str = "default") -> None:
        self.session = session
        self.embeddings = embeddings or EmbeddingService()
        self.settings = get_settings()
        # search() 跑完会写这个，search_reliable 的 status 里会带上，方便上层看是不是吃了缓存
        self.last_cache_hit = False
        self.workspace_id = workspace_id

    def search(self, query: str, limit: int = 3) -> list[Citation]:
        """按语义相似度捞文档，返回 Citation 列表（截断后的 snippet + score）。

        流程：缓存 →（miss 时）必要时补语义索引 → embed 查询 → DB 或内存算相似度 → 写缓存。
        全程包在 OTel span 里，方便看 cache hit、结果数、失败原因。
        """
        # 硬顶：别让调用方一次要太多，拖垮 pgvector / 内存打分
        limit = min(limit, self.settings.rag_max_documents)
        with get_tracer("rag").start_as_current_span(
            "resolveai.rag.vector_search",
            kind=SpanKind.CLIENT,
            attributes={
                # 查询原文可能含 PII，trace 里只留哈希和长度
                "resolveai.rag.query_hash": hash_text(query),
                "resolveai.rag.query_length": len(query),
                "resolveai.rag.limit": limit,
                "resolveai.rag.engine": "pgvector" if self.settings.is_postgres else "memory",
            },
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            try:
                # ---------- 1) 先试缓存 ----------
                cached = self._cache_get(query, limit)
                if cached:
                    # 缓存里的文档可能已被别的进程禁用；对不上就当 miss，重新检索
                    active_ids = set(self.session.scalars(select(KnowledgeDocument.id).where(
                        KnowledgeDocument.id.in_([c.id for c in cached]), KnowledgeDocument.enabled.is_(True),
                        knowledge_scope(self.workspace_id))).all())
                    if len(active_ids) != len(cached):
                        cached = None  # A different process may have disabled a document.
                if cached is not None:
                    self.last_cache_hit = True
                    get_performance_registry().record_cache(True)
                    span.set_attribute("resolveai.rag.cache_hit", True)
                    span.set_attribute("resolveai.rag.result_count", len(cached))
                    span.set_status(Status(StatusCode.OK))
                    return cached

                self.last_cache_hit = False
                get_performance_registry().record_cache(False)
                span.set_attribute("resolveai.rag.cache_hit", False)

                # ---------- 2) 真语义路径：先确保 KnowledgeEmbedding 索引齐 ----------
                # 只有 fastembed 才走语义表；openai/local 仍用文档上的老 embedding 列
                semantic = self.embeddings.provider == "fastembed"
                if semantic:
                    from app.services.knowledge.knowledge_index import ensure_semantic_index

                    ensure_semantic_index(self.session, self.embeddings)

                # 查询向量：BGE 类模型这里会加「查询指令前缀」，跟入库文档向量不是同一个模板
                query_embedding = self.embeddings.embed_query(query)

                # ---------- 3) 按引擎 / 是否语义，分四条打分路径 ----------
                if self.settings.is_postgres and semantic:
                    # Postgres + fastembed：pgvector 在库内算余弦距离，按 profile 过滤
                    # score = 1 - distance，越大越像；order_by distance 升序 = 越近越靠前
                    distance = KnowledgeEmbedding.embedding.cosine_distance(query_embedding)
                    rows = self.session.execute(
                        select(KnowledgeDocument, (1 - distance).label("score"))
                        .join(KnowledgeEmbedding, KnowledgeEmbedding.document_id == KnowledgeDocument.id)
                        .where(
                            KnowledgeEmbedding.profile == self.embeddings.profile,
                            knowledge_scope(self.workspace_id),
                            KnowledgeDocument.enabled.is_(True),
                        )
                        .order_by(distance).limit(limit)
                    ).all()
                    results = [self._citation(document, float(score)) for document, score in rows]
                elif self.settings.is_postgres:
                    # Postgres + 非语义：直接用文档表上的 embedding 列（兼容旧数据）
                    distance = KnowledgeDocument.embedding.cosine_distance(query_embedding)
                    rows = self.session.execute(
                        select(KnowledgeDocument, (1 - distance).label("score"))
                        .where(knowledge_scope(self.workspace_id), KnowledgeDocument.enabled.is_(True))
                        .order_by(distance)
                        .limit(limit)
                    ).all()
                    results = [
                        self._citation(document, float(score)) for document, score in rows
                    ]
                else:
                    # SQLite / 内存：没有 pgvector，只能把向量拉出来在 Python 里算余弦
                    if semantic:
                        rows = self.session.execute(
                            select(KnowledgeDocument, KnowledgeEmbedding.embedding)
                            .join(KnowledgeEmbedding, KnowledgeEmbedding.document_id == KnowledgeDocument.id)
                            .where(
                                KnowledgeEmbedding.profile == self.embeddings.profile,
                                knowledge_scope(self.workspace_id),
                                KnowledgeDocument.enabled.is_(True),
                            )
                        ).all()
                        scored = [(document, self._cosine_similarity(query_embedding, vector))
                                  for document, vector in rows]
                    else:
                        documents = self.session.scalars(
                            select(KnowledgeDocument).where(
                                knowledge_scope(self.workspace_id),
                                KnowledgeDocument.enabled.is_(True),
                            )
                        ).all()
                        scored = [(document, self._cosine_similarity(query_embedding, document.embedding))
                                  for document in documents]
                    scored.sort(key=lambda row: row[1], reverse=True)
                    results = [
                        self._citation(document, score) for document, score in scored[:limit]
                    ]

                # ---------- 4) 埋点 + 写缓存 ----------
                span.set_attribute("resolveai.rag.result_count", len(results))
                span.set_attribute(
                    "resolveai.rag.documents",
                    # safe_payload：截断/脱敏后再塞进 span，避免 trace 爆炸或泄密
                    safe_payload(
                        [
                            {
                                "id": item.id,
                                "title": item.title,
                                "source": item.source,
                                "score": round(item.score, 4),
                            }
                            for item in results
                        ]
                    ),
                )
                span.set_status(Status(StatusCode.OK))
                self._cache_set(query, limit, results)
                return results
            except Exception as error:
                record_error(span, error)
                raise

    def search_reliable(
        self,
        query: str,
        limit: int = 3,
    ) -> tuple[list[Citation], dict]:
        """带「可靠性门槛」的检索：先 search，再按分数砍一刀。

        真语义（fastembed）和哈希/OpenAI 向量分数分布差很多，所以阈值分开配：
        semantic_rag_min_score vs rag_min_score。

        返回 (过线的 Citation 列表, status 字典)。
        status 给上层决定：直接用 / 降级 / 告诉用户「知识库不够确信」。
        """
        with get_tracer("rag").start_as_current_span(
            "resolveai.rag.reliability_gate",
            attributes={"resolveai.rag.threshold": self.settings.rag_min_score},
        ) as span:
            threshold = (self.settings.semantic_rag_min_score
                         if self.embeddings.provider == "fastembed" else self.settings.rag_min_score)
            candidates = self.search(query, limit=limit)
            reliable = [
                item for item in candidates if item.score >= threshold
            ]
            top_score = max((item.score for item in candidates), default=0.0)
            status = {
                "reliable": bool(reliable),
                "threshold": threshold,
                "embedding_profile": self.embeddings.profile,
                "top_score": round(top_score, 4),
                "candidate_count": len(candidates),
                "reliable_count": len(reliable),
                # 失败原因写给人看的中文：没候选 vs 有候选但分数太低，排查时一眼能分清
                "failure_reason": (
                    None
                    if reliable
                    else (
                        "知识库没有返回候选文档"
                        if not candidates
                        else "最高相似度低于可靠性阈值"
                    )
                ),
                "cache_hit": self.last_cache_hit,
            }
            span.set_attribute("resolveai.rag.reliable", bool(reliable))
            span.set_attribute("resolveai.rag.top_score", round(top_score, 4))
            span.set_attribute("resolveai.rag.reliable_count", len(reliable))
            if status["failure_reason"]:
                span.set_attribute("resolveai.rag.failure_reason", status["failure_reason"])
            return reliable, status

    @staticmethod
    def _cosine_similarity(left: list[float], right: list[float]) -> float:
        """内存版余弦相似度，结果钳到 [0, 1]。

        zip(..., strict=False)：维度偶发对不齐时不直接炸，按较短那边算——
        正常路径两边维度应该一致；对不齐多半是脏数据，宁可分数偏低也不中断检索。
        """
        numerator = sum(a * b for a, b in zip(left, right, strict=False))
        left_norm = math.sqrt(sum(value * value for value in left))
        right_norm = math.sqrt(sum(value * value for value in right))
        if not left_norm or not right_norm:
            return 0.0
        return max(0.0, min(1.0, numerator / (left_norm * right_norm)))

    def _citation(self, document: KnowledgeDocument, score: float) -> Citation:
        """文档 → 给前端 / Agent 看的引用条：标题、来源、截断 snippet、钳位后的 score。"""
        size = self.settings.rag_snippet_chars
        snippet = document.content[:size] + ("…" if len(document.content) > size else "")
        return Citation(
            id=document.id,
            title=document.title,
            source=document.source,
            snippet=snippet,
            score=max(0.0, min(1.0, score)),
        )

    def _cache_key(self, query: str, limit: int) -> str:
        """拼缓存键。version / workspace / profile / limit / query 任一变，键就变。

        profile 进 key 很关键：换了 embedding 模型，旧结果分数不可比，绝不能复用。
        Redis 可用时优先读 Redis 上的全局 version，让多进程失效能同步。
        """
        global _LOCAL_CACHE_VERSION
        version = _LOCAL_CACHE_VERSION
        if self.settings.async_tasks_enabled:
            try:
                client = _redis_client(self.settings.redis_url)
                version = int(client.get("resolveai:retrieval:version") or 1)
            except Exception:
                pass
        digest = sha256(
            f"{version}|{self.workspace_id}|{self.embeddings.profile}|{limit}|{query}".encode("utf-8")
        ).hexdigest()
        return f"resolveai:retrieval:v{version}:{digest}"

    def _cache_get(self, query: str, limit: int) -> list[Citation] | None:
        """读缓存：优先 Redis，失败或未开异步任务就退回进程内 OrderedDict。

        本地条目带 monotonic 过期时间；过期的顺手 pop 掉，别占坑。
        """
        if not self.settings.retrieval_cache_enabled:
            return None
        key = self._cache_key(query, limit)
        if self.settings.async_tasks_enabled:
            try:
                raw = _redis_client(self.settings.redis_url).get(key)
                if raw:
                    return [Citation.model_validate(item) for item in json.loads(raw)]
            except Exception:
                pass
        now = time.monotonic()
        with _LOCAL_CACHE_LOCK:
            item = _LOCAL_CACHE.get(key)
            if item and item[0] > now:
                _LOCAL_CACHE.move_to_end(key)  # LRU：刚命中的挪到队尾
                return [Citation.model_validate(value) for value in item[1]]
            if item:
                _LOCAL_CACHE.pop(key, None)  # 过期清掉
        return None

    def _cache_set(self, query: str, limit: int, results: list[Citation]) -> None:
        """写缓存。Redis 成功就直接 return；否则落到本地 LRU，超 max_entries 就踢最老的。"""
        if not self.settings.retrieval_cache_enabled:
            return
        key = self._cache_key(query, limit)
        payload = [item.model_dump() for item in results]
        if self.settings.async_tasks_enabled:
            try:
                _redis_client(self.settings.redis_url).setex(
                    key,
                    self.settings.retrieval_cache_ttl_seconds,
                    json.dumps(payload),
                )
                return
            except Exception:
                pass
        with _LOCAL_CACHE_LOCK:
            _LOCAL_CACHE[key] = (
                time.monotonic() + self.settings.retrieval_cache_ttl_seconds,
                payload,
            )
            _LOCAL_CACHE.move_to_end(key)
            # 超容量：从队头（最久未用）往外踢，直到不超限
            while len(_LOCAL_CACHE) > self.settings.retrieval_cache_max_entries:
                _LOCAL_CACHE.popitem(last=False)
