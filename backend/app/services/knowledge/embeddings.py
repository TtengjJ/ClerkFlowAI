"""文本 → 向量。跟聊天用的生成模型是两套东西，别混。

三种提供商：
- fastembed：本地中文语义模型（Docker 默认），真语义，要先 prepare_embeddings
- openai：走 OpenAI Embedding API
- local：纯哈希凑出来的假向量，只够 SQLite 演示 / 自动化测试，别当语义检索成绩

语义推理绝不偷偷下载权重；缺模型就报错，绝不用哈希向量冒充「已经装好了」。
"""

import hashlib
import math
import re
import json
from functools import lru_cache
from pathlib import Path

from openai import OpenAI

from app.core.config import Settings, get_settings


class EmbeddingService:
    """LLM-independent embedding providers; semantic inference never downloads implicitly."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.provider = self.settings.embedding_provider
        # auto：跟着 agent_mode 走——聊 openai 就用 openai 向量，否则退到 local 哈希
        # 真要中文语义检索，部署侧应显式配 embedding_provider=fastembed
        if self.provider == "auto":
            self.provider = "openai" if self.settings.agent_mode == "openai" else "local"
        self.client = (
            OpenAI(api_key=self.settings.openai_api_key)
            if self.provider == "openai" and self.settings.openai_api_key
            else None
        )
        if self.provider == "openai" and self.client is None:
            raise ValueError("OpenAI embedding provider requires OPENAI_API_KEY")

    @property
    def profile(self) -> str:
        """当前向量「身份卡」。检索和建索引都按这个过滤，换模型不能跟旧向量混着比。

        格式大致是 provider:模型名:指纹。fastembed 还把 manifest 内容哈希进去，
        权重文件换了指纹就变，旧 knowledge_embeddings 行自然对不上，避免静默错配。
        """
        if self.provider == "fastembed":
            manifest = Path(self.settings.embedding_cache_dir) / "resolveai-model-manifest.json"
            if not manifest.is_file():
                raise RuntimeError("Embedding模型清单缺失，请先运行 python -m scripts.prepare_embeddings")
            # 清单里写的模型和配置对不上 → 直接炸，别拿错权重硬跑
            if json.loads(manifest.read_text(encoding="utf-8"))["model"] != self.settings.semantic_embedding_model:
                raise RuntimeError("Embedding模型清单与配置不一致")
            fingerprint = hashlib.sha256(manifest.read_bytes()).hexdigest()[:16]
            return f"fastembed:{self.settings.semantic_embedding_model}:{fingerprint}"
        if self.provider == "openai":
            return f"openai:{self.settings.openai_embedding_model}:{self.settings.embedding_dimensions}"
        return f"local-hash-v1:{self.settings.embedding_dimensions}"

    def embed(self, text: str) -> list[float]:
        """单条文本编码。fastembed 走批量接口取第一条，其它按 provider 分支。"""
        if self.provider == "fastembed":
            return self.embed_documents([text])[0]
        if self.client:
            response = self.client.embeddings.create(
                model=self.settings.openai_embedding_model,
                input=text,
                dimensions=self.settings.embedding_dimensions,
            )
            return response.data[0].embedding
        return self._local_embedding(text)

    def embed_query(self, text: str) -> list[float]:
        """检索侧查询向量。

        BGE 中文模型对「查询」和「文档」用法不一样：查询要加指令前缀，
        文档入库（embed_documents）不加。少了这前缀，相似度会系统性偏歪。
        """
        if self.provider == "fastembed":
            text = "为这个句子生成表示以用于检索相关文章：" + text
        return self.embed(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """文档入库批量编码。knowledge_index 建语义索引时走这里。"""
        if self.provider != "fastembed":
            return [self.embed(text) for text in texts]
        model = _semantic_model(self.settings.semantic_embedding_model, self.settings.embedding_cache_dir)
        return [vector.tolist() for vector in model.embed(texts, batch_size=16)]

    def legacy_embed(self, text: str) -> list[float]:
        """写 knowledge_documents.embedding 旧列用的。

        语义真向量进 knowledge_embeddings；旧列固定宽度，跑着的库还依赖它。
        fastembed 模式下故意退回哈希向量，免得把 512 维语义塞进旧 256 维列。
        """
        # Keep the existing fixed-width column compatible with already-running databases.
        return self._local_embedding(text) if self.provider == "fastembed" else self.embed(text)

    def _local_embedding(self, text: str) -> list[float]:
        """确定性哈希袋：词/字切碎 → SHA256 打到固定维度 → L2 归一化。

        同一段文字永远同一向量，适合测试和 SQLite 快速体验；
        没有真正语义，Hit@K 不能拿它当「中文语义检索成绩」宣传。
        """
        dimensions = self.settings.embedding_dimensions
        vector = [0.0] * dimensions
        normalized = re.sub(r"\s+", " ", text.lower()).strip()
        # 英文数字按词；中文先单字，再叠一层 bigram，稍微多抓点邻近信息
        words = re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", normalized)
        chinese = "".join(char for char in normalized if "\u4e00" <= char <= "\u9fff")
        tokens = words + [chinese[i : i + 2] for i in range(max(0, len(chinese) - 1))]
        for token in tokens or [normalized]:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % dimensions
            # 正负号随机化，避免全往同一方向堆
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]


@lru_cache(maxsize=2)
def _semantic_model(model_name: str, cache_dir: str):
    """懒加载 + 进程内缓存 TextEmbedding。local_files_only：缺权重就失败，不联网偷下。"""
    from fastembed import TextEmbedding

    if not Path(cache_dir).is_dir():
        raise RuntimeError("中文Embedding模型未准备，请先运行 python -m scripts.prepare_embeddings")
    return TextEmbedding(
        model_name=model_name, cache_dir=cache_dir, local_files_only=True, threads=2,
    )
