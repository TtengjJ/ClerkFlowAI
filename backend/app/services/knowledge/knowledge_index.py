"""给知识库文档建 / 补语义向量索引。

注意：这里只动「向量表」KnowledgeEmbedding，不改文档正文本身。
换了 embedding 模型（profile 变了）会多出一套新向量，旧 profile 的行留着不管——
检索时按当前 profile 过滤，两套不会串台。
"""

from hashlib import sha256

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from app.models import KnowledgeDocument, KnowledgeEmbedding, new_id
from app.services.knowledge.embeddings import EmbeddingService


def ensure_semantic_index(session, embeddings: EmbeddingService) -> dict:
    """确保「当前 profile」下，每篇文档都有一份跟正文对得上的向量。

    增量逻辑很朴素：
    1. 用 title+content 算内容指纹（sha256）
    2. 跟库里同 profile 的旧指纹比
    3. 指纹变了 / 压根没行 → 重新 embed，再 upsert 进去

    返回值给调用方看一眼进度：用了哪个 profile、总共多少文档、这次更新了几条。
    """
    # 全量拉文档——索引是「库级」的，不按 workspace 切；检索那边再做 scope 过滤
    documents = session.scalars(select(KnowledgeDocument)).all()

    # 内容指纹：title 和 content 拼在一起哈希。正文一改，hash 就变，才会触发重算向量。
    # 用 "\n" 拼是为了跟下面 embed 时的文本格式保持一致，别出现「hash 按 A 算、向量按 B 编」的错位。
    hashes = {d.id: sha256(f"{d.title}\n{d.content}".encode()).hexdigest() for d in documents}

    # 只看「当前 embedding profile」下已有的行。
    # profile 里带着 provider/模型/指纹，换模型等于换了一套索引空间，旧行不会被误当成「已索引」。
    existing = {
        row.document_id: row.content_sha256
        for row in session.scalars(select(KnowledgeEmbedding).where(
            KnowledgeEmbedding.profile == embeddings.profile,
        )).all()
    }

    # missing = 没行，或者行在但内容指纹对不上（文档改过了）
    missing = [d for d in documents if existing.get(d.id) != hashes[d.id]]

    if missing:
        # 批量编码，比一篇一篇 embed 省往返。输入格式必须跟上面算 hash 的拼接方式一致。
        vectors = embeddings.embed_documents([f"{d.title}\n{d.content}" for d in missing])

        # Postgres / SQLite 的 upsert 语法方言不一样，按当前连接挑 insert 构造器。
        # on_conflict 命中的唯一键是 (document_id, profile)，跟模型上的 UniqueConstraint 对齐。
        insert = pg_insert if session.bind.dialect.name == "postgresql" else sqlite_insert

        for document, vector in zip(missing, vectors, strict=True):
            # 新行：生成新 id；冲突（同文档同 profile 已有行）时只刷新向量相关字段，不换 id。
            statement = insert(KnowledgeEmbedding).values(
                id=new_id(),
                document_id=document.id,
                profile=embeddings.profile,
                content_sha256=hashes[document.id],
                dimensions=len(vector),
                embedding=vector,
            )
            # upsert：冲突时更新指纹、维度、向量本身。
            # 故意不更新 id——保留原主键，避免外键 / 缓存之类的间接引用被弄乱。
            session.execute(statement.on_conflict_do_update(
                index_elements=["document_id", "profile"],
                set_={
                    "content_sha256": hashes[document.id],
                    "dimensions": len(vector),
                    "embedding": vector,
                },
            ))
        session.commit()

    return {
        "profile": embeddings.profile,
        "documents": len(documents),
        "updated": len(missing),  # 0 表示全是最新的，这次什么都没干
    }
