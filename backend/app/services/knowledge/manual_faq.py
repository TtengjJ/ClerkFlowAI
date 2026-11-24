"""手工配置 FAQ（source 以 faq://manual/ 开头）的统一匹配入口。

干啥用：向量检索可能「差不多」就返回一条；手工 FAQ 要求更严——
标题对上了 / 语义够近且不歧义，才敢当权威答案甩出去。

所有业务类目都走这一套，别在 graph 里各写各的匹配逻辑。
"""

import re
import unicodedata

from sqlalchemy import select

from app.models import KnowledgeDocument
from app.services.identity.auth import knowledge_scope
from app.services.dialogue.business_questions import allows_manual_faq, is_guidance_question
from app.services.identity.security import SecurityService, redact_text


def question_key(text: str) -> str:
    """把问句压成可比较的「归一化键」。

    目标：口语变体（您好请问…吗？/ 我的订单状态 vs 订单进度）能对上同一条 FAQ 标题，
    又不至于把完全不同的问题糊成一个 key。

    指引类问题（怎么 / 如何…）额外走 guidance: 分支——去掉虚词后按字排序，
    这样「怎么改密码」和「密码怎么改」能撞上同一个键。
    """
    # NFKC：全角数字/字母收成半角，兼容用户从别处复制过来的怪字符
    text = unicodedata.normalize("NFKC", text).lower()
    # 只留字母数字和汉字，标点空格全砍——匹配靠内容不靠标点
    text = re.sub(r"[^a-z0-9\u4e00-\u9fff]", "", text)
    # 剥开头客套话（可重复叠：您好请问我想了解…）
    text = re.sub(r"^(?:(?:您好|你好|请问|麻烦问一下|我想知道|我想了解|想了解|我该|我应该|请教一下))+", "", text)
    # 剥句尾语气词
    text = re.sub(r"[吗呢呀啊]+$", "", text)
    text = text.replace("我的", "").replace("本人的", "")
    # 同义词压平：状态→进度、更改/变更→修改、查询/查阅→查看……
    # 注意顺序：先换长词（登录密码→密码），避免半截替换
    for old, new in [("订单状态", "订单进度"), ("登录密码", "密码"), ("更改", "修改"),
                     ("变更", "修改"), ("查询", "查看"), ("查阅", "查看")]:
        text = text.replace(old, new)
    if is_guidance_question(text):
        # 指引句：虚词对匹配没帮助，砍掉后再把「看」统一成「查看」（但「查看」本身别二次改）
        text = re.sub(r"怎么|如何|怎样|咋|在哪里|在哪|哪里|哪儿|一下|我该|的", "", text)
        text = re.sub(r"(?<!查)看", "查看", text)
        # 字排序：语序打乱的同一指引仍共享一个 key；主题/动作/否定字一个都不能丢
        return "guidance:" + "".join(sorted(text))
    return text


def canonical_manual_faq(session, workspace_id, document_id, *, score=1.0):
    """按文档 id 拉出「权威」手工 FAQ 引用——始终读库，不信缓存里的旧正文。

    门槛：
    - 必须 enabled，且 source 形如 faq://manual/...
    - 落在当前 workspace 的 knowledge_scope 里
    - 正文非空；安全评估没 block
    - 标题/正文过 redact，避免敏感信息进引用卡片

    过不了任一条就返回 None，调用方当「没匹配上」处理。
    """
    document = session.scalar(select(KnowledgeDocument).where(
        KnowledgeDocument.id == document_id, KnowledgeDocument.enabled.is_(True),
        KnowledgeDocument.source.like("faq://manual/%"), knowledge_scope(workspace_id)))
    if not document or not document.content.strip():
        return None
    if SecurityService().assess(subject=document.title, message=document.content).blocked:
        return None
    return {"id": document.id, "title": redact_text(document.title), "source": document.source,
            "snippet": redact_text(document.content.strip()), "score": score}


def refresh_manual_faq_citations(session, workspace_id, citations):
    """检索缓存里的文本对手工 FAQ 不算数——有 manual 的条目一律回库重取权威正文。

    为啥：FAQ 运营改了答案，缓存还可能挂着旧 snippet；直接吐给用户会答错。
    非 manual 的 citation 原样保留。manual 但库里已删/禁用 → 这条直接丢掉，不留僵尸引用。
    """
    refreshed = []
    for citation in citations:
        document = session.get(KnowledgeDocument, citation.get("id"))
        # source 字段或库里的文档 source，任一标明 manual 就算手工 FAQ
        manual = citation.get("source", "").startswith("faq://manual/") or bool(
            document and document.source.startswith("faq://manual/"))
        if manual:
            canonical = canonical_manual_faq(session, workspace_id, citation.get("id"), score=citation.get("score", 0))
            if canonical:
                refreshed.append(canonical)
        else:
            refreshed.append(citation)
    return refreshed


def match_manual_faq(session, workspace_id, question, citations, rag_status):
    """对用户问题尝试命中一条手工 FAQ。

    匹配优先级：
    1. 归一化标题唯一精确命中 → 直接返回（原文全等 or 归一化相等，method 不同）
    2. 多个标题撞同一 key → 歧义，宁可不答（绝不随便挑一条）
    3. 精确没命中，但 RAG 可靠 → 在过线 citation 里做字符重叠语义兜底
    4. 其它情况 → None

    返回形如 {"citation": {...}, "match_method": "..."}，或 None。
    """
    # 有些问题不允许走手工 FAQ（比如带具体金额的退款指令），上层业务规则说了算
    if not allows_manual_faq(question):
        return None
    key = question_key(question)
    documents = session.scalars(select(KnowledgeDocument).where(
        KnowledgeDocument.enabled.is_(True), KnowledgeDocument.source.like("faq://manual/%"),
        knowledge_scope(workspace_id))).all()

    # ----- 精确：归一化 title == 问题 key -----
    exact = [document for document in documents if question_key(document.title) == key]
    if len(exact) == 1:
        citation = canonical_manual_faq(session, workspace_id, exact[0].id)
        if citation:
            # 一字不差 vs 只是归一化后相等——观测/评测时能分清「标题照抄」和「口语变体」
            method = "configured_faq_title" if question.strip() == exact[0].title.strip() else "configured_faq_normalized"
            return {"citation": citation, "match_method": method}
    if exact:
        # 多条 FAQ 归一化后撞车：不安全，禁止回落到「缓存里碰巧靠前的那条」
        return None

    # ----- 语义兜底：必须先过 RAG 可靠性门槛 -----
    if not rag_status.get("reliable"):
        return None
    by_id = {document.id: document for document in documents}
    candidates = []
    for item in citations:
        if item.get("score", 0) < rag_status.get("threshold", 1):
            continue
        document = by_id.get(item.get("id"))
        if document is None:
            continue  # citation 不是手工 FAQ，或已不在当前 workspace 列表里
        # 支付密码 ≠ 登录密码：问句和标题必须同有或同无「支付密码」，防串答
        if ("支付密码" in question) != ("支付密码" in document.title):
            continue
        # 否定极性要对齐：「不能登录」别配上「能登录」类标题
        if bool(re.search(r"不|未|没", question)) != bool(re.search(r"不|未|没", document.title)):
            continue
        # 去掉 guidance: 前缀后，把字符集做成 Jaccard 风格重叠度
        # 交集至少 3 个字 且 overlap≥0.6，才算「语义上够像」
        left, right = set(key.removeprefix("guidance:")), set(question_key(document.title).removeprefix("guidance:"))
        overlap = 2 * len(left & right) / max(1, len(left) + len(right))
        if len(left & right) >= 3 and overlap >= .6:
            candidates.append((item, overlap))

    # 按向量分数降序；头两名分差 < 0.05 视为并列歧义，同样拒答
    candidates.sort(key=lambda pair: pair[0].get("score", 0), reverse=True)
    if not candidates or (len(candidates) > 1 and candidates[0][0]["score"] - candidates[1][0]["score"] < .05):
        return None
    citation = canonical_manual_faq(session, workspace_id, candidates[0][0]["id"], score=candidates[0][0]["score"])
    return {"citation": citation, "match_method": "manual_faq_semantic"} if citation else None
