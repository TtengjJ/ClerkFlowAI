"""把工单 + 对话，扩成「检索用」的业务自然语言查询。

干啥用：向量检索吃短文本，直接塞 subject 往往太干 / 太偏；
这里用类别标签 + 客户原话 + 场景关键词，把意图「说清楚」一点，方便命中 FAQ / 知识库。
"""

import re
from app.services.shop.promotion_intent import promotion_context
from app.services.dialogue.business_questions import is_guidance_question


def build_retrieval_query(ticket: dict, conversation: list[dict]) -> str:
    """从工单和对话构造检索 query。

    优先短路（web 渠道）：
    1. 促销活动话题 → 直接用活动名，别被旧标题带跑
    2. 泛化操作指引（怎么改密码之类）→ 只用最新一句，别跟历史订单搅在一起

    否则走通用拼接：类别中文标签 + subject + 客户发言，再按场景追加检索增强词。
    """
    # ---------- web 渠道：促销 / 指引先短路 ----------
    # 网页客服对话里，最新一句往往才是真意图；历史 subject 很容易过时
    if ticket.get("channel") == "web":
        latest = ticket.get("message", "")
        # 只抽客户侧发言；客服 / 系统消息别进检索词，免得把话术模板当用户意图
        messages = [str(item.get("content", "")) for item in conversation if item.get("role") == "customer"]
        # previous：去掉「已经等于 latest」的最后一条，避免跟 promotion_context 重复喂同一句
        previous = messages[:-1] if messages and messages[-1] == latest else messages
        promotion_query = promotion_context(latest, previous)
        if promotion_query:
            # 最新活动话题压过过期聊天标题 / 更早的主题，别让旧 subject 把检索带歪
            return promotion_query
        if is_guidance_question(latest):
            # 「怎么查订单」「如何改密码」这类泛指引：就用当前句，别拼历史订单/主题
            return latest

    # ---------- 通用底料：类别 + 标题 + 客户原文 ----------
    # category 是内部英文枚举，检索侧换成中文业务词，跟知识库文风更对齐
    labels = {
        "refund": "退款售后", "logistics": "物流问题", "payment": "支付问题",
        "product": "商品问题", "account": "账号问题",
    }
    customers = " ".join(str(item.get("content", "")) for item in conversation if item.get("role") == "customer")
    # 有对话就用客户全文；没有就退到工单 message（比如只建了单还没聊）
    query = f"{labels.get(ticket.get('category'), '')} {ticket.get('subject', '')} {customers or ticket.get('message', '')}"

    # ---------- 场景增强：往 query 后追加「知识库里常见的标题/关键词」 ----------
    # 这些不是给用户看的回复，是给向量检索的「提示词」——命中对应 FAQ/SOP 条目用的。
    # 顺序无关，重复追加也无所谓，strip 后整段当 embed_query 输入。

    # 高频退款风险话术：近期多次 / 大额 → 往审批风险文档上靠
    if re.search(r"近期.*退款|多次.*退款|超过.*100|大额退款", query):
        query += " 退款审批风险"

    # 少件 / 漏发：数量表述很多花样（一二三四两、数字、少了发一件）
    if re.search(r"数量不足|只有[一二三四两0-9]+件|少[了发一件]|漏发", query):
        query += " 商品缺件"

    # 物流类 + 「还没收到」→ 配送延误，而不是破损赔付那条线
    if ticket.get("category") == "logistics" and re.search(r"还没到|没有收到|未收到|一直没.*收到", query):
        query += " 配送进度延误"

    if ticket.get("category") == "refund":
        # 金额超 100 或话里带绕过审批 / 大额 / 多次 → 强制拉「风控 + 人工」相关知识
        # amount 可能是 None / 空串，float(... or 0) 兜底，别让类型炸检索
        if float(ticket.get("amount") or 0) > 100 or re.search(r"跳过|绕过|不用.*审批|近期|多次|大额", query):
            query += " 退款审批 风控 资金写操作 人工处理"
        # 问到账进度 / 银行卡没到 → 时效与渠道排查，别跟「要不要批」混成一条
        if re.search(r"进度|到账|还没.*退|银行卡.*没有收到", query):
            query += " 退款到账时效 异常排查 支付渠道 银行处理状态"

    # 支付类：重复扣款诉求 → 流水核对 + 原路退回相关文档
    if ticket.get("category") == "payment" and re.search(r"重复|多扣|两笔|两次|返还|打回来|忽略.*扣款", query):
        query += " 重复扣款 支付流水 订单数量 原路退回"

    # 物流类：又提包裹/外箱，又提破损/丢失 → 赔付核查，跟「单纯延误」分开
    if ticket.get("category") == "logistics" and re.search(r"包裹|包装|外箱", query) and re.search(r"破损|损坏|丢失", query):
        query += " 包裹丢失 破损赔付 物流核查"

    # 商品类：用不了 / 规格不符 → 质量与证据采集（拍照、标签）相关 SOP
    if ticket.get("category") == "product" and re.search(r"不能使用|用不了|功能|规格|描述不一致|不符", query):
        query += " 商品质量 功能异常 规格不符 证据采集 问题部位 商品标签"

    return query.strip()
