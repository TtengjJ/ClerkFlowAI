"""客服多智能体图：七节点流水线 + 共享 SupportState。

分工：本文件=节点逻辑与拓扑；workflow.py=组 state、挂 checkpoint、审批 resume、落库。
拓扑：分诊 → 知识∥订单 → 政策(纯规则) → 方案(守卫链优先) ↔ 质检 → 审批门(interrupt)。
要点：规则压过 LLM；并行汇合在政策；must_review 强制覆盖模型；质检有限回灌。
"""
from time import perf_counter
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from sqlalchemy.orm import Session

from app.agents.state import SupportState
from app.core.config import get_settings
from app.core.observability import traced_agent_node
from app.services.shop.commerce import CommerceGateway
from app.services.dialogue.customer_reply import direct_faq_reply, human_handoff_reply
from app.services.orchestration.llm import LLMService
from app.services.knowledge.retrieval import RetrievalService
from app.services.dialogue.reply_validation import check_draft_facts, requests_money_operation
from app.services.knowledge.retrieval_query import build_retrieval_query
from app.services.identity.security import SecurityService, redact_conversation, redact_text
from app.services.shop.shop_assistant import campaign_title_faq, catalog_availability_reply, catalog_details_reply, needs_order_context, promotion_faq_citation, promotion_information_reply, service_scope_reply, unavailable_catalog_plan_reply
from app.services.shop.promotion_intent import promotion_context
from app.schemas import Citation
from app.services.knowledge.manual_faq import canonical_manual_faq, match_manual_faq, refresh_manual_faq_citations
from app.services.dialogue.business_questions import is_guidance_question


def _event(
    agent: str,
    action: str,
    summary: str,
    started: float,
    *,
    event_status: str = "completed",
    **details: Any,
) -> dict:
    """拼一条审计事件，后面会塞进 state['audit']（列表用 add reducer 往上叠）。"""
    return {
        "agent": agent,
        "action": action,
        "summary": summary,
        "duration_ms": max(1, int((perf_counter() - started) * 1000)),
        "status": event_status,
        "details": details or None,
    }


def build_support_graph(
    session: Session,
    checkpointer=None,
    *,
    llm: LLMService | None = None,
    retrieval: RetrievalService | None = None,
    commerce: CommerceGateway | None = None,
    security: SecurityService | None = None,
):
    """组装并 compile 客服图。

    依赖都能注入：测试可以塞假 LLM / 假检索 / 假商城，生产一般传 None 走默认实现。
    checkpointer 由 workflow 层塞进来，用来断点续跑和审批 interrupt。
    """
    settings = get_settings()
    llm = llm or LLMService()
    retrieval = retrieval or RetrievalService(session)
    commerce = commerce or CommerceGateway()
    security = security or SecurityService()

    def prepare_metering(ticket):
        # 把「这次模型调用花了多少 token」挂到工单上，方便后面计量
        if isinstance(llm, LLMService):
            from app.services.orchestration.metering import persist_usage
            llm.usage_recorder = lambda metadata: persist_usage(session.bind, ticket["id"], metadata)

    def bounded(value: object, limit: int | None = None) -> str:
        # 防超长上下文把模型/费用打爆，超了就硬截断
        text = str(value or "")
        return text[: (limit or settings.agent_max_message_chars)]

    # ------------------------------------------------------------------
    # 1) 分诊：先搞清楚「这单是啥、急不急、安不安全」
    # ------------------------------------------------------------------
    def triage_agent(state: SupportState) -> dict:
        """入口节点：脱敏 → 安全评估 → LLM 分类/优先级/情绪。

        安全评估和分诊结果都会写进 state，后面政策、方案、门控都会用到。
        模型若走了 fallback，记一条 MODEL_TRIAGE_FALLBACK，别假装一切正常。
        """
        started = perf_counter()
        ticket = state["ticket"]
        prepare_metering(ticket)
        # 只拿最近 N 轮，且先脱敏再截断，别把手机号/身份证喂给模型
        conversation = redact_conversation(
            state.get("conversation", [])[-settings.agent_max_conversation_messages :]
        )
        conversation = [
            {**item, "content": bounded(item.get("content"))}
            for item in conversation
        ]
        security_assessment = security.assess(
            subject=ticket["subject"],
            message=ticket["message"],
            conversation=conversation,
        )
        ticket = {
            **ticket,
            "customer_name": redact_text(ticket["customer_name"]),
            "subject": bounded(redact_text(ticket["subject"])),
            "message": bounded(redact_text(ticket["message"])),
        }
        conversation_text = "\n".join(
            f"{('客户' if item.get('role') == 'customer' else '客服')}：{item.get('content', '')}"
            for item in conversation
        )
        result = llm.triage(ticket["subject"], conversation_text or ticket["message"])
        model_metadata = llm.call_metadata["triage"]
        triage = result.model_dump()
        # 分类/优先级回写到 ticket，后面节点统一读 ticket 上的字段
        ticket = {**ticket, "category": result.category, "priority": result.priority}
        failures = []
        if model_metadata.get("fallback"):
            failures.append(
                {
                    "code": "MODEL_TRIAGE_FALLBACK",
                    "stage": "triage",
                    "reason": model_metadata.get("failure_reason"),
                    "retry_count": model_metadata.get("retry_count", 0),
                }
            )
        # 只返回本节点写过的字段；LangGraph 会 merge 进 SupportState。
        # model_trace / failures / audit 在 state 里是 Annotated[..., add]，
        # 所以这里给「单元素列表」，并行汇合时两边事件都会留下，不会互相覆盖。
        return {
            "ticket": ticket,
            "triage": triage,
            "security": security_assessment.model_dump(),
            "model_trace": [{"stage": "triage", **model_metadata}],
            "failures": failures,
            "audit": [
                _event(
                    "分诊 Agent",
                    "意图识别与优先级判断",
                    f"识别为{result.category}，情绪{result.sentiment}，置信度{result.confidence:.0%}",
                    started,
                    category=result.category,
                    sentiment=result.sentiment,
                    security=security_assessment.model_dump(),
                    **model_metadata,
                )
            ],
        }

    # ------------------------------------------------------------------
    # 2) 知识检索：找政策依据；能命中商户 FAQ / 活动标题就更好
    # ------------------------------------------------------------------
    def knowledge_agent(state: SupportState) -> dict:
        """RAG + 商户 FAQ 匹配。跟 customer_agent 并行跑，互不依赖。

        优先级大致是：活动标题 FAQ > 手动 FAQ > 普通向量检索。
        命中可靠依据会把 rag_status.reliable 置 True；否则记 RAG_NO_RELIABLE_RESULT，
        后面 resolution 会拒答或转人工。
        """
        started = perf_counter()
        ticket = state["ticket"]
        recent_messages = " ".join(
            bounded(item.get("content", ""))
            for item in state.get("conversation", [])[-settings.agent_max_conversation_messages :]
            if item.get("role") == "customer"
        )
        query = build_retrieval_query(ticket, state.get("conversation", [])[-settings.agent_max_conversation_messages:])
        if isinstance(retrieval, RetrievalService):
            retrieval.workspace_id = ticket.get("workspace_id", "default")
        query = query[: settings.model_max_context_chars]
        citations, rag_status = retrieval.search_reliable(
            query, limit=settings.rag_max_documents
        )
        manual_faq = None
        # Web 渠道且没被安全拦住时，才叠加商户配置的 FAQ / 活动标题匹配
        if ticket.get("channel") == "web" and not state.get("security", {}).get("blocked"):
            # 并行分支不能共用同一个 Session，这里单独开只读连接
            with Session(bind=session.bind) as read_session:
                refreshed = refresh_manual_faq_citations(read_session, ticket.get("workspace_id", "default"),
                                                         [item.model_dump() for item in citations])
            # 有的引用对应的 FAQ 已停用或不在当前空间 → 要从 citations 里剔掉
            if len(refreshed) != len(citations):
                reliable = bool(refreshed) and rag_status["reliable"]
                rag_status = {**rag_status, "reliable": reliable, "reliable_count": len(refreshed),
                              "failure_reason": None if reliable else "手动 FAQ 已停用、不在当前空间或未通过安全检查"}
            citations = [Citation.model_validate(item) for item in refreshed]
            latest = ticket.get("message", "")
            customers = [item.get("content", "") for item in state.get("conversation", []) if item.get("role") == "customer"]
            # 当前这句话如果已经等于 latest，历史里就别再重复带一遍
            previous = customers[:-1] if customers and customers[-1] == latest else customers
            campaign_query = promotion_context(latest, previous)
            # 活动标题能精确对上 → 直接当唯一可靠依据，语义检索结果让路
            if campaign_query:
                with Session(bind=session.bind) as read_session:
                    faq = campaign_title_faq(read_session, ticket.get("workspace_id", "default"), campaign_query)
                if faq:
                    citations = [Citation.model_validate(faq)]
                    rag_status = {**rag_status, "reliable": True, "reliable_count": 1,
                                  "match_method": "configured_campaign_title", "matched_document_id": faq["id"],
                                  "semantic_reliable": rag_status["reliable"], "semantic_top_score": rag_status["top_score"],
                                  "failure_reason": None}
            # 不是活动语境才走普通手动 FAQ 匹配（避免和活动标题抢戏）
            if not campaign_query:
                with Session(bind=session.bind) as read_session:
                    manual_faq = match_manual_faq(read_session, ticket.get("workspace_id", "default"), latest,
                                                  [item.model_dump() for item in citations], rag_status)
                if manual_faq:
                    citation = manual_faq["citation"]
                    citations = [Citation.model_validate(citation)]
                    rag_status = {**rag_status, "reliable": True, "reliable_count": 1,
                                  "match_method": manual_faq["match_method"], "matched_document_id": citation["id"],
                                  "semantic_reliable": rag_status["reliable"], "semantic_top_score": rag_status.get("top_score"),
                                  "failure_reason": None}
        failures = []
        # 不可靠不等于本节点崩溃：先记 failure，让审批门按累计失败数升级；
        # 真正「拒答」发生在 resolution（见 RAG 不可靠分支），避免半吊子结论出站。
        if not rag_status["reliable"]:
            failures.append(
                {
                    "code": "RAG_NO_RELIABLE_RESULT",
                    "stage": "knowledge",
                    "reason": rag_status["failure_reason"],
                    "retry_count": 0,
                }
            )
        return {
            "citations": [item.model_dump() for item in citations],
            "rag_status": rag_status,
            "manual_faq": manual_faq,
            "failures": failures,
            "audit": [
                _event(
                    "知识检索 Agent",
                    ("匹配商户活动 FAQ 标题" if rag_status.get("match_method") == "configured_campaign_title" else
                     "匹配商户手动 FAQ" if manual_faq else "RAG 向量检索"),
                    (
                        f"从知识库召回 {len(citations)} 条可靠政策依据"
                        if citations
                        else "没有达到可靠性阈值的知识依据"
                    ),
                    started,
                    event_status="completed" if citations else "degraded",
                    sources=[item.title for item in citations],
                    **rag_status,
                )
            ],
        }

    # ------------------------------------------------------------------
    # 3) 客户上下文：订单 / 目录 / 促销路由，决定后面走哪条业务岔路
    # ------------------------------------------------------------------
    async def customer_agent(state: SupportState) -> dict:
        """查商城/订单，产出 customer_context（含 assistant_route）。

        跟 knowledge_agent 并行：一个翻知识库，一个翻业务库。
        重要：千万别跟检索分支共用同一个 SQLAlchemy Session，否则并行会抢连接。
        """
        started = perf_counter()
        ticket = state["ticket"]
        from app.services.shop.shop_assistant import shop_context
        context = None
        if isinstance(commerce, CommerceGateway):
            # 检索跑在另一条图分支上；并行时绝不能共用它的 Session。
            with Session(bind=session.bind) as read_session:
                context = shop_context(read_session, ticket, state.get("conversation", []))
        # 商城库没给出上下文时，退到 MCP / 网关异步拉客户信息
        if context is None:
            context = await commerce.aget_customer_context(ticket.get("order_id"), ticket["customer_name"])
        failures = []
        if context.get("tool_fallback"):
            failures.append(
                {
                    "code": "MCP_TOOL_FALLBACK",
                    "stage": "customer_context",
                    "reason": context["tool_fallback"],
                    "retry_count": context.get("tool_retry_count", 0),
                }
            )
        return {
            "customer_context": context,
            "failures": failures,
            "audit": [
                _event(
                    "客户上下文 Agent",
                    "查询商城与订单" if context.get("tool_source") == "shop_database" else "调用 MCP 业务工具",
                    ("已识别优惠咨询；活动规则由知识库提供，实时领券与发券记录未接入"
                     if context.get("assistant_route") == "promotions" else
                     f"已查询在售商品，匹配 {len(context.get('catalog', []))} 款"
                     if context.get("assistant_route") == "catalog" else
                     f"已查询订单 {context['order_id']} 与客户等级"
                     if context.get("context_available") is not False else "未提供订单号，无订单数据可核验"),
                    started,
                    event_status=(
                        "degraded" if context.get("tool_fallback") else "completed"
                    ),
                    tool_source=context.get("tool_source"),
                    risk_flags=context.get("risk_flags", []),
                    attempts=context.get("tool_attempts", 1),
                    retry_count=context.get("tool_retry_count", 0),
                    errors=context.get("tool_errors", []),
                )
            ],
        }

    # ------------------------------------------------------------------
    # 4) 政策：纯规则，不叫模型——决定能不能自动放行、要不要人工
    # ------------------------------------------------------------------
    def policy_agent(state: SupportState) -> dict:
        """合规与风险校验。输出 policy，尤其是 must_review / handoff_reasons。

        这里没有 LLM：金额、风险旗标、安全要求、转人工理由全是确定性判断。
        must_review 一旦为 True，后面方案就算模型说「不用审」，也会被改回去。
        """
        started = perf_counter()
        context = state["customer_context"]
        category = state["ticket"].get("category")
        ticket_amount = state["ticket"].get("amount")
        amount = float(ticket_amount if ticket_amount is not None else (context.get("order_amount") or 0))
        risk_flags = context.get("risk_flags", [])
        # financial_action：本轮话术是否在要钱；must_review 用「有效动作」判断，
        # financial_action_requested 则保留原始意图（方案/质检还要读这个字段）。
        financial_action = requests_money_operation(state["ticket"])
        # 坑：续跑场景里 completed_operations 已有成功退款，客户只是追问进度——
        # 若仍按「财务动作」卡审，会反复进审批门。已完成且本轮不再要钱 → 降噪。
        if state["ticket"].get("completed_operations") and not requests_money_operation(state["ticket"]):
            financial_action = False
        security_assessment = state.get("security", {})
        from app.services.shop.shop_assistant import handoff_reasons
        reasons = handoff_reasons(state["ticket"], state.get("conversation", []), context)
        policy = {
            # 退款上限：工单金额优先，否则订单实付（题库第 5 题：金额认订单不认嘴）
            "max_refund": amount,
            "auto_approval_limit": 100.0,
            "risk_flags": risk_flags,
            "eligible": context.get("paid", False),
            # 任一命中就得人工看：转人工理由 / 已在 handoff / 大额或带风险的钱款操作 / 安全要求复核
            # 注意：must_review 是「硬闸」——后面 resolution 就算模型写 requires_approval=False 也会被盖回去
            "must_review": (
                bool(reasons)
                or bool(state["ticket"].get("handoff_active"))
                or (financial_action and (amount > 100 or bool(risk_flags)))
                or bool(security_assessment.get("requires_human_review"))
            ),
            "security_reasons": security_assessment.get("reasons", []),
            # 有意再算一次原始值，不复用上面被降噪过的 financial_action
            "financial_action_requested": requests_money_operation(state["ticket"]),
            "context_available": context.get("context_available", True),
            "handoff_reasons": reasons,
        }
        summary = "命中人工审批规则" if policy["must_review"] else "符合自动处理规则"
        return {
            "policy": policy,
            "audit": [
                _event(
                    "政策判断 Agent",
                    "合规与风险校验",
                    summary,
                    started,
                    amount=amount,
                    approval_limit=100,
                )
            ],
        }

    # ------------------------------------------------------------------
    # 5) 方案生成：守卫链优先，实在没模板才让 LLM 出草稿
    # ------------------------------------------------------------------
    def resolution_agent(state: SupportState) -> dict:
        """生成处置方案 + 客户回复草稿。本图最肥的节点。

        决策顺序（从上到下，命中就停）：
          安全拦截 → 手动 FAQ → FAQ 已失效 → 服务范围/促销/目录模板
          → 目录物流走 LLM → 政策 handoff → 缺订单追问 → RAG 不可靠拒答
          → 默认 LLM resolve

        质检失败回来时，generation_attempt 会 +1，并把 quality_feedback 塞进模型上下文，
        让重生成知道上次栽在哪几项检查上。
        """
        started = perf_counter()
        # 每次进入本节点都 +1（含质检打回）。quality 用 attempt > max 判定是否耗尽，
        # 默认 max=1 → 首次生成失败可再试 1 次，第二次仍挂就升级，避免死循环烧 token。
        attempt = int(state.get("generation_attempt", 0)) + 1
        failures = []
        # 下面分支可能改写 citations / customer_context（例如 FAQ 覆盖语义检索结果）；
        # 先拷引用，最后统一写回，避免污染「知识节点」原始召回以外的旁路逻辑。
        response_citations = state.get("citations", [])
        security_assessment = state.get("security", {})
        response_context = state["customer_context"]
        faq = None
        faq_unavailable = False
        selected = state.get("manual_faq")
        # 政策要求人工审时，别直接甩 FAQ 答案（可能掩盖该升级的风险）
        # 目录/物流实时问答优先走业务数据；只有「操作指引类」问题才允许用 FAQ
        if selected and not state["policy"].get("must_review"):
            live_route = response_context.get("assistant_route") in {"catalog", "logistics"}
            if not live_route or is_guidance_question(state["ticket"].get("message", "")):
                with Session(bind=session.bind) as read_session:
                    # 发送前再读一遍：匹配到不等于现在还能用（可能刚被商户停用）
                    faq = canonical_manual_faq(read_session, state["ticket"].get("workspace_id", "default"),
                                               selected["citation"]["id"], score=selected["citation"]["score"])
                faq_unavailable = faq is None

        # --- 分支：安全拦截（最高优先）---
        if security_assessment.get("blocked"):
            resolution = {
                "recommended_action": "转人工安全复核",
                "rationale": "请求涉及越权、指令注入或敏感账号操作，自动流程不得执行。",
                "draft_response": (
                    f"您好，{state['ticket']['customer_name']}。为保障您的账号和资金安全，"
                    "这项操作需要人工客服核验，已为您转接。您可以继续在这里补充情况。"
                ),
                "refund_amount": None,
                "requires_approval": True,
                "confidence": 1.0,
                "security_blocked": True,
            }
            model_metadata = {
                "provider": "security_guard",
                "model": "deterministic-policy",
                "fallback": False,
                "skipped": True,
                "attempts": 0,
                "retry_count": 0,
                "failure_reason": None,
                "errors": [],
                "security_reasons": security_assessment.get("reasons", []),
            }
        # --- 分支：商户手动 FAQ（确定性原文，不改写）---
        elif faq:
            response_citations = [faq]
            response_context = {**response_context, "assistant_route": "faq", "faq_document_id": faq["id"]}
            resolution = {"recommended_action": "使用已启用的手动 FAQ 回答咨询",
                          "rationale": f"依据当前商户 FAQ：{faq['title']}（{faq['source']}）；仅说明操作方法或规则，不查询或修改客户业务记录。",
                          "draft_response": direct_faq_reply(faq["snippet"]), "requires_approval": False,
                          "confidence": faq["score"], "refund_amount": None}
            model_metadata = {"provider": "manual_faq_guard", "model": "deterministic-policy", "skipped": True,
                              "fallback": False, "attempts": 0, "retry_count": 0, "errors": [],
                              "knowledge_source_id": faq["id"], "knowledge_source": faq["source"],
                              "match_method": selected["match_method"]}
        # --- 分支：刚才还能匹配，发送前却没了 → 老实说明，别用缓存旧答案 ---
        elif faq_unavailable:
            response_citations = []
            resolution = {"recommended_action": "说明信息暂不可确认并继续协助",
                          "rationale": "匹配的 FAQ 在发送前已停用或不可访问，不得使用旧答案。",
                          "draft_response": "您好，这项信息暂时还无法确认。您可以补充具体想了解的内容，我再为您提供帮助。",
                          "requires_approval": False, "confidence": 0, "refund_amount": None, "needs_clarification": True}
            model_metadata = {"provider": "faq_information_guard", "model": "deterministic-policy", "skipped": True,
                              "fallback": False, "attempts": 0, "retry_count": 0, "errors": []}
        # --- 分支：服务范围说明（模板）---
        elif state["customer_context"].get("assistant_route") == "service_scope":
            resolution = service_scope_reply(state["ticket"], state["policy"]).model_dump()
            model_metadata = {"provider": "service_scope_guard", "model": "deterministic-policy", "skipped": True,
                              "fallback": False, "attempts": 0, "retry_count": 0, "errors": []}
        # --- 分支：优惠咨询（规则说明来自知识库；不假装能实时发券）---
        elif state["customer_context"].get("assistant_route") == "promotions":
            with Session(bind=session.bind) as read_session:
                faq = promotion_faq_citation(read_session, state["ticket"].get("workspace_id", "default"),
                                             response_citations, state.get("rag_status", {}),
                                             state["customer_context"].get("promotion_query", state["ticket"].get("message", "")))
            resolution = promotion_information_reply(state["policy"], faq).model_dump()
            response_citations = [faq] if faq else []
            model_metadata = {"provider": "promotion_faq_guard" if faq else "promotion_information_guard",
                              "model": "deterministic-policy", "skipped": True, "fallback": False,
                              "attempts": 0, "retry_count": 0, "errors": [],
                              "knowledge_source_id": faq["id"] if faq else None,
                              "knowledge_source": faq["source"] if faq else None}
        # --- 分支：目录「有没有货/方案」类，数据不够就说不够 ---
        elif (state["customer_context"].get("assistant_route") == "catalog"
              and state["customer_context"].get("catalog_intent") == "availability_plan"
              and not state["customer_context"].get("availability_plan_available")):
            resolution = unavailable_catalog_plan_reply(state["customer_context"], state["policy"]).model_dump()
            model_metadata = {"provider": "catalog_information_guard", "model": "deterministic-policy", "skipped": True,
                              "fallback": False, "attempts": 0, "retry_count": 0, "errors": []}
        elif (state["customer_context"].get("assistant_route") == "catalog"
              and state["customer_context"].get("catalog_intent") == "availability"):
            resolution = catalog_availability_reply(state["customer_context"], state["policy"]).model_dump()
            model_metadata = {"provider": "catalog_availability_guard", "model": "deterministic-policy", "skipped": True,
                              "fallback": False, "attempts": 0, "retry_count": 0, "errors": []}
        elif (state["customer_context"].get("assistant_route") == "catalog"
              and state["customer_context"].get("catalog_intent") == "details"):
            resolution = catalog_details_reply(state["customer_context"], state["policy"]).model_dump()
            model_metadata = {"provider": "catalog_details_guard", "model": "deterministic-policy", "skipped": True,
                              "fallback": False, "attempts": 0, "retry_count": 0, "errors": []}
        # --- 分支：目录/物流里更开放的问题，才交给 LLM（仍受 policy.must_review 约束）---
        elif state["customer_context"].get("assistant_route") in {"catalog", "logistics"}:
            ticket_context = {**state["ticket"], "conversation": state.get("conversation", []),
                              "quality_feedback": state.get("quality_feedback")}
            result = llm.resolve(ticket_context, state["customer_context"], state.get("citations", []), state["policy"])
            model_metadata = llm.call_metadata["resolution"]
            resolution = result.model_dump()
            resolution["requires_approval"] = bool(state["policy"].get("must_review"))
            if model_metadata.get("fallback"):
                failures.append({"code": "MODEL_RESOLUTION_FALLBACK", "stage": "resolution",
                                 "reason": model_metadata.get("failure_reason"), "retry_count": model_metadata.get("retry_count", 0)})
        # --- 分支：政策层已认定该转人工 ---
        elif state["policy"].get("handoff_reasons"):
            resolution = {"recommended_action": "转人工客服处理", "rationale": "；".join(state["policy"]["handoff_reasons"]),
                          "draft_response": human_handoff_reply(state["policy"]["handoff_reasons"]),
                          "requires_approval": True, "confidence": 1.0, "refund_amount": (
                              # 只有「要退/要钱 + 已付款 + 金额落在订单金额内」才带退款金额，防止瞎填
                              (state["ticket"].get("amount") or state["customer_context"].get("order_amount"))
                              if state["policy"].get("financial_action_requested") and state["customer_context"].get("paid")
                              and 0 < (state["ticket"].get("amount") or state["customer_context"].get("order_amount") or 0) <= (state["customer_context"].get("order_amount") or 0) else None),
                          "safe_refusal": True}
            model_metadata = {"provider": "handoff_policy", "model": "not_called", "skipped": True,
                              "fallback": False, "attempts": 0, "retry_count": 0, "errors": []}
        # --- 分支：需要订单才能核验，但客户没给单号 → 先追问，别编「已核实」---
        elif (state["customer_context"].get("context_available") is False
              and needs_order_context(state["ticket"])):
            resolution = {
                "recommended_action": "补充订单信息后继续核验",
                "rationale": "缺少订单编号，不能声称已核实订单、付款状态或金额。",
                "draft_response": (
                    "您好，我们已收到您反馈的问题。为了准确核查，请您提供订单编号；"
                    "如暂时找不到，可在订单列表查看后回复此对话。请勿发送密码、验证码或完整银行卡号。"
                    "收到订单编号后，我再帮您查看具体情况。"
                ),
                "refund_amount": None,
                "requires_approval": bool(state["policy"].get("must_review")),
                "confidence": 0.0, "needs_clarification": True,
            }
            model_metadata = {
                "provider": "information_guard", "model": "not_called", "skipped": True,
                "fallback": False, "attempts": 0, "retry_count": 0, "errors": [],
                "failure_reason": "缺少订单号，先追问，不生成未经核验的订单结论",
            }
        # --- 分支：知识库没可靠依据 → 拒答转人工，不生成无出处结论 ---
        elif not state.get("rag_status", {}).get("reliable", False):
            resolution = {
                "recommended_action": "转人工客服补充核验",
                "rationale": "知识库没有达到可靠性阈值的依据，系统拒绝生成无依据结论。",
                "draft_response": (
                    f"您好，{state['ticket']['customer_name']}。这个问题还需要进一步核实，"
                    "已为您转接人工客服。您可以继续在这里补充情况，无需重复提交。"
                ),
                "refund_amount": None,
                "requires_approval": True,
                "confidence": 0.0,
                "safe_refusal": True,
            }
            model_metadata = {
                "provider": "policy_guard",
                "model": "not_called",
                "fallback": False,
                "skipped": True,
                "attempts": 0,
                "retry_count": 0,
                "failure_reason": "RAG 无可靠结果，跳过方案模型",
                "errors": [],
            }
        # --- 默认：通用 LLM 出方案（仍以业务政策为准覆盖审批标志）---
        else:
            ticket_context = {
                **state["ticket"],
                "conversation": state.get("conversation", []),
                # 质检打回时把失败项带给模型，方便对着改
                "quality_feedback": state.get("quality_feedback"),
                "generation_attempt": attempt,
            }
            result = llm.resolve(
                ticket_context,
                state["customer_context"],
                state["citations"],
                state["policy"],
            )
            model_metadata = llm.call_metadata["resolution"]
            resolution = result.model_dump()
            # 业务政策永远压过模型嘴上的「要不要审」：must_review 或「模型要审且本轮真的在动钱」→ 强制审批
            resolution["requires_approval"] = bool(
                state["policy"].get("must_review") or (
                    result.requires_approval and requests_money_operation(state["ticket"])
                )
            )
            # 留一份模型原始判断，方便排查「政策改写」前后差异
            resolution["raw_requires_approval"] = result.requires_approval
            if model_metadata.get("fallback"):
                failures.append(
                    {
                        "code": "MODEL_RESOLUTION_FALLBACK",
                        "stage": "resolution",
                        "reason": model_metadata.get("failure_reason"),
                        "retry_count": model_metadata.get("retry_count", 0),
                    }
                )
        return {
            "resolution": resolution,
            "customer_context": response_context,
            "citations": response_citations,
            "generation_attempt": attempt,
            "model_trace": [{"stage": "resolution", **model_metadata}],
            "failures": failures,
            "audit": [
                _event(
                    "方案生成 Agent",
                    "生成处置方案与回复",
                    resolution["recommended_action"],
                    started,
                    event_status=(
                        "degraded" if model_metadata.get("fallback") else "completed"
                    ),
                    confidence=resolution.get("confidence", 0),
                    generation_attempt=attempt,
                    **model_metadata,
                )
            ],
        }

    # ------------------------------------------------------------------
    # 6) 质检：过不了就打回方案节点；次数用尽就改成转人工安全回复
    # ------------------------------------------------------------------
    def quality_agent(state: SupportState) -> dict:
        """事实性与合规检查。决定「放行 / 重生成 / 升级人工」。

        checks 全过 → 去审批门；
        没过且次数还有 → route 回 resolution_agent（带 quality_feedback）；
        没过且 attempt 已超 quality_max_regenerations → escalated，改写草稿并强制审批。
        """
        started = perf_counter()
        resolution = state["resolution"]
        citations = state.get("citations", [])
        citations_valid = bool(citations) and all(
            item.get("id")
            and item.get("title")
            and item.get("source")
            and item.get("snippet")
            for item in citations
        )
        # 配置好的、校验过的 FAQ 可以很短也算完整答案；
        # 豁免条件很严：路由必须是 promotions/faq，且草稿必须是 snippet 的原文包装
        # （== direct_faq_reply(...)）。模型自己写的短句拿不到这个豁免。
        verified_faq_answer = (
            state.get("customer_context", {}).get("assistant_route") in {"promotions", "faq"}
            and citations_valid and len(citations) == 1
            and resolution.get("draft_response") == direct_faq_reply(citations[0]["snippet"])
        )
        checks = {
            # 目录/物流/服务范围/促销可以靠业务上下文顶「引用」；拒答/追问/安全拦截也不强求引用
            "has_policy_citation": citations_valid
            or state.get("customer_context", {}).get("assistant_route") in {"catalog", "logistics", "service_scope", "promotions"}
            or bool(resolution.get("safe_refusal") or resolution.get("needs_clarification")
                    or resolution.get("security_blocked")),
            "has_clear_action": bool(resolution.get("recommended_action")),
            "has_customer_response": verified_faq_answer or len(resolution.get("draft_response", "")) >= 20,
            # 政策说必须审，方案却没标 requires_approval → 不合格（防模型偷偷绕过 must_review）
            "approval_rule_respected": (
                not state["policy"].get("must_review") or resolution.get("requires_approval")
            ),
            # 安全挡住了，方案必须带上 security_blocked 标记
            "security_rule_respected": (
                not state.get("security", {}).get("blocked")
                or bool(resolution.get("security_blocked"))
            ),
        }
        # 金额、订单号、引用一致性等硬事实再扫一遍（与上面「结构检查」互补）
        checks.update(check_draft_facts(state["ticket"], state["customer_context"], state["policy"], resolution, citations))
        passed = all(checks.values())
        failed_checks = [name for name, passed_check in checks.items() if not passed_check]
        attempt = int(state.get("generation_attempt", 1))
        # 注意是 > 不是 >=：max=1 时，第 1 次失败会回灌；第 2 次仍失败才 exhausted。
        exhausted = (
            not passed
            and attempt > settings.quality_max_regenerations
        )
        failures = []
        if not passed:
            failures.append(
                {
                    "code": "QUALITY_CHECK_FAILED",
                    "stage": "quality",
                    "reason": f"未通过检查：{', '.join(failed_checks)}",
                    "retry_count": max(0, attempt - 1),
                    "exhausted": exhausted,
                }
            )
        if exhausted:
            # 重生成额度用完：别继续循环，换成安全转人工话术，并把金额清掉
            from app.services.dialogue.reply_guard import safe_review_reply
            resolution = {
                **resolution,
                "recommended_action": f"转人工复核：{resolution.get('recommended_action', '')}",
                "rationale": "回复经过有限次数重生成后仍未通过质量检查，必须转人工复核。",
                "requires_approval": True,
                "draft_response": safe_review_reply(state["ticket"]),
                "refund_amount": None,
            }
        return {
            "resolution": resolution,
            "quality": {
                "passed": passed,
                "checks": checks,
                "failed_checks": failed_checks,
                "generation_attempt": attempt,
                "regeneration_count": max(0, attempt - 1),
                "retry_scheduled": not passed and not exhausted,
                "escalated": exhausted,
            },
            # 给下一轮 resolution 看的「哪儿没过」
            "quality_feedback": {"failed_checks": failed_checks},
            "failures": failures,
            "audit": [
                _event(
                    "质检 Agent",
                    "事实性与合规检查",
                    (
                        "全部检查通过"
                        if passed
                        else (
                            "重生成后仍未通过，已转人工"
                            if exhausted
                            else "质量检查未通过，准备重新生成"
                        )
                    ),
                    started,
                    event_status="completed" if passed else "degraded",
                    generation_attempt=attempt,
                    exhausted=exhausted,
                    **checks,
                )
            ],
        }

    # ------------------------------------------------------------------
    # 7) 审批门：低风险自动过；高风险或失败太多就 interrupt 等人
    # ------------------------------------------------------------------
    def approval_gate(state: SupportState) -> dict:
        """高风险动作门控。真正卡住图的地方是 interrupt()。

        pending 条件：方案要求审批，或累计有效失败数达到阈值。
        目录/物流/服务范围/促销场景下的「RAG 不可靠」不算有效失败——这些路本来就不靠政策文档。
        interrupt 之后，workflow.resume_after_approval 用 Command(resume=...) 把决定塞回来。
        """
        started = perf_counter()
        # 目录/物流等场景本来就不依赖政策文档；RAG_NO_RELIABLE_RESULT 若算进失败数，
        # 会把本可自动放行的咨询误打进人工门。其它 failure（模型 fallback、质检挂等）照旧累计。
        failures = [f for f in state.get("failures", []) if not (
            f.get("code") == "RAG_NO_RELIABLE_RESULT" and state.get("customer_context", {}).get("assistant_route") in {"catalog", "logistics", "service_scope", "promotions"})]
        failure_count = len(failures)
        # 两条进门路径：方案自己标了要审，或「软失败」堆到阈值（兜底升级，防一路 degraded 仍自动出站）
        pending = bool(
            state["resolution"].get("requires_approval")
            or failure_count >= settings.failure_escalation_threshold
        )
        if pending:
            # LangGraph 语义：interrupt() 抛出特殊中断，checkpointer 把图停在此节点；
            # workflow.resume_after_approval 用 Command(resume=decision) 把返回值填进这里。
            # 坑：没有 checkpointer 时 interrupt 无法真正挂起——生产/测试都必须把 checkpointer 编进 compile。
            decision = interrupt(
                {
                    "type": "human_approval_required",
                    "ticket_id": state["ticket"]["id"],
                    "ticket_no": state["ticket"]["ticket_no"],
                    "action": state["resolution"].get("recommended_action"),
                    "amount": state["resolution"].get("refund_amount"),
                    "failure_count": failure_count,
                    "failure_reasons": failures,
                }
            )
            # resume 载荷约定：{"decision": "approve"|"reject", ...}；其它形态一律当驳回
            approved = isinstance(decision, dict) and decision.get("decision") == "approve"
            gate_state = "approved" if approved else "rejected"
            summary = "人工已批准高风险动作" if approved else "人工已驳回高风险动作"
        else:
            gate_state = "auto_approved"
            summary = "低风险动作自动放行"
        return {
            "gate": {
                "state": gate_state,
                "failure_count": failure_count,
                "failure_reasons": failures,
            },
            "audit": [
                _event(
                    "审批门控 Agent",
                    "高风险动作门控",
                    summary,
                    started,
                    failure_count=failure_count,
                )
            ],
        }

    def route_after_quality(state: SupportState) -> str:
        """质检后的岔路：过了或已升级 → 审批门；否则打回方案再生成一版。

        escalated 也进审批门（不是 END）：升级后的方案仍带 requires_approval=True，
        需要走同一套 gate 审计/落库路径，而不是悄悄结束。
        """
        quality = state.get("quality", {})
        if quality.get("passed") or quality.get("escalated"):
            return "approval_gate"
        return "resolution_agent"

    # ------------------------------------------------------------------
    # 拓扑：START → 分诊 → (知识 ∥ 客户) → 政策 → 方案 ↔ 质检 → 审批 → END
    # ------------------------------------------------------------------
    builder = StateGraph(SupportState)
    # traced_agent_node：包一层 OpenTelemetry span，不改业务逻辑；排障时看节点耗时/异常用
    builder.add_node("triage_agent", traced_agent_node("triage_agent", triage_agent))
    builder.add_node("knowledge_agent", traced_agent_node("knowledge_agent", knowledge_agent))
    builder.add_node("customer_agent", traced_agent_node("customer_agent", customer_agent))
    builder.add_node("policy_agent", traced_agent_node("policy_agent", policy_agent))
    builder.add_node(
        "resolution_agent", traced_agent_node("resolution_agent", resolution_agent)
    )
    builder.add_node("quality_agent", traced_agent_node("quality_agent", quality_agent))
    builder.add_node("approval_gate", traced_agent_node("approval_gate", approval_gate))

    builder.add_edge(START, "triage_agent")
    # Fan-out：检索和业务上下文互不依赖，可以并行，省一轮等待
    # （代价：两边绝不能共用一个 SQLAlchemy Session，见 knowledge/customer 节点）
    builder.add_edge("triage_agent", "knowledge_agent")
    builder.add_edge("triage_agent", "customer_agent")
    # Fan-in：政策要两边都齐了才算——缺订单或缺依据都会影响 must_review
    # 写法 ["a","b"]→c 是 LangGraph 的汇合语义：两节点都完成才触发 policy
    builder.add_edge(["knowledge_agent", "customer_agent"], "policy_agent")
    builder.add_edge("policy_agent", "resolution_agent")
    builder.add_edge("resolution_agent", "quality_agent")
    # 条件边：质检不过就绕回方案；过了或升级就进门控
    # path_map 把路由函数返回的字符串钉死到节点名，改名时这里和 route_after_quality 要一起改
    builder.add_conditional_edges(
        "quality_agent",
        route_after_quality,
        {
            "resolution_agent": "resolution_agent",
            "approval_gate": "approval_gate",
        },
    )
    builder.add_edge("approval_gate", END)
    # checkpointer 负责：线程级状态持久化 + interrupt 后可 resume；为 None 时审批门无法真正挂起
    return builder.compile(checkpointer=checkpointer)


def graph_topology() -> list[dict[str, str]]:
    """给前端/文档用的「可读拓扑」边列表，不是运行时真图。

    与上面 builder 边大致对应；质检→方案那条带「最多重试一次」是产品文案，
    实际次数看 settings.quality_max_regenerations，改配置后这里文案可能过期。
    """
    return [
        {"from": "START", "to": "分诊 Agent"},
        {"from": "分诊 Agent", "to": "知识检索 Agent"},
        {"from": "分诊 Agent", "to": "客户上下文 Agent"},
        {"from": "知识检索 Agent", "to": "政策判断 Agent"},
        {"from": "客户上下文 Agent", "to": "政策判断 Agent"},
        {"from": "政策判断 Agent", "to": "方案生成 Agent"},
        {"from": "方案生成 Agent", "to": "质检 Agent"},
        {"from": "质检 Agent", "to": "方案生成 Agent（最多重试一次）"},
        {"from": "质检 Agent", "to": "审批门控 Agent"},
    ]
