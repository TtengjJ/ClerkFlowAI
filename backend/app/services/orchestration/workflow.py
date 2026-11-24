"""客服 Agent 工作流的「跑图 + 落库」层。

跟 question_routing.py 的分工：
  - question_routing：这一轮客户提问走自动回复还是转人工（对外结果）
  - 本文件：真正拉起 LangGraph、落 Checkpoint、写 ticket.assessment、挂审批单

核心入口就两个：
  - analyze()              ：从头（或续跑 running 断点）跑一轮分析
  - resume_after_approval()：人工点了同意/驳回后，把图从中断处唤醒继续跑
"""
from datetime import datetime, timezone
from time import perf_counter
from uuid import uuid4

from langgraph.types import Command
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.agents.graph import build_support_graph
from app.models import Approval, AuditEvent, Ticket, TicketAccess, ToolExecution, WorkflowCheckpoint, utc_now
from app.schemas import Citation, CustomerFeedbackOut, TicketDetail
from app.services.orchestration.checkpoint import SQLAlchemyCheckpointSaver
from app.services.orchestration.confidence import calculate_confidence
from app.core.observability import current_trace_id, trace_url, traced_workflow
from app.services.identity.security import redact_conversation, redact_text
from app.services.orchestration.metering import meter_workflow


class WorkflowService:
    def __init__(
        self,
        session: Session,
        *,
        graph_dependencies: dict | None = None,
    ) -> None:
        self.session = session
        # 测试或特殊场景可注入假依赖（假 LLM / 假工具），生产一般为空
        self.graph_dependencies = graph_dependencies or {}
        # question_routing 会把本轮 QuestionRoute.request_time 灌进来，方便按时间窗对账
        self.submitted_at = None
        self.task_id = None

    @traced_workflow("analyze")
    @meter_workflow("analyze")
    async def analyze(self, ticket: Ticket) -> TicketDetail:
        """跑一轮完整（或续跑）客服图，结果写回 ticket + checkpoint。

        三种开局：
          1) 已在 waiting_approval → 直接返回当前详情，不重跑（等真人审）
          2) 没有 checkpoint，或状态不是 running → 开新 thread，重建 initial_state
          3) status=running → 不重建 state，用已有 thread_id 让 checkpointer 续跑
        """
        workflow_started = perf_counter()
        previous_assessment = dict(ticket.assessment or {})
        conversation = ticket_conversation(ticket)
        # 进图之前先脱敏：姓名、手机号等不要进模型上下文
        safe_conversation = redact_conversation(conversation)
        checkpoint = self.session.scalar(
            select(WorkflowCheckpoint).where(WorkflowCheckpoint.ticket_id == ticket.id)
        )
        # 已经卡在审批门：analyze 再进来也不动，避免把「等审批」冲掉
        if checkpoint and checkpoint.status == "waiting_approval":
            return ticket_to_detail(self.session, ticket)

        initial_state = None
        if checkpoint is None or checkpoint.status != "running":
            # 新开一轮：换新 thread_id，清掉旧审批单，组装图的初始 state
            checkpoint = self._start_checkpoint(ticket, safe_conversation, checkpoint)
            self.session.execute(delete(Approval).where(Approval.ticket_id == ticket.id))
            self.session.commit()
            initial_state = {
                "ticket": {
                    "id": ticket.id,
                    "workspace_id": (self.session.get(TicketAccess, ticket.id).workspace_id
                                     if self.session.get(TicketAccess, ticket.id) else "default"),
                    "ticket_no": ticket.ticket_no,
                    "customer_name": redact_text(ticket.customer_name),
                    "customer_tier": ticket.customer_tier,
                    "channel": ticket.channel,
                    "owner_id": (self.session.get(TicketAccess, ticket.id).owner_id
                                 if self.session.get(TicketAccess, ticket.id) else None),
                    "customer_owned": bool(self.session.get(TicketAccess, ticket.id)),
                    "handoff_active": previous_assessment.get("handoff", {}).get("active", False),
                    # memory：给多轮对话用的「短期记忆」——原问题、最近客户话、历史反馈
                    "memory": {"original_question": safe_conversation[0].get("content", "") if safe_conversation else ticket.message,
                               "customer_turns": [m["content"] for m in safe_conversation if m.get("role") == "customer"][-20:],
                               "customer_feedback": previous_assessment.get("customer_feedback_history", [])[-10:]},
                    "subject": redact_text(ticket.subject),
                    "message": redact_text(ticket.message),
                    "priority": ticket.priority,
                    "category": ticket.category,
                    "order_id": ticket.order_id,
                    "amount": ticket.amount,
                    # 已经成功执行过的工具结果带进图，避免同一工单重复扣款/发券之类
                    "completed_operations": [
                        {"tool_name": item.tool_name, "result": item.result}
                        for item in self.session.scalars(select(ToolExecution).where(
                            ToolExecution.ticket_id == ticket.id, ToolExecution.status == "completed",
                        )).all()
                    ],
                },
                "conversation": safe_conversation,
                "model_trace": [],
                "audit": [],
                "errors": [],
                "failures": [],
                "generation_attempt": 0,
            }
        # status=running 时 initial_state 仍是 None：ainvoke(None, config) 会从 checkpointer 恢复
        graph = build_support_graph(
            self.session,
            checkpointer=SQLAlchemyCheckpointSaver(),
            **self.graph_dependencies,
        )
        config = {"configurable": {"thread_id": checkpoint.thread_id}}
        state = await graph.ainvoke(initial_state, config)
        snapshot = await graph.aget_state(config)
        self.session.refresh(checkpoint)
        # LangGraph interrupt（审批门）→ 本轮不算跑完，要挂 pending_approval
        waiting_for_approval = _snapshot_has_interrupt(snapshot)
        return self._persist_state(
            ticket,
            checkpoint,
            state,
            previous_assessment=previous_assessment,
            waiting_for_approval=waiting_for_approval,
            workflow_duration_ms=round((perf_counter() - workflow_started) * 1000, 3),
        )

    @traced_workflow("resume_after_approval")
    @meter_workflow("resume_after_approval")
    async def resume_after_approval(
        self,
        ticket: Ticket,
        *,
        decision: str,
        reviewer: str,
        note: str,
    ) -> TicketDetail:
        """人工审批通过/驳回后，用 Command(resume=...) 把图从 interrupt 处叫醒。

        decision 一般是 approve / reject，会一路传到图里的审批节点。
        若唤醒后仍有 interrupt，说明状态机坏了，直接抛错，别假装成功。
        """
        workflow_started = perf_counter()
        checkpoint = self.session.scalar(
            select(WorkflowCheckpoint).where(WorkflowCheckpoint.ticket_id == ticket.id)
        )
        if checkpoint is None or checkpoint.status != "waiting_approval":
            raise ValueError("该工单没有可恢复的人工审批 Checkpoint")

        previous_assessment = dict(ticket.assessment or {})
        graph = build_support_graph(
            self.session,
            checkpointer=SQLAlchemyCheckpointSaver(),
            **self.graph_dependencies,
        )
        config = {"configurable": {"thread_id": checkpoint.thread_id}}
        # update：审批期间客户可能又聊了几句，把最新脱敏会话带进图
        # resume：把审批人的决定塞回 interrupt 等待点
        state = await graph.ainvoke(
            Command(
                update={
                    "conversation": redact_conversation(ticket_conversation(ticket))
                },
                resume={
                    "decision": decision,
                    "reviewer": reviewer,
                    "note": note,
                }
            ),
            config,
        )
        snapshot = await graph.aget_state(config)
        if _snapshot_has_interrupt(snapshot):
            raise RuntimeError("审批已提交，但 Agent 工作流仍处于中断状态")
        self.session.refresh(checkpoint)
        checkpoint.resumed_at = utc_now()
        return self._persist_state(
            ticket,
            checkpoint,
            state,
            previous_assessment=previous_assessment,
            waiting_for_approval=False,
            decision=decision,
            workflow_duration_ms=round((perf_counter() - workflow_started) * 1000, 3),
        )

    def _start_checkpoint(
        self,
        ticket: Ticket,
        conversation: list[dict],
        checkpoint: WorkflowCheckpoint | None,
    ) -> WorkflowCheckpoint:
        """开新一轮图执行用的 Checkpoint：换新 thread_id，旧断点信息清零。

        为什么每次新开都换 thread_id？
          LangGraph 按 thread_id 存状态；复用旧 id 会跟上次半成品缠在一起。
          新 uuid 等于告诉 checkpointer：「这是全新一局」。
        """
        thread_id = f"{ticket.id}:{uuid4().hex}"
        if checkpoint is None:
            checkpoint = WorkflowCheckpoint(
                ticket_id=ticket.id,
                thread_id=thread_id,
            )
            self.session.add(checkpoint)
        else:
            # 复用同一行记录，但内容整页翻新（status 可能是 completed / superseded 等）
            checkpoint.thread_id = thread_id
            checkpoint.checkpoint_id = None
            checkpoint.current_node = "START"
            checkpoint.next_node = "triage_agent"
            checkpoint.status = "running"
            checkpoint.state = {}
            checkpoint.tool_results = []
            checkpoint.audit_count = 0
            checkpoint.resumed_at = None
            checkpoint.completed_at = None
        checkpoint.conversation = conversation
        checkpoint.updated_at = utc_now()
        self.session.commit()
        self.session.refresh(checkpoint)
        return checkpoint

    def _persist_state(
        self,
        ticket: Ticket,
        checkpoint: WorkflowCheckpoint,
        state: dict,
        *,
        previous_assessment: dict,
        waiting_for_approval: bool,
        decision: str | None = None,
        workflow_duration_ms: float = 0.0,
    ) -> TicketDetail:
        """把图跑完（或卡在审批）后的 state 刷进 ticket / Approval / AuditEvent。

        这里是业务侧真正「看得见结果」的地方：
          分类、置信度、草稿、是否要审批、handoff、可观测性……全都在这落章。
        """
        triage = state["triage"]
        resolution = state["resolution"]
        citations = state.get("citations", [])
        model_trace = state.get("model_trace", [])
        # 置信度不是模型嘴上说的，而是综合分诊/引用/上下文/质检算出来的
        confidence_breakdown = calculate_confidence(
            triage=triage,
            citations=citations,
            customer_context=state["customer_context"],
            quality=state["quality"],
            resolution=resolution,
            model_trace=model_trace,
        )
        failures = state.get("failures", [])
        # resilience：给排障看的「这轮有多坎坷」——失败次数、重试、RAG、质检重生、是否升人工
        resilience = {
            "failures": failures,
            "failure_count": len(failures),
            "model_retry_counts": {
                str(item.get("stage", "unknown")): int(item.get("retry_count", 0))
                for item in model_trace
            },
            "tool_retry_count": int(
                state.get("customer_context", {}).get("tool_retry_count", 0)
            ),
            "rag": state.get("rag_status", {}),
            "quality_regeneration_count": int(
                state.get("quality", {}).get("regeneration_count", 0)
            ),
            "escalated_to_human": waiting_for_approval,
        }
        # ---- 同步工单主字段（列表页能直接筛到的那些）----
        ticket.category = triage["category"]
        # 只有工具真从店铺库查到了可用上下文，才回写 order_id，避免幻觉订单号污染主表
        if state["customer_context"].get("tool_source") == "shop_database" and state["customer_context"].get("context_available"):
            ticket.order_id = state["customer_context"].get("order_id")
        ticket.priority = triage["priority"]
        ticket.sentiment = triage["sentiment"]
        ticket.confidence = confidence_breakdown["final_score"]
        ticket.customer_name = redact_text(ticket.customer_name)
        ticket.subject = redact_text(ticket.subject)
        ticket.message = redact_text(ticket.message)
        ticket.recommended_action = redact_text(resolution["recommended_action"])
        messages = ticket_conversation(ticket)
        # 审批通过后若会话末尾已是客服回复（且不是转人工那句 ack），就别再覆盖草稿，
        # 免得把已经发出去的话又改回「未发送草稿」语义。
        ticket.draft_response = (
            None
            if decision and previous_assessment.get("sent_response")
            and messages and messages[-1].get("role") == "support"
            and messages[-1].get("id") != previous_assessment.get("handoff_ack_id")
            else redact_text(resolution["draft_response"])
        )
        ticket.requires_approval = resolution["requires_approval"]
        # ---- 链路追踪：当前 trace + 历史 trace（最多留 10 个）----
        active_trace_id = current_trace_id()
        previous_observability = dict(previous_assessment.get("observability") or {})
        trace_history = list(previous_observability.get("trace_history") or [])
        previous_trace_id = previous_observability.get("trace_id")
        if previous_trace_id and previous_trace_id != active_trace_id:
            trace_history.append(previous_trace_id)
        observability = {
            "provider": "opentelemetry",
            "trace_id": active_trace_id,
            "trace_url": trace_url(active_trace_id),
            "trace_history": list(dict.fromkeys(trace_history))[-10:],
            "workflow_duration_ms": workflow_duration_ms,
        }
        # assessment 是「这一轮分析的完整快照」；question_routing 后面会再往上面叠 conversation / handoff
        ticket.assessment = {
            "intent": triage["intent"],
            "rationale": resolution["rationale"],
            "refund_amount": resolution.get("refund_amount"),
            "resolution": {
                **resolution,
                "draft_response": redact_text(resolution.get("draft_response")),
                "rationale": redact_text(resolution.get("rationale")),
            },
            "customer_context": state["customer_context"],
            "policy": state["policy"],
            "security": state.get("security", {}),
            "quality": state["quality"],
            "gate": state.get("gate") or {"state": "pending"},
            "model_trace": model_trace,
            "citations": citations,
            "confidence_breakdown": confidence_breakdown,
            "resilience": resilience,
            "observability": observability,
            "conversation": redact_conversation(
                previous_assessment.get("conversation")
                or state.get("conversation")
                or ticket_conversation(ticket)
            ),
            # 本轮卡在审批，或历史上已经 handoff 过，都算 active
            "handoff": {"active": waiting_for_approval or previous_assessment.get("handoff", {}).get("active", False),
                        "reasons": state.get("policy", {}).get("handoff_reasons", [])},
            "memory": state.get("ticket", {}).get("memory", {}),
        }
        # 这些字段属于「已经发生过的对外事实」，分析轮不能抹掉
        for key in ("sent_response", "sent_at", "customer_feedback_history", "handoff_ack_id"):
            if previous_assessment.get(key):
                ticket.assessment[key] = (
                    redact_text(previous_assessment[key])
                    if key == "sent_response"
                    else previous_assessment[key]
                )
        # 以「图是否 interrupt」为准覆盖 requires_approval（比 resolution 里的布尔更可信）
        ticket.requires_approval = waiting_for_approval
        if waiting_for_approval:
            ticket.status = "pending_approval"
        elif decision == "reject":
            ticket.status = "needs_review"
            ticket.resolution = "人工驳回，转交客服复核"
        elif decision == "approve":
            messages = ticket_conversation(ticket)
            # 审批通过且末尾已是客服话 → 等客户；否则还在处理中
            ticket.status = (
                "awaiting_customer"
                if messages and messages[-1].get("role") == "support"
                else "in_progress"
            )
            ticket.resolution = resolution["recommended_action"]
        else:
            # 普通 analyze 跑完、未挂审批
            ticket.status = "in_progress"
            ticket.resolution = resolution["recommended_action"]

        # ---------- 挂/刷新审批单（只有 interrupt 时才进）----------
        # 金额怎么定：不能光看模型有没有填 refund_amount；
        # 要有「客户明确要退钱 + 已付款订单事实对得上 + 质检过 + 不是安全误报」才把金额写进审批。
        if waiting_for_approval:
            approval_action = resolution["recommended_action"]
            approval_amount = resolution.get("refund_amount")
            requested_amount = state["ticket"].get("amount")
            verified_paid_amount = state["customer_context"].get("order_amount")
            explicit_money_request = (
                state["policy"].get("financial_action_requested")
                and requested_amount is not None and requested_amount > 0
                and verified_paid_amount is not None and requested_amount <= verified_paid_amount
                and state["customer_context"].get("paid")
                and not state["customer_context"].get("tool_fallback")
                and not state["policy"].get("security_reasons")
                and state["quality"].get("passed")
                and triage["category"] in {"refund", "payment"}
            )
            # Approval scope comes from an explicit, validated request plus paid
            # order facts, not from whether an LLM happens to fill an optional field.
            if approval_amount is None and explicit_money_request:
                approval_amount = requested_amount
            # The reviewer must see the concrete money operation, even when the
            # model's prose only says "人工审批". Do not relabel security/QA reviews.
            if (approval_amount is not None
                    and state["policy"].get("financial_action_requested")
                    and not state["policy"].get("security_reasons")
                    and state["quality"].get("passed")
                    and triage["category"] in {"refund", "payment"}):
                approval_action = f"退款 {approval_amount:g} 元：{approval_action}"
            approval = self.session.scalar(
                select(Approval).where(Approval.ticket_id == ticket.id)
            )
            if approval is None:
                approval = Approval(
                    ticket_id=ticket.id,
                    state="pending",
                    action=approval_action,
                    amount=approval_amount,
                    risk_reason=_approval_reason(state),
                )
                self.session.add(approval)
            else:
                approval.state = "pending"
                approval.action = approval_action
                approval.amount = approval_amount
                approval.risk_reason = _approval_reason(state)

        # 只把「上次 audit_count 之后」的新审计条目入库，避免重复灌 AuditEvent
        state_audit = state.get("audit", [])
        for item in state_audit[checkpoint.audit_count :]:
            self.session.add(AuditEvent(ticket_id=ticket.id, **item))
        checkpoint.audit_count = len(state_audit)
        # 落整份图状态（跳过 LangGraph 内部 __ 前缀键）
        checkpoint.state = {
            key: value
            for key, value in state.items()
            if not str(key).startswith("__")
        }
        checkpoint.conversation = state.get("conversation") or ticket_conversation(ticket)
        checkpoint.tool_results = (
            [
                {
                    "tool_name": "get_order_context",
                    "result": state["customer_context"],
                }
            ]
            if state.get("customer_context")
            else []
        )
        checkpoint.updated_at = utc_now()
        if waiting_for_approval:
            # 暂停在审批门：下次只能走 resume_after_approval，analyze 会直接短路返回
            checkpoint.current_node = "approval_gate"
            checkpoint.next_node = "approval_gate"
            checkpoint.status = "waiting_approval"
            self.session.add(
                AuditEvent(
                    ticket_id=ticket.id,
                    agent="审批门控 Agent",
                    action="保存人工审批 Checkpoint",
                    summary="工作流已持久化并暂停，等待人工审批后恢复",
                    details={"thread_id": checkpoint.thread_id},
                )
            )
        else:
            checkpoint.current_node = "approval_gate"
            checkpoint.next_node = None
            checkpoint.status = "completed"
            checkpoint.completed_at = utc_now()

        self.session.commit()
        self.session.refresh(ticket)
        return ticket_to_detail(self.session, ticket)


def _snapshot_has_interrupt(snapshot) -> bool:
    """LangGraph 快照里只要还有带 interrupts 的 task，就说明卡在人工门。"""
    return any(getattr(task, "interrupts", ()) for task in getattr(snapshot, "tasks", ()))


def _approval_reason(state: dict) -> str:
    """给审批单写一句人话原因：优先策略 handoff，其次安全，再次失败码，最后兜底。"""
    reasons = state.get("policy", {}).get("handoff_reasons", [])
    if reasons:
        return "；".join(reasons)
    security_reasons = state.get("security", {}).get("reasons", [])
    if security_reasons:
        return "安全策略要求人工确认：" + ", ".join(security_reasons)
    failures = state.get("failures", [])
    if failures:
        codes = ", ".join(str(item.get("code", "UNKNOWN_FAILURE")) for item in failures)
        return f"自动流程出现异常或依据不足，需要人工确认：{codes}"
    return "退款或命中转人工规则，需要人工确认"


def ticket_to_detail(session: Session, ticket: Ticket) -> TicketDetail:
    """组装后台详情：工单 + 引用 + 审计时间线 + 审批单 + 会话 + 客户反馈。"""
    events = session.scalars(
        select(AuditEvent)
        .where(AuditEvent.ticket_id == ticket.id)
        .order_by(AuditEvent.created_at.asc())
    ).all()
    approval = session.scalar(select(Approval).where(Approval.ticket_id == ticket.id))
    raw_citations = (ticket.assessment or {}).get("citations", [])
    citations = [Citation.model_validate(item) for item in raw_citations]
    assessment = ticket.assessment or {}
    data = TicketDetail.model_validate(ticket).model_dump()
    data.update(
        citations=citations,
        audit_events=events,
        approval=approval,
        sent_response=assessment.get("sent_response"),
        sent_at=assessment.get("sent_at"),
        conversation=ticket_conversation(ticket),
        customer_feedbacks=ticket_customer_feedback(ticket, events),
    )
    return TicketDetail.model_validate(data)


def ticket_customer_feedback(ticket: Ticket, events: list[AuditEvent]) -> list[CustomerFeedbackOut]:
    """读客户「确认处理结果」反馈；优先审计表，老数据才回落到 assessment 快照。"""
    def record(source, identifier, created_at):
        if isinstance(created_at, str):
            try:
                created_at = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
            except ValueError:
                created_at = None
        if isinstance(created_at, datetime) and created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=timezone.utc)
        rating = source.get("rating")
        return CustomerFeedbackOut(
            id=identifier,
            resolved=source.get("resolved") if isinstance(source.get("resolved"), bool) else None,
            rating=rating if type(rating) is int and 1 <= rating <= 5 else None,
            feedback=redact_text(source.get("feedback") if isinstance(source.get("feedback"), str) else ""),
            created_at=created_at,
        )

    rows = [record(event.details or {}, event.id, event.created_at) for event in events
            if event.agent == "客户" and event.action == "确认处理结果"]
    if not rows:
        # Old snapshots may predate audit confirmations. Never rewrite them or
        # invent ratings/timestamps; the legacy history only stored unresolved feedback.
        assessment = ticket.assessment or {}
        snapshots = [{**item, "resolved": False} for item in assessment.get("customer_feedback_history", [])
                     if isinstance(item, dict)]
        confirmation = assessment.get("customer_confirmation")
        if isinstance(confirmation, dict) and confirmation:
            snapshots.append(confirmation)
        unique = {}
        for index, item in enumerate(snapshots):
            row = record(item, f"{ticket.id}-feedback-{index}", item.get("confirmed_at") or item.get("created_at"))
            unique[(row.created_at, row.feedback, row.resolved)] = row
        rows = list(unique.values())
    return sorted(rows, key=lambda item: item.created_at or datetime.min.replace(tzinfo=timezone.utc))


def ticket_conversation(ticket: Ticket) -> list[dict]:
    """取出会话消息列表。

    优先用 assessment.conversation（多轮正式结构）；
    没有的话用 ticket.message + sent_response 拼一套「老数据兼容」会话。
    """
    assessment = ticket.assessment or {}
    stored = assessment.get("conversation")
    if stored:
        return list(stored)

    messages = [
        {
            "id": f"{ticket.id}-initial",
            "role": "customer",
            "content": ticket.message,
            "created_at": ticket.created_at.isoformat(),
        }
    ]
    if assessment.get("sent_response"):
        messages.append(
            {
                "id": f"{ticket.id}-legacy-reply",
                "role": "support",
                "content": assessment["sent_response"],
                "created_at": assessment.get("sent_at") or ticket.updated_at.isoformat(),
            }
        )
    return messages
