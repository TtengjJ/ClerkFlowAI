"""客户每一轮提问的「路由记账本」。

一句话讲清楚这文件干啥：
  客户发来一条消息 → 先落一条 QuestionRoute（防止丢单）→ 再决定走自动 Agent 还是转人工。

为什么要单独一张表、而不是只改 ticket？
  - 一次工单可能聊很多轮；每一轮都要有独立的 outcome / 耗时 / 调了几次模型。
  - 出事故时能按「这一轮提问」回放：走了哪条路、降级了没有、错误是什么。
"""
from time import perf_counter
from sqlalchemy import select

from app.models import QuestionRoute, ModelUsage, WorkflowRun, WorkflowCheckpoint, AuditEvent, new_id, utc_now
from app.services.orchestration.workflow import WorkflowService, ticket_conversation
from app.services.dialogue.customer_reply import human_handoff_reply


def begin_question(session, ticket):
    """开局：把「这一轮客户问了啥」立刻写进数据库。

    为什么一上来就 commit？
      后面 answer_question 可能跑很久（调 LLM、查工具）。
      万一中途进程挂了，至少留下一条 outcome=processing 的记录，方便排查「客户到底有没有发过这句」。
    """
    # 会话里最后一条就是刚进来的那句客户消息
    message = ticket_conversation(ticket)[-1]
    row = QuestionRoute(ticket_id=ticket.id, message_id=message["id"], question=message["content"])
    session.add(row)
    session.commit()
    return row


def append_reply(ticket, text, *, human=False):
    """把一条客服回复追加进 ticket.assessment.conversation，并清掉草稿。

    注意：这里只改内存里的 ticket 对象，真正入库靠调用方的 session.commit。
    human=True 表示真人客服发的；False 表示 Agent 自动发的。
    """
    assessment = dict(ticket.assessment or {})
    messages = ticket_conversation(ticket)
    messages.append({"id": new_id(), "role": "support", "content": text, "created_at": utc_now().isoformat(),
                     "sender": "human" if human else "agent"})
    # sent_response / sent_at：给前端和审计看「最后发出去的那句是什么、什么时候发的」
    assessment.update(conversation=messages, sent_response=text, sent_at=messages[-1]["created_at"])
    # 发完回复后清掉「等客户确认」标记，避免旧确认状态污染下一轮
    assessment.pop("customer_confirmation", None)
    ticket.assessment = assessment
    ticket.draft_response = None
    # 不需要审批的工单：状态切成「等客户回话」；需要审批的保持原状（通常已是 pending_approval）
    if not ticket.requires_approval:
        ticket.status = "awaiting_customer"


async def answer_question(session, ticket, row):
    """核心：对 begin_question 建好的那一行，真正跑一轮回答 / 转人工 / 失败降级。

    三种正常结局（写在 row.outcome）：
      - waiting_human  ：这单已经在人工会话里了，客户又说话了 → 不再自动回，继续等真人
      - handed_off     ：本轮分析后判定要转人工 → 发一句安抚话术，进人工队列
      - replied        ：自动回复成功发出

    异常结局：
      - failed_to_human：Workflow 中途炸了 → 也转人工，保证客户不会「说了没人理」
    """
    timer = perf_counter()
    # 上一轮（或更早）已经把手递出去了？看 assessment.handoff.active
    previous_handoff = (ticket.assessment or {}).get("handoff", {}).get("active", False)
    try:
        # ---------- 分支 A：已经在人工通道 ----------
        # 客户继续补充信息时，不要再跑 Agent，免得自动回复和真人抢话。
        if previous_handoff:
            row.outcome = "waiting_human"
            row.route = "human_queue"
            row.handed_off = True
            row.handoff_reasons = (ticket.assessment or {}).get("handoff", {}).get("reasons", [])
            row.steps = [{"agent": "转人工路由", "duration_ms": 0, "status": "completed", "summary": "后续问题保留在人工会话，不重复自动回复"}]
            # 还要审批就挂 pending_approval；否则标 needs_review 让后台客服看到
            ticket.status = "needs_review" if not ticket.requires_approval else "pending_approval"
            return

        # ---------- 分支 B：走完整 Workflow（分析 → 草稿 → 质检 → 是否转人工）----------
        service = WorkflowService(session)
        # 把本轮提问的落库时间传给 workflow，方便后面按时间窗统计审计 / 用量
        service.submitted_at = row.request_time
        await service.analyze(ticket)
        session.refresh(ticket)

        handoff = (ticket.assessment or {}).get("handoff", {})
        # requires_approval=True 就视为本轮转人工（资金类、高风险、质检不过等）
        row.handed_off = bool(ticket.requires_approval)
        row.handoff_reasons = handoff.get("reasons", [])
        # route 字段：人工队列 or Workflow 里定的助手路由名（缺省 "agent"）
        row.route = "human_queue" if row.handed_off else (ticket.assessment or {}).get("customer_context", {}).get("assistant_route", "agent")

        if row.handed_off:
            # 转人工：给客户一句「我们帮你接真人」的话术，并记下这条 ack 的 message id
            row.outcome = "handed_off"
            append_reply(ticket, human_handoff_reply(row.handoff_reasons))
            assessment = dict(ticket.assessment)
            assessment["handoff_ack_id"] = assessment["conversation"][-1]["id"]
            ticket.assessment = assessment
        else:
            # 自动发送前再做一次事实校验（防止草稿里编造订单/金额等）
            from app.api.routes import validate_reply_before_send
            validate_reply_before_send(ticket, session, ticket.draft_response or "")
            append_reply(ticket, ticket.draft_response)
            row.outcome = "replied"

        # 写一条可审计的动作记录：转人工 or 自动发出
        session.add(AuditEvent(ticket_id=ticket.id, agent="客服路由", action="转人工" if row.handed_off else "自动发送回复",
                               summary="已进入人工队列" if row.handed_off else "低风险回复已自动发送，无需后台审批",
                               details={"question_route_id": row.id}))

        # ---- 用量统计：模型调用次数 + 工具 HTTP 次数 = api_requests ----
        run_id = getattr(service, "last_run_id", None)
        usages = session.scalars(select(ModelUsage).where(ModelUsage.workflow_run_id == run_id)).all() if run_id else []
        # demo / guard 不算「真模型请求」，避免把本地模拟和规则守卫算进账单
        row.model_requests = sum(1 for u in usages if u.usage.get("provider") not in {"demo", "information_guard", "policy_guard"})
        context = (ticket.assessment or {}).get("customer_context", {})
        row.tool_requests = int(context.get("tool_http_requests", 0))
        row.api_requests = row.model_requests + row.tool_requests

        # 把本轮 request_time 之后产生的审计事件收成 steps，方便前端时间线展示
        events = session.scalars(select(AuditEvent).where(AuditEvent.ticket_id == ticket.id, AuditEvent.created_at >= row.request_time).order_by(AuditEvent.created_at)).all()
        row.steps = [{"agent": e.agent, "action": e.action, "summary": e.summary, "duration_ms": e.duration_ms, "status": e.status} for e in events]

        # degraded=True 表示这轮「勉强能交差但质量打折」：模型走了 fallback、工具失败兜底、或质检没过
        traces = (ticket.assessment or {}).get("model_trace", [])
        row.degraded = any(t.get("fallback") for t in traces) or bool(context.get("tool_fallback")) or not (ticket.assessment or {}).get("quality", {}).get("passed", True)

    except Exception as error:
        # ---------- 分支 C：异常降级到人工 ----------
        # 任何未捕获异常都不能让客户干等：回滚半成品、标记转人工、发道歉话术。
        session.rollback()
        session.refresh(ticket)
        # rollback 之后 ORM 上的 row 可能过期，按主键重新捞回来再改
        row = session.get(QuestionRoute, row.id)
        row.outcome, row.route, row.handed_off, row.degraded = "failed_to_human", "human_queue", True, True
        from app.core.observability import safe_error_message
        # 错误信息截断 + 脱敏，避免把密钥/堆栈整段塞进业务表
        row.error = f"{type(error).__name__}: {safe_error_message(error)[:400]}"
        row.handoff_reasons = ["自动处理失败，转人工核验"]
        assessment = dict(ticket.assessment or {})
        assessment["handoff"] = {"active": True, "reasons": row.handoff_reasons}
        ticket.assessment = assessment
        ticket.status = "needs_review"
        append_reply(ticket, "您好，抱歉没能直接解决您的问题，已为您转接人工客服。您可以继续在这里补充情况，无需重复提交。")
        row.steps = [{"agent": "异常降级", "duration_ms": round((perf_counter() - timer) * 1000, 3), "status": "failed", "summary": "自动处理失败，保留对话并转人工"}]

        # 若 workflow 中途留了 checkpoint：把已经跑完的步骤拼到 steps 前面，并把 checkpoint 标成 superseded
        # （下次不会从断点续跑这次失败的图，避免带着坏状态重试）
        checkpoint = session.scalar(select(WorkflowCheckpoint).where(WorkflowCheckpoint.ticket_id == ticket.id))
        if checkpoint:
            completed_steps = (checkpoint.state or {}).get("audit", [])
            row.steps = [{"agent": e["agent"], "action": e.get("action"), "duration_ms": e.get("duration_ms", 0),
                          "status": e.get("status", "completed"), "summary": e.get("summary", "")} for e in completed_steps] + row.steps
            checkpoint.status = "superseded"
            checkpoint.next_node = None

        session.add(AuditEvent(ticket_id=ticket.id, agent="异常路由", action="转人工", summary="自动处理失败，问题已持久化", details={"question_route_id": row.id, "error": row.error}))

        # 失败路径下仍尽量统计本轮相关的模型用量（按 submitted_at 时间窗抓 WorkflowRun）
        runs = session.scalars(select(WorkflowRun.id).where(WorkflowRun.ticket_id == ticket.id, WorkflowRun.submitted_at >= row.request_time)).all()
        if runs:
            usages = session.scalars(select(ModelUsage).where(ModelUsage.workflow_run_id.in_(runs))).all()
            row.model_requests = sum(u.usage.get("provider") != "demo" for u in usages)
            row.api_requests = row.model_requests

    finally:
        # 无论成功、等待人工、还是炸了：都要把结束时间和总耗时写上，并 commit。
        # begin_question 已经 commit 过一行 processing；这里是这一行的「收尾落章」。
        row.finished_at = utc_now()
        row.total_ms = round((perf_counter() - timer) * 1000, 3)
        session.add(row)
        session.commit()
