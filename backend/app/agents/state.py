"""SupportState：七节点共享的图状态。

面试要点（题库第 4 题 · 并行归并）：
  - 知识支路写 citations / rag_status / manual_faq
  - 订单支路写 customer_context
  - audit / errors / failures / model_trace 用 Annotated[..., add] 拼接累加，
    两边并行事件都保留，不会后写盖前写
  - 其余 dict 字段后写覆盖（同支路内更新），汇合点是 policy_agent
"""
from operator import add
from typing import Annotated, Any, TypedDict


class SupportState(TypedDict, total=False):
    ticket: dict[str, Any]
    conversation: list[dict[str, Any]]
    triage: dict[str, Any]
    # 客户/订单支路独占写入
    customer_context: dict[str, Any]
    # 知识支路独占写入
    citations: list[dict[str, Any]]
    rag_status: dict[str, Any]
    manual_faq: dict[str, Any] | None
    policy: dict[str, Any]
    resolution: dict[str, Any]
    quality: dict[str, Any]
    quality_feedback: dict[str, Any]
    security: dict[str, Any]
    generation_attempt: int
    gate: dict[str, Any]
    # 下列列表字段：并行节点各自 append，LangGraph 用 operator.add 归并
    model_trace: Annotated[list[dict[str, Any]], add]
    audit: Annotated[list[dict[str, Any]], add]
    errors: Annotated[list[str], add]
    failures: Annotated[list[dict[str, Any]], add]
