# 产品优化方案（提案）

文档性质：设计提案，**尚未实现**。与当前已上线行为对照见 [ARCHITECTURE](ARCHITECTURE.md)、[COMMERCE](COMMERCE.md)、[HARDENING](HARDENING.md)。实现前不得把本文当作验收标准。

当前痛点来自实操观察：转人工后会话粘住、订单页无售后入口、缺少可审批的下单写工具、商品咨询仅有纯文本无结构化卡片。

---

## 1. 交还机器人与意图变化后重新 analyze

### 1.1 现状

- 首次进入审批门控或转人工后，`assessment.handoff.active` 被置为 `true`，并用 `or` 保留，批准/驳回/执行退款均不清除。
- 客户后续消息在 `answer_question` 中若发现 `previous_handoff`，直接 `return`，**不再**调用 `WorkflowService.analyze`，因此不会再次 `interrupt`、不会新建 `Approval`。
- 仅当客户确认「问题已解决」时，才将 `handoff` 清为 `{active: false, reasons: []}`。
- 设计意图：人工接管后机器人不抢答。副作用：同一会话无法「交还机器人」，意图从退款改为查物流时也无法自动再跑七节点。

相关位置（只读参考）：

- `backend/app/services/orchestration/question_routing.py`：`previous_handoff` 早退
- `backend/app/services/orchestration/workflow.py`：`handoff.active` 粘性写入
- `backend/app/api/routes.py`：客户确认解决时清除 handoff；追问时可能取消旧审批但仍保留 handoff

### 1.2 目标

1. 管理员可显式 **「交还机器人」**，清除 `handoff.active`，后续客户消息恢复自动 analyze。
2. 在仍处人工会话时，若客户 **意图明显变化**（例如从退款改问物流/商品），允许本轮重新 analyze，而不是一律 `waiting_human`。

### 1.3 方案

#### A. 「交还机器人」操作（显式释放）

| 项 | 说明 |
| --- | --- |
| API | 建议 `POST /api/v1/tickets/{id}/handoff/release`（仅 admin） |
| 服务端动作 | `handoff = {active: false, reasons: [], released_at, released_by}`；若存在 `pending` 审批则取消并注明「交还机器人」；将 `waiting_approval` Checkpoint 标为 `superseded`；`requires_approval=false`；状态改为 `in_progress` 或 `awaiting_customer` |
| 审计 | 写入 `AuditEvent`：`agent=人工坐席`，`action=交还机器人` |
| 前端 | 聊天/售后工作台增加按钮；仅 `handoff.active===true` 时可见；二次确认文案说明「客户下一句将重新由 Agent 处理」 |
| 客户侧 | 可选系统提示：「人工客服已结束接管，您可以继续向智能客服提问。」不自动声称业务已办结 |

约束：

- 交还 **不等于** 已退款/已发货；未执行的写工具不得在话术中写成已完成。
- 交还后若客户再次提出退款，应重新走 handoff + 审批，新建或重置 `Approval`，不得复用已取消凭证。

#### B. 意图变化时允许重新 analyze（条件释放）

在 `answer_question` 中，将「有 handoff 则一律早退」改为：

```text
若 handoff.active：
  计算本轮意图标签 intent_now（规则优先，可选轻量分诊）
  取 handoff.anchor_intent（转入工时冻结的意图，缺省用 reasons 推导）
  若 intent_now 与 anchor 同族（仍属售后资金类）→ 保持早退，waiting_human
  若 intent_now 变为非资金类（logistics / catalog / service_scope / promotions / account 咨询等）
    → 本轮允许 analyze；不自动清除 handoff.active，或仅「软释放」本轮
  若用户明确「继续退款/我还是要退」→ 仍早退
```

建议意图族：

| 族 | 示例 |
| --- | --- |
| `money_ops` | 退款、退货、退钱、发券、重复扣款 |
| `logistics` | 物流、发货、快递、签收、到哪了 |
| `catalog` | 有哪些商品、价格、库存、详情 |
| `other` | 问候、范围说明、账号政策 FAQ 等 |

实现要点：

1. 转入工时写入 `handoff.anchor_intent`（如 `money_ops`），避免仅靠模糊 reasons 字符串。
2. 意图检测复用/扩展现有规则：`requests_money_operation`、`handoff_reasons`、`shop_assistant` 路由、`business_questions`；**不要**仅靠模型自报意图决定是否跳过人工锁。
3. 意图变化后重新 analyze 时：
   - 若新路径低风险 → 可自动回复；`handoff.active` 可改为 false，或保留但本轮 `bypass_once`。
   - 若新路径仍高风险 → 正常门控；旧 pending 审批已在客户追问时取消的逻辑保持。
4. 「交还机器人」与「意图变化」可并存：前者人工显式，后者自动启发式；启发式误判时管理员仍可再接管。

#### C. 验收建议

- 退款转人工后连续追问「还是要退」→ 仍不自动回复。
- 同会话改问「我的物流到哪了」→ 重新 analyze 并给出物流答复（有订单上下文时）。
- 管理员点交还后，客户问商品价格 → 自动回复，且 `handoff.active=false`。
- 交还后再说「我要退款」→ 再次转人工并出现新审批。

---

## 2. 订单页售后入口

### 2.1 现状

- 商户订单 API 仅允许 `ship` / `advance` / `deliver`；前端订单页对应发货、运输 +1 天、确认送达。
- 客户订单仅有支付、取消（待支付）、签收；「咨询此订单」跳转聊天并带订单号。
- **支付后没有「申请退款」按钮**；退款只能聊天触发 handoff → 审批 → `execute_refund`。
- 订单页可展示已退款金额与流水，但不能发起退款。

### 2.2 目标

缩短「已支付订单 → 售后」路径；**不在订单页绕过审批直接退款**，保持「模型/坐席提案 → 审批 → 写工具」边界。

### 2.3 方案

#### A. 客户订单：「申请退款 / 售后」

| 项 | 说明 |
| --- | --- |
| 展示条件 | `status in {paid, in_transit, delivered, signed}` 且可退余额 `total - refunded > 0` |
| 主按钮 | 「申请退款」 |
| 行为 | 跳转 `/customer?order={order_no}&intent=refund`（或等价 query）；若无进行中会话则新建咨询，首条消息模板如「我要申请退款，订单 {order_no}」；若有进行中会话可追加该消息 |
| 可选次要 | 「咨询物流」「商品问题」→ 同样深链，intent 不同，避免全部挤进退款 |

约束：

- 按钮 **只创建/唤起对话**，不直接调用 `execute_refund`。
- 未支付订单继续用「取消订单」，不展示申请退款。
- 已全额退款或已取消 → 隐藏或置灰并说明原因。

#### B. 商户订单：「关联售后」而非「直接退款」

| 项 | 说明 |
| --- | --- |
| 不新增 | 订单页「一键退款」按钮（避免绕过工单审批与凭证） |
| 新增 | 「查看/创建售后」：按 `order_id` 跳转售后处理列表或打开已有 `after_sales` 工单 |
| 展示 | 若该订单已有 pending 审批或已执行退款，订单卡片显示徽章「售后处理中 / 已退款」并链到工单 |

商户物流按钮保留不变。

#### C. 后端辅助（可选）

- `GET /orders/{id}/related-tickets`：返回关联咨询/售后摘要（workspace + 权限校验）。
- 创建售后会话时复用现有 `Ticket` + `TicketAccess`，`order_id` 预填，金额可用订单可退余额作为 `ticket.amount` 候选（仍须审批确认）。

#### D. 验收建议

- 客户已支付订单可见「申请退款」→ 进入聊天且首条为明确退款办理意图 → 进入待人工/审批。
- 商户订单无直接退款按钮；能跳到对应售后工单。
- 待支付订单无申请退款，仅有取消。

---

## 3. 帮助用户下单的可审批写操作

### 3.1 现状

- 工具白名单：`get_order_context`、`calculate_refund_quote`、`execute_refund`、`issue_care_coupon`。
- 下单仅客户商城 `POST /customer/orders`（选品、数量、地址）；Agent **不能**代客下单。
- 写工具须审批凭证 + 幂等键；Agent 图内不自动执行写操作。

### 3.2 目标

支持「客户在聊天中确认购买意向 → Agent 生成代客下单方案 → 人工（或客户二次确认策略）审批 → 执行写工具创建待支付/已配置订单」，并完整审计。默认仍 **不处理真实资金**；支付保持客户本人在订单页完成。

### 3.3 方案

#### A. 新增写工具（建议）

| 工具名 | 种类 | 作用 |
| --- | --- | --- |
| `create_store_order` | write | 按已核验的 `product_id`、数量、收货地址、客户归属创建商城订单（默认 `pending_payment`） |
| （可选）`reserve_stock_quote` | query | 试算库存与金额，不扣减；供方案与审批展示 |

不建议首版让 Agent 直接「代客支付」；支付仍走现有客户 `pay` 动作，降低资金与同意范围风险。

#### B. 参数与校验（草拟）

`create_store_order` 参数示例：

- `product_id`：必须属于当前 `workspace_id` 且 `active`、库存充足
- `quantity`：正整数，≤ 库存
- `address`：非空，长度上限，脱敏进审计
- `customer_account_id`：必须等于工单 `TicketAccess.owner_id`（禁止代他人下单）
- `unit_price_cents`：下单时快照，须与当前商品售价一致（防审批后改价偷换）
- `currency`：`CNY`
- `reason`：如「客户聊天确认代客下单」

校验失败抛业务错误，不落单。成功后：

- 复用 `create_order` 同等库存预留与 `OrderEvent`
- 写 `ToolExecution` + 审计
- 将 `order_no` 回填工单 `order_id` / assessment，供后续物流咨询

#### C. 审批与门控

与退款对称：

```text
客户：「帮我买一个手机支架，地址……」
  → 分诊/目录确认 product_id 与库存
  → resolution.recommended_action = 「代客创建待支付订单：…」
  → requires_approval = true（代客写订单一律人工或强确认）
  → interrupt → 管理员核对商品/数量/地址/金额
  → 批准后工作台显示「执行下单」
  → create_store_order（approval_token + idempotency_key）
  → 草稿提示客户去「我的订单」完成支付
```

策略选项（实现时二选一写进配置）：

1. **仅管理员批准**（与现退款一致，适合演示治理）。
2. **客户聊天内确认卡片**（点「确认下单」视为授权）+ 仍写审批/凭证，管理员可抽查——更偏产品体验，权限模型要额外设计。

首版建议采用策略 1，与现有 `execute_refund` 治理一致。

#### D. 前端与 MCP

- `TOOL_REGISTRY` + MCP Server 同步暴露工具；本地适配器在 MCP 不可用时可降级到直接调 `store.create_order`（须同样验票与幂等）。
- 工作台：批准后若 `action` 含「代客下单/创建订单」，显示「执行下单」按钮（类比「执行退款」）。
- 事实校验：未成功 `create_store_order` 前，禁止回复「已为您下单成功」；成功后须说明「待支付、非真实扣款」。

#### E. 验收建议

- 无审批调用写工具 → 拒绝。
- 审批商品 A，执行时改成商品 B → 参数哈希/范围校验失败。
- 库存不足 → 不落单。
- 成功后订单出现在客户「我的订单」，状态待支付；客户自行支付后商户可发货。
- 重复幂等键 → 回放同一订单，不二次扣库存。

---

## 4. 聊天界面引用并展示商品信息

### 4.1 现状

- 目录/详情多由确定性路径生成 **纯文本** 回复（名称、价格、库存等）。
- RAG/FAQ 有 `citations` 结构供后台展示；客户气泡通常只有文字。
- 缺少面向客户的「商品卡片」消息部件（图、价、库存、链到商城）。

### 4.2 目标

客户询问在售商品时，聊天中除文案外展示 **可点击的商品引用卡片**，数据来自当前 workspace 商品表，不编造。

### 4.3 方案

#### A. 消息结构化扩展

在会话消息（`assessment.conversation[]`）中，对 `role=support` 增加可选字段，例如：

```json
{
  "id": "...",
  "role": "support",
  "content": "为您找到以下在售商品：",
  "created_at": "...",
  "product_refs": [
    {
      "product_id": "uuid",
      "name": "手机支架",
      "price_cents": 1990,
      "stock": 12,
      "image_url": "/...",
      "active": true
    }
  ]
}
```

原则：

- `product_refs` 只含发送瞬间快照；下架/改价以再查询为准，卡片可标「可能已变更」或发送前再校验 `active`。
- 客户消息不需要该字段；商户后台轨迹可同样渲染，便于核对。

#### B. 后端填充时机

在自动发送或坐席发送前：

1. `catalog` / `catalog_details` / 推荐类路由根据本轮命中的 `Product` 行生成 `product_refs`。
2. 数量上限（如 Top 3～5），与 `RAG_MAX_DOCUMENTS` 类似可配置。
3. 售罄商品：可展示但标注「暂时无法购买」，与现文案策略一致；推荐列表默认过滤零库存（可配置）。
4. 发送前再次 `knowledge`/`product` 权限与 workspace 校验，防止串租户。

坐席手动发送时：若正文未带 refs，可不强制；若采用「插入商品」编辑器组件，则写入 refs。

#### C. 前端客户聊天

- `CustomerPortal` 气泡内：文案 + 卡片列表（缩略图、名称、价格、库存状态）。
- 卡片点击 → `/customer/shop` 对应商品或打开下单抽屉（带 `product_id`）。
- 与「申请退款」深链可并存：商品卡负责购买路径，订单卡负责售后路径。

商户工作台对话流同步渲染卡片，避免只在客户侧可见导致稽核困难。

#### D. 与下单写工具的衔接（可选）

卡片上「想买这个」→ 预填聊天「我想购买 {name}，数量 1」→ 进入第 3 节代客下单审批流，或仅跳转商城手买。首版建议 **跳转商城** 更简单；代客下单稳定后再加「请帮我下单」按钮。

#### E. 验收建议

- 「有哪些手机支架」→ 回复含 1～N 张真实商品卡，价格与库一致。
- 下架后旧消息卡片仍显示历史快照，点击时若已下架给出友好提示。
- 跨客户/跨 workspace 不会出现他人商品卡。
- 纯政策 FAQ、退款转人工话术 **不** 附带无关商品卡。

---

## 5. 建议落地顺序

| 优先级 | 项 | 依赖 | 说明 |
| --- | --- | --- | --- |
| P0 | §1 交还机器人 | 无 | 改动面小，立刻改善「粘住」体验 |
| P0 | §2 客户申请退款入口 | 无 | 深链即可，不改资金链路 |
| P1 | §1 意图变化再 analyze | §1A 更稳 | 需扎实的意图族规则与评测用例 |
| P1 | §4 商品卡片 | 消息结构 | 显著提升选购体验 |
| P2 | §3 代客下单写工具 | 工具治理 + 工作台 | 与退款对称；需新契约/MCP/幂等测试 |
| P2 | §2 商户关联售后 | §2A | 导航增强，非资金入口 |

---

## 6. 非目标（本提案明确不做）

- 订单页绕过审批的一键真实/模拟退款。
- Agent 未经审批自动改库存、自动支付。
- 将 `handoff.active` 在任意客户消息时无条件清除（会导致资金会话机器人抢答）。
- 用模型幻觉规格填充商品卡字段。

---

## 7. 文档关系

| 文档 | 关系 |
| --- | --- |
| [ARCHITECTURE](ARCHITECTURE.md) | 现状架构与门控；本文为演进提案 |
| [COMMERCE](COMMERCE.md) | 现行验收步骤；实现后需增补对应用例 |
| [HARDENING](HARDENING.md) | 工具与人工边界；新写下单工具须遵循同等治理 |
| [ASYNC_TASKS](ASYNC_TASKS.md) / [OBSERVABILITY](OBSERVABILITY.md) | 新 API 与工具 Span 落地时再对齐 |

实现完成后：将对应小节移入 COMMERCE 验收，并在本文标注「已落地」版本与日期；未完成前 CI 与演示话术仍以旧行为为准。
