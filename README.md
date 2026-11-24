# ClerkFlow — 电商多智能体客服系统

ClerkFlow 用多节点工作流编排电商客服：检索政策与 FAQ、核对订单事实、规则控风险，必要时挂起人工审批，再对退款等写操作做幂等落地。不是「一个大模型端到端答客服」，而是 **检索 + 规则 + 人机协同 + 幂等写操作** 叠在一起的可控流水线。

未接入真实支付清算、承运商或呼叫中心；演示通道上的发送与写工具仍受审批与幂等约束，可运行不等于生产验收。

## 怎么跑

```text
客户消息
  → 建单 / 乐观锁抢会话（防并发追问）
  → 先记本轮提问账本，再跑 Agent（防丢单）
  → 分诊 → 并行(知识检索 ∥ 订单上下文) → 政策规则 → 方案 → 质检环 → 审批门
  → 低风险自动回复；高风险挂起等人批；失败降级转人工
  → 客户看裁剪视图；坐席看完整办案详情
```

| 阶段 | 做什么 |
| --- | --- |
| 分诊 | 脱敏、安全评估、意图分类；统一控上下文预算 |
| 并行汇合 | 知识检索与客户/商城上下文 Fan-out，汇合后再合规判断 |
| 政策 | 纯规则输出必须审 / 转人工 / 风险旗标（无 LLM） |
| 方案 | 业务守卫链优先于生成模型；无可靠依据则拒答 |
| 质检环 | 引用、动作、事实校验；有限次回灌，禁止无限循环 |
| 审批门 | 低风险放行；高风险 interrupt，审批后续跑 |

「多智能体」在此指 **多节点流水线 + 共享黑板状态**，不是多个独立 Agent 自由协商。

### 知识与检索

业务查询扩展 → Embedding → 按模型身份建/查语义索引 → 相似度检索 + 可靠性门槛 → 手工 FAQ 权威匹配（歧义拒答）→ 可靠引用才进方案。

- Embedding 与生成模型解耦；换模型后旧向量按身份隔离，避免静默错配。
- 召回与「过门槛可引用」分离；配置型 FAQ 确定性匹配优先，多条撞键宁可拒答。
- 活动/手动 FAQ 可覆盖过门槛的向量结果；未命中不硬失败，回落政策引用或转人工。

## 四大治理

| 维度 | 要点 |
| --- | --- |
| 状态 | 追问作废断点、整图重开；审批从中断处续跑；转人工后粘性路由，Agent 不再抢话 |
| 幂等 | 写工具须审批通过且范围一致；幂等键 + 请求指纹，重试只回放不二次落地 |
| 护栏 | 出站事实校验、政策强制审批、审批金额以订单事实为准、无依据拒答 |
| 降级 | 异常强制转人工并作废坏断点；缓存短超时，可用性优先于命中率 |

已完成写操作注入上下文与出站校验：工具层防重复落地，话术层防重复承诺。

## 可观测与评测口径

- 五路加权综合置信度（意图、RAG、上下文、质检、方案）+ 降级罚分；可解释工程分，不是模型自评分或线上解决率。
- 全链路 Trace；按提问轮次记录耗时、调用次数与路由结果（自动回 / 转人工 / 失败降级）。
- 回归集上的 Hit@K 等数字见 [指标汇总](docs/RESULTS.md)；标题匹配命中 ≠ 纯向量召回，阈值与分数不代表生产泛化。

## 技术栈

| 层次 | 技术 |
| --- | --- |
| 前端 | Next.js、React、TypeScript |
| API / 工作流 | Python、FastAPI、LangGraph |
| 数据与检索 | PostgreSQL、pgvector、SQLAlchemy、Alembic、fastembed |
| 工具与观测 | MCP、Redis、RQ、SSE、OpenTelemetry |
| 交付 | Docker Compose、pytest、Playwright |

支持 DeepSeek / OpenAI 与无 Key 时的确定性演示逻辑；非关键阶段可走低成本模型。费用以供应商账单为准。

## 快速启动

推荐 **Docker Desktop（或 Engine）+ Compose v2**。首次构建与语义模型下载需要网络。

**Windows**（启动 Docker 后，在项目根目录）：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/start.ps1
```

也可双击 `启动ResolveAI.bat`（启动脚本文件名暂未改名）。初始管理员凭据生成本机 `.env.auth`，无公开默认密码；客户自行注册。

**Linux / macOS**：

```bash
test -f .env || cp .env.example .env
python3 scripts/bootstrap-auth.py
mkdir -p .build/embedding-models
docker compose build backend
docker compose run --rm --no-deps -T -v "$PWD/.build/embedding-models:/app/embedding-models:rw" backend python -m scripts.prepare_embeddings --cache-dir /app/embedding-models
docker compose up -d --build
```

| 入口 | 地址 |
| --- | --- |
| 登录 | http://localhost:3000/login |
| 客户端 | http://localhost:3000/customer |
| API / 健康检查 | http://localhost:8000/docs · `/health` |
| Jaeger | http://localhost:16686 |

详细配置、备份与验收见 [交付指南](docs/DELIVERY.md)。

## 目录与边界

```text
backend/     API、工作流、知识检索、工具、迁移与评测
frontend/    客户聊天/商城与商户后台
scripts/     一键启动、账号与健康检查
docs/        架构、交付、安全、指标与加固说明
```

公开副本不预置业务工单、商品或订单；通用知识可初始化。基本角色隔离（客户 / 管理员）≠ 企业 SSO 或完整多租户治理。更多说明：[架构](docs/ARCHITECTURE.md) · [安全](docs/SECURITY.md) · [指标](docs/RESULTS.md) · [加固边界](docs/HARDENING.md)。
