# 会话管理设计

> 状态：已实现 S1–S4 核心能力（2026-12-15）；P2 审计回放等见文末“实现状态与差异”。
> 关联：[短期记忆与会话状态](memory_production_plan.md#8-短期记忆与会话状态)、[Q43/Q44](interview_qa.md)、[分层架构](architecture.md)

## 1. 背景与现状

当前系统是**单次请求无状态流水线**，不具备会话管理能力：

| 环节 | 现状 | 位置 |
| --- | --- | --- |
| EMR 状态机 | `builder.compile()` 未挂 checkpointer，`invoke` 结束状态即丢弃 | `graph/emr_graph.py` |
| `thread_id` | 每次请求 `uuid4().hex`，仅作 `case_id` 关联标识，无接口可续接 | `api/main.py` `/api/emr/generate` |
| 人工复核 | `human_review` 节点入队后即到 `END`，批准后无法恢复原流程 | `graph/emr_graph.py`、`agents/coordinators.py` |
| 指南问答 | 每次独立请求，无历史上下文/指代消解 | `api/main.py` `/api/guidelines/query` |
| 患者记忆 | 按 `patient_id` 跨 case 持久化，是长期事实记忆，不是会话 | `memory.py`、`postgres_memory.py` |

### 目标

1. **可恢复**：一次 EMR 处理流程（含人工复核挂起）可跨请求暂停、恢复，不重新生成。
2. **可承接**：长对话可分段录入；多轮追问有上下文，但不污染长期记忆。
3. **可治理**：会话有明确归属、状态、TTL、审计与权限边界。

### 非目标

- 不做通用聊天机器人式无限会话；
- 不把会话内容自动晋升为患者长期记忆；
- 不做跨患者/跨租户共享会话；
- 不替代现有复核队列（队列仍是审批记录的真相源）。

## 2. 概念边界

会话管理必须先分清三层，避免混成一个"聊天历史"：

| 类型 | 内容 | 存储 | 生命周期 | 写入/晋升规则 |
| --- | --- | --- | --- | --- |
| **Case 执行会话** | 一次 EMR 流程的 `EMRState`（dialogue、extraction、validation、reextract_round、trace 等） | LangGraph checkpointer（Postgres），`thread_id = session_id` | 单 case，TTL + 最长存活 | 流程结束/过期清理 |
| **对话会话缓冲** | 多轮追问的消息列表与上下文摘要 | `session_message` 表（或可选 Redis 缓冲） | 30 分钟 idle 左右 | 仅作上下文，不自动写入长期记忆 |
| **患者长期记忆** | 诊断 / 过敏 / 用药等结构化事实 | `PatientMemory`（JSON/Postgres） | 跨就诊 | **只有定稿或医生批准的抽取结果**才写回（现有 `memory_writeback`） |

**核心原则：会话是临时过程态，患者记忆是经审核的事实态。** 会话结束/过期不应改变患者长期记忆。

## 3. 应用场景（按优先级）

| 场景 | 当前痛点 | 会话管理价值 | 优先级 |
| --- | --- | --- | --- |
| 1. 人工复核中断与恢复 | `human_review` 是终点节点，审批后只能重新触发，原抽取/校验/重抽状态丢失 | 流程停在 `waiting_review`，审批后从原 thread 恢复，保留中间结果、不重跑 LLM | P0 |
| 2. 长对话分片录入 | 超 `MAX_DIALOGUE_CHARS` 直接 413，提示拆分但无承接载体 | 同一 case 会话内多次追加片段，攒齐后生成 | P0 |
| 3. 多轮修订 / 定向重抽 | 请求结束即丢 `extraction`，医生看完草稿想再改只能整段重来 | 基于会话中已有抽取结果发起字段级重抽/修订，保留版本 | P1 |
| 4. 指南多轮追问 | `/api/guidelines/query` 每次独立，无法处理"那合并糖尿病呢" | 会话携带最近几轮问答做指代消解；患者背景仍只作适用性参考 | P1 |
| 5. 会话列表与断线续传 | 刷新/断网后中间结果丢失 | 展示"进行中 / 待复核 / 已完成"，恢复现场；防多标签覆盖 | P1 |
| 6. 审计回放与交接 | trace 散落在单次响应里，无法按 case 回放 | 按 `session_id` 回放处理轨迹，支持质控与交接 | P2 |

**明确不适用**：同一患者多次复诊的病史延续（用 `PatientMemory`）；会话内容自动沉淀为患者事实；多人实时同聊式协作。

## 4. 总体架构

```mermaid
flowchart LR
    UI["前端 app.js<br/>会话列表 / 恢复 / 复核面板"] -->|X-API-Key + session_id| API["FastAPI<br/>api/main.py"]

    API --> SVC["SessionService<br/>sessions.py"]
    SVC --> DB[("session / session_message<br/>Postgres 或 JSON 演示")]

    API --> EMR["EMR Graph<br/>get_emr_graph(checkpointer)"]
    EMR <--> CP[("LangGraph Checkpointer<br/>thread_id = session_id")]

    API --> RAG["RAG Graph<br/>可选历史上下文"]
    API --> RQ["ReviewQueue<br/>审批记录真相源"]
    RQ -. "review_item_id / case_id" .- SVC
    RQ -->|"resolve 后触发 resume"| EMR
    EMR --> MEM["PatientMemory<br/>仅 approved 写回"]
    RQ -. "旧条目兼容路径" .-> MEM
```

### 单一真相源约定

| 关注点 | 真相源 | 一致性方式 |
| --- | --- | --- |
| 流程状态 | LangGraph checkpointer | `thread_id = session_id` |
| 审批结论与审计 | `ReviewQueue` 条目（现有 `status / audits / field_updates`） | `Session.review_item_id` 关联；以队列状态为准 |
| 会话元数据与状态 | `session` 表 | 由 checkpointer 事件/接口推进，存 `version` 乐观锁 |
| 患者长期事实 | `PatientMemory` | 仅 `memory_writeback` 或复核批准写回，按 `case_id` 幂等 |

## 5. 会话状态机

```mermaid
stateDiagram-v2
    [*] --> active: 创建 / 首次 generate
    active --> waiting_review: 校验路由到 human_review（interrupt）
    active --> completed: 校验通过 fill_template + memory_writeback
    waiting_review --> completed: 复核 approved → resume → 定稿/写回
    waiting_review --> rejected: 复核 rejected → resume
    active --> expired: 超过 idle TTL 或最长存活
    waiting_review --> expired: 超过最长存活（保留复核队列条目）
    active --> deleted: 主动删除（软删后清理）
    completed --> deleted: 主动删除
    rejected --> deleted: 主动删除
```

- `kind`：`emr`（case 执行会话）或 `qa`（指南多轮对话缓冲）。
- 复核条目仍在 `ReviewQueue` 中独立存在；会话过期清理不能删除待审复核条目（复核队列有自己的生命周期）。
- 状态推进必须写 `version`，并发冲突返回 409。

## 6. 数据模型

### 6.1 会话主表

```sql
CREATE TABLE session (
  session_id      uuid PRIMARY KEY,
  tenant_id       text NOT NULL DEFAULT 'default',
  patient_id      text,                       -- 可空（一般指南问答）；创建后不可变更
  kind            text NOT NULL,              -- emr | qa
  owner           text NOT NULL,              -- 创建者 actor（医生）
  title           text,
  status          text NOT NULL,              -- active / waiting_review / completed / rejected / expired
  case_id         text NOT NULL,              -- 关联 memory case_id / review case_id
  review_item_id  text,
  version         int NOT NULL DEFAULT 1,
  created_at      timestamptz NOT NULL DEFAULT now(),
  updated_at      timestamptz NOT NULL DEFAULT now(),
  expires_at      timestamptz NOT NULL,       -- min(idle TTL, 最长存活)
  deleted_at      timestamptz
);
CREATE INDEX idx_session_patient_status ON session (tenant_id, patient_id, status);
```

### 6.2 消息/轮次表

```sql
CREATE TABLE session_message (
  message_id  uuid PRIMARY KEY,
  session_id  uuid NOT NULL REFERENCES session(session_id),
  turn_index  int NOT NULL,
  role        text NOT NULL,                  -- doctor | assistant | system
  content     jsonb NOT NULL,                 -- 输入/输出；生产需静态加密
  state_ref   jsonb,                          -- 摘要引用：extraction/validation summary、review_item_id
  created_at  timestamptz NOT NULL DEFAULT now(),
  UNIQUE (session_id, turn_index)
);
```

- 对话正文只进 `content`（或加密列/加密存储），不进日志与指标标签。
- `state_ref` 只存摘要和引用，**不把整个 `EMRState` / `trace` / `tool_events` 重复塞进消息表**；完整流程状态在 checkpointer。
- Checkpointer 表由 LangGraph Postgres saver 管理（`thread_id = session_id`），需纳入加密、备份、清理策略。

### 6.3 配置项（`config.py`）

| 配置 | 默认值 | 说明 |
| --- | --- | --- |
| `SESSION_BACKEND` | `json` | `json` 演示 / `postgres` 生产；测试用内存实现 |
| `SESSION_DB_URL` | 复用 `MEMORY_DB_URL` | 可独立配置 |
| `SESSION_TTL_MINUTES` | `30` | idle 过期时间（对话缓冲） |
| `SESSION_MAX_LIFETIME_HOURS` | `24` | 最长存活（含 waiting_review） |
| `SESSION_CONTEXT_MAX_TURNS` | `6` | 多轮上下文最多携带最近轮数 |
| `SESSION_CONTEXT_MAX_CHARS` | `6000` | 历史上下文总字符预算 |
| `SESSION_ENCRYPTION_KEY_ID` | 空 | 静态加密密钥标识（生产必填） |
| `SESSION_CLEANUP_INTERVAL_SECONDS` | `300` | 过期清理周期 |

## 7. 图改造与复核恢复流程

### 7.1 挂 checkpointer

- `get_emr_graph()` 编译时传入 checkpointer：生产用 Postgres saver，测试用内存 saver；未配置会话后端时保持 `checkpointer=None`（向后兼容）。
- 每次调用传 `config={"configurable": {"thread_id": session_id}}`。
- 图状态 `EMRState` 增加 `session_id`、`review_decision` 等字段。

### 7.2 拆节点：先入队、再挂起

LangGraph 的 `interrupt()` 恢复时会**重新执行整个节点**，因此节点内副作用必须幂等或拆开：

```text
enqueue_review（现有 FinalizationCoordinator.human_review：检索证据 + 入队，按 case_id 幂等）
        │
        ▼
await_review（无副作用）：interrupt({"type": "review_required", "review_item_id": ...})
        │  Command(resume={"decision": "approved" | "rejected", "review_item_id": ...})
        ▼
finalize_after_review：
  - approved → finalized=True → memory_writeback（按 case_id 幂等）→ END
  - rejected → finalized=False → END（不写长期记忆）
```

要点：

1. **`review.enqueue` 目前不按 `case_id` 去重**，改造时需加幂等键（同 `case_id` 已有 pending 条目则复用），避免恢复重跑重复入队。
2. `waiting_review` 期间不改写病历，不改长期记忆；医生修订仍走现有 `PATCH /api/review/{item_id}` 与 `review_edits.py`。
3. `resolve_review` 成功后若条目关联了活跃会话，服务端调用 `graph.invoke(Command(resume=...), config=thread_config)` 恢复；**记忆写回统一在恢复后的 `memory_writeback` 节点执行**，`resolve_review` 不再直接写记忆（无会话的旧条目保留原兼容路径）。两处都按 `case_id` 幂等，重复调用不会重复写。
4. 恢复时不重新调用抽取/校验 LLM，`trace` 保留挂起前的记录；`reextract_round`、`validation`、`extraction` 均来自 checkpoint。
5. 异常兜底：若 `resolve` 成功但 `resume` 失败，记录补偿任务——扫描 `status=waiting_review` 且关联复核条目已 `approved/rejected` 的会话重新 `resume`（幂等）。

### 7.3 无状态兼容

- `POST /api/emr/generate` 不传 `session_id` 时行为不变，响应里的 `thread_id` 保留并等于新 `session_id`；新增 `session_id`、`session_status` 字段。
- 未启用会话后端（`SESSION_BACKEND` 未配置/关闭）时，旧流程与测试全部保持通过。

## 8. 多轮上下文与对话缓冲

### 8.1 EMR 会话内修订（P1）

- 会话已保存 `extraction` 与 `validation`；后续字段级请求（如"重抽现病史用药剂量"）在会话内构造定向重抽输入，不要求重贴整段对话。
- 产出的新抽取版本写回 checkpoint 并追加一条 `session_message`（`state_ref` 记录变更摘要），不进入患者长期记忆，除非流程定稿或复核批准。

### 8.2 长对话分片（P0）

- 会话维护 `dialogue_fragments`（可存于 checkpoint state 或 `session_message`）。
- 追加片段校验累计长度不超过 `MAX_DIALOGUE_CHARS`；达到上限返回 413 并保留已录入片段。
- 触发 `generate` 时合并为 `dialogue_raw` 进入现有图流程；同一会话未结束前不允许并行生成。

### 8.3 指南多轮追问（P1）

- `qa` 会话按 `turn_index` 存消息；`/api/guidelines/query` 传 `session_id` 时：
  - 上下文装配：最近 `SESSION_CONTEXT_MAX_TURNS` 轮原文，总长不超过 `SESSION_CONTEXT_MAX_CHARS`，采用抽取式选择（沿用现有不先让 LLM 改写历史的原则）；
  - query rewrite 可看到最近轮次以解析指代（"那合并糖尿病呢" → 补全为完整查询）；
  - 患者背景仍来自 `PatientMemory`，且**只作适用性参考，不是指南证据**；引用仍来自 chunk；
  - 响应回传 `session_id`，不传则保持单次问答行为。

## 9. 并发、幂等与错误码

| 问题 | 方案 |
| --- | --- |
| 同一会话并发请求 | `session.version` 乐观锁 + 每次变更 `UPDATE ... WHERE version = ?`；冲突返回 409 |
| 重复提交 | 客户端可带 `Idempotency-Key`，服务端按 session + key 去重；`turn_index` 唯一约束 |
| 与患者绑定不一致 | 请求 `patient_id` 与会话 `patient_id` 不一致返回 409 |
| 会话已过期/已删 | 返回 410（Gone）或 404 |
| 复核条目已处理 | 沿用现有 409（`ReviewQueueConflict`） |
| 记忆重复写回 | 按 `case_id` 幂等（现有记忆写入已有此保护） |

## 10. API 设计

| 方法与路径 | 角色 | 说明 | 阶段 |
| --- | --- | --- | --- |
| `POST /api/sessions` | doctor | 创建会话 `{kind, patient_id?, title?}` → `session` | S1 |
| `GET /api/sessions?patient_id=&status=&limit=` | viewer+ | 列表；默认只返回未删除、未过期；医生看本人/授权范围，admin 全部 | S1 |
| `GET /api/sessions/{id}` | viewer+ | 元数据 + 消息列表 + 流程状态摘要（extraction/validation/review_item_id） | S1 |
| `POST /api/emr/generate` | doctor | 新增可选 `session_id`；不传则新建会话或无状态兼容；响应新增 `session_id / session_status` | S1 |
| `PATCH /api/review/{item_id}` | doctor | 保持现状（暂存修改） | 已有 |
| `POST /api/review/{item_id}/resolve` | doctor | 保持现状；若关联会话则自动 `resume` 并返回 `session` 状态 | S1 |
| `PATCH /api/sessions/{id}` | doctor(owner) | 改名/归档 | S2 |
| `DELETE /api/sessions/{id}` | doctor(owner)/admin | 软删除，后台清理 checkpoint 与消息 | S2 |
| `POST /api/sessions/{id}/dialogue` | doctor(owner) | 追加对话片段（长对话分片） | S3 |
| `POST /api/sessions/{id}/generate` | doctor(owner) | 用已累计片段触发生成 | S3 |
| `POST /api/sessions/{id}/reextract` | doctor(owner) | 基于已有抽取做字段级重抽/修订 | S3 |
| `POST /api/guidelines/query` | viewer+ | 新增可选 `session_id`（`kind=qa`），返回 `session_id` | S4 |

响应中的 `thread_id` 继续保留，值等于 `session_id`，避免破坏现有前端/脚本。

## 11. 权限、隐私与生命周期

### 11.1 RBAC 与归属

- 复用 `security.py` 的 `Principal / require_role / actor_for`：`viewer < doctor < admin`。
- 创建与写入需 `doctor`；读需 `viewer+`；运维指标/清理需 `admin`。
- 会话归属：`owner == principal.actor` 或 `admin`；复核队列是共享工作队列，其他医生可处理 `pending` 条目并触发服务端 `resume`，`audits` 记录实际操作者。
- `patient_id` 创建后不可变更；跨患者复用/查询返回 403/409。
- 租户隔离：表带 `tenant_id`，Postgres 生产启用 RLS（与记忆后端方案一致）。

### 11.2 隐私

- 会话正文与 checkpointer 含 PHI：静态加密（TDE/列加密 + `SESSION_ENCRYPTION_KEY_ID`）、传输 TLS。
- 日志与指标标签禁止出现患者 ID、`session_id`、对话正文（沿用 `_route_label` 的路由模板做法）。
- 审计：记录 `actor / action / session_id / patient_id(哈希) / ts`，覆盖创建、生成、挂起、恢复、删除、过期清理。
- 保留与删除：过期/软删后定时 purge 消息与 checkpoint；支持按患者删除（合规导出/删除请求）。

### 11.3 生命周期清理

- 读时惰性过期 + 后台定时清理（`SESSION_CLEANUP_INTERVAL_SECONDS`）。
- `waiting_review` 会话过期时不删复核队列条目；仅标记会话过期并清理过程态，避免丢失待审任务。
- 清理 checkpoint thread 与 `session_message`；保留脱敏审计事件。

## 12. 前端交互

- 侧栏会话列表：进行中 / 待复核 / 已完成，支持切换与刷新后恢复（URL 携带 `session_id`，初始化 `GET /api/sessions/{id}`）。
- 待复核会话展示现有复核面板；审批/驳回后后端自动 resume，前端刷新为完成/驳回状态及最终病历。
- 多标签页：每次写请求携带 `version`，409 时提示刷新而不是静默覆盖。
- 无 `session_id` 的旧用法保持当前单页体验。

## 13. 可观测性

- 指标（接入现有 `metrics.py`）：活跃会话数、`waiting_review` 数、平均轮数、resume 成功/失败数、resume 延迟、过期清理数。
- 告警（接入 `alerts.py` / `/api/memory/alerts` 模式）：待复核积压、resume 连续失败、清理任务失败。
- 标签只使用 `kind / status` 等低基数字段，不含患者/session 标识。

## 14. 代码改造清单

| 文件 | 改动 | 阶段 |
| --- | --- | --- |
| `pyproject.toml` | `postgres` 可选组增加 `langgraph-checkpoint-postgres`（版本与 `langgraph` 锁定） | S1 |
| `config.py` | 新增第 6.3 节配置项与校验 | S1 |
| `schemas/session.py` | 新增 `Session`、`SessionMessage`、请求/响应模型 | S1 |
| `sessions.py` | `SessionRepository` 协议、`JsonSessionStore`、`InMemorySessionStore`、`PostgresSessionStore`、`get_session_store()` | S1 |
| `graph/emr_graph.py` | checkpointer 注入、`thread_id` config、`enqueue_review → await_review → finalize_after_review` 拆分、resume 入口 | S1 |
| `agents/coordinators.py` | `human_review` 入队按 `case_id` 幂等；恢复后写回逻辑 | S1 |
| `review.py` | `enqueue` 支持按 `case_id` 去重；查询按 `case_id` 定位 pending 条目 | S1 |
| `api/main.py` | `/api/sessions*`、`generate` 兼容 `session_id`、`resolve_review` 自动 resume、错误码 | S1/S2 |
| `api/static/app.js` / `styles.css` / `index.html` | 会话列表、恢复、版本冲突提示 | S2 |
| `metrics.py` / `alerts.py` | 会话指标与告警 | S2 |
| `graph/rag_graph.py`、`agents/rag_coordinator.py` | 可选历史上下文接入 query rewrite/上下文装配 | S4 |
| `tests/test_sessions.py` | 会话存储、生命周期、权限、过期 | S1/S2 |
| `tests/test_api_sessions.py` | API 与兼容路径 | S1 |
| `tests/test_review_resume.py` | 挂起→修改→批准/驳回→恢复→写回幂等 | S1 |
| `tests/test_session_postgres.py` | 复用 `pgserver` 模式验证 Postgres 实现与 checkpointer | S1 |

## 15. 分阶段实施与验收

### S0：设计评审（本文档）
- 评审状态机、单一真相源、API 与配置；确认范围后再动代码。

### S1：最小可恢复闭环（P0）
内容：session 表 + checkpointer + `interrupt/resume` + 复核自动恢复 + `session_id` 兼容 + 测试。
验收：
- 生成进入人工复核后进程重启仍可恢复；恢复过程不重复调用抽取/校验 LLM；
- 修改字段后批准：最终 `record_markdown` 反映修改，患者记忆按 `case_id` 只写一次；
- 驳回：`finalized=False`，不写患者记忆；
- 不传 `session_id` 的旧请求与现有测试全部通过；
- 重复 approve/reject 返回 409，不重复 resume；resume 失败可补偿重试。

### S2：生命周期与治理（P0/P1）
内容：归属/RBAC 校验、TTL 过期清理、软删、审计、前端会话列表与恢复、指标告警。
验收：
- 跨患者访问 403/409；越权操作 403；RBAC 开启时 401/403 行为符合预期；
- 过期会话读取返回 410/404，后台清理消息与 checkpoint，待审复核条目保留；
- 日志/指标中无 PHI；会话/患者标识不出现在标签；
- 刷新页面可恢复 `waiting_review` 现场。

### S3：长对话分片与多轮修订（P1）
内容：片段追加、累计长度校验、会话内字段级重抽与版本记录。
验收：超长对话可分段录入并生成；片段超限明确 413 且不丢已录片段；多次修订保留版本且不写长期记忆。

### S4：指南多轮追问（P1）
内容：`qa` 会话缓冲、上下文装配、指代消解、TTL。
验收：追问能正确解析指代；历史上下文受 `SESSION_CONTEXT_MAX_CHARS` 限制；患者背景仍不被当作指南证据；超出预算有确定性截断。

## 16. 风险与待决问题

| 风险/问题 | 说明与建议 |
| --- | --- |
| LangGraph 版本与 checkpoint 表结构 | 锁定 `langgraph` 与 `langgraph-checkpoint-postgres` 版本；升级前评估 checkpoint 兼容与迁移 |
| Checkpointer 内 PHI 加密 | LangGraph saver 原生不加密 JSONB；生产用磁盘/TDE 加密或自定义 serde/列加密，需安全评审 |
| `interrupt()` 节点重跑语义 | 节点内副作用必须幂等或拆节点（本文档采用拆节点 + `case_id` 幂等） |
| 复核队列与恢复双写不一致 | `resolve_review` 成功但 resume 失败的补偿扫描（幂等重试） |
| 复核队列当前为 JSON 文件 | 多进程/高并发前需先升级为 Postgres/共享存储，否则 resume 触发点不可靠 |
| 过期与待审冲突 | 待审条目不可随会话清理而丢失；会话过期只清过程态 |
| 多 worker 与内存 saver | 内存 saver 仅用于单进程开发/测试；生产必须 Postgres saver |
| 上下文预算 | 多轮历史纳入现有 token 预算体系，需同步验证 `LLM_MAX_PROMPT_TOKENS` 下 prompt 不超限 |


## 17. 实现状态与差异（2026-12-15）

### 已实现

- **会话存储与数据模型**：`schemas/session.py`、`sessions.py`（`JsonSessionStore` / `InMemorySessionStore` / `PostgresSessionStore` + `SessionService`）、`scripts/sql/002_sessions.sql`（RLS）；配置项落在 `config.py`。
- **流程状态持久化**：`graph/emr_graph.py` 接入 checkpointer（JSON 演示模式用 `InMemorySaver`，`SESSION_BACKEND=postgres` 用 `PostgresSaver`）；`thread_id = session_id`；`human_review` 入队后进入 `await_review` 节点 `interrupt()`，批准/驳回后通过 `resume_emr_graph()` 恢复，不重跑抽取/校验。
- **复核闭环**：`ReviewQueue.enqueue` 按 `case_id` 幂等；`POST /api/review/{item_id}/resolve` 对 `waiting_review` 会话自动 resume，长期记忆统一在恢复后的 `memory_writeback` 节点按 `case_id` 幂等写回；无会话旧条目保留直接写回兼容路径；`GET /api/sessions` 触发等待复核补偿扫描。
- **API**：`/api/sessions` 创建/列表/详情/改名/软删、`/api/sessions/{id}/dialogue` 分片、`/generate` 生成、`/reextract` 字段级重抽（显式字段仅允许非高风险字段）、`/api/emr/generate` 可选 `session_id/version`、`/api/guidelines/query` 可选 `session_id` 多轮历史。
- **权限与生命周期**：RBAC + owner 校验、患者绑定不可变、`version` 乐观锁、TTL 惰性过期 + 后台定时清理、软删后清理消息与 checkpoint。
- **前端与观测**：`app.js` 新增“处理会话”页签（列表、详情、恢复 active 会话、刷新保留 URL `session_id`）；会话事件/恢复指标、Prometheus 统计、`/api/sessions/alerts` 运营告警。
- **测试**：`tests/test_sessions.py`、`tests/test_api_sessions.py`、`tests/test_session_postgres.py`（含 Postgres checkpointer 重建图后恢复测试）；全量 194 passed。

### 与设计稿的差异 / 尚未实现

- **Postgres checkpointer 建表**：属迁移动作，默认不自动执行；需管理员运行 `scripts/setup_checkpointer.py`，或显式设置 `SESSION_CHECKPOINTER_SETUP=true`（连接需有建表权限）。
- **静态加密**：`SESSION_ENCRYPTION_KEY_ID` 为配置占位，未实现应用层列加密；生产依赖 TDE/磁盘加密或自定义 saver serde。
- **审计表**：尚未建独立 `session_audit` 表；当前审计信息保存在 `session_message.state_ref`、复核队列 `audits` 与日志中。
- **幂等键**：`Idempotency-Key` 请求头去重未实现；由 `version` 乐观锁、`turn_index` 唯一约束和复核队列 409 覆盖主要并发场景。
- **P2 能力**：完整 trace 回放、导出会话审计报告、多医生协作尚未实现；`PATCH /api/sessions/{id}` 仅支持改标题与版本校验。
