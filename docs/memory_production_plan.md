# 生产级患者记忆改造方案

> 目标：把当前"每患者一个 JSON、三个字符串列表"的演示实现，升级为**可溯源、可审计、可并发、可合规**的生产级患者记忆。
>
> 相关实现：`src/med_agent/memory.py`、`src/med_agent/schemas/memory.py`、`src/med_agent/agents/coordinators.py`、`src/med_agent/validation/engine.py`、`src/med_agent/api/main.py`。
> 面试速答版见 `docs/interview_qa.md` Q42–Q44。

## 实施进度

| 阶段 | 状态 | 说明 |
|---|---|---|
| Phase 0：接口与合同 | ✅ 2026-12-03 | `MemoryRepository` 协议、`InMemoryMemoryStore`、`MemoryItem/MemoryConflict` 模型、`MEMORY_BACKEND` 配置；合同测试 |
| Phase 1：Postgres + 双写 | ✅ 2026-12-03 | `PostgresMemoryStore`、`DualWriteMemoryStore`、连接池、`scripts/migrate_memory.py`、`001_memory.sql`；集成测试用 `pgserver` + 非超级用户 `med_app` 实跑，验证 RLS 跨租户隔离；当前全量 154 passed；迁移 CLI 双跑验证幂等 |
| Phase 2：影子读与灰度 | ✅ 2026-12-03 | `DualWriteMemoryStore` 同时读 JSON/Postgres，比对诊断/过敏/用药/case 集合差异（只记计数，不暴露 PHI）；`MEMORY_SHADOW_READ`、`MEMORY_READ_SOURCE`、`MEMORY_POSTGRES_READ_TENANTS` 支持全局/按租户切读；Postgres 读失败回退 JSON；`/api/health` 暴露 shadow stats；回滚可切 `MEMORY_BACKEND=json` 或 `MEMORY_READ_SOURCE=json` |
| Phase 3：合并与冲突 | ✅ 2026-12-03 | 过敏否认 / 诊断否认 / 停药冲突检测；`memory_conflict` 持久化；召回注入待确认冲突；`resolve_conflict` 事务裁决；`/api/memory/conflicts`；前端“记忆冲突”Tab 与复核队列联动；写/裁决审计。遗留：复核队列仍在 JSON，批准与记忆写入未同事务 |
| Phase 4：检索与运营 | ✅ 2026-12-04 | 召回返回全量与 prompt 双视图（全量给规则校验做遗漏检查；诊断/用药按 0.45 相似 + 0.35 新近 + 0.20 类别排序、`MEMORY_RECALL_MAX_ITEMS` 截断的视图只用于 LLM prompt；过敏两视图均全量）；进程内 LRU 召回缓存（版本失效，`MEMORY_CACHE_TTL_SECONDS`/`MEMORY_CACHE_MAX_ENTRIES`）；`/api/memory/stats` 含缓存命中/未命中；`scripts/purge_memory.py` 按 TTL 清理访问日志；RBAC（viewer/doctor/admin，`X-API-Key`）；`/api/metrics` Prometheus 导出与 `MEMORY_ALERT_*` 告警；`scripts/eval_memory.py` 纵向患者评测（P/R、冲突检出、幂等、隔离）。缓存未引入 Redis，单节点用进程内 LRU，多实例部署再替换 |

---

## 1. 现状与差距

### 1.1 当前实现

- 存储：`src/med_agent/data/memory/<sha256(patient_id)[:32]>.json`，一个患者一个文件。
- 字段：`scope_id / allergies / diagnoses / medications / updated_at / case_ids`。
- 写入：仅定稿（`finalized=True`）或复核批准后写；只追加列表中没有的项，不删除、不覆盖。
- 召回：`MemoryStore.recall(patient_id)` 读整份文件；`to_prompt(max_items=20)` 注入抽取 prompt，过敏史不截断。
- 指南问答：同一份记忆用 `to_clinical_context(max_items=10)` 作为患者适用性背景。
- 冲突：校验层检查既往过敏与本次用药、既往过敏是否被遗漏，命中转人工。

### 1.2 主要差距

| 维度 | 当前 | 生产要求 |
|---|---|---|
| 数据模型 | 三个字符串列表 | 条目级：类别、编码、状态、来源、时间、置信度 |
| 溯源 | 无 | 每条可追溯到 `case_id`、原始 quote、操作人 |
| 更新策略 | 只增不删 | 新增/合并/否认/解决/过期，且可审计 |
| 冲突处理 | 校验层临时检查 | 冲突条目持久化、待办、医生裁决 |
| 并发 | 进程内 `threading.Lock` | 数据库事务、行锁/乐观锁、多实例安全 |
| 隔离 | 文件哈希 | 租户/院区隔离、行级安全（RLS） |
| 安全 | 文件权限 | 加密、RBAC、访问审计、TTL、软删除 |
| 短期记忆 | LangGraph 内存态 | Checkpointer 持久化、中断恢复 |
| 可运维 | 无指标 | 延迟、冲突率、重复率、覆盖率、告警 |

---

## 2. 目标与非目标

### 2.1 目标

1. **结构化事实是真相源**：长期记忆只存归一化后的临床事实，不存对话原文。
2. **追加式审计**：所有变更先写事件，再更新当前态；任何一条记忆都能回答"谁在什么时候因为哪次就诊改的"。
3. **确定性合并**：合并/冲突策略是代码，不是 LLM；LLM 只能提议候选。
4. **高风险不自动裁决**：过敏、药物、手术冲突必须人工确认。
5. **召回有预算**：硬约束全量注入，其余按相关性和新近度取 top-k。
6. **兼容现有接口**：编排层尽量不改，通过适配器替换存储。

### 2.2 非目标

- 不做"聊天历史"存储；多轮会话属于短期记忆。
- 不自动删除或覆盖过敏史。
- 不替代 EMR/医院主数据；长期看应与院内患者主索引、诊断库、药品库对接。
- 不在本期做跨院区患者合并（需主数据管理）。

---

## 3. 目标架构

```text
Graph / API
   │
   ├─ MemoryService（领域服务）
   │    ├─ recall(scope, query)        召回 + 预算 + 出处
   │    ├─ write(scope, extraction)    归一化 + 合并 + 冲突
   │    └─ resolve_conflict(...)       医生裁决
   │
   ├─ Postgres（真相源）
   │    ├─ memory_event         追加式事件日志
   │    ├─ memory_item          当前态投影（可重建）
   │    ├─ memory_conflict      待裁决冲突
   │    └─ memory_access_log    读写审计
   │
   ├─ Redis（可选）
   │    └─ 患者记忆热缓存，按 version 失效
   │
   └─ LangGraph Checkpointer（Postgres）
        └─ 短期会话状态，thread_id = case_id
```

原则：**Postgres 是唯一真相源；Redis 只是缓存；checkpointer 只存流程状态，不承担患者长期记忆。**

---

## 4. 领域模型与接口

### 4.1 模型

```python
class MemoryItem(BaseModel):
    item_id: str
    category: Literal["allergy", "diagnosis", "medication", "surgery"]
    identity_key: str          # 归一化唯一键
    display_value: str
    status: Literal["active", "resolved", "negated", "uncertain", "conflict"]
    confidence: float | None
    source_case_id: str | None
    source_type: Literal["auto_final", "doctor_approved", "legacy", "manual"]
    source_quote: str | None
    first_seen_at: datetime
    last_seen_at: datetime
    valid_from: date | None
    valid_to: date | None
    version: int


class MemoryConflict(BaseModel):
    conflict_id: str
    item_id: str | None
    category: str
    existing_value: dict
    incoming_value: dict
    source_case_id: str | None
    status: Literal["pending", "approved", "rejected"]
    created_at: datetime
    resolved_by: str | None


class PatientMemory(BaseModel):
    """保留为 prompt/展示视图，由 MemoryItem 投影生成。"""
    scope_id: str
    allergies: list[str]
    diagnoses: list[str]
    medications: list[str]
    conflicts: list[MemoryConflict] = []
    updated_at: str | None = None
    case_ids: list[str] = []
```

### 4.2 服务接口

保持现有调用方式，新增参数均可选：

```python
class MemoryService:
    def recall(self, scope_id: str, *, query: str | None = None) -> PatientMemory: ...
    def write(
        self,
        scope_id: str,
        extraction: EMRExtraction,
        case_id: str | None = None,
        *,
        actor: str = "system",
        source_type: str = "auto_final",
    ) -> MemoryWriteResult: ...
    def resolve_conflict(
        self, conflict_id: str, *, decision: str, actor: str
    ) -> MemoryWriteResult: ...
```

`AgentDeps.get_memory_store` 的类型不变，工厂按 `MEMORY_BACKEND` 返回 JSON 或 Postgres 实现。

---

## 5. 存储设计

### 5.1 事件表（追加式）

```sql
CREATE TABLE memory_event (
  event_id        uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  tenant_id       text NOT NULL,
  patient_scope   text NOT NULL,
  category        text NOT NULL,
  action          text NOT NULL,      -- add/update/resolve/confirm/reject
  identity_key    text NOT NULL,
  payload         jsonb NOT NULL,     -- display_value/status/quote/编码
  source_case_id  text,
  actor           text NOT NULL,      -- system / doctor:<id>
  created_at      timestamptz NOT NULL DEFAULT now(),
  UNIQUE (patient_scope, source_case_id, category, identity_key, action)
);
```

唯一约束用于**写入幂等**：同一 case 重放不会重复记账。

### 5.2 当前态投影

```sql
CREATE TABLE memory_item (
  item_id         uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  tenant_id       text NOT NULL,
  patient_scope   text NOT NULL,
  category        text NOT NULL,
  identity_key    text NOT NULL,
  display_value   text NOT NULL,
  status          text NOT NULL,
  confidence      numeric(3,2),
  source_case_id  text,
  source_type     text NOT NULL,
  first_seen_at   timestamptz NOT NULL,
  last_seen_at    timestamptz NOT NULL,
  valid_from      date,
  valid_to        date,
  version         int NOT NULL DEFAULT 1,
  updated_at      timestamptz NOT NULL DEFAULT now()
);

CREATE UNIQUE INDEX ux_memory_identity
  ON memory_item (tenant_id, patient_scope, category, identity_key)
  WHERE status <> 'resolved';
```

`identity_key` 按类别生成：

| 类别 | identity_key |
|---|---|
| 过敏 | 过敏原标准编码；无编码时用归一化文本 |
| 诊断 | ICD-10 编码；无编码时用归一化诊断名 |
| 用药 | 药品编码 + episode 起始日（同一药可有多段用药史） |
| 手术 | 手术编码 + 日期 |

### 5.3 冲突与审计

```sql
CREATE TABLE memory_conflict (
  conflict_id     uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  tenant_id       text NOT NULL,
  patient_scope   text NOT NULL,
  item_id         uuid,
  category        text NOT NULL,
  existing_value  jsonb NOT NULL,
  incoming_value  jsonb NOT NULL,
  source_case_id  text,
  status          text NOT NULL DEFAULT 'pending',
  created_at      timestamptz NOT NULL DEFAULT now(),
  resolved_by     text,
  resolved_at     timestamptz
);

CREATE TABLE memory_access_log (
  log_id          bigserial PRIMARY KEY,
  tenant_id       text NOT NULL,
  patient_scope   text NOT NULL,
  actor           text NOT NULL,
  action          text NOT NULL,      -- recall/write/resolve/export/delete
  item_id         uuid,
  purpose         text,
  created_at      timestamptz NOT NULL DEFAULT now()
);
```

### 5.4 租户隔离

```sql
ALTER TABLE memory_item ENABLE ROW LEVEL SECURITY;

CREATE POLICY tenant_isolation ON memory_item
  USING (tenant_id = current_setting('app.tenant_id'));
```

应用连接启动时设置 `SET app.tenant_id = ...`；管理/迁移使用单独角色。

---

## 6. 写入流程与合并策略

### 6.1 流程

```text
定稿 / 复核批准
  → 生成候选：present 诊断、过敏、用药、手术
  → 归一化：ICD-10 / 药品词典 / 过敏类别
  → 获取患者级锁：pg_advisory_xact_lock(hashtext(patient_scope))
  → 读取当前 item
  → 逐条执行合并策略
       ├─ 无冲突：upsert memory_item + insert memory_event
       └─ 冲突：insert memory_conflict，条目不生效，进入复核队列
  → 同一事务写 memory_access_log
  → version 自增，失效缓存
```

### 6.2 分类策略

| 类别 | 规则 |
|---|---|
| 过敏 | 只追加，不自动删除/覆盖；新过敏 → active；与旧记录矛盾 → conflict + 人工；跨类别交叉过敏检查（如青霉素 ↔ 阿莫西林） |
| 诊断 | 按 ICD-10 归一；同码只更新 `last_seen_at`，保留 `first_seen_at`；明确否认 → `uncertain/negated`，不删除；状态变更需医生确认 |
| 用药 | episode 模型：同药同剂量同频次 → 更新 `last_seen_at`；停药 → 关闭 `valid_to`；新方案 → 新 episode；历史用药不能当作当前用药注入 |
| 手术 | 追加，带日期与来源；冲突转人工 |

### 6.3 冲突优先级

1. 过敏冲突：critical，必须人工。
2. 药物/手术冲突：major，必须人工。
3. 诊断冲突：major 或 uncertain，按场景转人工。
4. 非冲突条目正常写入，不被单条冲突阻断。

### 6.4 幂等与并发

- 事件表唯一约束 + `ON CONFLICT DO NOTHING`。
- 患者级 advisory lock 串行化同一患者的写。
- `memory_item.version` 乐观锁，更新时校验版本。
- 复核批准与记忆写入放在**同一数据库事务**；若复核队列暂不在同一库，用 outbox 事件补偿。

---

## 7. 召回策略

### 7.1 注入规则

1. **硬约束全量**：所有 `active` 过敏，不截断。
2. **只取当前态**：`active` 诊断/用药；`resolved/negated` 不作为当前事实。
3. **相关性排序**：

```text
score = 0.45 * similarity(query, item)
      + 0.35 * recency_decay(last_seen_at)
      + 0.20 * category_weight
```

- `similarity`：对归一化文本做 BM25 或向量相似度；可复用现有 jieba/embedding 组件。
- `recency_decay`：指数衰减，例如半衰期 180 天。
- `category_weight`：当前用药 > 既往诊断 > 历史用药。

4. **预算截断**：按 `MEMORY_PROMPT_MAX_ITEMS` 与记忆 token 配额取 top-k。
5. **出处标注**：注入时带"值 + 状态 + 最后就诊时间 + 来源 case"。
6. **冲突展示**：`conflict` 条目单独列为"待确认冲突"，不参与 top-k 截断。

### 7.2 缓存

- Redis key：`mem:{tenant}:{scope}:v{version}:{query_hash}`。
- TTL 5 分钟；写入后 version 自增，旧 key 自然失效。
- 缓存只存投影后的召回结果，不存原始 PHI 明文（或使用短 TTL + 加密）。

---

## 8. 短期记忆与会话状态

| 类型 | 存储 | 生命周期 | 说明 |
|---|---|---|---|
| 长期记忆 | Postgres `memory_item/event` | 跨就诊 | 结构化临床事实 |
| 短期记忆 | LangGraph Checkpointer（Postgres） | 单次 case，可配置 TTL | dialogue/extraction/validation/trace |
| 会话缓冲 | Redis（可选） | 30 分钟 | 多轮追问上下文，不自动晋升长期记忆 |

- `thread_id = case_id`；人工复核前 `interrupt()`，批准后恢复原 thread，不重新生成。
- Checkpointer 表含 PHI，同样需要加密、访问控制和定期清理。
- 只有定稿或批准的抽取结果才能写入长期记忆；未验证的对话轮次永不自动晋升。
- **实现状态（2026-12）**：已按 [会话管理设计](session_design.md) 落地会话 CRUD、checkpointer + `interrupt()`/resume、TTL 清理与消息缓冲；Redis 缓冲尚未启用，当前使用 `session_message` 表。

---

## 9. 安全与合规

- **租户隔离**：`tenant_id` + RLS；跨院区查询默认禁止。
- **加密**：TLS；静态加密（TDE 或列级 `pgcrypto` + KMS）；备份加密。
- **RBAC**：医生、复核医生、管理员、服务账号分权；记忆读取也授权。
- **审计**：`memory_access_log` 记录 actor、action、patient、item、purpose。
- **保留与删除**：按合规策略设 TTL；软删除 + 定期 purge；支持患者导出/删除请求。
- **最小化**：长期记忆只存归一化事实与来源引用，不存原始对话；日志中患者 ID 哈希化，不打印对话正文。
- **合规**：PIPL、数据安全法、等保、医院数据管理协议；上线前完成安全评估。

---

## 10. 代码改造清单

| 文件 | 改动 |
|---|---|
| `config.py` | 新增 `MEMORY_BACKEND=json\|postgres`、`MEMORY_DB_URL`、`MEMORY_TTL_DAYS`、`MEMORY_ENCRYPTION_KEY_ID` |
| `schemas/memory.py` | 新增 `MemoryItem`、`MemoryConflict`；`PatientMemory` 保留为视图 |
| `memory.py` | 抽 `MemoryRepository` 协议；`JsonMemoryStore` 保留；新增 `PostgresMemoryStore` |
| `agents/deps.py` | `get_memory_store` 保持不变，工厂按配置返回实现 |
| `agents/tools.py` | `recall_memory` 增加可选 `query`；`write_memory` 增加 `actor/source_type` |
| `agents/coordinators.py` | `recall_memory` 传入本次对话文本；`writeback` 传入 actor/source |
| `validation/engine.py` | `_check_memory` 改读结构化 item/conflict，而不是三个列表 |
| `review.py` | 复核批准与记忆写入同事务；或写 outbox |
| `api/main.py` | 复核响应返回新增冲突/写入明细；未来加 `actor`（登录用户） |
| `scripts/migrate_memory.py` | 新增：JSON → Postgres 迁移，幂等可重跑 |
| `tests/` | 双后端合同测试、并发、幂等、冲突、迁移、RLS |

---

## 11. 迁移与灰度

### Phase 0：接口与合同（1–2 天）

- 抽 `MemoryRepository` 协议，JSON 实现保持默认。
- 补合同测试和假实现，确保原有 93 个测试不变。

### Phase 1：Postgres + 双写（3–5 天）

- 建表、迁移脚本、`PostgresMemoryStore`。
- 现有 JSON 导入：
  - `diagnoses/allergies/medications` → `active`；
  - `source_type=legacy`；
  - `first_seen_at` 用文件 `updated_at`（未知则写迁移时间）；
  - `confidence=null`；
  - `case_ids` 仅保留为审计线索，不生成 item。
- 主流程仍读 JSON，同时双写 Postgres。

### Phase 2：影子读与灰度切读（3–5 天）

- 每次 recall 同时读两边，比对集合差异并打点。
- 差异率达标后按租户灰度切读；保留双写一个版本。
- 回滚开关：`MEMORY_BACKEND=json` 立即切回。

### Phase 3：合并策略与冲突工作流（5–7 天）

- 启用分类合并、冲突表、复核 UI 展示来源/冲突。
- 复核批准与记忆写入同事务。
- 补冲突场景测试：过敏矛盾、诊断否认、停药、换药。

### Phase 4：相关性召回与运营（持续）

- ✅ 相关性召回：召回同时返回全量记忆与 prompt 视图；全量给规则校验，诊断/用药按相似度 + 新近度 + 类别权重排序截断的视图只注入 LLM prompt；过敏两视图均全量。
- ✅ 缓存：进程内 LRU（版本失效 + TTL）。未引入 Redis：当前单节点部署足够；多实例时再替换为共享缓存。
- ✅ TTL：访问审计日志按 `MEMORY_TTL_DAYS` 清理；临床记忆不自动删除，必须走医生裁决。
- ✅ RBAC：viewer / doctor / admin 三级，`X-API-Key` 认证；开启后未配置 key 启动失败。
- ✅ 指标聚合/告警：`/api/metrics` Prometheus 文本导出；召回错误率/p95、影子读差异率、冲突积压阈值告警；`/api/memory/alerts` 查看当前告警。
- ✅ 纵向患者评测集：`scripts/eval_memory.py` 覆盖 3 患者/6 就诊，输出记忆 P/R/F1、冲突检出率、医生可见覆盖率、重复写入率、跨患者泄漏。

> 工期为单人估算，仅用于排期参考。

---

## 12. 测试计划

- **合同测试**：JSON 与 Postgres 实现同一套行为。
- **幂等**：同一 `case_id` 重放，结果不变。
- **并发**：同一患者并发写，无丢失更新、无重复 item。
- **冲突**：过敏矛盾、诊断否认、停药/换药、跨类别过敏。
- **迁移**：JSON → Postgres 可重跑、差异可解释。
- **安全**：RLS 越权、未授权读写、日志无 PHI。
- **预算**：记忆注入不超过 token 配额，过敏不截断。
- **端到端**：定稿写回、复核批准写回、驳回不写。

---

## 13. 验收指标

| 维度 | 指标 |
|---|---|
| 正确性 | 重复写入率 0；幂等重放一致；冲突可追溯率 100% |
| 安全 | 跨患者泄漏 0；未授权读写 0；日志无 PHI |
| 性能 | recall p95 < 50ms（缓存）/ < 100ms（DB）；write p95 < 100ms |
| 效果 | 记忆召回 P/R、冲突检出率、医生覆盖/驳回率、记忆 token 占比 |
| 运营 | 过期条目数、冲突积压、迁移差异数、回滚次数 |

---

## 14. 风险与取舍

1. **事件溯源增加复杂度**：收益是审计和可重建；如果团队规模小，可先只做 `memory_item + audit trigger`，事件表后续补。
2. **双写期一致性**：必须有 shadow read 和差异告警，不能默默双写。
3. **冲突疲劳**：冲突太多会让医生忽略；按 severity 分级，只有高风险强制阻塞。
4. **用药 episode 建模**：比字符串列表复杂，但这是"当前用药/既往用药"正确性的前提。
5. **LLM 不参与裁决**：合并策略确定性执行；LLM 只用于候选归一化，且要可回退。
6. **缓存一致性**：写入必须 bump version；缓存 TTL 要短。
7. **合规不是加个字段**：RBAC、审计、加密、保留策略、患者权利响应需要一起设计。

---

## 15. 一句话总结

**生产级记忆不是"把 JSON 换成数据库"，而是把记忆当成一份有来源、有版本、有冲突状态、有审计的临床数据来治理；数据库只是其中最容易的一步。**
