# 心内科 AI 病历助手

面向心血管内科医生的 EMR 草稿生成 + 指南循证 Agent，使用 **LangGraph** 实现分层多智能体编排：L0 受限自治监督者、L1 阶段协调器、L2 原子工具。

核心目标不是“让模型自动写病历”，而是：

1. 从医患对话中抽取结构化信息，并为每个字段给出置信度；
2. 用独立校验 Agent + 规则/工具做差异报告；
3. 编排层根据差异决定：**通过 / 定向重抽 / 转人工复核队列**；
4. 基于指南库做带版本过滤、带出处、低置信度会拒答的 RAG；
5. 所有内容由医生终审后才能定稿导出。

> 本项目是工程演示，不是医疗器械。输出不构成诊断、处方或临床决策依据。

---

## 核心流程

```mermaid
flowchart TD
    U[医生 / 医患对话] --> P[对话解析 + 患者 scope 记忆召回]
    P --> E[抽取 Agent<br/>JSON + per-field confidence]
    E --> T[术语工具<br/>ICD-10 映射]
    T --> D[渲染校验用病历草稿]
    D --> R[规则 + 工具校验]
    R --> L[LLM 校验 Agent]
    L --> DF[差异报告 diff report]
    DF -->|pass| F[模板填充 / 定稿]
    DF -->|少量非高风险 unsupported| RX[定向重抽<br/>只注入相关原文片段]
    RX --> D
    DF -->|高风险字段 / 重抽失败 / 超过轮次| H[人工复核队列]
    F --> M[患者 scope 记忆写回]
    H --> Q[医生批准/驳回]

    U --> RAG[指南 RAG]
    RAG --> V[最新版本过滤]
    V --> RET[BM25 + 可选向量检索]
    RET --> CONF{置信度足够?}
    CONF -->|是| ANS[带引用回答]
    CONF -->|否| REFUSE[明确拒答 + 展示候选片段]
```

### 条件编排规则

| 差异报告结论 | 下一步 |
| --- | --- |
| 无 critical/major/high-risk unsupported | 模板填充 → 定稿 → 记忆写回 |
| 少量非高风险 unsupported（≤4 个字段） | 定向重抽该字段（只带相关原文片段），最多 1 轮 |
| 非高风险 unsupported 过多（>4 个字段） | 不重抽，直接人工复核 |
| 药物/过敏/手术等高风险字段 unsupported | 直接人工复核，禁止自动改写 |
| 重抽失败 / 相关片段不足 / 重抽后仍失败 | 人工复核队列 |
| 药物相互作用工具超时/报错 | 视为检查未完成，人工复核 |
| 规则问题被 LLM 异议且反证复核通过 | 非高危字段降一级严重度；高危字段仍人工；规则问题保留审计 |
| ICD-10 工具失败 | 标记“待人工编码”，不阻断病历 |

## 分层多智能体架构

```text
L0 CaseSupervisor    受限自治：阶段路由、预算、风险否决、人工升级
      │
L1 Coordinators      Intake / Extraction / Terminology / Verification /
      │              Resolution / Finalization / GuidelineQA
L2 Atomic Tools      抽取 / 规则 / ICD-10 / DDI / 校验 /
                     BM25+Dense 检索 / 上下文压缩 / 引用构建
```

- **L0 只做控制流**：确定性策略，风险只能升级不能降级；LLM planner 默认不启用。
- **L1 负责协调**：任务分解、工具编排、结果合并、局部降级；不直接生成临床结论。
- **L2 只做原子能力**：强类型合同、无副作用、可失败、可单测；LLM-backed tool 也没有工具选择权。
- 详细设计、合同与工具清单见 [分层架构](docs/architecture.md)。

---

## 已实现能力

### 1. 抽取 Agent

- 对话角色分离、轮次编号。
- Function Calling 输出完整 `EMRExtraction`。
- 每个非空字段带：
  - `evidence.quote` 逐字原文
  - `evidence.turn` 轮次
  - `confidence` 字段路径 → 0~1 置信度
- 缺失信息留空，不生成初步诊断/处理意见。
- 患者 scope 的既往过敏/诊断作为**历史约束**注入 prompt，但不作为本次事实来源。

### 2. 校验 Agent + 差异报告

规则层：

- 药物名称、剂量、频次、途径、疗程逐项核对；
- 停药/未服药/否认用药；
- 过敏史、既往病、手术史、查体数值；
- 证据引用能否回溯原文；
- 独立扫描最终病历文本，防止模板默认值/人工编辑引入新药；
- “否认糖尿病”写成“有糖尿病”等否定反转；
- 条件同义词/别名（血压高→高血压、房颤→心房颤动、心衰→心力衰竭）与后缀否定（“糖尿病也没有”）；
- 患者记忆中的过敏类别与当前用药交叉核对。

LLM 层：

- 独立 Prompt 对比病历草稿与原始对话；
- 输出字段级差异，不改写病历；
- 对已知规则问题逐条裁决 `agree / disagree / uncertain`；异议必须带可回溯原文；
- 规则问题永不删除；反证通过原文回溯 + 确定性复核后，仅非高危字段降一级严重度，高危字段仍强制人工（见 `docs/interview_qa.md` Q17.2）。

差异报告包含：

```json
{
  "field": "past_history.medications[1].dose",
  "status": "unsupported",
  "severity": "major",
  "type": "dose_not_in_source",
  "reason": "...",
  "suggested_action": "human_review",
  "high_risk": true
}
```

### 3. 真实工具与失败分支

**术语标准化工具（ICD-10）**

- 本地术语表 + 同义词 + 模糊匹配；
- 映射成功：返回标准名/编码；
- 映射失败：`needs_manual_coding`，界面标记“待人工编码”；
- 词表损坏：`error`，仍为每个术语生成“待人工编码”占位，不阻断病历；
- 返回格式/编码非法：`invalid_response`；
- 超时：`timeout`。

**药物相互作用工具**

- 本地药物相互作用表；
- 校验 Agent 在发现药物实体后调用；
- 命中 critical/major → 差异报告 → 人工复核；
- 少于 2 种药：`empty`（没有可检查组合）；
- 表损坏/超时/格式错误：`tool_unavailable`，按未完成检查转人工复核；
- 未发现表中组合：正常通过。

所有工具统一经过 `ToolResult`：`ok / empty / timeout / invalid_response / error`。

### 4. 患者维度记忆

- 按 `patient_id` 做 scope 隔离；文件名使用哈希，不直接拼路径。
- 抽取前召回：
  - 过敏史（硬约束）
  - 既往确诊诊断
  - 既往记录用药
- 注入 prompt 时明确“来自既往 scope，不是本次对话事实”。
- 校验后写回：
  - 只有自动校验通过并定稿才写回；
  - 写入新增诊断、过敏、用药；
  - 人工复核条目只有医生批准后才写回。
- 记忆冲突：
  - 既往青霉素过敏 + 本次使用阿莫西林 → critical，转人工；
  - 既往过敏未在本次病历体现 → major，转人工。

### 5. 指南 RAG

- 指南元数据：`guideline_family / year / section / page / source_url`。
- 默认 `latest_only=true`，同一指南家族只检索最新版本，避免过期指南。
- 切块按章节，保留表格和推荐等级/证据级别。
- BM25 + 可选 OpenAI 兼容 embedding，RRF 融合。
- 检索置信度低于阈值时**不生成结论性回答**，只展示候选片段并拒答。
- 回答必须带 `[n]` 引用，展示指南名、年份、章节、页码、原文摘录。

详细说明见 [docs/rag.md](docs/rag.md)。

### 6. 人工复核队列

- 高风险差异、重抽失败、工具不可用会进入队列。
- 队列条目包含：原因、高风险字段、差异报告、病历草稿、抽取 JSON、患者 scope、原始快照和审计记录。
- UI 支持查看、编辑病历草稿、按字段修正抽取结果、批准（用修改后的抽取结果写入患者记忆）、驳回。
- 每次修改记录操作人、时间、字段旧值/新值；只允许修改 `pending` 条目。
- 生产可替换为数据库/工单系统。

### 7. 评估集

- 30 条合成心血管对话：6 个场景 × 5 个变体。
- 第 5 个变体是口语挑战集：同义症状、品牌药名、后缀否定、家属称谓、检查别名。
- 字段级 gold + evidence，gold 记录 30/30 能通过规则校验。
- 指标：
  - 字段级 Precision / Recall / F1
  - 分类指标
  - clean 记录误报率
  - 伪造药物/错误剂量/伪造过敏拦截率
- 详见 [docs/eval.md](docs/eval.md)。

### 8. FastAPI + 前端

- 病历生成 / 指南问答 / 复核队列 / 记忆冲突四个 Tab。
- 病历生成和指南问答都支持患者 ID（记忆 scope）输入。
- 展示抽取 JSON、置信度、差异报告、工具结果、复核队列。
- 复核面板展示自动检索的指南参考证据。
- 医生编辑病历 → 导出 DOCX。

### 9. 上下文预算与抽取式压缩

医疗场景只做**抽取式压缩**：只选择原文轮次，不改写、不摘要临床事实，轮次编号保留，`evidence.quote` 始终可回溯。

- 所有 LLM 调用前按 `LLM_MAX_PROMPT_TOKENS` 做保守 token 预算检查，超限直接报错，不发送超长请求。
- 长对话抽取：超过 `EXTRACTION_MAX_CONTEXT_CHARS` 时，只保留含临床线索的轮次及相邻问答。
- LLM 校验：超过 `VALIDATOR_MAX_CONTEXT_CHARS` 时，保留 `evidence.turn` 指向的证据轮次、规则命中轮次和抽取值命中轮次；证据轮次无条件保留。
- 定向重抽复用同一套选择器 `context.select_dialogue_turns`。
- RAG 装配回答上下文时跨 chunk 去重并按 `RAG_MAX_CONTEXT_CHARS` 截断；引用仍展示完整片段。
- 患者记忆注入只截断诊断/用药列表，过敏史硬约束不截断。

配置项见 `.env.example`；压缩是否生效会写入 `trace`。

### 10. 患者上下文指南问答与复核证据增强

**患者上下文指南问答**

- `/api/guidelines/query` 新增可选 `patient_id`；从患者 scope 读取诊断/过敏/用药，作为**适用性背景**，不作为指南证据。
- 检索查询会附加患者背景；回答 prompt 明确要求区分“指南推荐”和“本患者适用性”，不生成个体化处方。
- 响应返回 `patient_id` 与 `patient_context`，前端展示“患者背景（仅用于适用性判断）”。
- 患者背景为空时按一般人群回答，不阻断检索。

**复核证据增强**

- 条目进入人工复核时，自动用诊断、用药、过敏和差异原因构造查询，检索最新版指南。
- 证据包含指南名、年份、章节、页码、推荐等级、原文摘录和来源链接，随复核条目持久化。
- 前端复核面板直接展示“指南参考”，仅作参考，不改变复核结论。
- 检索失败不阻断入队；开关 `REVIEW_EVIDENCE_ENABLED`，条数 `REVIEW_EVIDENCE_TOP_K`。

后续推荐卡、缺口清单、风险分层、监测计划、用药覆盖等阶段见
[RAG + 患者病历融合路线图](docs/guideline_patient_fusion_roadmap.md)。

---

## 安全护栏

完整说明见 [docs/safety.md](docs/safety.md)。

关键边界：

- 药物、过敏、手术史走强校验；任何高风险 unsupported 或高风险字段低置信度必须人工复核。
- 不做自动改写；只允许“通过 / 定向重抽非高风险字段 / 人工复核”。
- 初步诊断、处理意见不生成，留给医生。
- 所有结论带依据来源；指南回答必须引用，低置信度拒答。
- 开发用 DeepSeek 仅限合成/脱敏数据；生产用医院内网模型。
- 患者记忆和复核队列属于运行时 PHI，已 gitignore，不得提交。

---

## 快速启动

要求：Python 3.12+（项目 pin 到 3.12），[uv](https://docs.astral.sh/uv/)。

```bash
uv sync

# Windows
copy .env.example .env
# macOS / Linux
cp .env.example .env
```

### 方式 A：DeepSeek 开发测试

```dotenv
LLM_PROVIDER=deepseek
LLM_API_KEY=sk-你的DeepSeekKey
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_MODEL=deepseek-chat
ALLOW_MOCK_FALLBACK=false
```

```bash
uv run uvicorn med_agent.api.main:app --reload
# 或
uv run python main.py
```

打开 <http://127.0.0.1:8000>。

### 方式 B：医院内网本地模型

只要模型提供 OpenAI 兼容的 `/v1/chat/completions`：

```dotenv
LLM_PROVIDER=local
LLM_BASE_URL=http://10.0.0.10:8000/v1
LLM_MODEL=hospital-med-llm
LLM_API_KEY=internal-placeholder
ALLOW_MOCK_FALLBACK=false
```

不支持 Function Calling 时，会自动回退到“严格 JSON Prompt + Pydantic 校验”。

### 方式 C：无 Key 离线演示

不配置 `LLM_API_KEY` 时自动进入 mock 模式：

- 示例对话走预置抽取结果；
- 其他对话走正则/关键词抽取；
- 不调用任何外部模型；
- UI 显示“离线演示模式”。

生产必须设置：

```dotenv
ALLOW_MOCK_FALLBACK=false
```

### 可选：向量检索

```dotenv
EMBEDDING_BASE_URL=http://10.0.0.10:8000/v1
EMBEDDING_MODEL=bge-m3
EMBEDDING_API_KEY=internal-placeholder
```

不配置时使用 BM25，仍可完成检索与引用回答。

### 可选：Postgres 患者记忆

演示默认使用本地 JSON；生产可切换到 Postgres（Phase 1–4）：

```bash
uv sync --extra postgres
psql "$MEMORY_DB_URL" -f scripts/sql/001_memory.sql
```

```dotenv
# dual：迁移期双写 Postgres；影子读比对，验证后再切读
MEMORY_BACKEND=dual
MEMORY_DB_URL=postgresql://user:pass@127.0.0.1:5432/med_agent
MEMORY_TENANT_ID=default
MEMORY_POOL_MIN_SIZE=1
MEMORY_POOL_MAX_SIZE=4
MEMORY_SHADOW_READ=true
MEMORY_READ_SOURCE=json
MEMORY_RECALL_MAX_ITEMS=20
MEMORY_CACHE_TTL_SECONDS=30
MEMORY_CACHE_MAX_ENTRIES=256
# 按租户灰度切读：MEMORY_POSTGRES_READ_TENANTS=tenant-a,tenant-b
# MEMORY_TTL_DAYS=90
```

`MEMORY_SHADOW_READ=true` 时每次召回同时读 JSON 和 Postgres，只记录差异计数，不输出 PHI；`/api/health` 的 `memory_shadow` 可查看匹配率和字段差异。租户命中 `MEMORY_POSTGRES_READ_TENANTS` 或 `MEMORY_READ_SOURCE=postgres` 时改读 Postgres；回滚可切回 `json` 或 `MEMORY_BACKEND=json`。

相关性召回：召回同时返回两个视图——全量 active 记忆给规则校验（`memory_diagnosis_omitted` / `memory_medication_omitted` 不看截断），按“文本相似 + 新近度 + 类别权重”排序、最多 `MEMORY_RECALL_MAX_ITEMS` 条的视图只用于 LLM prompt；过敏史两个视图都全量。

召回缓存：`PostgresMemoryStore` 使用进程内 LRU 缓存，写回或冲突裁决后按 scope 失效；`MEMORY_CACHE_TTL_SECONDS=0` 可关闭。多 worker 部署时各进程独立缓存，TTL 是跨进程一致性的上限。

运维接口与清理：

```bash
# 记忆数量统计（按患者可选）
curl "http://127.0.0.1:8000/api/memory/stats?patient_id=P-001"

# 仅清理过期访问审计日志，不删除临床记忆
uv run python scripts/purge_memory.py --dry-run
uv run python scripts/purge_memory.py
```

测试会自动创建非超级用户 `med_app` 并用它连接，确保 RLS 租户隔离真的生效。

迁移旧 JSON 记忆（可重复执行）：

```bash
uv run python scripts/migrate_memory.py --dry-run
uv run python scripts/migrate_memory.py
```

集成测试默认用 `pgserver` 启动临时嵌入式 PostgreSQL 并自动建表：

```bash
uv run pytest tests/test_memory_postgres.py -q

# 也可以指定真实库（需先执行 001_memory.sql）
MEMORY_TEST_DB_URL=postgresql://... uv run pytest tests/test_memory_postgres.py -q
```

### 可选：API RBAC

默认 `RBAC_ENABLED=false`，方便本地演示；生产建议开启：

```dotenv
RBAC_ENABLED=true
RBAC_API_KEYS=viewer-key:viewer:viewer:1,doctor-key:doctor:doctor:1,admin-key:admin:admin:1
```

角色层级：

| 角色 | 权限 |
|---|---|
| viewer | 指南问答、复核队列、记忆冲突/统计等只读接口 |
| doctor | viewer + 病历生成、复核批准、记忆冲突裁决 |
| admin | 全部权限，含 `/api/metrics` 与 `/api/memory/alerts` |

请求头使用 `X-API-Key`；开启 RBAC 但未配置 key 时服务启动失败。前端顶栏可填写 key，仅保存在浏览器 `localStorage`。健康检查和示例数据保持公开。

```bash
curl -H "X-API-Key: doctor-key" \
  "http://127.0.0.1:8000/api/memory/stats?patient_id=P-001"
```

### 指标与告警

```bash
# Prometheus 文本格式（需 admin）
curl -H "X-API-Key: admin-key" http://127.0.0.1:8000/api/metrics

# 当前触发的告警（需 admin）
curl -H "X-API-Key: admin-key" http://127.0.0.1:8000/api/memory/alerts
```

指标包括 HTTP 请求/延迟、记忆召回/写入次数与延迟、冲突事件、影子读比对、缓存命中，以及按类别/状态的记忆条目数。指标标签只使用固定枚举和路由模板，不写患者 ID 或对话内容。

告警阈值（`MEMORY_ALERT_*`）覆盖召回错误率、召回 p95、影子读差异率、待裁决冲突积压；在 `/api/metrics` 抓取或查询 `/api/memory/alerts` 时即时评估，不启动后台线程。

### 纵向记忆评测

```bash
# 有 pgserver 时自动启动嵌入式 Postgres，完整评测冲突检出
uv run python scripts/eval_memory.py --strict

# 只评召回/幂等/跨患者隔离（不检查冲突）
uv run python scripts/eval_memory.py --backend json
```

数据集为合成数据：3 名患者、6 次就诊，覆盖跨次累积、过敏否认、诊断否认、停药、重复写入和跨患者隔离。当前结果：召回 P/R/F1 = 1.000/1.000/1.000，冲突检出 3/3，重复写入率 0，跨患者泄漏 0。

---

## 验证

```bash
# 单元 + API + 状态机 + 工具 + 记忆 + 评测集完整性
uv run pytest -q

# 30 条合成对话：字段级 P/R/F1、拦截率、误报率
uv run python scripts/run_extraction_eval.py --mode mock

# 配置 DeepSeek 后跑真实抽取指标
uv run python scripts/run_extraction_eval.py --mode llm

# 用本地假 OpenAI 兼容服务验证 DeepSeek / 内网模型调用路径
# 不需要真实 Key，不会访问外网
uv run python scripts/test_llm_path.py

# 原有单样本幻觉注入回归
uv run python scripts/run_eval.py

# 规则校验逐条演示：基线通过 + 8 类注入错误的 issue 明细
uv run python scripts/demo_rule_validation.py

# 纵向多就诊记忆评测（召回/冲突/幂等/隔离）
uv run python scripts/eval_memory.py --strict
```

当前结果：

```text
194 passed
# Postgres 集成测试使用 pgserver 嵌入式实例，自动建表
# 测试连接使用非超级用户 med_app，RLS 真正生效
# 纵向记忆评测：3 患者 / 6 就诊，F1=1.000，冲突 3/3，重复写入 0，泄漏 0

30 条评测：
  字段级 P/R/F1 = 0.990 / 1.000 / 0.995
  template 子集 = 1.000 / 1.000 / 1.000
  hard 子集     = 0.948 / 0.779 / 0.855
  clean 记录误报 = 0/30
  伪造药物/错误剂量/伪造过敏拦截 = 30/30 / 30/30 / 30/30

EMR path OK ... RAG path OK ...
```

> mock 模式与模板对话共享词汇，模板子集接近满分是**上限参考**，不代表真实临床性能。真实指标请用 `--mode llm`。

---

## 指南入库

### Markdown

在 `src/med_agent/data/guidelines/` 新建 `.md`：

```markdown
---
guideline: 指南名称
guideline_family: 高血压
year: 2024
society: 制定机构
source_url: https://...
---

## 章节名

正文……（保留“Ⅰ，A”等推荐等级/证据级别）
```

### PDF

```bash
uv sync --extra pdf
uv run python scripts/ingest_guidelines.py data/guidelines/raw/xxx.pdf \
  --title "指南名称" --year 2024 --family "高血压" \
  --society "制定机构" --source-url "https://..."
```

脚本会生成 `.jsonl` 分块，重启服务后自动加载。原始 PDF 放在 `data/guidelines/raw/`，已被 gitignore。

---

## API

### 健康检查

```bash
curl http://127.0.0.1:8000/api/health
```

### 生成病历

```bash
curl -X POST http://127.0.0.1:8000/api/emr/generate \
  -H "Content-Type: application/json" \
  -d '{"dialogue":"医生：您好，请坐。\n患者：我最近一个月胸闷、心慌……","patient_id":"P-001"}'
```

返回关键字段：

```json
{
  "branch": "pass",
  "finalized": true,
  "human_review_required": false,
  "review_reason": null,
  "review_item_id": null,
  "validation": {
    "verdict": "pass",
    "recommended_action": "pass",
    "diffs": [],
    "high_risk_fields": [],
    "summary": {"critical": 0, "major": 0, "minor": 0, "info": 0}
  },
  "term_mappings": [],
  "drug_interaction_findings": [],
  "tool_events": [],
  "memory_recalled": {"diagnoses": ["高血压"], "allergies": [], "medications": []},
  "memory_write": {"written": true},
  "confidence": {}
}
```

### 人工复核队列

```bash
curl http://127.0.0.1:8000/api/review/queue
# 保存复核修改：字段修正 + 可选病历草稿
curl -X PATCH http://127.0.0.1:8000/api/review/<item_id> \
  -H "Content-Type: application/json" \
  -d '{"field_updates":[{"field":"past_history.medications[0].dose","value":"5mg"}],"note":"核对原文后修正"}'
# 批准时写回修改后的抽取结果
curl -X POST http://127.0.0.1:8000/api/review/<item_id>/resolve \
  -H "Content-Type: application/json" \
  -d '{"decision":"approved"}'
```

- `PATCH` 只允许 `pending` 条目；`field_updates` 走白名单根节点并用 `EMRExtraction` 重新校验。
- 只改字段时，服务端按修改后的抽取结果重新渲染病历草稿；同时传 `record_markdown` 时以医生的草稿为准。
- `resolve` 也可以携带 `field_updates / record_markdown / note`，先保存再批准/驳回。
- 条目保留 `original_extraction / original_record_markdown` 和 `audits`（操作人、时间、字段旧值/新值）供审计。
- 每个条目包含 `guideline_evidence`：`query`、`low_confidence` 和 `citations`（指南名/年份/章节/页码/推荐等级/原文/来源链接）。它是复核参考，不改变 `status` 或定稿逻辑。

### 处理会话（可恢复流程）

```bash
# 新建会话（kind=emr|qa；也可直接 /api/emr/generate 不传 session_id 自动新建）
curl -X POST http://127.0.0.1:8000/api/sessions   -H "Content-Type: application/json" -d '{"kind":"emr","patient_id":"P-DEMO"}'
# 长对话分片录入
curl -X POST http://127.0.0.1:8000/api/sessions/<session_id>/dialogue   -H "Content-Type: application/json" -d '{"dialogue":"医生：……"}'
curl -X POST http://127.0.0.1:8000/api/sessions/<session_id>/generate   -H "Content-Type: application/json" -d '{}'
# 会话列表 / 详情（详情含消息与流程状态摘要）
curl "http://127.0.0.1:8000/api/sessions?patient_id=P-DEMO"
curl http://127.0.0.1:8000/api/sessions/<session_id>
```

- 生成进入人工复核时图在 `await_review` 节点 `interrupt()` 挂起，会话状态为 `waiting_review`；批准/驳回后 `resolve` 自动从原 thread 恢复，不重新调用抽取/校验模型，批准后的抽取结果在恢复流程中写回患者记忆。
- 会话内修订：`POST /api/sessions/<session_id>/reextract` 支持指定字段重抽（高风险字段不会进入自动重抽）。
- 多轮指南问答：`/api/guidelines/query` 传 `session_id`（`kind=qa` 会话）时携带最近轮次历史做指代消解；患者背景仍只作适用性参考。
- 会话是短期过程态，不会自动写入患者长期记忆；只有定稿/批准结果才写回。
- Postgres 后端：执行 `scripts/sql/002_sessions.sql`，并由管理员运行 `scripts/setup_checkpointer.py` 初始化 checkpointer 表。

### 记忆冲突

Postgres / dual 后端会在写入时检测过敏否认、诊断否认和停药冲突；JSON 后端返回空列表。

```bash
# 查询待裁决冲突
curl "http://127.0.0.1:8000/api/memory/conflicts?patient_id=P-001"

# 医生裁决：approved / rejected
curl -X POST http://127.0.0.1:8000/api/memory/conflicts/<conflict_id>/resolve \
  -H "Content-Type: application/json" \
  -d '{"decision":"approved","actor":"doctor:1"}'
```

### 导出 DOCX

```bash
curl -X POST http://127.0.0.1:8000/api/emr/export \
  -H "Content-Type: application/json" \
  -d '{"record_markdown":"..."}' \
  -o emr_draft.docx
```

### 指南问答

```bash
# 一般人群问答
curl -X POST http://127.0.0.1:8000/api/guidelines/query \
  -H "Content-Type: application/json" \
  -d '{"query":"一般高血压患者的降压目标是多少？","top_k":6,"latest_only":true}'

# 患者上下文问答：把历史诊断/过敏/用药作为适用性背景
curl -X POST http://127.0.0.1:8000/api/guidelines/query \
  -H "Content-Type: application/json" \
  -d '{"query":"这个患者的降压目标是多少？","top_k":6,"patient_id":"P-001"}'
```

响应新增 `patient_id` 和 `patient_context`；患者背景只用于适用性判断，不作为指南证据。

---

## 项目结构

```text
src/med_agent/
├── api/
│   ├── main.py                 # FastAPI 入口 + 复核队列 API
│   └── static/                 # 原生 HTML/CSS/JS 前端
├── agents/
│   ├── contracts.py            # ToolSpec / ToolResult / AgentTask 合同
│   ├── registry.py             # 能力注册表
│   ├── deps.py                 # 协调器依赖注入
│   ├── tools.py                # EMR 原子工具
│   ├── rag_tools.py            # 指南检索原子工具
│   ├── coordinators.py         # Intake / Extraction / Verification / Resolution / Finalization
│   ├── rag_coordinator.py      # GuidelineQACoordinator
│   ├── policy.py               # L0 风险否决与有界路由
│   └── supervisor.py           # CaseSupervisor
├── graph/
│   └── emr_graph.py            # L0 确定性状态机 + 节点适配器
├── context.py                  # token 预算 + 抽取式上下文选择
├── extraction.py               # 抽取 Agent 公共入口
├── reextract.py                # 字段定位 + 上下文裁剪 + section 合并
├── memory.py                   # 患者 scope 记忆
├── review.py                   # 人工复核队列
├── review_evidence.py          # 复核条目的指南证据增强
├── tools/
│   ├── base.py                 # ToolResult + 超时/空/格式失败分支
│   ├── icd10.py                # ICD-10 术语标准化工具
│   └── drug_interactions.py    # 本地药物相互作用工具
├── rag/
│   ├── ingest.py               # Markdown/JSONL 入库、章节切块
│   ├── retriever.py            # BM25 + 可选向量 + 版本过滤 + 置信度
│   ├── assembly.py             # 上下文拼接、引用构建、抽取式降级
│   └── graph.py                # RAG LangGraph 子图
├── validation/
│   ├── context.py              # LLM 校验的对话上下文选择
│   ├── adjudication.py         # 规则/LLM 冲突裁决 + 确定性复核
│   ├── aliases.py              # 疾病等价类 + 过敏类别
│   ├── drug_matcher.py
│   ├── numeric.py
│   ├── evidence.py
│   └── engine.py
├── schemas/
├── templates/
├── data/
│   ├── guidelines/
│   ├── eval/                   # 30 条合成评测集 + gold
│   ├── samples/
│   ├── drugs_cardiovascular.yaml
│   ├── drug_interactions.yaml
│   └── icd10_cardiovascular.yaml
├── config.py
├── llm.py
├── mock.py
├── prompts.py
└── export.py
docs/
├── architecture.md
├── safety.md
├── rag.md
└── eval.md
scripts/
├── build_eval_set.py
├── run_extraction_eval.py
├── ingest_guidelines.py
├── run_eval.py
├── demo_rule_validation.py
└── test_llm_path.py
```

---

## 设计取舍

1. **不用自由 ReAct 写病历**：固定阶段 + 有界重抽 + 强制人工出口，比开放式 Agent 更可控、可测试、可审计。
2. **风险分级编排**：高风险字段直接人工，非高风险字段才允许定向重抽。
3. **不自动修复**：v1 只报告和重抽，不让模型自动删改药物/过敏/手术。
4. **定向重抽做上下文裁剪**：只注入相关原文片段，减少无关上下文干扰和 token 成本。
5. **不生成诊断/处理意见**：留给医生。
6. **指南必须引用、低置信度拒答**：不用模型内部知识补答案。
7. **记忆不污染本次事实**：既往 scope 只作为硬约束/冲突检查，必须有本次证据才能进病历。
8. **PHI 不外发**：开发用合成数据；生产用内网模型和本地检索。
9. **L2 工具化而不是自治化**：原子能力用强类型工具实现，自治权集中在 L0/L1；LLM 只作为固定流程的语义工具。

---

## 已知限制 / 生产前待办

- **审核闭环**：当前复核队列是本地 JSON 文件，缺少登录、角色权限、审核签名、审计日志；导出接口本身不做权限校验。
- **记忆/队列持久化**：演示用 JSON 文件，生产建议 Redis/Postgres + 加密 + TTL。
- **会话持久化**：会话管理已实现（见 [会话管理设计](docs/session_design.md)）；`SESSION_BACKEND=json` 时元数据落 JSON、checkpointer 为进程内 `InMemorySaver`，多进程/重启恢复需切 `SESSION_BACKEND=postgres`、执行 `scripts/sql/002_sessions.sql` 与 `scripts/setup_checkpointer.py`。
- **分层当前形态**：L2 仍以串行工具调用为主，section 并行扇出和 LLM planner 尚未启用；增加前建议先做 shadow 对比。
- **指南语料**：仅 3 份演示摘录；生产需要医院授权的最新版指南，并做解析质量抽检。
- **向量/重排**：默认 BM25；向量检索需配置 embedding，bge-reranker 尚未接入。
- **评测规模**：30 条合成对话是工程回归集，不是临床验证；上线前需要脱敏真实对话 + 医生标注 + 更大规模 RAG QA。
- **LLM 校验成本**：每份病历多一次强模型调用；高并发建议异步队列、缓存和限流。
- **合规**：真实 PHI 场景需完成 PIPL/数据安全法、医院数据管理、等保、模型服务合同等评估。

---

## 文档

- [分层多智能体架构](docs/architecture.md)
- [RAG + 患者病历融合路线图](docs/guideline_patient_fusion_roadmap.md)
- [会话管理设计](docs/session_design.md)
- [安全护栏](docs/safety.md)
- [指南 RAG 工程细节](docs/rag.md)
- [评估集与指标](docs/eval.md)

## 指南来源（演示摘录）

- [中国高血压防治指南（2024年修订版）](https://m.365yixue.com/detail/article/5EA3AA67-3D77-4654-9F7E-81A6DACF2BBE)
- [中国血脂管理指南（2023年）](https://cs.medjournals.cn/article/doi/full/10.3760/cma.j.cn112148-20230119-00038)
- [稳定性冠心病诊断与治疗指南（2018）](https://cs.medjournals.cn/article/en/doi/full/10.3760/cma.j.issn.0253-3758.2018.09.004)

再次强调：以上为公开指南的短摘录，非完整指南；引用与页码在生产前需以正式全文核对。
