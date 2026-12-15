# EMR 生成状态机（emr_graph）

> 来源：`src/med_agent/graph/emr_graph.py` 的 `get_emr_graph()`（约 186-228 行）。
> 本文档把代码中的节点、边和条件路由整理成可视化图。Mermaid 图在 GitHub、VS Code（需 Mermaid 插件）等环境中可直接渲染。

## 这个模块是干什么的

`graph/emr_graph.py` 是整个 **EMR 生成流程的总调度模块**：把"对话 → 抽取 → 校验 → 定稿 / 重抽 / 人工复核"固定成一张确定性状态机。它负责五件事：

1. **定义共享状态** `EMRState`：在节点之间传递对话、抽取结果、校验报告、复核信息和 `trace`；
2. **定义 12 个阶段节点**：每个节点只是薄适配器，构造 `AgentDeps` 后调用 `agents/coordinators.py` 里的 L1 协调器；
3. **定义边和条件分支**：静态边固定主链，条件边调用 L0 `CaseSupervisor` 决定 `pass` / `re_extract` / `human_review`；
4. **编译并缓存图**：`get_emr_graph()` 配合 `@lru_cache`，启动时建图一次并挂载 checkpointer，后续请求复用；
5. **提供便捷入口** `run_emr_graph()`，供脚本和测试直接跑完整流程。

它**不负责**这些：

| 不负责的内容 | 实际位置 |
| --- | --- |
| 抽取、校验的具体实现 | `extraction.py`、`validation/` |
| 原子工具与失败处理 | `agents/tools.py`、`tools/` |
| 阶段路由规则本身 | `agents/policy.py` |
| HTTP 请求与响应 | `api/main.py` |
| 模板渲染、记忆、复核队列 | `templates/`、`memory.py`、`review.py` |

一句话：**它是"流程骨架"，不是"业务肌肉"**。业务逻辑在 L1 协调器和 L2 工具里，路由规则在 L0 策略里；`emr_graph.py` 只负责把它们按固定顺序串起来，并在关键节点做出确定性分支。

调用入口：`POST /api/emr/generate`（`api/main.py:196`）→ `get_emr_graph().invoke(...)`。

## 1. 总览图

```mermaid
flowchart TD
    START([START]) --> preprocess

    preprocess["preprocess · 预处理<br/><small>解析对话、校验长度、生成 case_id</small>"]
    memory_recall["memory_recall · 记忆召回<br/><small>按 patient_id 召回历史诊断/过敏/用药</small>"]
    extract["extract · 抽取<br/><small>产出结构化 EMR + 字段证据 + 置信度</small>"]
    normalize_terms["normalize_terms · 术语标准化<br/><small>ICD-10 映射，失败标记待人工编码</small>"]
    build_draft["build_draft · 渲染草稿<br/><small>生成用于校验的病历文本</small>"]
    validate_rules["validate_rules · 规则校验<br/><small>规则检查 + 药物相互作用工具</small>"]
    validate_llm["validate_llm · LLM 语义校验<br/><small>独立 Prompt 核对并合并差异报告</small>"]
    targeted_reextract["targeted_reextract · 定向重抽<br/><small>只重抽非高风险字段，最多 1 轮</small>"]
    fill_template["fill_template · 模板定稿<br/><small>校验通过，生成最终病历</small>"]
    memory_writeback["memory_writeback · 记忆写回<br/><small>把新增诊断/过敏/用药写回患者 scope</small>"]
    human_review["human_review · 人工复核入队<br/><small>附指南证据后写入复核队列</small>"]
    await_review["await_review · 等待复核<br/><small>interrupt() 挂起，等待医生审批</small>"]

    preprocess --> memory_recall
    memory_recall --> extract
    extract --> normalize_terms
    normalize_terms --> build_draft
    build_draft --> validate_rules
    validate_rules --> validate_llm

    validate_llm --> route_validation{"路由判定<br/><small>L0 CaseSupervisor → SupervisorPolicy</small>"}
    route_validation -->|"pass（通过）"| fill_template
    route_validation -->|"re_extract（定向重抽）"| targeted_reextract
    route_validation -->|"human_review（人工复核）"| human_review

    targeted_reextract --> route_reextract{"重抽后判定<br/><small>L0 CaseSupervisor</small>"}
    route_reextract -->|"retry（重试）"| normalize_terms
    route_reextract -->|"human_review（人工复核）"| human_review

    fill_template --> memory_writeback
    memory_writeback --> END([END])
    human_review --> await_review
    await_review --> route_review{"复核结论<br/><small>resume 后路由</small>"}
    route_review -->|"approved（批准）"| memory_writeback
    route_review -->|"rejected（驳回）"| END

    classDef l1 fill:#eef4ff,stroke:#7a9cc6,color:#1f3b57
    classDef l0 fill:#fff1f0,stroke:#d48888,color:#7a2e2e
    classDef terminal fill:#eefaf0,stroke:#7fbf8f,color:#245c33

    class preprocess,memory_recall,extract,normalize_terms,build_draft,validate_rules,validate_llm,targeted_reextract,fill_template,memory_writeback,human_review,await_review l1
    class route_validation,route_reextract,route_review l0
    class START,END terminal
```

> 说明：`route_validation` / `route_reextract` 是**条件路由函数**，不是 LangGraph 节点。
> 代码中它们通过 `add_conditional_edges()` 挂在 `validate_llm` 和 `targeted_reextract` 后面，图中用菱形表示以便阅读。

**图例**

- **蓝色方块**：L1 阶段节点，负责具体业务（抽取、校验、渲染等）。
- **红色菱形**：L0 确定性路由，只决定下一步走哪条边，不调用工具、不生成内容。
- **绿色椭圆**：流程的开始（START）和结束（END）。

**关键名词对照**

| 名词 | 中文 | 含义 |
| --- | --- | --- |
| L0 CaseSupervisor | 监督者 | 只做阶段路由和风险否决；风险只能升级，不能降级 |
| L1 Coordinator | 阶段协调器 | 阶段内的任务分解、工具编排、结果合并与降级 |
| L2 Tool | 原子工具 | 单一能力，统一返回 `ToolResult`，可失败、可单测 |
| `pass` | 通过 | 差异可接受，进入模板定稿和记忆写回 |
| `re_extract` | 定向重抽 | 只对非高风险字段重新抽取，最多 1 轮 |
| `human_review` | 人工复核 | 高风险疑点或重抽失败，转医生终审 |
| `retry` | 重试 | 重抽成功，回到标准化 → 渲染 → 校验链路重新检查 |
| `trace` | 执行轨迹 | 每个节点写入的状态日志，可通过 API 响应的 `trace` 字段查看 |

## 2. 节点与职责

| 节点 | L1 协调器 / 方法 | 主要职责 | trace 名称 |
| --- | --- | --- | --- |
| `preprocess` | `IntakeCoordinator.preprocess` | 校验对话长度、解析对话轮次、生成/接收 `case_id` | `emr.preprocess` |
| `memory_recall` | `IntakeCoordinator.recall_memory` | 按 `patient_id` 召回历史诊断/过敏/用药，生成 `memory_context` | `emr.memory_recall` |
| `extract` | `ExtractionCoordinator.run` | 长对话上下文选择 + 调用抽取工具，产出 `EMRExtraction` | `emr.extract` |
| `normalize_terms` | `TerminologyCoordinator.run` | ICD-10 术语映射；失败时标记"待人工编码" | `emr.normalize_terms` |
| `build_draft` | `FinalizationCoordinator.render` | 渲染用于校验的病历草稿（不定稿、不写记忆） | `emr.build_draft` |
| `validate_rules` | `VerificationCoordinator.validate_rules` | 规则校验 + 药物相互作用工具，合并为 `ValidationReport` | `emr.validate_rules` |
| `validate_llm` | `VerificationCoordinator.validate_llm` | LLM 语义校验，与规则结果去重合并；LLM 失败时保留规则结果降级 | `emr.validate_llm` |
| `targeted_reextract` | `ResolutionCoordinator.run` | 仅对非高风险 `re_extract` 字段做有界定向重抽 | `emr.targeted_reextract` |
| `fill_template` | `FinalizationCoordinator.render(finalize=True)` | 校验通过，渲染最终病历，`branch=pass` | `emr.fill_template` |
| `memory_writeback` | `FinalizationCoordinator.writeback` | 定稿后把新增诊断/过敏/用药写回患者 scope | `emr.memory_writeback` |
| `human_review` | `FinalizationCoordinator.human_review` | 自动检索指南证据、渲染草稿并写入人工复核队列（按 `case_id` 幂等） | `emr.human_review` |
| `await_review` | `_await_review_node` | `interrupt()` 挂起；恢复后读取复核队列中的审核结果，批准则用审核后抽取定稿并走记忆写回，驳回则结束 | `emr.review_resume` |

所有节点都是薄适配器：节点函数只构造 `AgentDeps`、调用 L1 协调器、返回 state 补丁；业务逻辑在 `agents/coordinators.py`。

## 3. 边

### 3.1 静态边

```text
START → preprocess → memory_recall → extract → normalize_terms → build_draft
      → validate_rules → validate_llm

fill_template → memory_writeback → END
human_review → await_review →（条件路由）approved → memory_writeback → END / rejected → END
```

### 3.2 条件边

| 起点 | 路由函数 | 目标 |
| --- | --- | --- |
| `validate_llm` | `_route_after_validation` → `CaseSupervisor.next_after_validation` | `fill_template`（pass） / `targeted_reextract`（re_extract） / `human_review`（human_review） |
| `targeted_reextract` | `_route_after_reextract` → `CaseSupervisor.next_after_reextract` | `normalize_terms`（retry，重新走校验） / `human_review`（human_review） |
| `await_review` | `_route_after_review` | `memory_writeback`（approved） / `END`（rejected） |

对应代码位置：`emr_graph.py:208-224`。

## 4. 条件路由判定

路由是**确定性策略**，不经过 LLM。实现在 `agents/policy.py` 的 `SupervisorPolicy`。

### 4.1 `decide_after_validation`（`policy.py:30-63`）

| 优先级 | 条件 | 结果 | reason |
| --- | --- | --- | --- |
| 1 | `report.high_risk_unsupported == True` | `human_review`，`risk_veto=True` | `high_risk_unsupported` |
| 2 | `recommended_action != "re_extract"` | 直接采用 `recommended_action`（`pass` / `human_review`） | `recommended_action` |
| 3 | 待重抽字段数 > `MAX_REEXTRACT_FIELDS`（默认 4） | `human_review` | `too_many_reextract_fields` |
| 4 | 已重抽轮次 < `MAX_REEXTRACT_ROUNDS`（默认 1） | `re_extract` | `bounded_retry` |
| 5 | 重抽轮次已用完 | `human_review` | `reextract_round_limit` |

高风险字段（`past_history.medications` / `allergies` / `surgeries` 等）出现任何问题都会被规则层强制标成 `suggested_action=human_review`，从而命中第 1 条**风险否决**，风险只能升级不能降级。

### 4.2 `decide_after_reextract`（`policy.py:65-71`）

| 条件 | 结果 | reason |
| --- | --- | --- |
| `reextract_failed == True` | `human_review` | `reextract_failed` |
| 否则 | `retry`（回到 `normalize_terms`） | `reextract_succeeded` |

### 4.3 一次重抽后的路径

```text
targeted_reextract（reextract_round: 0 → 1）
  → retry
  → normalize_terms → build_draft → validate_rules → validate_llm
  → 第二次 decide_after_validation
```

因为 `reextract_round` 已为 1，第 4 条不再满足；若仍有待重抽字段，会命中第 5 条进入人工复核，不会无限循环。

## 5. `EMRState` 字段

定义在 `emr_graph.py:51-77`，`total=False`，只有 API 传入的三个初始字段是必填语义。

| 分组 | 字段 |
| --- | --- |
| 输入 | `dialogue_raw`、`patient_id`、`case_id` |
| 中间状态 | `dialogue`、`memory`、`memory_context`、`extraction`、`term_mappings`、`drug_interaction_findings`、`validation`、`record_markdown`、`reextract_round`、`reextract_failed`、`reextract_fields`、`reextract_context_info` |
| 最终结果 | `branch`、`finalized`、`human_review_required`、`review_reason`、`review_item_id`、`review_decision`、`memory_write`、`prompt_version`、`model_label` |
| 累加器 | `trace`、`tool_events`（`Annotated[list, operator.add]`，节点追加而不是覆盖） |

## 6. 与 README 核心流程图的差异

README 的"核心流程"是业务概念图，与代码主链基本一一对应，但有三处简化：

1. **`preprocess` + `memory_recall`** 在 README 中合并为"对话解析 + 患者 scope 记忆召回"一个框。
2. **重抽回路**：README 画成 `定向重抽 → 渲染草稿`；代码实际回到 `normalize_terms`，即重抽后还会重新做 ICD-10、渲染、规则校验和 LLM 校验。
3. **指南 RAG 分支**不属于本图，它是 `rag/graph.py` 的独立图，由 `POST /api/guidelines/query` 触发，与 EMR 状态机没有边相连。
4. **人工复核恢复**：`POST /api/review/{item_id}/resolve` 落库后触发服务端 `resume`，通过 `Command(resume=...)` 让 `await_review` 继续执行；批准后复用 `memory_writeback` 节点写回患者记忆。

## 7. 如何观察实际执行路径

启动服务后调用病例生成接口，响应中的 `trace` 数组就是本图的运行日志：

```bash
uv run python -c "
import json, urllib.request, pathlib
text = pathlib.Path('src/med_agent/data/samples/dialogue_hypertension.txt').read_text(encoding='utf-8')
req = urllib.request.Request(
    'http://127.0.0.1:8000/api/emr/generate',
    data=json.dumps({'dialogue': text, 'patient_id': 'P-DEMO'}).encode('utf-8'),
    headers={'Content-Type': 'application/json'},
)
r = json.load(urllib.request.urlopen(req, timeout=300))
for t in r['trace']:
    print(f\"{t['node']:28s} {t['status']:8s} {t['detail']}\")
"
```

每个 `node` 名称与本文档第 2 节的 `trace 名称` 对应，可以据此确认实际走了哪条分支。

## 8. 相关文件

- `src/med_agent/graph/emr_graph.py`：状态机定义、节点适配器、路由函数
- `src/med_agent/agents/coordinators.py`：L1 协调器实现
- `src/med_agent/agents/policy.py`：L0 确定性路由策略
- `src/med_agent/agents/supervisor.py`：`CaseSupervisor` 门面
- `src/med_agent/agents/tools.py`：L2 原子工具与注册
- `src/med_agent/sessions.py`：会话元数据/消息存储与 TTL 清理
- `docs/session_design.md`：会话管理与人工复核恢复设计
- `docs/architecture.md`：分层架构设计说明
