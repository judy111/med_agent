# 分层多智能体架构

目标不是把节点拆碎，而是让每一层拥有不同的决策视野和失败处理方式：

```text
L0 决策层   CaseSupervisor（阶段路由、预算、风险否决、人工升级）
              │  只决定下一步走哪个阶段
L1 协调层   Stage Coordinators（任务分解、工具编排、结果合并、局部降级）
              │  Intake / Extraction / Terminology / Verification /
              │  Resolution / Finalization / GuidelineQA
L2 执行层   Atomic Tools（单一能力、强类型合同、无副作用、可失败）
              │  抽取 / 规则 / ICD-10 / 药物相互作用 / 校验 /
              │  检索 / 融合 / 压缩 / 引用构建
治理面       ToolRegistry / RiskPolicy / BudgetPolicy / Trace
```

## 1. 职责边界

| 层 | 决策范围 | 是否允许 LLM | 失败处理 |
| --- | --- | --- | --- |
| L0 CaseSupervisor | 阶段路由、预算、升级、终止 | 默认不启用；可选 planner 仅做提案 | 强制人工出口 |
| L1 Coordinators | 阶段内分解、并行、合并、局部重试 | 仅调用 LLM 工具，不做路由 | 降级或升级 |
| L2 Tools | 单次能力执行 | LLM-backed tool 流程固定 | 返回状态码 |
| 人 | 高风险与终审 | — | 最高权限 |

**关键原则：L2 之间不互相调用、不写共享状态；L1 负责合并与冲突；L0 只能升级风险，不能降级。**

## 2. L0：受限自治监督者

实现：

- `src/med_agent/agents/policy.py`：`SupervisorPolicy`
- `src/med_agent/agents/supervisor.py`：`CaseSupervisor`
- `src/med_agent/graph/emr_graph.py`：确定性 LangGraph 状态机

行为：

- 有限阶段集合：`pass / re_extract / human_review`；
- 重抽轮次 ≤ `MAX_REEXTRACT_ROUNDS`，重抽字段 ≤ `MAX_REEXTRACT_FIELDS`；
- 高风险 unsupported 直接风险否决，即使报告建议 `pass`；
- 人工复核是强制终态出口；
- 不直接调用 L2 工具，只调用 L1。

当前 L0 是确定性策略，不启用 LLM planner。后续如果需要处理“补充询问哪一项信息”这类非安全决策，可以让 LLM 只输出结构化提案，由 `SupervisorPolicy` 校验后再执行。

## 3. L1：阶段协调器

实现：`src/med_agent/agents/coordinators.py`

| 协调器 | 职责 |
| --- | --- |
| `IntakeCoordinator` | 对话分段、患者 scope 记忆召回 |
| `ExtractionCoordinator` | 上下文预算、抽取工具调用、trace |
| `TerminologyCoordinator` | ICD-10 映射与失败占位 |
| `VerificationCoordinator` | 规则 + 药物相互作用 + LLM 语义校验、差异合并 |
| `ResolutionCoordinator` | 定向重抽：planner 字段 → 上下文选择 → 重抽 → 合并 |
| `FinalizationCoordinator` | 模板渲染、记忆写回、人工复核入队 |

指南问答协调器：`src/med_agent/agents/rag_coordinator.py`

- `GuidelineQACoordinator`：query rewrite → retrieve → context compress → answer compose → citation build；
- 检索、融合、压缩、引用构建为确定性工具；LLM 只负责改写与作答；
- 可选患者上下文：诊断/过敏/用药只用于检索和适用性判断，不是指南证据。

`FinalizationCoordinator` 在人工复核入队前调用 `review.evidence`：用诊断、用药、过敏和差异原因检索指南，把引用随条目一起持久化。检索失败不阻断入队，证据只作复核参考。

## 4. L2：原子工具

合同：`src/med_agent/agents/contracts.py`

- `ToolSpec`：能力声明（名称、类型、风险、超时、预算）；
- `ToolResult`：统一状态 `ok / empty / partial / timeout / invalid / error / escalate`；
- 每个结果携带 `evidence / confidence / issues / metrics`。

注册表：`src/med_agent/agents/registry.py`，启动时由 `tools.py` / `rag_tools.py` 注册能力。

能力清单：

- 抽取：`extract.dialogue`、`extract.targeted`、`context.prepare_extraction`
- 校验：`validate.rules`、`verify.claims`、`tool.icd10`、`tool.drug_interactions`
- 重抽：`context.select`、`section.merge`
- 终稿：`record.render`、`memory.recall`、`memory.write`、`review.evidence`、`review.enqueue`
- 指南：`query.rewrite`、`retrieve.guidelines`、`context.compress`、`answer.compose`、`citations.build`

LLM-backed tool 的内部流程固定，不能自主选择其他工具；自治权保留在 L0/L1。

## 5. 协同协议

- 协调器通过 `AgentDeps` / `RagDeps` 注入依赖，便于单测与替换；
- `emr_graph.py` 的节点是薄适配器，调用协调器并写回状态；
- 每个工具调用都有 `metrics`，节点/协调器写入 `trace`；
- 证据轮次和逐字引用始终保留，压缩只做抽取式选择。

## 6. 安全与预算

- 风险策略只能升级：`SupervisorPolicy` 在高风险 unsupported 时返回 `risk_veto`；
- 工具失败不吞掉：DDI 失败 → 人工复核；ICD-10 失败 → 待人工编码；
- 每次 LLM 调用前做 token 预算检查（`LLM_MAX_PROMPT_TOKENS`）；
- 长对话抽取/校验使用抽取式上下文压缩，证据轮次无条件保留；
- 人工复核条目包含完整审计上下文，医生批准后才写回患者记忆。

## 7. 测试

- `tests/test_agents.py`：合同、注册表、策略、协调器、RAG 协调器；
- `tests/test_context.py`：压缩与证据保留；
- `tests/test_orchestration.py`：条件路由与人工复核；
- `tests/test_pipeline.py` / `tests/test_rag.py`：端到端行为；
- `tests/test_sessions.py` / `tests/test_api_sessions.py` / `tests/test_session_postgres.py`：会话存储、复核恢复、分片/重抽、多轮问答与 Postgres checkpointer；
- `scripts/test_llm_path.py`：本地假 OpenAI 兼容服务验证真实调用路径。

## 8. 后续扩展

- 可选 LLM planner：只输出结构化提案，由确定性策略校验；
- 抽取 section 并行扇出：`Send` + 确定性合并，先做 shadow 对比；
- Checkpointer + `interrupt()`：人工复核挂起与恢复已实现，会话管理见 [会话管理设计](session_design.md)；
- 每工具预算/超时配置化；
- RAG 重排、claim-level 引用校验。

## 相关文档

- [RAG + 患者病历融合路线图](guideline_patient_fusion_roadmap.md)
- [会话管理设计](session_design.md)
- [安全护栏](safety.md)
- [指南 RAG 工程细节](rag.md)
