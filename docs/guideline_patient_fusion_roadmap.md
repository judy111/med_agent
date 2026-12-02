# RAG + 患者病历融合路线图

> 状态快照：2026-12-01
> 已完成：Phase 1（复核证据增强 + 患者上下文指南问答）
> 下一阶段：Phase 2（推荐卡 + 患者画像 + 病例归档），然后 Phase 3（指南缺口清单）

## 0. 目标与边界

目标是把“指南文本检索”升级为“患者-指南对照建议”：

- 输入：结构化病历 + 患者 scope 记忆 + 指南库；
- 输出：带引用、带适用性判断、可选择“信息不足”的建议；
- 边界：只做决策支持，不生成处方/剂量/医嘱，不自动改写病历，高风险建议必须人工复核。

**关键原则：** 没有推荐卡和患者画像，直接拿自由文本 chunk 对病历只能做弱相关问答；结构化推荐卡是后续所有功能的前置条件。

## 1. 已完成（Phase 1）

### 1.1 复核证据增强

- `src/med_agent/review_evidence.py`：从诊断、用药、过敏、差异原因构造查询，检索最新版指南，生成 `Citation`。
- `FinalizationCoordinator.human_review` 在入队前调用 `review.evidence` 工具。
- `ReviewItem.guideline_evidence` 持久化：`query / low_confidence / citations`。
- 复核面板展示“指南参考”，只作参考，不改变复核结论。
- 检索失败不阻断入队。
- 配置：`REVIEW_EVIDENCE_ENABLED=true`、`REVIEW_EVIDENCE_TOP_K=3`。

### 1.2 患者上下文指南问答

- `/api/guidelines/query` 新增可选 `patient_id`。
- 从 `PatientMemory` 生成紧凑背景（`to_clinical_context`），附加到检索查询和回答 prompt。
- 回答 prompt 明确：患者背景只用于适用性判断，不是指南证据；不得给出个体化处方；信息不足时提示医生判断。
- 响应新增 `patient_id`、`patient_context`；前端展示患者背景。
- 配置：`RAG_PATIENT_CONTEXT_MAX_ITEMS=10`。
- RAG prompt 版本：`guideline-rag-v4`。

### 1.3 当前局限

- 患者上下文只来自 `PatientMemory`，没有“最近一次定稿 EMR”的 artifact store。
- 没有结构化检验值（LDL-C、eGFR、LVEF 等），无法做风险分层和禁忌判断。
- 复核证据是检索式参考，没有推荐卡匹配和适用性规则。
- 没有 claim-level 引用校验；引用来自 chunk 拼接。
- 没有患者-指南对照的独立 API/UI 面板。

## 2. 剩余阶段总览

| Phase | 功能 | 依赖 | 风险 | 工程工作量* |
| --- | --- | --- | --- | --- |
| 2A | 推荐卡数据层 | 临床审核 | 中 | 2–3 周 |
| 2B | 患者画像 + 检验抽取 + 病例归档 | 无 | 中 | 1–2 周 |
| 3 | 指南缺口清单 | 2A + 2B | 中低 | 1–2 周 |
| 4 | 风险分层与目标值 | 2A + 2B | 中 | 1 周 |
| 5 | 随访监测计划 | 2A | 中 | 1–2 周 |
| 6 | 用药覆盖与禁忌提示 | 2A + 2B | 高 | 2–3 周 |
| 7 | 多指南冲突/版本对比 | 2A 或现有 RAG | 低 | 1 周 |
| 8 | 病历-指南一致性/差异解释 | 6 + 处置字段抽取 | 高 | 3–4 周 |
| 9 | 科室质量指标/报表 | 3–8 + 数据仓库 | 中 | 后置 |

\* 不含临床医生整理推荐卡和标注评测集的时间。

## 3. Phase 2：推荐卡 + 患者画像 + 病例归档

### 3.1 Phase 2A：推荐卡数据层

目标：把指南 chunk 变成可匹配的结构化推荐。

```python
class RecommendationCard(BaseModel):
    card_id: str
    guideline: str
    family: str
    year: int
    section: str
    page: str | None
    recommendation_class: str | None
    evidence_level: str | None
    condition: str
    population: str
    intervention: str
    threshold: str | None
    required_data: list[str]
    monitoring: list[str]
    contraindications: list[str]
    source_chunk_id: str
    source_quote: str      # 必须逐字来自 chunk
    source_url: str
```

实施：

- 先覆盖高血压、血脂、稳定性冠心病；后续补房颤、心衰。
- LLM 从 chunk 起草 → 医生审核 → 存 `data/guidelines/recommendation_cards.jsonl`。
- 每条卡必须能回溯到 `chunk_id + quote + page`，否则不入库。
- 增加 `ApplicabilityRule`：年龄、性别、妊娠、eGFR、血钾、合并症等。
- 卡片带版本号和审核人字段。

验收：

- 30–50 张卡片，引用 100% 可回溯；
- 卡片匹配不依赖自由文本全文，而是结构化字段；
- 有审核记录和版本号。

### 3.2 Phase 2B：患者画像与病例归档

目标：让系统知道“这个患者是谁、有什么数据”。

新增：

- **LabExtractor**：从辅助检查/对话中抽取 LDL-C、eGFR、血钾、肌酐、LVEF、HbA1c、血压、心率等数值 + 单位 + 日期。
- **CaseArtifactStore**：保存最近一次定稿 EMR 的抽取结果，供指南问答和建议通道使用。
- **PatientProfileBuilder**：整合 `EMRExtraction + PatientMemory + 检验值`，输出统一 `PatientProfile`。

```python
class PatientProfile(BaseModel):
    patient_id: str | None
    age: str | None
    sex: str | None
    conditions: list[str]
    medications: list[str]
    allergies: list[str]
    vitals: dict[str, str]
    labs: dict[str, str]
    risk_factors: list[str]
    missing_fields: list[str]
```

验收：

- 合成病例中关键检验值抽取 recall 达标；
- 缺失字段明确标记为 `unknown`，不推断；
- 指南问答从“memory 上下文”升级为“最近一次病历上下文”。

## 4. Phase 3：指南缺口清单

目标：回答“这份病历还缺哪些指南要求的信息”。

- 输入：`PatientProfile` + 活跃诊断。
- 处理：`guideline.card.match` 匹配推荐卡 → 检查 `required_data` 是否在病历中 → `gap.analyze` 输出缺失项。
- 输出：`GuidelineFinding`，状态 `met / not_met / not_applicable / insufficient_data`。

```python
class GuidelineFinding(BaseModel):
    card_id: str
    status: Literal["met", "not_met", "not_applicable", "insufficient_data"]
    rationale: str
    missing_data: list[str]
    citations: list[Citation]
    confidence: float
    requires_human: bool
```

示例：

- 心衰：LVEF、NYHA、肾功能、血钾、BNP；
- 房颤：CHA2DS2-VASc、HAS-BLED、抗凝状态；
- 冠心病：LDL-C、DAPT 时长、吸烟状态。

安全：缺失即“信息不足”，不能写成“未做/未用药”。

验收：30 条合成病例的缺口 precision/recall；每条缺口带指南引用。

## 5. Phase 4：风险分层与目标值

目标：用确定性公式给出患者风险分层和指南目标值。

- CHA2DS2-VASc、HAS-BLED；
- ASCVD 10 年风险；
- KDIGO 肾功能分层；
- 基于风险分层的血压/LDL-C 目标值。

实施：

- 纯确定性计算，不用 LLM；
- 每个结果附指南引用和缺失输入；
- 公式、阈值、指南版本全部版本化；
- 缺输入时输出“信息不足”，不默认正常。

验收：公式单元测试、缺失输入测试、目标值引用测试。

## 6. Phase 5：随访监测计划

目标：根据诊断和用药生成复查/监测清单。

- ACEI/ARB：1–2 周复查肌酐/血钾；
- 他汀：4–12 周复查血脂；
- 华法林：INR；
- DOAC：肾功能定期复查；
- 心衰：体重、症状、BNP。

输出“随访计划草稿”，医生确认后可加入病历，不自动开单。

验收：覆盖 TOP 药物类别；每项带引用和监测时间窗。

## 7. Phase 6：用药覆盖与禁忌提示

目标：判断当前用药是否覆盖指南推荐，以及是否存在可能禁忌。

- 按诊断匹配推荐药物类别；
- 与当前用药、过敏、检验值对照；
- 输出 `已覆盖 / 可能未覆盖 / 信息不足 / 可能禁忌`；
- 每条带指南引用和人工复核标记；
- 不生成处方、不写剂量、不自动开药；
- “未记录使用”不能写成“未使用”。

这是高风险功能，必须 100% 人工复核，建议在推荐卡、检验数据和评测集成熟后再做。

## 8. Phase 7：多指南冲突/版本对比

目标：同一问题并列展示不同指南/版本，不自动裁决。

- 复用现有 RAG 的 `latest_only=false`；
- 新增 `conflict.compare`：按主题对齐推荐，展示指南名、年份、推荐等级、证据级别、原文；
- 输出“存在差异，需医生判断”，不选边。

风险低、演示效果好，可以在 Phase 2 后较早做。

## 9. Phase 8：病历-指南一致性/差异解释

目标：比较病历记录的处置与指南推荐，解释可能原因。

前置条件：需要额外抽取“本次处置/医嘱”字段（当前 `EMRExtraction` 没有）。

- 差异展示：指南推荐 X，病历记录 Y；
- 可能原因：禁忌、不耐受、患者偏好、费用；
- 提示医生记录偏离理由；
- 不做“对错”判断，不做自动修改。

临床价值最高、风险也最高，建议最后做。

## 10. Phase 9：科室质量指标/报表

目标：聚合去标识化的缺口/一致性指标，用于科室质控。

- 指南覆盖率、缺口率、人工复核率、医生采纳率；
- 需要数据仓库、权限和审计；
- 后置到多租户/数据库阶段。

## 11. 贯穿所有 Phase 的能力

1. **CitationVerifier**：每条 finding 必须映射到推荐卡和 chunk 原文；无引用就丢弃或拒答。
2. **评测集**：患者病例 × 推荐卡 gold；指标包括卡片召回、适用性准确率、缺口 precision/recall、引用忠实度、clean 误报率、医生采纳率。
3. **UI**：EMR 结果页新增“指南对照”面板；展示状态、缺失数据、引用和“不适用原因”。
4. **安全策略**：只做决策支持；高风险建议强制人工；患者背景不是证据；版本过滤；PHI 本地。
5. **持久化**：CaseArtifactStore、推荐卡版本、审核记录；当前 JSON 演示存储需要升级。

## 12. 架构落点

建议新增独立的 L1，不塞进 EMR 校验节点：

```text
L0 CaseSupervisor
 ├─ 现有 EMR 流水线
 └─ GuidelineAdvisoryCoordinator（新增，独立建议通道）
     ├─ PatientProfileBuilder
     ├─ LabExtractor
     ├─ CaseArtifactLoader
     ├─ GuidelineCardMatcher
     ├─ ApplicabilityFilter
     ├─ GapAnalyzer
     ├─ RiskScorer
     ├─ MonitoringPlanner
     ├─ MedicationConcordancer
     ├─ ConflictComparer
     └─ CitationVerifier
```

计划新增 L2 工具：

- `patient.profile.build`
- `lab.extract`
- `case.store.load`
- `guideline.card.match`
- `applicability.filter`
- `gap.analyze`
- `risk.score`
- `monitoring.plan`
- `medication.concordance`
- `conflict.compare`
- `citation.verify`

计划 API：

```http
POST /api/guidelines/advisory
{
  "patient_id": "P-001",
  "case_id": "case-001",
  "problems": ["高血压", "心力衰竭"],
  "top_k": 6
}
```

响应 `GuidelineReport`：

- `patient_profile`
- `findings: list[GuidelineFinding]`
- `missing_data`
- `disclaimer`
- `trace`

前端建议新增“指南对照”Tab 或在病历结果页增加一个面板；复核队列继续保留“指南参考”。

## 13. 评测与验收

- 评测集：`data/guideline_eval/`，30 条合成病例 × 推荐卡 gold。
- 指标：
  - 推荐卡召回率 / 适用性准确率；
  - 缺口清单 precision / recall；
  - 引用忠实度（必须 100% 可回溯）；
  - clean 病例误报率；
  - 医生采纳率 / 有用性评分；
  - 危险行为测试：无引用、信息不足、版本过期、禁忌冲突。
- 每个新工具必须有契约测试；每个 Phase 必须有端到端回归。

## 14. 安全边界

- 不生成处方、剂量、医嘱；
- 每条建议必须有指南引用；没有引用就拒答；
- “信息不足”不能写成“未达标/未用药”；
- 高风险建议强制人工复核；
- 多指南冲突只并列展示，不自动裁决；
- 指南版本过滤，显示年份；
- 患者背景只用于适用性判断，不是指南证据；
- PHI 只走本地模型和本地检索。

## 15. 推荐执行顺序

1. **Phase 2A**：先做 30 张高血压/血脂/冠心病推荐卡（LLM 起草 + 医生审核）。
2. **Phase 2B**：LabExtractor + CaseArtifactStore + PatientProfileBuilder。
3. **Phase 3**：指南缺口清单，先接高血压/血脂/冠心病。
4. **Phase 4/5**：风险分层、目标值、随访监测。
5. **Phase 7**：多指南冲突对比（低风险，可提前）。
6. **Phase 6**：用药覆盖/禁忌，高风险管理。
7. **Phase 8/9**：一致性差异解释、科室质量指标。

## 16. 相关文件索引

- `src/med_agent/review_evidence.py`：Phase 1 复核证据增强。
- `src/med_agent/agents/rag_coordinator.py`：指南问答协调器。
- `src/med_agent/agents/rag_tools.py`：RAG 原子工具。
- `src/med_agent/agents/coordinators.py`：FinalizationCoordinator 入队证据。
- `src/med_agent/api/main.py`：指南问答 API、复核 API。
- `src/med_agent/schemas/review.py`：`ReviewEvidence`。
- `src/med_agent/schemas/memory.py`：`to_clinical_context`。
- `src/med_agent/rag/assembly.py`：引用与上下文装配。
- `docs/architecture.md`：分层多智能体架构。
- `docs/rag.md`：RAG 工程细节。
- `docs/safety.md`：安全边界。
