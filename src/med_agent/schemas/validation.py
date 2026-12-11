"""校验报告、差异报告与校验 Agent 的输出 Schema。"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Severity = Literal["critical", "major", "minor", "info"]
Verdict = Literal["pass", "needs_review", "fail"]
DiffStatus = Literal["supported", "unsupported", "contradicted", "uncertain", "missing"]
DiffAction = Literal["keep", "re_extract", "human_review", "remove"]
RecommendedAction = Literal["pass", "re_extract", "human_review"]

SEVERITY_ORDER: dict[str, int] = {"critical": 0, "major": 1, "minor": 2, "info": 3}

HIGH_RISK_FIELD_PREFIXES = (
    "past_history.medications",
    "past_history.allergies",
    "past_history.surgeries",
    "record.medications",
)

_UNSUPPORTED_TYPES = {
    "drug_not_in_source",
    "dose_not_in_source",
    "frequency_not_in_source",
    "route_not_in_source",
    "duration_not_in_source",
    "condition_not_in_source",
    "numeric_not_in_source",
    "allergy_not_in_source",
    "unsupported_claim",
}
_CONTRADICTED_TYPES = {
    "negation_conflict",
    "drug_interaction",
    "memory_allergy_conflict",
}
_UNCERTAIN_TYPES = {
    "evidence_not_traceable",
    "evidence_missing",
    "evidence_empty_quote",
    "low_confidence",
    "tool_unavailable",
    "validator_unavailable",
}
_MISSING_TYPES = {
    "missing_required_field",
    "missing_emr_section",
    "memory_allergy_omitted",
}


def is_high_risk_field(field_path: str) -> bool:
    return any(field_path.startswith(prefix) for prefix in HIGH_RISK_FIELD_PREFIXES)


def _status_for_issue(issue: ValidationIssue) -> DiffStatus:
    if issue.type in _UNSUPPORTED_TYPES:
        return "unsupported"
    if issue.type in _CONTRADICTED_TYPES:
        return "contradicted"
    if issue.type in _MISSING_TYPES:
        return "missing"
    if issue.type in _UNCERTAIN_TYPES:
        return "uncertain"
    return "uncertain"


def _action_for_issue(issue: ValidationIssue, status: DiffStatus) -> DiffAction:
    high_risk = is_high_risk_field(issue.field)
    if issue.severity == "info":
        return "keep"
    if high_risk:
        return "human_review"
    if status in {"unsupported", "contradicted", "uncertain", "missing"}:
        return "re_extract"
    return "keep"


class ValidationIssue(BaseModel):
    model_config = ConfigDict(extra="ignore")

    field: str = Field(description="问题所在的字段路径，如 past_history.medications[0].dose")
    severity: Severity = Field(description="严重程度：critical / major / minor / info")
    type: str = Field(description="问题类型，如 drug_not_in_source、dose_not_in_source")
    message: str = Field(description="面向医生的中文说明")
    source_quote: str | None = Field(default=None, description="支持该判断的原文引用；没有则为空")
    suggestion: str | None = Field(default=None, description="建议处理方式")
    source: Literal["rule", "tool", "llm"] = Field(
        default="rule", description="问题来源：规则 / 工具 / LLM"
    )
    disputed: bool = Field(default=False, description="校验 Agent 是否对规则结论提出异议")
    dispute_reason: str | None = Field(default=None, description="异议理由")
    dispute_quote: str | None = Field(default=None, description="异议引用的原文")
    dispute_quote_traceable: bool = Field(
        default=False, description="异议反证是否能回溯到原文"
    )
    dispute_verified: bool = Field(
        default=False, description="异议反证是否通过原文回溯与确定性复核"
    )
    original_severity: Severity | None = Field(
        default=None, description="提出异议前的严重度，用于审计"
    )


class FieldDiff(BaseModel):
    """单个字段的差异结论，供编排层决定 pass / 重抽 / 人工复核。"""

    model_config = ConfigDict(extra="ignore")

    field: str
    status: DiffStatus
    severity: Severity
    type: str
    reason: str
    source_quote: str | None = None
    suggested_action: DiffAction = "keep"
    high_risk: bool = False
    source: Literal["rule", "tool", "llm"] = "rule"
    disputed: bool = False
    dispute_reason: str | None = None
    dispute_quote: str | None = None
    dispute_quote_traceable: bool = False
    dispute_verified: bool = False
    original_severity: Severity | None = None


def _recommended_action(diffs: list[FieldDiff]) -> RecommendedAction:
    """汇总字段级动作：任何字段要求人工复核即人工复核，其次重抽，否则放行。

    只看 ``suggested_action``，不额外要求 ``high_risk``。当前 ``_action_for_issue``
    只会给高危字段 ``human_review``，所以行为等价；这样写是保守兜底，避免未来
    出现非高危字段的人工复核动作时，在报告层被静默降级为 re_extract / pass。
    """
    if any(diff.suggested_action == "human_review" for diff in diffs):
        return "human_review"
    if any(diff.suggested_action == "re_extract" for diff in diffs):
        return "re_extract"
    return "pass"


class ValidationReport(BaseModel):
    model_config = ConfigDict(extra="ignore")

    verdict: Verdict = "pass"
    issues: list[ValidationIssue] = Field(default_factory=list)
    diffs: list[FieldDiff] = Field(default_factory=list)
    recommended_action: RecommendedAction = "pass"
    high_risk_fields: list[str] = Field(default_factory=list)
    high_risk_unsupported: bool = False
    checked_rules: list[str] = Field(default_factory=list)
    llm_checked: bool = False
    validator_model: str | None = None

    @classmethod
    def from_issues(
        cls,
        issues: list[ValidationIssue],
        *,
        checked_rules: list[str] | None = None,
        llm_checked: bool = False,
        validator_model: str | None = None,
    ) -> ValidationReport:
        unique: dict[tuple[str, str, str], ValidationIssue] = {}
        for issue in issues:
            key = (issue.field, issue.type, issue.message)
            if key not in unique:
                unique[key] = issue
        ordered = sorted(
            unique.values(),
            key=lambda item: (SEVERITY_ORDER.get(item.severity, 9), item.field, item.type),
        )
        if any(item.severity == "critical" for item in ordered):
            verdict: Verdict = "fail"
        elif any(item.severity in {"major", "minor"} for item in ordered):
            verdict = "needs_review"
        else:
            verdict = "pass"

        diffs = [
            FieldDiff(
                field=issue.field,
                status=_status_for_issue(issue),
                severity=issue.severity,
                type=issue.type,
                reason=issue.message,
                source_quote=issue.source_quote,
                suggested_action=_action_for_issue(issue, _status_for_issue(issue)),
                high_risk=is_high_risk_field(issue.field),
                source=issue.source,
                disputed=issue.disputed,
                dispute_reason=issue.dispute_reason,
                dispute_quote=issue.dispute_quote,
                dispute_quote_traceable=issue.dispute_quote_traceable,
                dispute_verified=issue.dispute_verified,
                original_severity=issue.original_severity,
            )
            for issue in ordered
        ]
        high_risk_fields = sorted({diff.field for diff in diffs if diff.high_risk})
        high_risk_unsupported = any(
            diff.high_risk and diff.suggested_action == "human_review" for diff in diffs
        )
        recommended = _recommended_action(diffs)

        return cls(
            verdict=verdict,
            issues=ordered,
            diffs=diffs,
            recommended_action=recommended,
            high_risk_fields=high_risk_fields,
            high_risk_unsupported=high_risk_unsupported,
            checked_rules=checked_rules or [],
            llm_checked=llm_checked,
            validator_model=validator_model,
        )

    def counts(self) -> dict[str, int]:
        counts = {"critical": 0, "major": 0, "minor": 0, "info": 0}
        for issue in self.issues:
            counts[issue.severity] = counts.get(issue.severity, 0) + 1
        return counts


class LLMValidationIssue(BaseModel):
    """校验 Agent 的单条输出。"""

    model_config = ConfigDict(extra="ignore")

    field: str = Field(description="问题字段路径")
    severity: Severity = Field(description="严重程度")
    type: str = Field(default="unsupported_claim", description="问题类型")
    message: str = Field(description="问题说明")
    source_quote: str | None = Field(default=None, description="原文依据；原文没有则留空")
    suggestion: str | None = Field(default=None, description="建议处理方式")


class RuleAdjudication(BaseModel):
    """校验 Agent 对一条已知规则问题的裁决。"""

    model_config = ConfigDict(extra="ignore")

    field: str = Field(description="被裁决的字段路径，必须与规则问题一致")
    rule_type: str = Field(description="被裁决的问题类型，如 dose_not_in_source")
    verdict: Literal["agree", "disagree", "uncertain"] = Field(
        default="uncertain", description="同意 / 不同意 / 无法判断"
    )
    counter_quote: str | None = Field(
        default=None, description="不同意时引用的反证原文；必须逐字来自对话"
    )
    rationale: str = Field(default="", description="裁决理由")


class LLMValidationResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    issues: list[LLMValidationIssue] = Field(
        default_factory=list,
        description="逐条核对后发现的问题；没有问题时返回空列表",
    )
    adjudications: list[RuleAdjudication] = Field(
        default_factory=list,
        description="对已知规则问题的逐条裁决；规则问题不在列表时返回空数组",
    )
