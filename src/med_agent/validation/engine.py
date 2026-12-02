"""规则校验引擎：确定性检查优先，LLM 校验负责语义层。"""

from __future__ import annotations

from functools import lru_cache

from ..config import get_settings
from ..schemas.dialogue import Dialogue
from ..schemas.emr import EMRExtraction
from ..schemas.memory import PatientMemory
from ..schemas.validation import (
    LLMValidationResult,
    ValidationIssue,
    ValidationReport,
    is_high_risk_field,
)
from .drug_matcher import DrugLexicon, get_drug_lexicon
from .evidence import check_evidence, quote_matches_dialogue
from .numeric import (
    contains_numeric_value,
    has_digits,
    normalize_for_match,
)

_RULE_IDS = [
    "structure.required_sections",
    "structure.required_fields",
    "evidence.traceability",
    "drug.presence",
    "drug.dose_frequency_route",
    "drug.record_scan",
    "condition.negation",
    "allergy.presence",
    "numeric.presence",
    "confidence.low",
    "memory.constraints",
]

_NEGATION_PREFIXES = ("否认", "没有", "无", "未", "不是", "排除")
_NEGATION_SUFFIXES = ("没有", "也没有", "否认", "无", "未", "不是", "排除")
_EMR_SECTIONS = ["主诉", "现病史", "既往史", "个人史", "家族史", "体格检查", "辅助检查"]

# 口语/别名 → 规范诊断名。生产可换成医院的诊断同义词表。
_CONDITION_ALIASES: dict[str, list[str]] = {
    "高血压": ["血压高", "高血压病", "原发性高血压"],
    "高脂血症": ["血脂高", "血脂异常", "高胆固醇血症"],
    "心房颤动": ["房颤", "心房纤颤"],
    "心力衰竭": ["心衰", "充血性心力衰竭"],
    "冠心病": ["冠状动脉粥样硬化性心脏病", "稳定性冠心病"],
    "糖尿病": ["2型糖尿病", "二型糖尿病"],
}

# 演示用交叉过敏类别；生产应接入医院过敏字典/药品知识库。
ALLERGY_CLASS_MEMBERS: dict[str, list[str]] = {
    "青霉素": [
        "青霉素",
        "青霉素V",
        "苄星青霉素",
        "阿莫西林",
        "氨苄西林",
        "哌拉西林",
        "阿莫西林克拉维酸",
        "哌拉西林他唑巴坦",
    ],
    "头孢": ["头孢", "头孢呋辛", "头孢曲松", "头孢他啶", "头孢克肟"],
    "磺胺": ["磺胺", "复方磺胺甲噁唑", "磺胺甲噁唑"],
}


def _allergy_class_members(allergy: str) -> list[str]:
    normalized_allergy = normalize_for_match(allergy)
    for main, members in ALLERGY_CLASS_MEMBERS.items():
        normalized_members = [normalize_for_match(item) for item in members]
        if normalize_for_match(main) in normalized_allergy or any(
            member in normalized_allergy for member in normalized_members if member
        ):
            return members
    return [allergy]


class RuleValidator:
    def __init__(self, lexicon: DrugLexicon | None = None):
        self.lexicon = lexicon or get_drug_lexicon()

    def validate(
        self,
        dialogue: Dialogue,
        extraction: EMRExtraction,
        record_markdown: str,
        memory: PatientMemory | None = None,
    ) -> ValidationReport:
        dialogue_text = dialogue.factual_text()
        issues: list[ValidationIssue] = []

        issues.extend(check_evidence(extraction, dialogue_text))
        issues.extend(self._check_required_sections(record_markdown))
        issues.extend(self._check_required_fields(extraction))
        issues.extend(self._check_conditions(dialogue_text, extraction))
        issues.extend(self._check_medications(dialogue_text, extraction, record_markdown))
        issues.extend(self._check_allergies(dialogue_text, extraction))
        issues.extend(self._check_numeric_values(dialogue_text, extraction))
        issues.extend(self._check_confidence(extraction))
        if memory is not None and not memory.is_empty:
            issues.extend(self._check_memory(extraction, memory))

        return ValidationReport.from_issues(issues, checked_rules=_RULE_IDS)

    @staticmethod
    def _check_confidence(extraction: EMRExtraction) -> list[ValidationIssue]:
        threshold = get_settings().high_risk_confidence_threshold
        issues: list[ValidationIssue] = []
        for field, confidence in extraction.confidence.items():
            if confidence < threshold:
                high_risk = is_high_risk_field(field)
                issues.append(
                    ValidationIssue(
                        field=field,
                        severity="major" if high_risk else "info",
                        type="low_confidence",
                        message=f"字段“{field}”抽取置信度较低（{confidence:.2f}）。",
                        suggestion=(
                            "高风险字段置信度不足，必须人工复核。"
                            if high_risk
                            else "请医生核对原文；如关键字段，建议重新抽取或人工确认。"
                        ),
                    )
                )
        return issues

    def _check_memory(
        self,
        extraction: EMRExtraction,
        memory: PatientMemory,
    ) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []
        allergy_text = " ".join(
            [*extraction.past_history.allergies, extraction.past_history.allergy_notes or ""]
        )
        normalized_allergy_text = normalize_for_match(allergy_text)
        medication_names = [
            medication.name for medication in extraction.past_history.medications if medication.name
        ]
        normalized_medications = [normalize_for_match(name) for name in medication_names]

        for allergy in memory.allergies:
            normalized = normalize_for_match(allergy)
            class_members = _allergy_class_members(allergy)
            reflected = bool(normalized and normalized in normalized_allergy_text) or any(
                normalize_for_match(member)
                and normalize_for_match(member) in normalized_allergy_text
                for member in class_members
            )
            if not reflected:
                issues.append(
                    ValidationIssue(
                        field="past_history.allergies",
                        severity="major",
                        type="memory_allergy_omitted",
                        message=f"患者既往 scope 记录有“{allergy}”过敏，本次病历过敏史未体现。",
                        suggestion="核对本次对话与既往记录；不要直接删除既往过敏史。",
                    )
                )
            for member in class_members:
                member_norm = normalize_for_match(member)
                if not member_norm:
                    continue
                for medication_name, normalized_med in zip(
                    medication_names, normalized_medications, strict=False
                ):
                    if member_norm in normalized_med or normalized_med in member_norm:
                        issues.append(
                            ValidationIssue(
                                field="past_history.medications",
                                severity="critical",
                                type="memory_allergy_conflict",
                                message=(
                                    f"患者既往记录“{allergy}”过敏，本次用药“{medication_name}”"
                                    f"可能属于同一过敏类别（{member}）。"
                                ),
                                suggestion="立即核对过敏史与用药；高风险的过敏冲突必须人工复核。",
                            )
                        )

        current_conditions = {
            normalize_for_match(condition.name)
            for condition in extraction.past_history.conditions
            if condition.present
        }
        for diagnosis in memory.diagnoses:
            normalized = normalize_for_match(diagnosis)
            if normalized and normalized not in current_conditions:
                issues.append(
                    ValidationIssue(
                        field="past_history.conditions",
                        severity="info",
                        type="memory_diagnosis_omitted",
                        message=f"患者既往 scope 记录有诊断“{diagnosis}”，本次病历未记录。",
                        suggestion="请医生确认是否需要补充；不要自动写入本次病历。",
                    )
                )

        current_medications = {normalize_for_match(name) for name in medication_names}
        for medication in memory.medications:
            normalized = normalize_for_match(medication)
            if normalized and normalized not in current_medications:
                issues.append(
                    ValidationIssue(
                        field="past_history.medications",
                        severity="info",
                        type="memory_medication_omitted",
                        message=f"患者既往 scope 记录用药“{medication}”，本次病历未记录。",
                        suggestion="请医生确认当前用药是否已停用或漏记。",
                    )
                )
        return issues

    @staticmethod
    def _check_required_sections(record_markdown: str) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []
        for section in _EMR_SECTIONS:
            if f"## {section}" not in record_markdown:
                issues.append(
                    ValidationIssue(
                        field=f"record.section.{section}",
                        severity="major",
                        type="missing_emr_section",
                        message=f"生成的病历缺少“{section}”段落。",
                        suggestion="检查 EMR 模板或重新生成。",
                    )
                )
        return issues

    @staticmethod
    def _check_required_fields(extraction: EMRExtraction) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []
        if not extraction.chief_complaint.text:
            issues.append(
                ValidationIssue(
                    field="chief_complaint.text",
                    severity="major",
                    type="missing_required_field",
                    message="主诉为空，病历必填项缺失。",
                    suggestion="从对话中补充主诉，或请医生手工填写。",
                )
            )
        present = extraction.present_illness
        if not any(
            [
                present.summary,
                present.onset,
                present.symptoms,
                present.treatment_history,
            ]
        ):
            issues.append(
                ValidationIssue(
                    field="present_illness",
                    severity="major",
                    type="missing_required_field",
                    message="现病史信息为空，病历必填项缺失。",
                    suggestion="从对话中补充现病史，或请医生手工填写。",
                )
            )
        if not extraction.physical_exam.findings and not extraction.physical_exam.notes:
            issues.append(
                ValidationIssue(
                    field="physical_exam",
                    severity="minor",
                    type="missing_required_field",
                    message="体格检查为空，请确认是否确实未记录。",
                    suggestion="补充查体结果或保留“待补充”。",
                )
            )
        return issues

    @staticmethod
    def _find_name_mentions(text: str, name: str) -> list[tuple[int, int, bool]]:
        normalized = normalize_for_match(text)
        if not normalized:
            return []
        targets = [name, *_CONDITION_ALIASES.get(name, [])]
        results: dict[tuple[int, int], bool] = {}
        for target_text in targets:
            target = normalize_for_match(target_text)
            if not target:
                continue
            start = normalized.find(target)
            while start != -1:
                end = start + len(target)
                prefix = normalized[max(0, start - 10) : start]
                suffix = normalized[end : end + 10]
                negated = prefix.endswith(_NEGATION_PREFIXES) or suffix.startswith(
                    _NEGATION_SUFFIXES
                )
                results[(start, end)] = negated
                start = normalized.find(target, start + 1)
        return [(start, end, negated) for (start, end), negated in sorted(results.items())]

    def _check_conditions(
        self, dialogue_text: str, extraction: EMRExtraction
    ) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []
        for index, condition in enumerate(extraction.past_history.conditions):
            mentions = self._find_name_mentions(dialogue_text, condition.name)
            field = f"past_history.conditions[{index}]"
            if condition.present:
                if not mentions:
                    issues.append(
                        ValidationIssue(
                            field=field,
                            severity="major",
                            type="condition_not_in_source",
                            message=f"病历记录有“{condition.name}”，但原文未出现该疾病名称。",
                            suggestion="核对疾病名称或删除该条。",
                        )
                    )
                elif all(negated for _, _, negated in mentions):
                    issues.append(
                        ValidationIssue(
                            field=field,
                            severity="critical",
                            type="negation_conflict",
                            message=f"原文否认“{condition.name}”，病历却记录为存在。",
                            suggestion="改为“否认该疾病”或删除。",
                        )
                    )
            else:
                # 记录为“否认”时，如果原文存在非否认的明确提及，说明抽取可能反了。
                if any(not negated for _, _, negated in mentions):
                    issues.append(
                        ValidationIssue(
                            field=field,
                            severity="major",
                            type="negation_conflict",
                            message=f"病历记录否认“{condition.name}”，但原文有肯定性提及。",
                            suggestion="核对疾病史，避免把“有”写成“无”。",
                        )
                    )
        return issues

    def _check_medications(
        self,
        dialogue_text: str,
        extraction: EMRExtraction,
        record_markdown: str,
    ) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []
        known_generics: set[str] = set()
        for index, medication in enumerate(extraction.past_history.medications):
            known_generics.add(self.lexicon.resolve(medication.name))
            issues.extend(
                self.lexicon.check_medication(
                    medication,
                    dialogue_text,
                    field_prefix=f"past_history.medications[{index}]",
                )
            )

        # 独立扫描最终病历文本，覆盖模板默认值、手工编辑等抽取结果之外的来源。
        for finding in self.lexicon.scan_record_drugs(record_markdown, dialogue_text):
            if finding.generic in known_generics:
                continue
            issues.append(finding.issue)
        return issues

    @staticmethod
    def _check_allergies(
        dialogue_text: str, extraction: EMRExtraction
    ) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []
        ignored = {"无", "没有", "否认", "不详", "未发现"}
        for index, allergy in enumerate(extraction.past_history.allergies):
            if not allergy or allergy.strip() in ignored:
                continue
            if not quote_matches_dialogue(allergy, dialogue_text):
                issues.append(
                    ValidationIssue(
                        field=f"past_history.allergies[{index}]",
                        severity="critical",
                        type="allergy_not_in_source",
                        message=f"病历记录过敏原“{allergy}”，但原始对话中未找到。",
                        suggestion="向患者核实；无法确认时删除该过敏史。",
                    )
                )
        return issues

    @staticmethod
    def _check_numeric_values(
        dialogue_text: str, extraction: EMRExtraction
    ) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []
        for index, finding in enumerate(extraction.physical_exam.findings):
            if has_digits(finding.value) and not contains_numeric_value(
                dialogue_text, finding.value
            ):
                issues.append(
                    ValidationIssue(
                        field=f"physical_exam.findings[{index}].value",
                        severity="major",
                        type="numeric_not_in_source",
                        message=f"查体数值“{finding.value}”未在原始对话中找到。",
                        suggestion="核对该数值；不要从常见值推断。",
                    )
                )
        for index, item in enumerate(extraction.auxiliary_exams.items):
            if has_digits(item.result) and not contains_numeric_value(
                dialogue_text, item.result
            ):
                issues.append(
                    ValidationIssue(
                        field=f"auxiliary_exams.items[{index}].result",
                        severity="major",
                        type="numeric_not_in_source",
                        message=f"辅助检查结果“{item.result}”中的数值未在原始对话中找到。",
                        suggestion="核对检查结果；无法回溯时删除该条。",
                    )
                )
        return issues


def merge_llm_validation(
    rule_report: ValidationReport,
    llm_result: LLMValidationResult,
    validator_model: str,
) -> ValidationReport:
    """把 LLM 校验结果并入规则报告，规则问题优先。"""
    issues = list(rule_report.issues)
    existing_keys = {(issue.field, issue.type) for issue in issues}
    existing_messages = {normalize_for_match(issue.message) for issue in issues}

    for item in llm_result.issues:
        key = (item.field, item.type)
        message_key = normalize_for_match(item.message)
        if key in existing_keys or message_key in existing_messages:
            continue
        issues.append(
            ValidationIssue(
                field=item.field,
                severity=item.severity,
                type=item.type,
                message=item.message,
                source_quote=item.source_quote,
                suggestion=item.suggestion or "请医生核对该处内容。",
            )
        )
        existing_keys.add(key)
        existing_messages.add(message_key)

    return ValidationReport.from_issues(
        issues,
        checked_rules=[*rule_report.checked_rules, "llm.semantic_review"],
        llm_checked=True,
        validator_model=validator_model,
    )


@lru_cache(maxsize=1)
def get_rule_validator() -> RuleValidator:
    return RuleValidator(get_drug_lexicon())
