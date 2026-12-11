from med_agent.metrics import RULE_DISPUTES_TOTAL
from med_agent.schemas.dialogue import parse_dialogue
from med_agent.schemas.emr import Medication
from med_agent.schemas.validation import (
    FieldDiff,
    LLMValidationIssue,
    LLMValidationResult,
    RuleAdjudication,
    ValidationIssue,
    ValidationReport,
    _recommended_action,
)
from med_agent.templates import render_emr
from med_agent.validation.engine import RuleValidator, get_rule_validator, merge_llm_validation


def test_sample_record_passes_rules(sample_dialogue_text, sample_extraction):
    dialogue = parse_dialogue(sample_dialogue_text)
    record = render_emr(sample_extraction)
    report = get_rule_validator().validate(dialogue, sample_extraction, record)
    assert report.verdict == "pass"
    assert report.issues == []


def test_hallucinated_medication_is_flagged(sample_dialogue_text, sample_extraction):
    dialogue = parse_dialogue(sample_dialogue_text)
    extraction = sample_extraction.model_copy(deep=True)
    extraction.past_history.medications.append(
        Medication(
            name="替格瑞洛",
            dose="90mg",
            frequency="bid",
            route="口服",
            evidence=[],
        )
    )
    record = render_emr(extraction)
    report = get_rule_validator().validate(dialogue, extraction, record)
    assert report.verdict == "fail"
    issues = {(issue.type, issue.severity) for issue in report.issues}
    assert ("drug_not_in_source", "critical") in issues


def test_hallucinated_allergy_is_critical(sample_dialogue_text, sample_extraction):
    dialogue = parse_dialogue(sample_dialogue_text)
    extraction = sample_extraction.model_copy(deep=True)
    extraction.past_history.allergies.append("青霉素")
    record = render_emr(extraction)
    report = get_rule_validator().validate(dialogue, extraction, record)
    assert any(
        issue.type == "allergy_not_in_source" and issue.severity == "critical"
        for issue in report.issues
    )


def test_condition_negation_conflict(sample_dialogue_text, sample_extraction):
    dialogue = parse_dialogue(sample_dialogue_text)
    extraction = sample_extraction.model_copy(deep=True)
    extraction.past_history.conditions[1].present = True
    record = render_emr(extraction)
    report = get_rule_validator().validate(dialogue, extraction, record)
    assert any(
        issue.type == "negation_conflict" and issue.severity == "critical"
        for issue in report.issues
    )


def test_untrusted_evidence_quote_is_flagged(sample_dialogue_text, sample_extraction):
    dialogue = parse_dialogue(sample_dialogue_text)
    extraction = sample_extraction.model_copy(deep=True)
    extraction.chief_complaint.evidence[0].quote = "患者否认胸闷"
    record = render_emr(extraction)
    report = get_rule_validator().validate(dialogue, extraction, record)
    assert any(issue.type == "evidence_not_traceable" for issue in report.issues)


def test_low_confidence_is_info_and_does_not_block(
    sample_dialogue_text, sample_extraction
):
    dialogue = parse_dialogue(sample_dialogue_text)
    extraction = sample_extraction.model_copy(deep=True)
    extraction.confidence["present_illness.summary"] = 0.2
    report = get_rule_validator().validate(
        dialogue, extraction, render_emr(extraction)
    )
    low = [issue for issue in report.issues if issue.type == "low_confidence"]
    assert low and low[0].severity == "info"
    assert report.recommended_action == "pass"


def test_high_risk_low_confidence_goes_human_review(
    sample_dialogue_text, sample_extraction
):
    dialogue = parse_dialogue(sample_dialogue_text)
    extraction = sample_extraction.model_copy(deep=True)
    extraction.confidence["past_history.medications[0].dose"] = 0.2
    report = get_rule_validator().validate(
        dialogue, extraction, render_emr(extraction)
    )
    low = [issue for issue in report.issues if issue.type == "low_confidence"]
    assert low and low[0].severity == "major"
    assert report.recommended_action == "human_review"


def test_record_level_drug_scan_catches_template_or_manual_edit(
    sample_dialogue_text, sample_extraction
):
    dialogue = parse_dialogue(sample_dialogue_text)
    record = render_emr(sample_extraction) + "\n\n患者目前服用华法林3mg每晚一次。\n"
    report = get_rule_validator().validate(dialogue, sample_extraction, record)
    assert any(
        issue.field == "record.medications" and issue.type == "drug_not_in_source"
        for issue in report.issues
    )


def test_any_human_review_dominates_recommended_action():
    """非高危字段要求人工复核时，报告动作也不能被降级为 re_extract。"""
    diffs = [
        FieldDiff(
            field="present_illness.summary",
            status="uncertain",
            severity="major",
            type="low_confidence",
            reason="非高危字段也要求人工复核",
            suggested_action="human_review",
            high_risk=False,
        ),
        FieldDiff(
            field="physical_exam.findings[1].value",
            status="unsupported",
            severity="major",
            type="numeric_not_in_source",
            reason="可重抽",
            suggested_action="re_extract",
            high_risk=False,
        ),
    ]
    assert _recommended_action(diffs) == "human_review"
    assert _recommended_action(diffs[1:]) == "re_extract"
    assert _recommended_action([]) == "pass"


def test_condition_alias_closure_covers_canonical_variants(
    sample_dialogue_text, sample_extraction
):
    """抽取写规范名、原文说简称时，不应误报 condition_not_in_source。"""
    dialogue = parse_dialogue(sample_dialogue_text)
    extraction = sample_extraction.model_copy(deep=True)
    extraction.past_history.conditions[0].name = "原发性高血压"
    report = get_rule_validator().validate(dialogue, extraction, render_emr(extraction))
    assert not any(
        issue.type == "condition_not_in_source"
        and "原发性高血压" in issue.message
        for issue in report.issues
    )


def test_dose_unit_equivalence_avoids_false_positive(
    sample_dialogue_text, sample_extraction
):
    """0.005g 与原文 5mg 是等价剂量，不应报 dose_not_in_source。"""
    dialogue = parse_dialogue(sample_dialogue_text)
    extraction = sample_extraction.model_copy(deep=True)
    extraction.past_history.medications[0].dose = "0.005g"
    report = get_rule_validator().validate(dialogue, extraction, render_emr(extraction))
    assert not any(
        issue.type == "dose_not_in_source"
        and issue.field == "past_history.medications[0].dose"
        for issue in report.issues
    )


def test_allergy_class_member_is_traceable(sample_extraction):
    """记录具体过敏原、原文说类别名时，应视为有依据。"""
    extraction = sample_extraction.model_copy(deep=True)
    extraction.past_history.allergies = ["青霉素类药物"]
    issues = RuleValidator._check_allergies("患者自述青霉素过敏。", extraction)
    assert issues == []


def _adjudication_merge(sample_dialogue_text, sample_extraction, issue, adjudication):
    dialogue_text = parse_dialogue(sample_dialogue_text).factual_text()
    report = ValidationReport.from_issues([issue])
    llm_result = LLMValidationResult(adjudications=[adjudication])
    return merge_llm_validation(
        report,
        llm_result,
        "test-validator",
        dialogue_text=dialogue_text,
        extraction=sample_extraction,
    )


def test_verified_llm_dispute_downgrades_low_risk_issue(
    sample_dialogue_text, sample_extraction
):
    issue = ValidationIssue(
        field="physical_exam.findings[1].value",
        severity="major",
        type="numeric_not_in_source",
        message="查体数值“80”未在原始对话中找到。",
    )
    merged = _adjudication_merge(
        sample_dialogue_text,
        sample_extraction,
        issue,
        RuleAdjudication(
            field=issue.field,
            rule_type=issue.type,
            verdict="disagree",
            counter_quote="心率80次/分",
            rationale="原文包含该数值。",
        ),
    )
    merged_issue = merged.issues[0]
    assert merged_issue.disputed is True
    assert merged_issue.dispute_quote_traceable is True
    assert merged_issue.dispute_verified is True
    assert merged_issue.severity == "minor"
    assert merged_issue.original_severity == "major"
    assert merged.diffs[0].disputed is True
    assert merged.diffs[0].dispute_verified is True
    assert (
        RULE_DISPUTES_TOTAL.total(
            rule_type="numeric_not_in_source", outcome="verified_downgraded"
        )
        == 1
    )


def test_verified_llm_dispute_never_downgrades_high_risk_issue(
    sample_dialogue_text, sample_extraction
):
    issue = ValidationIssue(
        field="past_history.medications[0].dose",
        severity="major",
        type="dose_not_in_source",
        message="药物剂量未能在原文找到依据。",
    )
    merged = _adjudication_merge(
        sample_dialogue_text,
        sample_extraction,
        issue,
        RuleAdjudication(
            field=issue.field,
            rule_type=issue.type,
            verdict="disagree",
            counter_quote="氨氯地平每天一次，5毫克",
            rationale="原文剂量是 5mg。",
        ),
    )
    merged_issue = merged.issues[0]
    assert merged_issue.disputed is True
    assert merged_issue.dispute_verified is True
    assert merged_issue.severity == "major"
    assert merged.diffs[0].suggested_action == "human_review"
    assert merged.recommended_action == "human_review"


def test_unverified_llm_dispute_keeps_rule_severity(
    sample_dialogue_text, sample_extraction
):
    issue = ValidationIssue(
        field="physical_exam.findings[1].value",
        severity="major",
        type="numeric_not_in_source",
        message="查体数值“80”未在原始对话中找到。",
    )
    merged = _adjudication_merge(
        sample_dialogue_text,
        sample_extraction,
        issue,
        RuleAdjudication(
            field=issue.field,
            rule_type=issue.type,
            verdict="disagree",
            counter_quote="这句话不在原始对话里",
            rationale="反证不可回溯。",
        ),
    )
    merged_issue = merged.issues[0]
    assert merged_issue.disputed is True
    assert merged_issue.dispute_quote_traceable is False
    assert merged_issue.dispute_verified is False
    assert merged_issue.severity == "major"
    assert (
        RULE_DISPUTES_TOTAL.total(
            rule_type="numeric_not_in_source", outcome="quote_untraceable"
        )
        == 1
    )


def test_traceable_dispute_without_recheck_keeps_severity(
    sample_dialogue_text, sample_extraction
):
    """反证可回溯但规则类型不支持自动复核时，只记录异议，不降级。"""
    issue = ValidationIssue(
        field="past_history.conditions[1]",
        severity="critical",
        type="negation_conflict",
        message="原文否认“糖尿病”，病历却记录为存在。",
    )
    merged = _adjudication_merge(
        sample_dialogue_text,
        sample_extraction,
        issue,
        RuleAdjudication(
            field=issue.field,
            rule_type=issue.type,
            verdict="disagree",
            counter_quote="没有糖尿病",
            rationale="原文确实是否定表述。",
        ),
    )
    merged_issue = merged.issues[0]
    assert merged_issue.disputed is True
    assert merged_issue.dispute_quote_traceable is True
    assert merged_issue.dispute_verified is False
    assert merged_issue.severity == "critical"


def test_merge_keeps_rule_issue_and_appends_new_llm_issue(
    sample_dialogue_text, sample_extraction
):
    rule_issue = ValidationIssue(
        field="physical_exam.findings[1].value",
        severity="major",
        type="numeric_not_in_source",
        message="查体数值“80”未在原始对话中找到。",
    )
    llm_result = LLMValidationResult(
        issues=[
            LLMValidationIssue(
                field="present_illness.summary",
                severity="minor",
                type="unsupported_claim",
                message="现病史存在推断性表述。",
            )
        ]
    )
    merged = merge_llm_validation(
        ValidationReport.from_issues([rule_issue]),
        llm_result,
        "test-validator",
        dialogue_text=parse_dialogue(sample_dialogue_text).factual_text(),
        extraction=sample_extraction,
    )
    types = {(issue.type, issue.source) for issue in merged.issues}
    assert ("numeric_not_in_source", "rule") in types
    assert ("unsupported_claim", "llm") in types
    assert len(merged.issues) == 2
