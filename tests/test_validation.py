from med_agent.schemas.dialogue import parse_dialogue
from med_agent.schemas.emr import Medication
from med_agent.templates import render_emr
from med_agent.validation.engine import get_rule_validator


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
