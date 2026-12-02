from med_agent.graph import emr_graph
from med_agent.review import ReviewQueue
from med_agent.schemas.dialogue import parse_dialogue
from med_agent.schemas.emr import Medication
from med_agent.templates import render_emr
from med_agent.tools.drug_interactions import DrugInteractionTool
from med_agent.tools.icd10 import ICD10Tool
from med_agent.validation.engine import get_rule_validator


def test_high_risk_unsupported_goes_to_human_review(
    monkeypatch, tmp_path, sample_dialogue_text, sample_extraction
):
    extraction = sample_extraction.model_copy(deep=True)
    extraction.past_history.medications.append(
        Medication(name="替格瑞洛", dose="90mg", frequency="bid", evidence=[])
    )
    monkeypatch.setattr(
        "med_agent.graph.emr_graph.extract_emr",
        lambda dialogue, memory_context="": extraction,
    )
    queue = ReviewQueue(tmp_path / "queue.json")
    monkeypatch.setattr("med_agent.graph.emr_graph.get_review_queue", lambda: queue)

    result = emr_graph.run_emr_graph(sample_dialogue_text)
    assert result["human_review_required"] is True
    assert result["finalized"] is False
    assert result["branch"] == "human_review"
    assert result["review_item_id"]
    assert result["validation"].high_risk_unsupported is True
    items = queue.list()
    assert items and items[0].status == "pending"
    assert any(
        field.startswith("past_history.medications")
        for field in items[0].high_risk_fields
    )
    assert items[0].guideline_evidence.query
    assert items[0].guideline_evidence.citations


def test_low_risk_field_triggers_targeted_reextract(
    monkeypatch, sample_dialogue_text, sample_extraction
):
    dialogue = parse_dialogue(sample_dialogue_text)
    broken = sample_extraction.model_copy(deep=True)
    broken.chief_complaint.evidence[0].quote = "患者否认胸闷"
    report = get_rule_validator().validate(
        dialogue, broken, render_emr(broken)
    )
    assert report.recommended_action == "re_extract"
    assert all(not item.high_risk for item in report.diffs)

    monkeypatch.setattr(
        "med_agent.graph.emr_graph.extract_targeted",
        lambda section, context, current, issues: sample_extraction,
    )
    result = emr_graph._targeted_reextract_node(
        {
            "dialogue": dialogue,
            "extraction": broken,
            "validation": report,
            "reextract_round": 0,
        }
    )
    assert result["reextract_failed"] is False
    assert result["reextract_round"] == 1
    assert result["extraction"].chief_complaint.evidence[0].quote.startswith("医生，我最近")
    info = result["reextract_context_info"][0]
    assert info["context_chars"] < info["dialogue_chars"]


def test_route_stops_reextract_after_max_rounds(sample_dialogue_text, sample_extraction):
    dialogue = parse_dialogue(sample_dialogue_text)
    broken = sample_extraction.model_copy(deep=True)
    broken.chief_complaint.evidence[0].quote = "患者否认胸闷"
    report = get_rule_validator().validate(dialogue, broken, render_emr(broken))
    assert emr_graph._route_after_validation(
        {"validation": report, "reextract_round": 0}
    ) == "re_extract"
    assert emr_graph._route_after_validation(
        {"validation": report, "reextract_round": 1}
    ) == "human_review"


def test_interaction_tool_failure_forces_human_review(
    monkeypatch, tmp_path, sample_dialogue_text
):
    bad = tmp_path / "bad_interactions.yaml"
    bad.write_text("interactions:\n  - drugs: [阿司匹林]\n    severity: major\n", encoding="utf-8")
    tool = DrugInteractionTool(bad)
    monkeypatch.setattr("med_agent.graph.emr_graph.get_drug_interaction_tool", lambda: tool)
    queue = ReviewQueue(tmp_path / "queue.json")
    monkeypatch.setattr("med_agent.graph.emr_graph.get_review_queue", lambda: queue)

    result = emr_graph.run_emr_graph(sample_dialogue_text)
    assert result["human_review_required"] is True
    assert any(issue.type == "tool_unavailable" for issue in result["validation"].issues)
    assert result["validation"].high_risk_unsupported is True


def test_icd_tool_failure_does_not_block_but_marks_manual_coding(
    monkeypatch, tmp_path, sample_dialogue_text
):
    bad = tmp_path / "bad_icd.yaml"
    bad.write_text("terms:\n  - code: BAD\n    name: 测试\n", encoding="utf-8")
    tool = ICD10Tool(bad)
    monkeypatch.setattr("med_agent.graph.emr_graph.get_icd10_tool", lambda: tool)
    queue = ReviewQueue(tmp_path / "queue.json")
    monkeypatch.setattr("med_agent.graph.emr_graph.get_review_queue", lambda: queue)

    result = emr_graph.run_emr_graph(sample_dialogue_text)
    assert result["finalized"] is True
    assert result["term_mappings"]
    assert all(item["status"] == "needs_manual_coding" for item in result["term_mappings"])


def test_too_many_low_risk_issues_goes_to_human_review():
    from med_agent.schemas.validation import ValidationIssue, ValidationReport

    fields = [
        "chief_complaint.text",
        "chief_complaint.duration",
        "present_illness.summary",
        "present_illness.onset",
        "physical_exam.findings[0].value",
    ]
    report = ValidationReport.from_issues(
        [
            ValidationIssue(
                field=field,
                severity="major",
                type="evidence_not_traceable",
                message="证据不可回溯",
            )
            for field in fields
        ]
    )
    assert report.recommended_action == "re_extract"
    assert emr_graph._route_after_validation(
        {"validation": report, "reextract_round": 0}
    ) == "human_review"


def test_review_queue_resolve(tmp_path):
    queue = ReviewQueue(tmp_path / "queue.json")
    item = queue.enqueue(
        reason="测试",
        record_markdown="record",
        extraction={},
        diffs=[],
        high_risk_fields=[],
        patient_scope=None,
        case_id=None,
    )
    assert queue.list()[0].item_id == item.item_id
    resolved = queue.resolve(item.item_id, "approved")
    assert resolved is not None and resolved.status == "approved"
    assert queue.get(item.item_id).status == "approved"
