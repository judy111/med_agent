from med_agent.review import ReviewQueue
from med_agent.review_evidence import build_review_query, collect_review_evidence
from med_agent.schemas.rag import Citation
from med_agent.schemas.review import ReviewEvidence
from med_agent.schemas.validation import ValidationIssue, ValidationReport


def test_build_review_query_contains_case_facts(sample_extraction):
    report = ValidationReport.from_issues(
        [
            ValidationIssue(
                field="past_history.medications[0].dose",
                severity="major",
                type="dose_not_in_source",
                message="剂量未在原文出现",
            )
        ]
    )
    query = build_review_query(sample_extraction, report)
    assert "高血压" in query
    assert "阿司匹林" in query
    assert "剂量未在原文出现" in query


def test_collect_review_evidence_returns_citations(sample_extraction):
    evidence = collect_review_evidence(
        sample_extraction,
        ValidationReport.from_issues([]),
        top_k=3,
    )
    assert evidence.query
    assert evidence.citations
    assert all(citation.quote for citation in evidence.citations)


def test_review_queue_persists_guideline_evidence(tmp_path):
    evidence = ReviewEvidence(
        query="高血压 阿司匹林",
        citations=[
            Citation(
                id=1,
                chunk_id="c1",
                guideline="高血压防治指南",
                quote="目标 <140/90 mmHg",
            )
        ],
    )
    queue = ReviewQueue(tmp_path / "queue.json")
    item = queue.enqueue(
        reason="测试",
        record_markdown="# draft",
        extraction={},
        diffs=[],
        high_risk_fields=[],
        patient_scope=None,
        case_id=None,
        guideline_evidence=evidence,
    )
    loaded = queue.get(item.item_id)
    assert loaded is not None
    assert loaded.guideline_evidence.query == "高血压 阿司匹林"
    assert loaded.guideline_evidence.citations[0].chunk_id == "c1"
