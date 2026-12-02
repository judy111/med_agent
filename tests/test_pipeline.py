from med_agent.graph.emr_graph import run_emr_graph
from med_agent.schemas.dialogue import parse_dialogue


def test_emr_graph_end_to_end_mock(sample_dialogue_text):
    result = run_emr_graph(sample_dialogue_text)
    assert result["validation"].verdict == "pass"
    assert len(result["extraction"].past_history.medications) == 3
    assert "## 主诉" in result["record_markdown"]
    assert result["finalized"] is True
    assert result["human_review_required"] is False
    assert len(result["trace"]) >= 8
    assert result["term_mappings"]
    assert any(event["tool"] == "drug_interactions" for event in result["tool_events"])


def test_empty_dialogue_does_not_crash():
    result = run_emr_graph("")
    assert result["validation"].verdict in {"needs_review", "fail"}
    assert "## 主诉" in result["record_markdown"]


def test_dialogue_parser_and_factual_text(sample_dialogue_text):
    dialogue = parse_dialogue(sample_dialogue_text)
    assert len(dialogue.turns) == 21
    factual = dialogue.factual_text()
    assert "以前有高血压、糖尿病这些吗" not in factual
    assert "没有糖尿病" in factual
    assert "我先给您量个血压" in factual
