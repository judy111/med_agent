from med_agent.rag.graph import run_rag_query
from med_agent.rag.retriever import get_retriever


def test_retriever_finds_hypertension_target():
    chunks = get_retriever().search("一般高血压患者的降压目标是多少", top_k=4)
    assert chunks
    assert chunks[0].section == "降压目标"
    assert "中国高血压防治指南" in chunks[0].guideline


def test_retriever_finds_scad_aspirin():
    chunks = get_retriever().search("稳定性冠心病患者阿司匹林剂量", top_k=4)
    assert chunks
    assert any("稳定性冠心病" in chunk.guideline for chunk in chunks[:2])
    assert any("阿司匹林" in chunk.text for chunk in chunks[:2])


def test_rag_insufficient_for_unrelated_query():
    result = run_rag_query("今天天气怎么样", top_k=4)
    assert result["answer"].insufficient_evidence is True
    assert result.get("citations", []) == []


def test_rag_answer_has_valid_citations():
    result = run_rag_query("一般高血压患者的降压目标是多少？", top_k=4)
    assert result["answer"].answer
    assert result["answer"].insufficient_evidence is False
    citations = result.get("citations", [])
    assert citations
    chunk_ids = {chunk.chunk_id for chunk in result["chunks"]}
    for citation in citations:
        assert citation.chunk_id in chunk_ids
        assert 1 <= citation.id <= len(result["chunks"])
