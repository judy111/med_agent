from med_agent.rag.graph import _build_citations, _build_context, run_rag_query
from med_agent.rag.retriever import HybridRetriever
from med_agent.schemas.rag import GuidelineChunk


def _chunk(chunk_id: str, year: int, text: str = "高血压患者降压目标 140/90 mmHg") -> GuidelineChunk:
    return GuidelineChunk(
        chunk_id=chunk_id,
        text=text,
        guideline="高血压防治指南",
        guideline_family="高血压",
        year=year,
        section="降压目标",
        page="42",
        source_url="https://example.com",
    )


def test_latest_version_filter():
    distractors = [
        GuidelineChunk(
            chunk_id=f"d{index}",
            text=f"糖尿病管理 第{index}版 血糖控制",
            guideline="糖尿病指南",
            guideline_family="糖尿病",
            year=2020,
            section="血糖",
        )
        for index in range(6)
    ]
    retriever = HybridRetriever(
        [_chunk("old", 2018), _chunk("new", 2024), *distractors]
    )
    latest = retriever.retrieve("高血压", top_k=4, latest_only=True)
    assert latest.chunks
    assert all(chunk.year == 2024 for chunk in latest.chunks)
    assert latest.version_filtered >= 1

    both = retriever.retrieve("高血压", top_k=8, latest_only=False)
    assert {chunk.year for chunk in both.chunks} >= {2018, 2024}


def test_retrieval_confidence_and_low_confidence_behaviour():
    strong = run_rag_query("一般高血压患者的降压目标是多少？", top_k=4)
    assert strong["retrieval_confidence"] > 0.5
    assert strong["low_retrieval_confidence"] is False
    assert strong["answer"].insufficient_evidence is False

    weak = run_rag_query("今天天气怎么样", top_k=4)
    assert weak["low_retrieval_confidence"] is True
    assert weak["answer"].insufficient_evidence is True
    assert weak["citations"] == []


def test_citation_carries_page_and_family():
    chunk = _chunk("c1", 2024)
    citations = _build_citations([chunk], [1])
    assert citations[0].page == "42"
    assert citations[0].guideline_family == "高血压"


def test_rag_context_dedupes_overlap_and_respects_budget():
    shared = "共同段落：高血压患者目标血压应低于 140/90 mmHg。"
    first = _chunk("c1", 2024, text=f"{shared}\n\n第一段独有内容。")
    second = _chunk("c2", 2024, text=f"{shared}\n\n第二段独有内容。")

    context = _build_context([first, second], max_chars=10_000)
    assert context.count("共同段落") == 1
    assert "第一段独有内容" in context
    assert "第二段独有内容" in context

    short = _build_context([first, second], max_chars=60)
    assert "第一段独有内容" in short
    assert "第二段独有内容" not in short
