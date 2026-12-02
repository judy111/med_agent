"""指南回答的证据装配：上下文拼接、引用构建、抽取式降级。

这些是确定性原子能力，供 L1 GuidelineQACoordinator 调用。
"""

from __future__ import annotations

import re

from ..config import get_settings
from ..prompts import RAG_INSUFFICIENT_ANSWER
from ..schemas.rag import Citation, GuidelineChunk, RAGAnswer


def dedupe_paragraphs(text: str, seen: set[str]) -> str:
    """跨 chunk 去除重复段落（切块 overlap 和重复章节头）。"""
    kept: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        key = re.sub(r"\s+", "", paragraph)
        if key in seen:
            continue
        seen.add(key)
        kept.append(paragraph)
    return "\n\n".join(kept)


def build_context(
    chunks: list[GuidelineChunk],
    max_chars: int | None = None,
) -> str:
    """拼接指南片段；去重并按配置预算截断，引用元数据不受影响。"""
    settings = get_settings()
    limit = settings.rag_max_context_chars if max_chars is None else max_chars
    blocks: list[str] = []
    seen: set[str] = set()
    used_chars = 0
    for index, chunk in enumerate(chunks, start=1):
        header = f"[{index}] 《{chunk.guideline}》"
        if chunk.year:
            header += f"（{chunk.year}）"
        if chunk.section:
            header += f" / {chunk.section}"
        if chunk.page:
            header += f"，第 {chunk.page} 页"
        body = dedupe_paragraphs(chunk.text, seen)
        if not body:
            continue
        block = f"{header}\n{body}"
        if blocks and limit > 0 and used_chars + len(block) > limit:
            break
        blocks.append(block)
        used_chars += len(block) + 2
    return "\n\n".join(blocks)


def extractive_answer(chunks: list[GuidelineChunk], reason: str) -> RAGAnswer:
    if not chunks:
        return RAGAnswer(
            answer=RAG_INSUFFICIENT_ANSWER,
            used_citation_ids=[],
            insufficient_evidence=True,
        )
    lines = [f"（{reason}，以下为检索到的指南片段摘录，请医生核对原文。）"]
    used: list[int] = []
    for index, chunk in enumerate(chunks[:3], start=1):
        snippet = re.sub(r"\s+", " ", chunk.text).strip()
        if len(snippet) > 260:
            snippet = snippet[:260] + "…"
        lines.append(f"{index}. {snippet} [{index}]")
        used.append(index)
    return RAGAnswer(
        answer="\n".join(lines),
        used_citation_ids=used,
        insufficient_evidence=False,
    )


def mock_answer(chunks: list[GuidelineChunk]) -> RAGAnswer:
    return extractive_answer(chunks, "离线演示模式")


def build_citations(
    chunks: list[GuidelineChunk],
    used_ids: list[int],
) -> list[Citation]:
    citations: list[Citation] = []
    for citation_id in used_ids:
        if citation_id < 1 or citation_id > len(chunks):
            continue
        chunk = chunks[citation_id - 1]
        citations.append(
            Citation(
                id=citation_id,
                chunk_id=chunk.chunk_id,
                guideline=chunk.guideline,
                guideline_family=chunk.guideline_family,
                year=chunk.year,
                section=chunk.section,
                page=chunk.page,
                source_url=chunk.source_url,
                recommendation_class=chunk.recommendation_class,
                evidence_level=chunk.evidence_level,
                quote=chunk.text,
            )
        )
    return citations
