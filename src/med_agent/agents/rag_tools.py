"""指南检索的 L2 原子工具。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..config import Settings
from ..prompts import (
    RAG_ANSWER_SYSTEM_PROMPT,
    RAG_ANSWER_USER_TEMPLATE,
    RAG_REWRITE_SYSTEM_PROMPT,
)
from ..rag.assembly import build_citations as _build_citations
from ..rag.assembly import build_context as _build_context
from ..schemas.rag import GuidelineChunk, RAGAnswer
from .contracts import RiskLevel, ToolResult, ToolSpec
from .registry import register_tool
from .tools import invoke


@dataclass(frozen=True)
class RagDeps:
    settings: Settings
    plain_text_call: Callable[..., str]
    structured_call: Callable[..., Any]
    get_retriever: Callable[[], Any]


def rewrite_query(
    deps: RagDeps,
    query: str,
    patient_context: str = "",
    history_context: str = "",
) -> ToolResult:
    user_prompt = f"医生问题：{query}"
    if patient_context:
        user_prompt = (
            f"患者背景（仅用于检索相关指南，不是指南证据）：{patient_context}\n"
            + user_prompt
        )
    if history_context:
        user_prompt = (
            f"最近对话（仅用于解析指代）：\n{history_context}\n" + user_prompt
        )
    return invoke(
        "query.rewrite",
        lambda: deps.plain_text_call(
            RAG_REWRITE_SYSTEM_PROMPT,
            user_prompt,
            max_tokens=200,
        ),
        estimated_tokens=len(user_prompt) + 200,
        model=deps.settings.llm_model,
    )


def retrieve_guidelines(
    deps: RagDeps,
    query: str,
    top_k: int,
    latest_only: bool,
) -> ToolResult:
    return invoke(
        "retrieve.guidelines",
        lambda: deps.get_retriever().retrieve(
            query, top_k=top_k, latest_only=latest_only
        ),
    )


def compress_context(chunks: list[GuidelineChunk], max_chars: int | None = None) -> ToolResult:
    return invoke("context.compress", lambda: _build_context(chunks, max_chars))


def compose_answer(
    deps: RagDeps,
    query: str,
    context: str,
    patient_context: str = "",
    history_context: str = "",
) -> ToolResult:
    user_prompt = RAG_ANSWER_USER_TEMPLATE.format(
        query=query,
        patient_context=patient_context or "（未提供患者背景，按一般人群回答）",
        history_context=history_context or "（无最近对话）",
        context=context,
    )
    return invoke(
        "answer.compose",
        lambda: deps.structured_call(
            RAGAnswer, RAG_ANSWER_SYSTEM_PROMPT, user_prompt
        ),
        estimated_tokens=len(user_prompt),
        model=deps.settings.llm_model,
    )


def build_citations(
    chunks: list[GuidelineChunk],
    used_ids: list[int],
) -> ToolResult:
    return invoke("citations.build", lambda: _build_citations(chunks, used_ids))


register_tool(
    ToolSpec(
        name="query.rewrite",
        kind="llm",
        risk=RiskLevel.LOW,
        max_prompt_tokens=1_000,
    )
)
register_tool(ToolSpec(name="retrieve.guidelines", kind="external"))
register_tool(ToolSpec(name="context.compress", kind="deterministic"))
register_tool(
    ToolSpec(
        name="answer.compose",
        kind="llm",
        risk=RiskLevel.MEDIUM,
        max_prompt_tokens=8_000,
    )
)
register_tool(ToolSpec(name="citations.build", kind="deterministic"))
