"""指南问答的 LangGraph 子图。

分层结构：
- L0：固定流水线 rewrite → retrieve → answer；
- L1：GuidelineQACoordinator 负责查询改写、检索、压缩、作答与引用构建；
- L2：RAG 原子工具（检索、融合、压缩、引用）。
"""

from __future__ import annotations

from functools import lru_cache

from langgraph.graph import END, START, StateGraph

from ..agents.rag_coordinator import GuidelineQACoordinator
from ..agents.rag_tools import RagDeps
from ..config import get_settings
from ..llm import plain_text_call, structured_call
from ..schemas.rag import GuidelineChunk, RAGState
from .assembly import build_citations, build_context
from .retriever import get_retriever


def _build_deps() -> RagDeps:
    return RagDeps(
        settings=get_settings(),
        plain_text_call=plain_text_call,
        structured_call=structured_call,
        get_retriever=get_retriever,
    )


def _rewrite_node(state: RAGState) -> dict:
    coordinator = GuidelineQACoordinator(_build_deps())
    return coordinator.rewrite(
        state.get("query") or "",
        state.get("patient_context") or "",
        state.get("history_context") or "",
    )


def _retrieve_node(state: RAGState) -> dict:
    coordinator = GuidelineQACoordinator(_build_deps())
    return coordinator.retrieve(
        state.get("rewritten_query") or state.get("query") or "",
        int(state.get("top_k") or 6),
        bool(state.get("latest_only", True)),
        state.get("patient_context") or "",
    )


def _answer_node(state: RAGState) -> dict:
    coordinator = GuidelineQACoordinator(_build_deps())
    return coordinator.answer(state)


# 兼容既有测试/调用方的工具函数名。
def _build_context(
    chunks: list[GuidelineChunk],
    max_chars: int | None = None,
) -> str:
    return build_context(chunks, max_chars)


def _build_citations(chunks: list[GuidelineChunk], used_ids: list[int]) -> list:
    return build_citations(chunks, used_ids)


@lru_cache(maxsize=1)
def get_rag_graph():
    builder = StateGraph(RAGState)
    builder.add_node("rewrite", _rewrite_node)
    builder.add_node("retrieve", _retrieve_node)
    builder.add_node("answer", _answer_node)
    builder.add_edge(START, "rewrite")
    builder.add_edge("rewrite", "retrieve")
    builder.add_edge("retrieve", "answer")
    builder.add_edge("answer", END)
    return builder.compile()


def run_rag_query(
    query: str,
    top_k: int = 6,
    *,
    latest_only: bool = True,
    patient_id: str | None = None,
    patient_context: str = "",
    history_context: str = "",
) -> RAGState:
    return get_rag_graph().invoke(
        {
            "query": query,
            "top_k": top_k,
            "latest_only": latest_only,
            "patient_id": patient_id,
            "patient_context": patient_context,
            "history_context": history_context,
        }
    )
