"""指南 RAG 包。

使用惰性导出，避免 ``rag.assembly`` / ``agents.rag_coordinator`` 与
``rag.graph`` 之间形成循环导入。
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "HybridRetriever",
    "get_rag_graph",
    "get_retriever",
    "load_chunks",
    "run_rag_query",
]


def __getattr__(name: str) -> Any:
    if name in {"get_rag_graph", "run_rag_query"}:
        from .graph import get_rag_graph, run_rag_query

        return {
            "get_rag_graph": get_rag_graph,
            "run_rag_query": run_rag_query,
        }[name]
    if name == "load_chunks":
        from .ingest import load_chunks

        return load_chunks
    if name in {"HybridRetriever", "get_retriever"}:
        from .retriever import HybridRetriever, get_retriever

        return {
            "HybridRetriever": HybridRetriever,
            "get_retriever": get_retriever,
        }[name]
    raise AttributeError(f"module 'med_agent.rag' has no attribute {name!r}")
