"""L1 指南问答协调器。

固定流水线：query rewrite → retrieve → context compress → answer compose → citation build。
LLM 只负责改写与作答；检索、融合、压缩、引用构建均为确定性工具。
"""

from __future__ import annotations

import logging
import re
import time

from ..llm import LLMUnavailableError, PromptBudgetError
from ..prompts import RAG_INSUFFICIENT_ANSWER
from ..rag.assembly import extractive_answer, mock_answer
from ..schemas.rag import GuidelineChunk, RAGAnswer
from .contracts import elapsed_ms
from .rag_tools import (
    RagDeps,
    build_citations,
    compose_answer,
    compress_context,
    retrieve_guidelines,
    rewrite_query,
)

logger = logging.getLogger(__name__)


def _trace(node: str, status: str, detail: str, started: float) -> dict:
    return {
        "node": node,
        "status": status,
        "detail": detail,
        "duration_ms": elapsed_ms(started),
    }


class GuidelineQACoordinator:
    def __init__(self, deps: RagDeps):
        self.deps = deps

    def rewrite(
        self,
        query: str,
        patient_context: str = "",
        history_context: str = "",
    ) -> dict:
        started = time.perf_counter()
        query = (query or "").strip()
        rewritten = query
        detail = "使用原始查询"
        if not self.deps.settings.is_mock:
            try:
                result = rewrite_query(
                    self.deps, query, patient_context, history_context
                )
            except (LLMUnavailableError, PromptBudgetError) as exc:
                logger.warning("查询改写失败，使用原始查询：%s", exc)
                result = None
            if result is None:
                detail = "查询改写失败，使用原始查询"
            elif result.ok:
                candidate = str(result.output).strip().strip('"').strip("“”")
                if candidate and len(candidate) <= 300:
                    rewritten = candidate
                    if patient_context and history_context:
                        detail = "LLM 查询改写（含患者背景与多轮上下文）"
                    elif patient_context:
                        detail = "LLM 查询改写（含患者背景）"
                    elif history_context:
                        detail = "LLM 查询改写（含多轮上下文）"
                    else:
                        detail = "LLM 查询改写"
                else:
                    detail = "改写结果不合法，使用原始查询"
            else:
                logger.warning(
                    "查询改写失败，使用原始查询：%s", result.message
                )
                detail = "查询改写失败，使用原始查询"
        return {
            "rewritten_query": rewritten,
            "trace": [_trace("rag.rewrite", "ok", detail, started)],
        }

    def retrieve(
        self,
        query: str,
        top_k: int,
        latest_only: bool,
        patient_context: str = "",
    ) -> dict:
        started = time.perf_counter()
        retrieval_query = query
        if patient_context:
            retrieval_query = f"{query} {patient_context}"
        result = retrieve_guidelines(
            self.deps, retrieval_query, top_k=top_k, latest_only=latest_only
        )
        if not result.ok:
            raise RuntimeError(f"指南检索工具失败：{result.message}")
        retrieval = result.output
        return {
            "chunks": retrieval.chunks,
            "retrieval_confidence": retrieval.confidence,
            "low_retrieval_confidence": retrieval.low_confidence,
            "retrieval_method": retrieval.method,
            "trace": [
                _trace(
                    "rag.retrieve",
                    "low_confidence"
                    if retrieval.low_confidence
                    else ("ok" if retrieval.chunks else "empty"),
                    (
                        f"命中 {len(retrieval.chunks)} 个片段；"
                        f"method={retrieval.method}；"
                        f"confidence={retrieval.confidence:.2f}；"
                        f"最新版过滤 {retrieval.version_filtered} 个片段"
                        + ("；含患者背景" if patient_context else "")
                    ),
                    started,
                )
            ],
        }

    def answer(self, state: dict) -> dict:
        started = time.perf_counter()
        chunks: list[GuidelineChunk] = state.get("chunks") or []
        patient_context = state.get("patient_context") or ""
        if not chunks:
            answer = RAGAnswer(
                answer=RAG_INSUFFICIENT_ANSWER,
                used_citation_ids=[],
                insufficient_evidence=True,
            )
            return {
                "answer": answer,
                "citations": [],
                "trace": [
                    _trace("rag.answer", "insufficient", "无检索结果", started)
                ],
            }

        if state.get("low_retrieval_confidence"):
            answer = RAGAnswer(
                answer=(
                    "检索置信度较低，当前指南库未能可靠匹配该问题。"
                    "请补充更具体的疾病、人群、药物或指标信息，或直接查阅原始指南。"
                    "下面仍展示检索到的候选片段，仅供核对，不作为回答依据。"
                ),
                used_citation_ids=[],
                insufficient_evidence=True,
            )
            return {
                "answer": answer,
                "citations": [],
                "trace": [
                    _trace(
                        "rag.answer",
                        "low_confidence",
                        "检索置信度低，拒答",
                        started,
                    )
                ],
            }

        context_chars: int | None = None
        if self.deps.settings.is_mock:
            answer = mock_answer(chunks)
            status = "mock"
        else:
            context_result = compress_context(chunks)
            context = context_result.output if context_result.ok else ""
            context_chars = len(context)
            query = state.get("query") or state.get("rewritten_query") or ""
            history_context = state.get("history_context") or ""
            try:
                composed = compose_answer(
                    self.deps, query, context, patient_context, history_context
                )
            except (LLMUnavailableError, PromptBudgetError) as exc:
                logger.warning("指南回答生成失败，退回检索摘录：%s", exc)
                composed = None
            if composed is not None and composed.ok:
                answer = composed.output
                status = "ok"
            else:
                if composed is not None:
                    logger.warning(
                        "指南回答生成失败，退回检索摘录：%s", composed.message
                    )
                answer = extractive_answer(chunks, "模型回答失败")
                status = "fallback"

        used_ids = list(dict.fromkeys(answer.used_citation_ids or []))
        if not used_ids:
            used_ids = [
                int(value)
                for value in re.findall(r"\[(\d+)\]", answer.answer)
                if 1 <= int(value) <= len(chunks)
            ]
        used_ids = [value for value in used_ids if 1 <= value <= len(chunks)]

        citation_result = build_citations(chunks, used_ids)
        citations = citation_result.output if citation_result.ok else []
        detail = f"引用 {len(used_ids)} 个片段"
        if patient_context:
            detail += "；含患者背景"
        if context_chars is not None:
            raw_chars = sum(len(chunk.text) for chunk in chunks)
            detail += f"；上下文 {context_chars}/{raw_chars} 字符"
        return {
            "answer": answer.model_copy(update={"used_citation_ids": used_ids}),
            "citations": citations,
            "trace": [_trace("rag.answer", status, detail, started)],
        }
