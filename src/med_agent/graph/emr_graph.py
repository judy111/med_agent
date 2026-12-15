"""带条件分支的病历生成状态机。

分层结构：
- L0 CaseSupervisor：确定性阶段路由 + 风险否决；
- L1 Coordinators：Intake / Extraction / Terminology / Verification / Resolution / Finalization；
- L2 Tools：抽取、规则、ICD-10、药物相互作用、记忆、复核队列等原子能力。
"""

from __future__ import annotations

import operator
import time
from functools import lru_cache
from typing import Annotated, TypedDict
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from ..agents.coordinators import (
    ExtractionCoordinator,
    FinalizationCoordinator,
    IntakeCoordinator,
    ResolutionCoordinator,
    TerminologyCoordinator,
    VerificationCoordinator,
    trace_event,
)
from ..agents.deps import AgentDeps
from ..agents.supervisor import CaseSupervisor
from ..config import get_settings
from ..extraction import extract_emr, extract_targeted, prepare_dialogue_for_extraction
from ..llm import structured_call
from ..memory import get_memory_store
from ..rag.retriever import get_retriever
from ..reextract import (
    current_section_payload,
    merge_section,
    section_for_field,
    select_context,
)
from ..review import get_review_queue
from ..schemas.dialogue import Dialogue
from ..schemas.emr import EMRExtraction
from ..schemas.memory import PatientMemory
from ..schemas.validation import ValidationReport
from ..templates import render_emr
from ..tools.drug_interactions import get_drug_interaction_tool
from ..tools.icd10 import get_icd10_tool
from ..validation.context import select_validation_dialogue
from ..validation.engine import get_rule_validator


class EMRState(TypedDict, total=False):
    dialogue_raw: str
    patient_id: str | None
    case_id: str
    dialogue: Dialogue
    memory: PatientMemory | None
    memory_context: str
    extraction: EMRExtraction
    term_mappings: list[dict]
    drug_interaction_findings: list[dict]
    validation: ValidationReport
    record_markdown: str
    reextract_round: int
    reextract_failed: bool
    reextract_fields: list[str]
    reextract_context_info: list[dict]
    branch: str
    finalized: bool
    human_review_required: bool
    review_reason: str | None
    review_item_id: str | None
    memory_write: dict | None
    prompt_version: str
    model_label: str
    review_decision: str | None
    tool_events: Annotated[list[dict], operator.add]
    trace: Annotated[list[dict], operator.add]


def _build_deps() -> AgentDeps:
    """每次节点执行时构造依赖，保证 monkeypatch 接缝仍然生效。"""
    return AgentDeps(
        settings=get_settings(),
        extract_emr=extract_emr,
        extract_targeted=extract_targeted,
        prepare_dialogue_for_extraction=prepare_dialogue_for_extraction,
        get_rule_validator=get_rule_validator,
        get_drug_interaction_tool=get_drug_interaction_tool,
        get_icd10_tool=get_icd10_tool,
        get_memory_store=get_memory_store,
        get_review_queue=get_review_queue,
        structured_call=structured_call,
        render_emr=render_emr,
        select_context=select_context,
        merge_section=merge_section,
        section_for_field=section_for_field,
        current_section_payload=current_section_payload,
        select_validation_dialogue=select_validation_dialogue,
        get_retriever=get_retriever,
    )


def _preprocess_node(state: EMRState) -> dict:
    coordinator = IntakeCoordinator(_build_deps())
    return coordinator.preprocess(
        state.get("dialogue_raw", ""),
        state.get("patient_id"),
        state.get("case_id"),
    )


def _memory_recall_node(state: EMRState) -> dict:
    coordinator = IntakeCoordinator(_build_deps())
    return coordinator.recall_memory(
        state.get("patient_id"),
        state.get("dialogue_raw", ""),
    )


def _extract_node(state: EMRState) -> dict:
    coordinator = ExtractionCoordinator(_build_deps())
    return coordinator.run(state["dialogue"], state.get("memory_context", ""))


def _normalize_terms_node(state: EMRState) -> dict:
    coordinator = TerminologyCoordinator(_build_deps())
    return coordinator.run(state["extraction"])


def _build_draft_node(state: EMRState) -> dict:
    coordinator = FinalizationCoordinator(_build_deps())
    return coordinator.render(state["extraction"])


def _validate_rules_node(state: EMRState) -> dict:
    coordinator = VerificationCoordinator(_build_deps())
    return coordinator.validate_rules(
        state["dialogue"],
        state["extraction"],
        state["record_markdown"],
        state.get("memory"),
    )


def _validate_llm_node(state: EMRState) -> dict:
    coordinator = VerificationCoordinator(_build_deps())
    return coordinator.validate_llm(state)


def _route_after_validation(state: EMRState) -> str:
    decision = CaseSupervisor(get_settings()).next_after_validation(
        state["validation"],
        state.get("reextract_round", 0),
    )
    return decision.stage


def _targeted_reextract_node(state: EMRState) -> dict:
    coordinator = ResolutionCoordinator(_build_deps())
    return coordinator.run(state)


def _route_after_reextract(state: EMRState) -> str:
    decision = CaseSupervisor(get_settings()).next_after_reextract(
        bool(state.get("reextract_failed"))
    )
    return decision.stage


def _fill_template_node(state: EMRState) -> dict:
    coordinator = FinalizationCoordinator(_build_deps())
    return coordinator.render(state["extraction"], finalize=True)


def _memory_writeback_node(state: EMRState) -> dict:
    coordinator = FinalizationCoordinator(_build_deps())
    return coordinator.writeback(
        state.get("patient_id"),
        state["extraction"],
        state.get("case_id"),
        bool(state.get("finalized")),
    )


def _human_review_node(state: EMRState) -> dict:
    coordinator = FinalizationCoordinator(_build_deps())
    return coordinator.human_review(state)


@lru_cache(maxsize=1)
def get_checkpointer():
    """按配置返回 checkpointer：Postgres 持久化，否则进程内内存 saver。"""
    settings = get_settings()
    if settings.session_backend == "postgres":
        return _build_postgres_checkpointer(settings)
    return InMemorySaver()


def _build_postgres_checkpointer(settings):
    dsn = settings.session_db_url or settings.memory_db_url
    if not dsn:
        raise ValueError(
            "SESSION_BACKEND=postgres 需要配置 SESSION_DB_URL 或 MEMORY_DB_URL"
        )
    try:
        import psycopg
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg.rows import dict_row
    except ImportError as exc:  # pragma: no cover - 依赖可选包
        raise RuntimeError(
            "Postgres checkpointer 需要 langgraph-checkpoint-postgres 与 psycopg"
        ) from exc
    conn = psycopg.connect(
        dsn,
        autocommit=True,
        prepare_threshold=0,
        row_factory=dict_row,
    )
    saver = PostgresSaver(conn)
    if getattr(settings, "session_checkpointer_setup", False):
        saver.setup()
    return saver


def clear_graph_cache() -> None:
    cache_clear = getattr(get_checkpointer, "cache_clear", None)
    if cache_clear is not None:
        cache_clear()
    get_emr_graph.cache_clear()


def _await_review_node(state: EMRState) -> dict:
    """挂起等待人工复核；恢复时读取复核队列中的审核后结果。"""
    started = time.perf_counter()
    item_id = state.get("review_item_id")
    resume_value = interrupt(
        {
            "type": "review_required",
            "review_item_id": item_id,
            "reason": state.get("review_reason"),
        }
    )
    decision: str | None = None
    if isinstance(resume_value, dict):
        decision = resume_value.get("decision")
    elif isinstance(resume_value, str):
        decision = resume_value

    queue = get_review_queue()
    item = queue.get(item_id) if item_id else None
    if item is not None and item.status in {"approved", "rejected"}:
        decision = item.status
    if decision not in {"approved", "rejected"}:
        raise ValueError(f"无效的复核结论：{decision!r}")

    if decision == "approved":
        extraction = state["extraction"]
        record = state.get("record_markdown") or ""
        if item is not None and item.extraction:
            extraction = EMRExtraction.model_validate(item.extraction)
            if item.record_markdown:
                record = item.record_markdown
        if not record:
            record = render_emr(extraction)
        return {
            "extraction": extraction,
            "record_markdown": record,
            "finalized": True,
            "human_review_required": False,
            "review_decision": "approved",
            "branch": "human_review_approved",
            "trace": [
                trace_event(
                    "emr.review_resume",
                    "approved",
                    "医生批准复核，使用审核后的抽取结果定稿",
                    started,
                )
            ],
        }
    return {
        "finalized": False,
        "human_review_required": False,
        "review_decision": "rejected",
        "branch": "human_review_rejected",
        "trace": [
            trace_event(
                "emr.review_resume",
                "rejected",
                "医生驳回复核，不写入患者记忆",
                started,
            )
        ],
    }


def _route_after_review(state: EMRState) -> str:
    if state.get("review_decision") == "approved":
        return "approved"
    return "rejected"


@lru_cache(maxsize=1)
def get_emr_graph():
    builder = StateGraph(EMRState)
    builder.add_node("preprocess", _preprocess_node)
    builder.add_node("memory_recall", _memory_recall_node)
    builder.add_node("extract", _extract_node)
    builder.add_node("normalize_terms", _normalize_terms_node)
    builder.add_node("build_draft", _build_draft_node)
    builder.add_node("validate_rules", _validate_rules_node)
    builder.add_node("validate_llm", _validate_llm_node)
    builder.add_node("targeted_reextract", _targeted_reextract_node)
    builder.add_node("fill_template", _fill_template_node)
    builder.add_node("memory_writeback", _memory_writeback_node)
    builder.add_node("human_review", _human_review_node)
    builder.add_node("await_review", _await_review_node)

    builder.add_edge(START, "preprocess")
    builder.add_edge("preprocess", "memory_recall")
    builder.add_edge("memory_recall", "extract")
    builder.add_edge("extract", "normalize_terms")
    builder.add_edge("normalize_terms", "build_draft")
    builder.add_edge("build_draft", "validate_rules")
    builder.add_edge("validate_rules", "validate_llm")
    builder.add_conditional_edges(
        "validate_llm",
        _route_after_validation,
        {
            "pass": "fill_template",
            "re_extract": "targeted_reextract",
            "human_review": "human_review",
        },
    )
    builder.add_conditional_edges(
        "targeted_reextract",
        _route_after_reextract,
        {
            "retry": "normalize_terms",
            "human_review": "human_review",
        },
    )
    builder.add_edge("fill_template", "memory_writeback")
    builder.add_edge("memory_writeback", END)
    builder.add_edge("human_review", "await_review")
    builder.add_conditional_edges(
        "await_review",
        _route_after_review,
        {
            "approved": "memory_writeback",
            "rejected": END,
        },
    )
    return builder.compile(checkpointer=get_checkpointer())


def resume_emr_graph(
    session_id: str,
    *,
    decision: str,
    actor: str = "doctor",
) -> EMRState:
    """从人工复核挂起点恢复图；线程 ID 即会话 ID。"""
    return get_emr_graph().invoke(
        Command(resume={"decision": decision, "actor": actor}),
        config={"configurable": {"thread_id": session_id}},
    )


def run_emr_graph(
    raw_text: str,
    *,
    patient_id: str | None = None,
    case_id: str | None = None,
) -> EMRState:
    case_id = case_id or uuid4().hex
    return get_emr_graph().invoke(
        {
            "dialogue_raw": raw_text,
            "patient_id": patient_id,
            "case_id": case_id,
        },
        config={"configurable": {"thread_id": case_id}},
    )
