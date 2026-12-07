"""L2 原子工具。

工具只执行单一能力，不决定下一步。LLM 工具也遵循固定流程，
不提供工具选择权；自治权保留在 L1 协调层。
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from ..llm import LLMUnavailableError, PromptBudgetError
from ..metrics import (
    MEMORY_CONFLICTS_TOTAL,
    MEMORY_RECALL_LATENCY_MS,
    MEMORY_RECALL_TOTAL,
    MEMORY_WRITE_LATENCY_MS,
    MEMORY_WRITE_TOTAL,
)
from ..review_evidence import collect_review_evidence
from .contracts import (
    AgentMetrics,
    RiskLevel,
    ToolResult,
    ToolSpec,
    ToolStatus,
    elapsed_ms,
)
from .deps import AgentDeps
from .registry import register_tool


def _is_empty(output: Any) -> bool:
    if output is None:
        return True
    if isinstance(output, (str, list, tuple, set, dict)):
        return len(output) == 0
    return False


def invoke(
    name: str,
    action: Callable[[], Any],
    *,
    estimated_tokens: int = 0,
    model: str | None = None,
) -> ToolResult:
    """执行一个工具动作，并把异常收敛成状态码。"""
    started = time.perf_counter()
    try:
        output = action()
    except TimeoutError as exc:
        return ToolResult(
            status=ToolStatus.TIMEOUT,
            message=str(exc) or "工具超时",
            metrics=AgentMetrics(duration_ms=elapsed_ms(started)),
        )
    except (LLMUnavailableError, PromptBudgetError):
        # 这两类错误需要保留原始类型，让 API 映射为 503/413。
        raise
    except Exception as exc:  # noqa: BLE001 - 工具失败必须进入状态机
        return ToolResult(
            status=ToolStatus.ERROR,
            message=f"{type(exc).__name__}: {exc}",
            metrics=AgentMetrics(duration_ms=elapsed_ms(started)),
        )
    return ToolResult(
        status=ToolStatus.EMPTY if _is_empty(output) else ToolStatus.OK,
        output=output,
        metrics=AgentMetrics(
            duration_ms=elapsed_ms(started),
            estimated_tokens=estimated_tokens,
            model=model,
        ),
    )


def prepare_extraction_context(deps: AgentDeps, dialogue: Any) -> ToolResult:
    return invoke(
        "context.prepare_extraction",
        lambda: deps.prepare_dialogue_for_extraction(dialogue),
    )


def extract_dialogue(
    deps: AgentDeps,
    dialogue: Any,
    memory_context: str,
) -> ToolResult:
    return invoke(
        "extract.dialogue",
        lambda: deps.extract_emr(dialogue, memory_context),
        model=deps.settings.llm_model,
    )


def extract_targeted(
    deps: AgentDeps,
    focus_section: str,
    context: str,
    current_section: dict,
    issues: list[str],
) -> ToolResult:
    return invoke(
        "extract.targeted",
        lambda: deps.extract_targeted(
            focus_section, context, current_section, issues
        ),
        model=deps.settings.llm_model,
    )


def validate_rules(
    deps: AgentDeps,
    dialogue: Any,
    extraction: Any,
    record: str,
    memory: Any,
) -> ToolResult:
    return invoke(
        "validate.rules",
        lambda: deps.get_rule_validator().validate(
            dialogue, extraction, record, memory=memory
        ),
    )


_DOMAIN_STATUS = {
    "ok": ToolStatus.OK,
    "empty": ToolStatus.EMPTY,
    "timeout": ToolStatus.TIMEOUT,
    "invalid_response": ToolStatus.INVALID,
    "error": ToolStatus.ERROR,
}


def _from_domain_result(result: Any) -> ToolResult:
    """把 tools/base.py 的 ToolResult 适配成分层架构的 ToolResult。"""
    return ToolResult(
        status=_DOMAIN_STATUS.get(str(result.status), ToolStatus.ERROR),
        output=result.data,
        message=result.message,
        metrics=AgentMetrics(duration_ms=float(result.latency_ms)),
    )


def check_drug_interactions(deps: AgentDeps, medications: Any) -> ToolResult:
    try:
        domain_result = deps.get_drug_interaction_tool().check(medications)
    except Exception as exc:  # noqa: BLE001 - 工具失败必须进入状态机
        return ToolResult(
            status=ToolStatus.ERROR,
            message=f"{type(exc).__name__}: {exc}",
        )
    return _from_domain_result(domain_result)


def map_icd10(deps: AgentDeps, terms: list[str]) -> ToolResult:
    try:
        domain_result = deps.get_icd10_tool().lookup(terms)
    except Exception as exc:  # noqa: BLE001
        return ToolResult(
            status=ToolStatus.ERROR,
            message=f"{type(exc).__name__}: {exc}",
        )
    return _from_domain_result(domain_result)


def verify_claims(
    deps: AgentDeps,
    schema: Any,
    system_prompt: str,
    user_prompt: str,
) -> ToolResult:
    return invoke(
        "verify.claims",
        lambda: deps.structured_call(schema, system_prompt, user_prompt),
        estimated_tokens=len(system_prompt) + len(user_prompt),
        model=deps.settings.llm_model,
    )


def render_record(deps: AgentDeps, extraction: Any) -> ToolResult:
    return invoke("record.render", lambda: deps.render_emr(extraction))


def _instrumented_recall(
    backend: str,
    action: Callable[[], Any],
) -> ToolResult:
    started = time.perf_counter()
    try:
        result = invoke("memory.recall", action)
    except Exception:
        MEMORY_RECALL_TOTAL.inc({"backend": backend, "outcome": "error"})
        raise
    finally:
        MEMORY_RECALL_LATENCY_MS.observe(
            (time.perf_counter() - started) * 1000,
            {"backend": backend},
        )
    MEMORY_RECALL_TOTAL.inc(
        {"backend": backend, "outcome": "ok" if result.ok else "error"}
    )
    return result


def recall_memory(
    deps: AgentDeps,
    patient_id: str,
    query: str | None = None,
) -> ToolResult:
    return _instrumented_recall(
        deps.settings.memory_backend,
        lambda: deps.get_memory_store().recall(patient_id, query=query),
    )


def recall_memory_views(
    deps: AgentDeps,
    patient_id: str,
    query: str | None = None,
) -> ToolResult:
    """一次召回同时返回全量记忆和 prompt 视图。"""

    def action():
        store = deps.get_memory_store()
        views = getattr(store, "recall_views", None)
        if callable(views):
            return views(patient_id, query=query)
        # 兼容没有 recall_views 的测试假实现。
        full = store.recall(patient_id)
        prompt = store.recall(patient_id, query=query) if query else full
        return full, prompt

    return _instrumented_recall(deps.settings.memory_backend, action)


def write_memory(
    deps: AgentDeps,
    patient_id: str,
    extraction: Any,
    case_id: str | None,
) -> ToolResult:
    backend = deps.settings.memory_backend
    started = time.perf_counter()
    try:
        result = invoke(
            "memory.write",
            lambda: deps.get_memory_store().write(patient_id, extraction, case_id),
        )
    except Exception:
        MEMORY_WRITE_TOTAL.inc({"backend": backend, "outcome": "error"})
        raise
    finally:
        MEMORY_WRITE_LATENCY_MS.observe(
            (time.perf_counter() - started) * 1000,
            {"backend": backend},
        )
    MEMORY_WRITE_TOTAL.inc(
        {"backend": backend, "outcome": "ok" if result.ok else "error"}
    )
    conflicts = getattr(result.output, "conflicts", None) or []
    if conflicts:
        MEMORY_CONFLICTS_TOTAL.inc({"action": "created"}, len(conflicts))
    return result


def review_evidence(
    deps: AgentDeps,
    extraction: Any,
    report: Any,
) -> ToolResult:
    return invoke(
        "review.evidence",
        lambda: collect_review_evidence(
            extraction,
            report,
            retriever_factory=deps.get_retriever,
        ),
    )


def enqueue_review(
    deps: AgentDeps,
    *,
    reason: str,
    record_markdown: str,
    extraction: dict,
    diffs: list,
    high_risk_fields: list[str],
    patient_scope: str | None,
    case_id: str | None,
    guideline_evidence: Any = None,
) -> ToolResult:
    return invoke(
        "review.enqueue",
        lambda: deps.get_review_queue().enqueue(
            reason=reason,
            record_markdown=record_markdown,
            extraction=extraction,
            diffs=diffs,
            high_risk_fields=high_risk_fields,
            patient_scope=patient_scope,
            case_id=case_id,
            guideline_evidence=guideline_evidence,
        ),
    )


def select_context(
    deps: AgentDeps,
    dialogue: Any,
    extraction: Any,
    fields: list[str],
) -> ToolResult:
    return invoke(
        "context.select",
        lambda: deps.select_context(dialogue, extraction, fields),
    )


def merge_section(
    deps: AgentDeps,
    original: Any,
    candidate: Any,
    section: str,
) -> ToolResult:
    return invoke(
        "section.merge",
        lambda: deps.merge_section(original, candidate, section),
    )


# ---------------------------------------------------------------------------
# 能力注册（供协调层/测试查询，不参与实际路由）
# ---------------------------------------------------------------------------

register_tool(ToolSpec(name="context.prepare_extraction", kind="deterministic"))
register_tool(
    ToolSpec(
        name="extract.dialogue",
        kind="llm",
        risk=RiskLevel.MEDIUM,
        max_prompt_tokens=24_000,
    )
)
register_tool(
    ToolSpec(
        name="extract.targeted",
        kind="llm",
        risk=RiskLevel.MEDIUM,
        max_prompt_tokens=8_000,
    )
)
register_tool(ToolSpec(name="validate.rules", kind="deterministic", risk=RiskLevel.HIGH))
register_tool(
    ToolSpec(name="tool.drug_interactions", kind="external", risk=RiskLevel.HIGH)
)
register_tool(ToolSpec(name="tool.icd10", kind="external", risk=RiskLevel.LOW))
register_tool(
    ToolSpec(
        name="verify.claims",
        kind="llm",
        risk=RiskLevel.HIGH,
        max_prompt_tokens=16_000,
    )
)
register_tool(ToolSpec(name="record.render", kind="deterministic"))
register_tool(ToolSpec(name="memory.recall", kind="external", risk=RiskLevel.MEDIUM))
register_tool(ToolSpec(name="memory.write", kind="external", risk=RiskLevel.MEDIUM))
register_tool(ToolSpec(name="review.enqueue", kind="external", risk=RiskLevel.HIGH))
register_tool(ToolSpec(name="review.evidence", kind="deterministic"))
register_tool(ToolSpec(name="context.select", kind="deterministic"))
register_tool(ToolSpec(name="section.merge", kind="deterministic"))
