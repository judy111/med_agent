from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from med_agent.agents.contracts import (
    AgentResult,
    AgentTask,
    RiskLevel,
    ToolResult,
    ToolSpec,
    ToolStatus,
)
from med_agent.agents.coordinators import (
    ExtractionCoordinator,
    IntakeCoordinator,
    VerificationCoordinator,
)
from med_agent.agents.deps import AgentDeps
from med_agent.agents.policy import SupervisorPolicy
from med_agent.agents.rag_coordinator import GuidelineQACoordinator
from med_agent.agents.rag_tools import RagDeps
from med_agent.agents.registry import DEFAULT_REGISTRY, ToolRegistry
from med_agent.agents.supervisor import CaseSupervisor
from med_agent.agents.tools import invoke
from med_agent.config import get_settings
from med_agent.llm import LLMUnavailableError, PromptBudgetError
from med_agent.rag.retriever import RetrievalResult, get_retriever
from med_agent.schemas.dialogue import parse_dialogue
from med_agent.schemas.emr import EMRExtraction
from med_agent.schemas.memory import PatientMemory
from med_agent.schemas.rag import GuidelineChunk, RAGAnswer
from med_agent.schemas.validation import FieldDiff, ValidationReport


def _noop(*_args, **_kwargs):
    return None


def _fake_deps(**overrides) -> AgentDeps:
    base = AgentDeps(
        settings=get_settings(),
        extract_emr=lambda dialogue, memory: EMRExtraction(),
        extract_targeted=_noop,
        prepare_dialogue_for_extraction=_noop,
        get_rule_validator=lambda: None,
        get_drug_interaction_tool=lambda: None,
        get_icd10_tool=lambda: None,
        get_memory_store=lambda: None,
        get_review_queue=lambda: None,
        structured_call=_noop,
        render_emr=lambda extraction: "",
        select_context=_noop,
        merge_section=_noop,
        section_for_field=lambda field: None,
        current_section_payload=lambda extraction, section: {},
        select_validation_dialogue=_noop,
    )
    return replace(base, **overrides)


def _chunk(chunk_id: str = "c1") -> GuidelineChunk:
    return GuidelineChunk(
        chunk_id=chunk_id,
        text="一般高血压患者诊室血压目标 <140/90 mmHg。",
        guideline="高血压防治指南",
        guideline_family="高血压",
        year=2024,
        section="降压目标",
        page="42",
        source_url="https://example.com",
    )


def _rag_deps(**overrides) -> RagDeps:
    base = RagDeps(
        settings=get_settings(),
        plain_text_call=lambda *_args, **_kwargs: "改写后的查询",
        structured_call=lambda *_args, **_kwargs: RAGAnswer(
            answer="目标 <140/90 mmHg [1]",
            used_citation_ids=[1],
            insufficient_evidence=False,
        ),
        get_retriever=get_retriever,
    )
    return replace(base, **overrides)


def test_registry_declares_core_tools():
    names = set(DEFAULT_REGISTRY.names())
    assert {
        "extract.dialogue",
        "extract.targeted",
        "validate.rules",
        "tool.icd10",
        "tool.drug_interactions",
        "verify.claims",
        "query.rewrite",
        "retrieve.guidelines",
        "answer.compose",
        "citations.build",
    } <= names
    assert DEFAULT_REGISTRY.require("validate.rules").risk == RiskLevel.HIGH


def test_registry_rejects_duplicate_and_missing():
    registry = ToolRegistry()
    spec = ToolSpec(name="demo", kind="deterministic")
    registry.register(spec)
    with pytest.raises(ValueError):
        registry.register(spec)
    with pytest.raises(KeyError):
        registry.require("missing")


def test_tool_status_semantics():
    assert ToolResult(status=ToolStatus.OK).ok
    assert ToolResult(status=ToolStatus.EMPTY).ok
    assert not ToolResult(status=ToolStatus.ERROR).ok
    assert not ToolResult(status=ToolStatus.ESCALATE).ok


def test_invoke_converts_exception_to_status():
    def boom():
        raise RuntimeError("工具坏了")

    result = invoke("boom", boom)
    assert result.status == ToolStatus.ERROR
    assert "RuntimeError" in result.message


def test_invoke_preserves_api_level_errors():
    with pytest.raises(LLMUnavailableError):
        invoke("llm", lambda: (_ for _ in ()).throw(LLMUnavailableError("no key")))
    with pytest.raises(PromptBudgetError):
        invoke("budget", lambda: (_ for _ in ()).throw(PromptBudgetError("too long")))


def test_agent_contract_round_trip():
    task = AgentTask(task_id="t1", case_id="c1", capability="extract.dialogue")
    result = AgentResult(
        task_id=task.task_id,
        capability=task.capability,
        status=ToolStatus.OK,
        output={"ok": True},
    )
    assert result.ok
    assert result.task_id == "t1"


def test_supervisor_vetoes_high_risk_even_if_recommended_pass():
    report = ValidationReport(
        recommended_action="pass",
        high_risk_unsupported=True,
        high_risk_fields=["past_history.medications[0].dose"],
    )
    supervisor = CaseSupervisor(get_settings())
    decision = supervisor.next_after_validation(report, 0)
    assert decision.stage == "human_review"
    assert decision.risk_veto is True


def test_supervisor_bounds_reextract_fields_and_rounds():
    settings = get_settings()
    diffs = [
        FieldDiff(
            field=f"present_illness.field{item}",
            status="unsupported",
            severity="major",
            type="unsupported_claim",
            reason="test",
            suggested_action="re_extract",
        )
        for item in range(settings.max_reextract_fields + 1)
    ]
    too_many = ValidationReport(recommended_action="re_extract", diffs=diffs)
    policy = SupervisorPolicy(settings)
    decision = policy.decide_after_validation(too_many, 0)
    assert decision.stage == "human_review"
    assert decision.reason == "too_many_reextract_fields"

    one_diff = ValidationReport(recommended_action="re_extract", diffs=diffs[:1])
    assert policy.decide_after_validation(one_diff, 0).stage == "re_extract"
    assert policy.decide_after_validation(one_diff, 1).stage == "human_review"


def test_verification_coordinator_keeps_rules_when_llm_unavailable():
    deps = _fake_deps(
        settings=SimpleNamespace(
            is_mock=False,
            validator_max_context_chars=16_000,
            validator_max_context_turns=40,
            provider_label="fake",
            llm_model="fake",
        ),
        structured_call=lambda *_args, **_kwargs: (_ for _ in ()).throw(
            LLMUnavailableError("no key")
        ),
    )
    state = {
        "dialogue": parse_dialogue("患者：我最近胸闷。"),
        "extraction": EMRExtraction(),
        "record_markdown": "record",
        "validation": ValidationReport(),
        "memory_context": "",
    }
    patch = VerificationCoordinator(deps).validate_llm(state)
    assert patch["trace"][0]["status"] == "error"
    assert any(
        issue.type == "validator_unavailable" for issue in patch["validation"].issues
    )


def test_extraction_coordinator_calls_injected_tool():
    extraction = EMRExtraction.model_validate(
        {"past_history": {"medications": [{"name": "阿司匹林"}]}}
    )
    deps = _fake_deps(extract_emr=lambda dialogue, memory: extraction)
    patch = ExtractionCoordinator(deps).run(
        parse_dialogue("患者：我每天吃阿司匹林。"),
        "（无）",
    )
    assert patch["extraction"] is extraction
    assert patch["model_label"] == "mock-rule-based"
    assert patch["trace"][0]["node"] == "emr.extract"
    assert "1 条用药" in patch["trace"][0]["detail"]


def test_intake_recall_separates_full_and_prompt_views():
    full = PatientMemory(
        scope_id="patient-a",
        allergies=["青霉素"],
        diagnoses=[f"诊断{i}" for i in range(25)],
    )
    prompt = full.model_copy(update={"diagnoses": full.diagnoses[-20:]})

    class Store:
        def recall_views(self, scope_id, *, query=None):
            return full, prompt

    deps = _fake_deps(get_memory_store=lambda: Store())
    patch = IntakeCoordinator(deps).recall_memory("patient-a", "本次对话")

    # 规则校验拿全量，prompt 只拿相关性视图。
    assert len(patch["memory"].diagnoses) == 25
    assert "诊断0" in patch["memory"].diagnoses
    assert "诊断0" not in patch["memory_context"]
    assert "诊断24" in patch["memory_context"]
    assert "另有" not in patch["memory_context"]
    assert "prompt 注入" in patch["trace"][0]["detail"]


def test_intake_recall_supports_store_without_views():
    full = PatientMemory(scope_id="patient-a", diagnoses=["高血压"])
    prompt = PatientMemory(scope_id="patient-a", diagnoses=["高血压"])

    class Store:
        def recall(self, scope_id, *, query=None):
            return full if query is None else prompt

    deps = _fake_deps(get_memory_store=lambda: Store())
    patch = IntakeCoordinator(deps).recall_memory("patient-a", "本次对话")
    assert patch["memory"].diagnoses == ["高血压"]
    assert "高血压" in patch["memory_context"]


def test_rag_coordinator_rewrite_falls_back_on_tool_failure():
    for error in (RuntimeError("模型不可用"), LLMUnavailableError("no key")):
        deps = _rag_deps(
            settings=SimpleNamespace(is_mock=False, llm_model="fake"),
            plain_text_call=lambda *_args, _error=error, **_kwargs: (_ for _ in ()).throw(
                _error
            ),
        )
        result = GuidelineQACoordinator(deps).rewrite("高血压目标？")
        assert result["rewritten_query"] == "高血压目标？"
        assert "查询改写失败" in result["trace"][0]["detail"]


def test_rag_coordinator_refuses_low_confidence():
    coordinator = GuidelineQACoordinator(_rag_deps())
    result = coordinator.answer(
        {"chunks": [_chunk()], "low_retrieval_confidence": True}
    )
    assert result["answer"].insufficient_evidence is True
    assert result["citations"] == []


def test_rag_coordinator_mock_answer_builds_citations():
    coordinator = GuidelineQACoordinator(_rag_deps())
    result = coordinator.answer({"chunks": [_chunk()]})
    assert result["answer"].answer
    assert result["answer"].insufficient_evidence is False
    assert result["citations"]
    assert result["citations"][0].chunk_id == "c1"


def test_rag_coordinator_falls_back_when_compose_fails():
    for error in (RuntimeError("作答失败"), PromptBudgetError("too long")):
        deps = _rag_deps(
            settings=SimpleNamespace(is_mock=False, llm_model="fake"),
            structured_call=lambda *_args, _error=error, **_kwargs: (
                _ for _ in ()
            ).throw(_error),
        )
        result = GuidelineQACoordinator(deps).answer(
            {"chunks": [_chunk()], "query": "高血压目标？"}
        )
        assert "模型回答失败" in result["answer"].answer
        assert result["citations"]


def test_rag_coordinator_retrieves_from_local_index():
    result = GuidelineQACoordinator(_rag_deps()).retrieve(
        "一般高血压患者的降压目标是多少？",
        top_k=4,
        latest_only=True,
    )
    assert result["chunks"]
    assert result["trace"][0]["node"] == "rag.retrieve"


def test_rag_coordinator_rewrite_prompt_contains_patient_context():
    captured: dict[str, str] = {}

    def fake_plain(system_prompt, user_prompt, **_kwargs):
        captured["user"] = user_prompt
        return "改写结果"

    deps = _rag_deps(
        settings=SimpleNamespace(is_mock=False, llm_model="fake"),
        plain_text_call=fake_plain,
    )
    result = GuidelineQACoordinator(deps).rewrite("目标是多少？", "诊断：高血压")
    assert "患者背景" in captured["user"]
    assert "高血压" in captured["user"]
    assert captured["user"].count("医生问题") == 1
    assert result["rewritten_query"] == "改写结果"


def test_rag_coordinator_retrieve_uses_patient_context():
    captured: dict[str, str] = {}

    class FakeRetriever:
        def retrieve(self, query, top_k=6, *, latest_only=True):
            captured["query"] = query
            return RetrievalResult(
                chunks=[_chunk()],
                confidence=0.8,
                method="bm25",
                low_confidence=False,
                latest_only=latest_only,
                version_filtered=0,
                bm25_top=4.0,
                dense_top=0.0,
            )

    deps = _rag_deps(get_retriever=lambda: FakeRetriever())
    result = GuidelineQACoordinator(deps).retrieve(
        "目标是多少",
        3,
        True,
        patient_context="诊断：高血压；用药：阿司匹林",
    )
    assert "高血压" in captured["query"]
    assert "阿司匹林" in captured["query"]
    assert result["chunks"]


def test_rag_coordinator_prompt_contains_patient_context():
    captured: dict[str, str] = {}

    def fake_structured(schema, system_prompt, user_prompt):
        captured["system"] = system_prompt
        captured["user"] = user_prompt
        return RAGAnswer(
            answer="目标 <140/90 mmHg [1]",
            used_citation_ids=[1],
            insufficient_evidence=False,
        )

    deps = _rag_deps(
        settings=SimpleNamespace(is_mock=False, llm_model="fake"),
        structured_call=fake_structured,
    )
    result = GuidelineQACoordinator(deps).answer(
        {
            "chunks": [_chunk()],
            "query": "目标是多少？",
            "patient_context": "诊断：高血压；过敏：青霉素",
        }
    )
    assert "患者背景" in captured["user"]
    assert "高血压" in captured["user"]
    assert "不是指南证据" in captured["system"]
    assert result["citations"]
