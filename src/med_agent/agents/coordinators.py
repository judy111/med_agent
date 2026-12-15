"""L1 阶段协调器。

协调器拥有阶段内的任务分解、工具编排、结果合并与局部降级；
它不决定病例的下一阶段，那是 L0 的职责。
"""

from __future__ import annotations

import logging
import time
from typing import Any
from uuid import uuid4

from ..llm import LLMUnavailableError, PromptBudgetError
from ..prompts import (
    EXTRACTION_PROMPT_VERSION,
    VALIDATOR_SYSTEM_PROMPT,
    VALIDATOR_USER_TEMPLATE,
)
from ..reextract import SECTION_LABELS
from ..schemas.dialogue import Dialogue, parse_dialogue
from ..schemas.emr import EMRExtraction
from ..schemas.memory import PatientMemory
from ..schemas.review import ReviewEvidence
from ..schemas.tools import DrugInteractionFinding, TermMapping
from ..schemas.validation import (
    LLMValidationResult,
    ValidationIssue,
    ValidationReport,
)
from ..validation.engine import merge_llm_validation
from . import tools
from .contracts import ToolResult, ToolStatus, elapsed_ms
from .deps import AgentDeps

logger = logging.getLogger(__name__)

_EVENT_STATUS = {ToolStatus.INVALID: "invalid_response"}


def tool_status_label(status: ToolStatus) -> str:
    """保持与 tools/base.py 既有事件状态字符串兼容。"""
    return _EVENT_STATUS.get(status, status.value)


def trace_event(node: str, status: str, detail: str, started: float) -> dict:
    return {
        "node": node,
        "status": status,
        "detail": detail,
        "duration_ms": elapsed_ms(started),
    }


class IntakeCoordinator:
    """对话分段、患者 scope 召回。"""

    def __init__(self, deps: AgentDeps):
        self.deps = deps

    def preprocess(
        self,
        raw_text: str,
        patient_id: str | None,
        case_id: str | None,
    ) -> dict:
        started = time.perf_counter()
        settings = self.deps.settings
        if len(raw_text) > settings.max_dialogue_chars:
            raise ValueError(
                f"对话过长（{len(raw_text)} 字符），请拆分为不超过 "
                f"{settings.max_dialogue_chars} 字符的片段。"
            )
        patient_id = (patient_id or "").strip() or None
        case_id = case_id or uuid4().hex
        dialogue = parse_dialogue(raw_text)
        return {
            "dialogue": dialogue,
            "patient_id": patient_id,
            "case_id": case_id,
            "trace": [
                trace_event(
                    "emr.preprocess",
                    "ok" if dialogue.turns else "empty",
                    f"解析 {len(dialogue.turns)} 轮对话；scope={'有' if patient_id else '无'}",
                    started,
                )
            ],
        }

    def recall_memory(
        self,
        patient_id: str | None,
        query: str | None = None,
    ) -> dict:
        started = time.perf_counter()
        settings = self.deps.settings
        if not settings.memory_enabled:
            return {
                "memory": None,
                "memory_context": "（患者记忆功能已关闭）",
                "trace": [
                    trace_event("emr.memory_recall", "skipped", "记忆功能关闭", started)
                ],
            }
        if not patient_id:
            return {
                "memory": None,
                "memory_context": "（无患者 scope，未召回历史约束）",
                "trace": [
                    trace_event(
                        "emr.memory_recall", "skipped", "未提供 patient_id", started
                    )
                ],
            }

        result = tools.recall_memory_views(self.deps, patient_id, query)
        memory = PatientMemory(scope_id=patient_id)
        prompt_memory = memory
        if (
            result.ok
            and isinstance(result.output, tuple)
            and len(result.output) == 2
        ):
            full, prompt_view = result.output
            if isinstance(full, PatientMemory):
                memory = full
            prompt_memory = memory
            if isinstance(prompt_view, PatientMemory):
                prompt_memory = prompt_view
        else:
            logger.warning("患者记忆召回失败，使用空记忆：%s", result.message)

        detail = (
            f"召回诊断 {len(memory.diagnoses)} / 过敏 {len(memory.allergies)} / "
            f"用药 {len(memory.medications)}"
        )
        if (
            len(prompt_memory.diagnoses) != len(memory.diagnoses)
            or len(prompt_memory.medications) != len(memory.medications)
        ):
            detail += (
                f"；prompt 注入诊断 {len(prompt_memory.diagnoses)} / "
                f"用药 {len(prompt_memory.medications)}"
            )
        return {
            "memory": memory,
            "memory_context": prompt_memory.to_prompt(
                max_items=settings.memory_prompt_max_items
            ),
            "trace": [
                trace_event(
                    "emr.memory_recall",
                    "hit" if not memory.is_empty else "ok",
                    detail,
                    started,
                )
            ],
        }


class ExtractionCoordinator:
    """长对话上下文选择 + 抽取工具调用。"""

    def __init__(self, deps: AgentDeps):
        self.deps = deps

    def run(self, dialogue: Dialogue, memory_context: str) -> dict:
        started = time.perf_counter()
        settings = self.deps.settings
        prepared = None
        if not settings.is_mock:
            prepared_result = tools.prepare_extraction_context(self.deps, dialogue)
            if prepared_result.ok:
                prepared = prepared_result.output

        result = tools.extract_dialogue(self.deps, dialogue, memory_context)
        if not result.ok:
            raise RuntimeError(f"抽取工具失败：{result.message}")
        extraction: EMRExtraction = result.output

        detail = (
            f"抽取 {len(extraction.past_history.medications)} 条用药，"
            f"confidence 字段 {len(extraction.confidence)} 个"
        )
        if prepared is not None and prepared.compressed:
            detail += (
                f"；上下文压缩至 {len(prepared.turns)}/{prepared.total_turns} 轮"
                f"（{prepared.context_chars}/{prepared.dialogue_chars} 字符）"
            )
        return {
            "extraction": extraction,
            "model_label": (
                "mock-rule-based"
                if settings.is_mock
                else f"{settings.provider_label} / {settings.llm_model}"
            ),
            "prompt_version": EXTRACTION_PROMPT_VERSION,
            "trace": [
                trace_event(
                    "emr.extract",
                    "mock" if settings.is_mock else "ok",
                    detail,
                    started,
                )
            ],
        }


class TerminologyCoordinator:
    """ICD-10 术语标准化，工具失败不阻断病历。"""

    def __init__(self, deps: AgentDeps):
        self.deps = deps

    def run(self, extraction: EMRExtraction) -> dict:
        started = time.perf_counter()
        terms = [
            condition.name
            for condition in extraction.past_history.conditions
            if condition.present and condition.name
        ]
        if not terms:
            event = {
                "tool": "icd10",
                "status": "empty",
                "message": "没有阳性诊断可编码",
                "latency_ms": 0.0,
            }
            return {
                "term_mappings": [],
                "tool_events": [event],
                "trace": [
                    trace_event("emr.normalize_terms", "empty", "无阳性诊断", started)
                ],
            }

        result = tools.map_icd10(self.deps, terms)
        raw = result.output
        status = tool_status_label(result.status)
        message = result.message
        latency_ms = result.metrics.duration_ms
        event = {
            "tool": "icd10",
            "status": status,
            "message": message,
            "latency_ms": latency_ms,
        }
        if status == "ok" and isinstance(raw, list):
            mappings = [
                item.model_dump(mode="json")
                if isinstance(item, TermMapping)
                else dict(item)
                for item in raw
            ]
        else:
            mappings = [
                TermMapping(
                    term=term,
                    status="needs_manual_coding",
                    note=f"ICD-10 工具不可用：{status} {message}".strip(),
                ).model_dump(mode="json")
                for term in terms
            ]
        manual = sum(
            1 for item in mappings if item.get("status") == "needs_manual_coding"
        )
        return {
            "term_mappings": mappings,
            "tool_events": [event],
            "trace": [
                trace_event(
                    "emr.normalize_terms",
                    status,
                    f"ICD-10 映射 {len(mappings) - manual} 条，待人工编码 {manual} 条",
                    started,
                )
            ],
        }


def _findings_to_issues(findings: list[DrugInteractionFinding]) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    for finding in findings:
        drugs = " + ".join(finding.drugs)
        issues.append(
            ValidationIssue(
                field="past_history.medications",
                severity=finding.severity,
                type="drug_interaction",
                message=f"药物相互作用（{drugs}）：{finding.mechanism}",
                suggestion=finding.recommendation or "请医生核对联合用药。",
                source="tool",
            )
        )
    return issues


def _rule_issue_summary(report: ValidationReport) -> str:
    if not report.issues:
        return "（无）"
    lines = []
    for issue in report.issues[:20]:
        line = f"- [{issue.severity}] {issue.field} ({issue.type})：{issue.message}"
        if issue.source_quote:
            line += f" | 原文：{issue.source_quote}"
        lines.append(line)
    return "\n".join(lines)


class VerificationCoordinator:
    """规则、工具与 LLM 语义校验的编排与合并。"""

    def __init__(self, deps: AgentDeps):
        self.deps = deps

    def validate_rules(
        self,
        dialogue: Dialogue,
        extraction: EMRExtraction,
        record: str,
        memory: PatientMemory | None,
    ) -> dict:
        started = time.perf_counter()
        rule_result = tools.validate_rules(
            self.deps, dialogue, extraction, record, memory
        )
        if not rule_result.ok or not isinstance(rule_result.output, ValidationReport):
            raise RuntimeError(f"规则校验工具失败：{rule_result.message}")
        report: ValidationReport = rule_result.output

        issues = list(report.issues)
        checked_rules = list(report.checked_rules)
        tool_events: list[dict] = []
        interaction_findings: list[DrugInteractionFinding] = []

        interaction_result = tools.check_drug_interactions(
            self.deps, extraction.past_history.medications
        )
        tool_events.append(
            {
                "tool": "drug_interactions",
                "status": tool_status_label(interaction_result.status),
                "message": interaction_result.message,
                "latency_ms": interaction_result.metrics.duration_ms,
            }
        )
        if (
            interaction_result.status == ToolStatus.OK
            and isinstance(interaction_result.output, dict)
        ):
            for item in interaction_result.output.get("findings", []):
                finding = (
                    item
                    if isinstance(item, DrugInteractionFinding)
                    else DrugInteractionFinding.model_validate(item)
                )
                interaction_findings.append(finding)
            issues.extend(_findings_to_issues(interaction_findings))
            checked_rules.append("tool.drug_interactions")
        elif interaction_result.status == ToolStatus.EMPTY:
            checked_rules.append("tool.drug_interactions.empty")
        else:
            issues.append(
                ValidationIssue(
                    field="past_history.medications",
                    severity="major",
                    type="tool_unavailable",
                    message=(
                        "药物相互作用工具未完成检查："
                        f"{tool_status_label(interaction_result.status)} "
                        f"{interaction_result.message}"
                    ),
                    suggestion="转人工复核用药组合，或修复工具后重试。",
                )
            )
            checked_rules.append("tool.drug_interactions")

        merged = ValidationReport.from_issues(
            issues,
            checked_rules=checked_rules,
            llm_checked=report.llm_checked,
            validator_model=report.validator_model,
        )
        counts = merged.counts()
        return {
            "validation": merged,
            "drug_interaction_findings": [
                finding.model_dump(mode="json") for finding in interaction_findings
            ],
            "tool_events": tool_events,
            "trace": [
                trace_event(
                    "emr.validate_rules",
                    "ok",
                    (
                        f"规则+工具校验：{counts['critical']} critical / "
                        f"{counts['major']} major / {counts['minor']} minor；"
                        f"interaction={tool_status_label(interaction_result.status)}"
                    ),
                    started,
                )
            ],
        }

    def validate_llm(self, state: dict) -> dict:
        started = time.perf_counter()
        report: ValidationReport = state["validation"]
        settings = self.deps.settings
        if settings.is_mock:
            return {
                "validation": report,
                "trace": [
                    trace_event(
                        "emr.validate_llm",
                        "skipped",
                        "离线演示模式，跳过 LLM 语义校验",
                        started,
                    )
                ],
            }

        dialogue: Dialogue = state["dialogue"]
        record = state["record_markdown"]
        dialogue_text = dialogue.render_with_turns()
        compression: dict | None = None
        limit = settings.validator_max_context_chars
        if limit > 0 and len(dialogue_text) > limit:
            selection = self.deps.select_validation_dialogue(
                dialogue,
                state["extraction"],
                report,
                max_chars=limit,
                max_turns=settings.validator_max_context_turns,
            )
            if selection.text:
                note = (
                    "（对话较长，以下为证据轮次与相关轮次摘录，"
                    "轮次编号保留；未列出的轮次未提供给模型。）\n"
                )
                dialogue_text = note + selection.text
                compression = {
                    "selected_turns": len(selection.turns),
                    "total_turns": selection.total_turns,
                    "context_chars": len(dialogue_text),
                    "dialogue_chars": selection.dialogue_chars,
                }

        user_prompt = VALIDATOR_USER_TEMPLATE.format(
            dialogue=dialogue_text,
            record=record,
            rule_issues=_rule_issue_summary(report),
            memory_context=state.get("memory_context", "（无）"),
        )
        try:
            llm_result = tools.verify_claims(
                self.deps, LLMValidationResult, VALIDATOR_SYSTEM_PROMPT, user_prompt
            )
        except (LLMUnavailableError, PromptBudgetError) as exc:
            # 校验 Agent 不可用不应阻断规则/工具结果。
            llm_result = ToolResult(status=ToolStatus.ERROR, message=str(exc))
        if not llm_result.ok:
            logger.warning("LLM 校验失败，保留规则/工具校验结果：%s", llm_result.message)
            issues = list(report.issues)
            issues.append(
                ValidationIssue(
                    field="validation.llm",
                    severity="info",
                    type="validator_unavailable",
                    message="LLM 语义校验暂不可用，当前仅展示规则/工具校验结果。",
                    suggestion=(
                        "检查模型服务后重试；关键药物/剂量/相互作用问题仍可依赖规则和工具。"
                    ),
                )
            )
            fallback = ValidationReport.from_issues(
                issues,
                checked_rules=report.checked_rules,
                llm_checked=False,
                validator_model=None,
            )
            return {
                "validation": fallback,
                "trace": [
                    trace_event(
                        "emr.validate_llm",
                        "error",
                        "LLM 校验失败，已保留规则/工具结果",
                        started,
                    )
                ],
            }

        merged = merge_llm_validation(
            report,
            llm_result.output,
            validator_model=f"{settings.provider_label} / {settings.llm_model}",
            dialogue_text=dialogue.factual_text(),
            extraction=state["extraction"],
        )
        counts = merged.counts()
        detail = (
            "LLM 语义校验："
            f"{counts['critical']} critical / {counts['major']} major / "
            f"{counts['minor']} minor；建议={merged.recommended_action}"
        )
        if compression:
            detail += (
                f"；上下文压缩至 {compression['selected_turns']}/"
                f"{compression['total_turns']} 轮"
                f"（{compression['context_chars']}/{compression['dialogue_chars']} 字符）"
            )
        return {
            "validation": merged,
            "trace": [trace_event("emr.validate_llm", "ok", detail, started)],
        }


class ResolutionCoordinator:
    """有界定向重抽：只处理非高风险字段，只注入相关片段。"""

    def __init__(self, deps: AgentDeps):
        self.deps = deps

    def run(self, state: dict, *, fields: list[str] | None = None) -> dict:
        started = time.perf_counter()
        report: ValidationReport = state["validation"]
        extraction: EMRExtraction = state["extraction"]
        dialogue: Dialogue = state["dialogue"]

        if fields:
            high_risk_fields = set(report.high_risk_fields) | {
                diff.field for diff in report.diffs if diff.high_risk
            }
            requested = [
                field
                for field in fields
                if self.deps.section_for_field(field) is not None
                and field not in high_risk_fields
            ]
            fields = list(dict.fromkeys(requested))
        else:
            fields = [
                diff.field
                for diff in report.diffs
                if diff.suggested_action == "re_extract" and not diff.high_risk
            ]
            fields = list(dict.fromkeys(fields))
        if not fields:
            return {
                "reextract_failed": True,
                "trace": [
                    trace_event(
                        "emr.targeted_reextract",
                        "failed",
                        "没有可重抽的非高风险字段",
                        started,
                    )
                ],
            }

        by_section: dict[str, list[str]] = {}
        for field in fields:
            section = self.deps.section_for_field(field)
            if section is None:
                continue
            by_section.setdefault(section, []).append(field)

        context_info: list[dict] = []
        failed_sections: list[str] = []
        changed_any = False
        for section, section_fields in list(by_section.items())[:2]:
            selection_result = tools.select_context(
                self.deps, dialogue, extraction, section_fields
            )
            selection = selection_result.output if selection_result.ok else None
            if selection is None:
                failed_sections.append(section)
                continue
            context_info.append(
                {
                    "section": section,
                    "fields": section_fields,
                    "turns": selection.turns,
                    "context_chars": selection.context_chars,
                    "dialogue_chars": selection.dialogue_chars,
                }
            )
            if not selection.context:
                failed_sections.append(section)
                continue
            issues = []
            known_fields: set[str] = set()
            for diff in report.diffs:
                if diff.field not in section_fields:
                    continue
                known_fields.add(diff.field)
                text = f"{diff.field}: {diff.reason}"
                if diff.disputed and diff.dispute_quote:
                    status = "反证已通过原文回溯" if diff.dispute_verified else "反证未通过原文回溯"
                    text += (
                        f"（校验 Agent 异议：{diff.dispute_reason or '无'}；{status}；"
                        f"引用：{diff.dispute_quote}。请以原文为准重新核对。）"
                    )
                issues.append(text)
            for field in section_fields:
                if field not in known_fields:
                    issues.append(f"{field}: 医生要求基于原文重新核对")
            try:
                candidate_result = tools.extract_targeted(
                    self.deps,
                    SECTION_LABELS.get(section, section),
                    selection.context,
                    self.deps.current_section_payload(extraction, section),
                    issues,
                )
            except (LLMUnavailableError, PromptBudgetError) as exc:
                logger.warning("定向重抽失败（%s）：%s", section, exc)
                failed_sections.append(section)
                continue
            if not candidate_result.ok:
                failed_sections.append(section)
                continue
            merge_result = tools.merge_section(
                self.deps, extraction, candidate_result.output, section
            )
            if not merge_result.ok:
                failed_sections.append(section)
                continue
            merged, changed = merge_result.output
            if changed:
                extraction = merged
                changed_any = True
            else:
                failed_sections.append(section)

        return {
            "extraction": extraction,
            "reextract_round": state.get("reextract_round", 0) + 1,
            "reextract_failed": not changed_any,
            "reextract_fields": fields,
            "reextract_context_info": context_info,
            "trace": [
                trace_event(
                    "emr.targeted_reextract",
                    "ok" if changed_any else "failed",
                    (
                        f"重抽字段 {len(fields)} 个；section={list(by_section)}；"
                        f"实际注入片段 "
                        f"{sum(item['context_chars'] for item in context_info)} 字符，"
                        f"原对话 "
                        f"{context_info[0]['dialogue_chars'] if context_info else len(dialogue.plain_text())} "
                        f"字符"
                        + (f"；失败 section={failed_sections}" if failed_sections else "")
                    ),
                    started,
                )
            ],
        }


class FinalizationCoordinator:
    """模板渲染、记忆写回、复核入队。"""

    def __init__(self, deps: AgentDeps):
        self.deps = deps

    def render(self, extraction: EMRExtraction, *, finalize: bool = False) -> dict:
        started = time.perf_counter()
        result = tools.render_record(self.deps, extraction)
        if not result.ok:
            raise RuntimeError(f"病历渲染失败：{result.message}")
        patch: dict[str, Any] = {
            "record_markdown": result.output,
            "trace": [
                trace_event(
                    "emr.fill_template" if finalize else "emr.build_draft",
                    "ok",
                    "校验通过，填充最终病历模板" if finalize else "渲染校验用病历草稿",
                    started,
                )
            ],
        }
        if finalize:
            patch.update(
                {
                    "finalized": True,
                    "human_review_required": False,
                    "branch": "pass",
                    "review_reason": None,
                }
            )
        return patch

    def writeback(
        self,
        patient_id: str | None,
        extraction: EMRExtraction,
        case_id: str | None,
        finalized: bool,
    ) -> dict:
        started = time.perf_counter()
        settings = self.deps.settings
        if not settings.memory_enabled or not patient_id or not finalized:
            return {
                "memory_write": {
                    "written": False,
                    "scope_id": patient_id,
                    "message": "未满足写回条件（无 scope / 未定稿 / 记忆关闭）",
                },
                "trace": [
                    trace_event(
                        "emr.memory_writeback", "skipped", "未写回患者 scope", started
                    )
                ],
            }
        result = tools.write_memory(self.deps, patient_id, extraction, case_id)
        if not result.ok:
            logger.warning("患者记忆写回失败：%s", result.message)
            return {
                "memory_write": {
                    "written": False,
                    "scope_id": patient_id,
                    "message": f"记忆写回失败：{result.message}",
                },
                "trace": [
                    trace_event(
                        "emr.memory_writeback", "error", "记忆写回失败", started
                    )
                ],
            }
        memory_result = result.output
        return {
            "memory_write": memory_result.model_dump(mode="json"),
            "trace": [
                trace_event(
                    "emr.memory_writeback",
                    "ok" if memory_result.written else "skipped",
                    memory_result.message,
                    started,
                )
            ],
        }

    def human_review(self, state: dict) -> dict:
        started = time.perf_counter()
        report: ValidationReport = state["validation"]
        extraction: EMRExtraction = state["extraction"]
        record = state.get("record_markdown") or (
            tools.render_record(self.deps, extraction).output or ""
        )
        reextract_fields = [
            diff for diff in report.diffs if diff.suggested_action == "re_extract"
        ]
        if state.get("reextract_failed"):
            reason = "定向重抽失败或没有找到足够的原文片段"
        elif report.high_risk_unsupported:
            reason = "高风险字段未通过校验：" + "、".join(report.high_risk_fields)
        elif (
            report.recommended_action == "re_extract"
            and len(reextract_fields) > self.deps.settings.max_reextract_fields
        ):
            reason = "未证实字段过多，超出定向重抽上限"
        elif report.recommended_action == "re_extract":
            reason = "定向重抽后仍存在未证实字段"
        else:
            reason = "校验要求人工复核"

        evidence_result = tools.review_evidence(self.deps, extraction, report)
        evidence = (
            evidence_result.output
            if evidence_result.ok and isinstance(evidence_result.output, ReviewEvidence)
            else ReviewEvidence()
        )
        result = tools.enqueue_review(
            self.deps,
            reason=reason,
            record_markdown=record,
            extraction=extraction.model_dump(mode="json"),
            diffs=report.diffs,
            high_risk_fields=report.high_risk_fields,
            patient_scope=state.get("patient_id"),
            case_id=state.get("case_id"),
            guideline_evidence=evidence,
        )
        item_id = result.output.item_id if result.ok and result.output else None
        queue_error = None if result.ok else result.message
        detail = f"转入人工复核队列：{reason}"
        if evidence.citations:
            detail += f"；指南参考 {len(evidence.citations)} 条"
        if queue_error:
            detail += f"；入队失败：{queue_error}"
        return {
            "record_markdown": record,
            "human_review_required": True,
            "review_reason": reason,
            "review_item_id": item_id,
            "finalized": False,
            "branch": "human_review",
            "trace": [
                trace_event(
                    "emr.human_review",
                    "ok" if item_id else "error",
                    detail,
                    started,
                )
            ],
        }
