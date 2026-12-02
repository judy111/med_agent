"""证据可追溯性校验。"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from ..schemas.emr import EMRExtraction, EvidenceRef
from ..schemas.validation import ValidationIssue
from .numeric import normalize_for_match


def _present(value: object) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, set, dict)):
        return len(value) > 0
    if isinstance(value, bool):
        return value
    return True


def quote_matches_dialogue(quote: str, dialogue_text: str) -> bool:
    """判断 LLM 给出的证据引用是否能回溯到原文。

    先做归一化后的精确子串匹配；失败时按句做模糊匹配，容忍标点和少量改写。
    """
    quote_norm = normalize_for_match(quote)
    dialogue_norm = normalize_for_match(dialogue_text)
    if not quote_norm or len(quote_norm) < 2:
        return False
    if quote_norm in dialogue_norm:
        return True

    sentences = [
        normalize_for_match(sentence)
        for sentence in re.split(r"[。！？；\n.!?;]+", dialogue_text)
        if normalize_for_match(sentence)
    ]
    best = 0.0
    for sentence in sentences:
        ratio = SequenceMatcher(None, quote_norm, sentence).ratio()
        best = max(best, ratio)
    return best >= 0.86


def _add_issue(
    issues: list[ValidationIssue],
    field: str,
    value: object,
    evidence: list[EvidenceRef],
    dialogue_text: str,
) -> None:
    if not _present(value):
        return
    if not evidence:
        issues.append(
            ValidationIssue(
                field=field,
                severity="major",
                type="evidence_missing",
                message=f"字段“{field}”有内容，但没有提供任何原文依据。",
                suggestion="补充可回溯的原文引用；无法回溯时将该字段置空。",
            )
        )
        return
    for ref in evidence:
        if not ref.quote or not ref.quote.strip():
            issues.append(
                ValidationIssue(
                    field=field,
                    severity="major",
                    type="evidence_empty_quote",
                    message=f"字段“{field}”的证据引用为空。",
                    suggestion="删除空引用或补充原文。",
                )
            )
            continue
        if not quote_matches_dialogue(ref.quote, dialogue_text):
            issues.append(
                ValidationIssue(
                    field=field,
                    severity="major",
                    type="evidence_not_traceable",
                    message=f"字段“{field}”的原文依据无法在对话中找到。",
                    source_quote=ref.quote,
                    suggestion="核对引用是否逐字来自原文；无法确认时删除该字段或标记待核实。",
                )
            )


def check_evidence(extraction: EMRExtraction, dialogue_text: str) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []

    patient = extraction.patient
    patient_content = any(
        [
            patient.name,
            patient.sex if patient.sex not in (None, "未知") else None,
            patient.age,
        ]
    )
    _add_issue(issues, "patient", patient_content, patient.evidence, dialogue_text)

    complaint = extraction.chief_complaint
    _add_issue(
        issues,
        "chief_complaint",
        complaint.text or complaint.duration,
        complaint.evidence,
        dialogue_text,
    )

    present = extraction.present_illness
    present_content = any(
        [
            present.summary,
            present.onset,
            present.symptoms,
            present.aggravating_factors,
            present.relieving_factors,
            present.associated_symptoms,
            present.treatment_history,
        ]
    )
    _add_issue(issues, "present_illness", present_content, present.evidence, dialogue_text)

    past = extraction.past_history
    past_content = any(
        [
            past.conditions,
            past.medications,
            past.surgeries,
            past.surgery_notes,
            past.allergies,
            past.allergy_notes,
        ]
    )
    _add_issue(issues, "past_history", past_content, past.evidence, dialogue_text)
    for index, condition in enumerate(past.conditions):
        _add_issue(
            issues,
            f"past_history.conditions[{index}]",
            condition.name,
            condition.evidence,
            dialogue_text,
        )
    for index, medication in enumerate(past.medications):
        _add_issue(
            issues,
            f"past_history.medications[{index}]",
            medication.name,
            medication.evidence,
            dialogue_text,
        )

    personal = extraction.personal_history
    _add_issue(
        issues,
        "personal_history",
        personal.smoking or personal.alcohol or personal.other,
        personal.evidence,
        dialogue_text,
    )

    family = extraction.family_history
    _add_issue(
        issues,
        "family_history",
        family.items or family.notes,
        family.evidence,
        dialogue_text,
    )
    for index, item in enumerate(family.items):
        _add_issue(
            issues,
            f"family_history.items[{index}]",
            f"{item.relation}{item.condition}",
            item.evidence,
            dialogue_text,
        )

    exam = extraction.physical_exam
    _add_issue(
        issues,
        "physical_exam",
        exam.findings or exam.notes,
        exam.evidence,
        dialogue_text,
    )
    for index, finding in enumerate(exam.findings):
        _add_issue(
            issues,
            f"physical_exam.findings[{index}]",
            f"{finding.name}{finding.value}",
            finding.evidence,
            dialogue_text,
        )

    auxiliary = extraction.auxiliary_exams
    _add_issue(
        issues,
        "auxiliary_exams",
        auxiliary.items or auxiliary.notes,
        auxiliary.evidence,
        dialogue_text,
    )
    for index, item in enumerate(auxiliary.items):
        _add_issue(
            issues,
            f"auxiliary_exams.items[{index}]",
            f"{item.name}{item.result}",
            item.evidence,
            dialogue_text,
        )

    return issues
