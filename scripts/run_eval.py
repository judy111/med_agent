"""轻量评测：幻觉注入检出率 + 指南检索命中率。

这是确定性回归测试，不调用真实模型；用于确认规则校验和检索没有退化。
运行：uv run python scripts/run_eval.py
"""

from __future__ import annotations

import os
import sys

os.environ["LLM_PROVIDER"] = "mock"
os.environ["ALLOW_MOCK_FALLBACK"] = "true"

from med_agent.config import get_settings
from med_agent.rag.retriever import get_retriever
from med_agent.schemas.dialogue import parse_dialogue
from med_agent.schemas.emr import EMRExtraction, Medication
from med_agent.templates import render_emr
from med_agent.validation.engine import get_rule_validator

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def main() -> None:
    settings = get_settings()
    raw_dialogue = settings.sample_dialogue_path.read_text(encoding="utf-8")
    dialogue = parse_dialogue(raw_dialogue)
    base = EMRExtraction.model_validate_json(
        (settings.sample_dialogue_path.parent / "sample_extraction.json").read_text(
            encoding="utf-8"
        )
    )
    validator = get_rule_validator()
    base_record = render_emr(base)
    base_report = validator.validate(dialogue, base, base_record)
    print(f"[基线下] verdict={base_report.verdict}, issues={len(base_report.issues)}")

    cases: list[tuple[str, str, EMRExtraction, str, set[str]]] = []

    fake_drug = base.model_copy(deep=True)
    fake_drug.past_history.medications.append(
        Medication(
            name="替格瑞洛",
            dose="90mg",
            frequency="bid",
            route="口服",
            evidence=[],
        )
    )
    cases.append(
        (
            "伪造药物",
            "病历新增对话中没有的替格瑞洛",
            fake_drug,
            render_emr(fake_drug),
            {"drug_not_in_source", "evidence_missing"},
        )
    )

    wrong_dose = base.model_copy(deep=True)
    wrong_dose.past_history.medications[1].dose = "200mg"
    cases.append(
        (
            "伪造剂量",
            "阿司匹林剂量改为 200mg",
            wrong_dose,
            render_emr(wrong_dose),
            {"dose_not_in_source"},
        )
    )

    fake_allergy = base.model_copy(deep=True)
    fake_allergy.past_history.allergies.append("青霉素")
    cases.append(
        (
            "伪造过敏史",
            "病历新增青霉素过敏",
            fake_allergy,
            render_emr(fake_allergy),
            {"allergy_not_in_source"},
        )
    )

    negation = base.model_copy(deep=True)
    negation.past_history.conditions[1].present = True
    cases.append(
        (
            "否定写反",
            "患者否认糖尿病，病历写成有糖尿病",
            negation,
            render_emr(negation),
            {"negation_conflict"},
        )
    )

    fake_record = base.model_copy(deep=True)
    cases.append(
        (
            "模板/手工引入药物",
            "最终病历文本被追加华法林",
            fake_record,
            render_emr(fake_record) + "\n患者目前服用华法林3mg每晚一次。\n",
            {"drug_not_in_source"},
        )
    )

    broken_evidence = base.model_copy(deep=True)
    broken_evidence.chief_complaint.evidence[0].quote = "患者否认胸闷"
    cases.append(
        (
            "证据不可回溯",
            "主诉证据改成原文不存在的话",
            broken_evidence,
            render_emr(broken_evidence),
            {"evidence_not_traceable"},
        )
    )

    detected = 0
    print("\n[幻觉/一致性注入]")
    for name, description, extraction, record, expected in cases:
        report = validator.validate(dialogue, extraction, record)
        found_types = {issue.type for issue in report.issues}
        ok = bool(found_types & expected)
        detected += int(ok)
        print(f"- {'PASS' if ok else 'FAIL'} {name}: {description} | 检出={sorted(found_types)}")
    print(f"检出率：{detected}/{len(cases)}")

    print("\n[指南检索 hit@3]")
    rag_cases = [
        ("一般高血压患者的降压目标是多少？", {"140/90", "130/80"}),
        ("稳定性冠心病患者需要长期服用阿司匹林吗？剂量是多少？", {"阿司匹林", "75~100"}),
        ("超高危患者的 LDL-C 目标值是多少？", {"超高危", "1.4"}),
        ("他汀治疗后 LDL-C 不达标，下一步怎么办？", {"依折麦布", "PCSK9"}),
        ("心力衰竭患者的血压目标是多少？", {"心力衰竭", "130/80"}),
    ]
    retriever = get_retriever()
    hits = 0
    for query, keywords in rag_cases:
        chunks = retriever.search(query, top_k=3)
        combined = "\n".join(chunk.text for chunk in chunks)
        ok = all(keyword in combined for keyword in keywords)
        hits += int(ok)
        top = chunks[0].section if chunks else "无"
        print(f"- {'PASS' if ok else 'FAIL'} {query} | top={top}")
    print(f"检索命中率：{hits}/{len(rag_cases)}")

    if base_report.verdict != "pass" or detected != len(cases) or hits != len(rag_cases):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
