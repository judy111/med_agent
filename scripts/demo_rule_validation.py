"""规则校验演示：复现 tools.validate_rules 背后的确定性检查。

以项目自带高血压样本为基线，先确认干净病历通过，再注入 8 处典型
错误，逐条打印 ValidationIssue，便于对照 src/med_agent/validation/engine.py
中的规则实现。断言式的回归评测见 scripts/run_eval.py。

不调用 LLM，不读写记忆存储。
运行：uv run python scripts/demo_rule_validation.py
"""

from __future__ import annotations

import os
import sys

os.environ["LLM_PROVIDER"] = "mock"
os.environ["ALLOW_MOCK_FALLBACK"] = "true"

from med_agent.config import get_settings
from med_agent.schemas.dialogue import Dialogue, parse_dialogue
from med_agent.schemas.emr import EMRExtraction, Medication
from med_agent.schemas.memory import PatientMemory
from med_agent.schemas.validation import ValidationReport
from med_agent.templates import render_emr
from med_agent.validation.engine import get_rule_validator

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

INJECTIONS = (
    "1. 新增替格瑞洛（原文没有，且无证据）    -> drug.presence / evidence.traceability",
    "2. 氨氯地平剂量改为 10mg（原文仅 5 毫克） -> drug.dose_frequency_route",
    "3. 新增青霉素过敏（原文说没有药物过敏）    -> allergy.presence",
    "4. 糖尿病 present=True（原文说没有）       -> condition.negation",
    "5. 心率改为 88（原文 80）                 -> numeric.presence",
    "6. 剂量置信度设为 0.20                    -> confidence.low",
    "7. 病历末尾追加华法林                      -> drug.record_scan",
    "8. 既往记忆记录阿司匹林过敏                -> memory.constraints",
)


def load_sample() -> tuple[Dialogue, EMRExtraction]:
    settings = get_settings()
    dialogue = parse_dialogue(settings.sample_dialogue_path.read_text(encoding="utf-8"))
    extraction = EMRExtraction.model_validate_json(
        (settings.sample_dialogue_path.parent / "sample_extraction.json").read_text(
            encoding="utf-8"
        )
    )
    return dialogue, extraction


def print_report(report: ValidationReport) -> None:
    print(f"verdict={report.verdict} | recommended_action={report.recommended_action}")
    print(f"counts={report.counts()} | high_risk_fields={report.high_risk_fields or '（无）'}")
    for issue in report.issues:
        print(f"[{issue.severity:<8}] {issue.type:<26} {issue.field}")
        print(f"    {issue.message}")


def main() -> None:
    dialogue, baseline = load_sample()
    validator = get_rule_validator()

    print("=" * 80)
    print("[基线] 原始样本：应当无任何 issue")
    print("=" * 80)
    baseline_report = validator.validate(dialogue, baseline, render_emr(baseline))
    print(f"checked_rules: {', '.join(baseline_report.checked_rules)}")
    print_report(baseline_report)
    if baseline_report.verdict != "pass":
        raise SystemExit("基线样本未通过：请检查样本或规则是否被改动")

    extraction = baseline.model_copy(deep=True)

    # 以下注入分别覆盖不同规则，故意叠加在同一个病例上。
    extraction.past_history.medications.append(
        Medication(name="替格瑞洛", dose="90mg", frequency="bid", route="口服", evidence=[])
    )
    extraction.past_history.medications[0].dose = "10mg"
    extraction.past_history.allergies.append("青霉素")
    extraction.past_history.conditions[1].present = True
    extraction.physical_exam.findings[1].value = "88"
    extraction.confidence["past_history.medications[0].dose"] = 0.2
    record = render_emr(extraction) + "\n患者目前服用华法林3mg每晚一次。\n"
    memory = PatientMemory(scope_id="demo-patient", allergies=["阿司匹林"])

    print()
    print("=" * 80)
    print("[注入错误] 对基线样本做 8 处修改后重新校验")
    print("=" * 80)
    print(*INJECTIONS, sep="\n")
    report = validator.validate(dialogue, extraction, record, memory=memory)
    print()
    print_report(report)


if __name__ == "__main__":
    main()
