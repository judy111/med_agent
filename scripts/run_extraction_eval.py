"""30 条合成对话的字段级抽取评测 + 校验 Agent 拦截/误报统计。

运行：
    uv run python scripts/run_extraction_eval.py --mode mock
    # 配置 DeepSeek 后：
    uv run python scripts/run_extraction_eval.py --mode llm

输出：
    src/med_agent/data/eval/report_failure_cases.md
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict

from med_agent.config import PACKAGE_DIR, get_settings
from med_agent.extraction import extract_emr
from med_agent.mock import mock_extract
from med_agent.schemas.dialogue import parse_dialogue
from med_agent.schemas.emr import EMRExtraction, Medication
from med_agent.templates import render_emr
from med_agent.validation.drug_matcher import get_drug_lexicon
from med_agent.validation.engine import get_rule_validator
from med_agent.validation.numeric import (
    frequency_canonical,
    normalize_dose,
    normalize_for_match,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

EVAL_DIR = PACKAGE_DIR / "data" / "eval"
LEXICON = get_drug_lexicon()


def _norm(value: str | None) -> str:
    return normalize_for_match(value or "")


def _smoking_fact(value: str | None) -> set[str]:
    text = value or ""
    if any(word in text for word in ("不吸烟", "不抽烟", "戒烟", "否认吸烟")):
        return {"smoking:no"}
    if any(word in text for word in ("吸烟", "抽烟", "烟")):
        return {"smoking:yes"}
    return set()


def flatten(extraction: EMRExtraction) -> set[str]:
    facts: set[str] = set()
    if extraction.patient.age:
        facts.add(f"age:{_norm(extraction.patient.age)}")
    if extraction.patient.sex and extraction.patient.sex != "未知":
        facts.add(f"sex:{_norm(extraction.patient.sex)}")
    if extraction.chief_complaint.duration:
        facts.add(f"cc_duration:{_norm(extraction.chief_complaint.duration)}")
    for symptom in extraction.present_illness.symptoms:
        if _norm(symptom):
            facts.add(f"symptom:{_norm(symptom)}")
    for condition in extraction.past_history.conditions:
        name = _norm(condition.name)
        if not name:
            continue
        facts.add(("condition_pos:" if condition.present else "condition_neg:") + name)
    for medication in extraction.past_history.medications:
        generic = _norm(LEXICON.resolve(medication.name))
        if not generic:
            continue
        facts.add(f"med:{generic}")
        if medication.dose:
            facts.add(f"med_dose:{generic}:{normalize_dose(medication.dose)}")
        if medication.frequency:
            facts.add(f"med_freq:{generic}:{frequency_canonical(medication.frequency)}")
        if medication.route:
            facts.add(f"med_route:{generic}:{_norm(medication.route)}")
    for allergy in extraction.past_history.allergies:
        if _norm(allergy):
            facts.add(f"allergy:{_norm(allergy)}")
    facts |= _smoking_fact(extraction.personal_history.smoking)
    for item in extraction.family_history.items:
        relation = _norm(item.relation)
        condition = _norm(item.condition)
        if relation and condition:
            facts.add(f"family:{relation}:{condition}")
    for finding in extraction.physical_exam.findings:
        if _norm(finding.name) and _norm(finding.value):
            facts.add(f"vital:{_norm(finding.name)}:{_norm(finding.value)}")
    for item in extraction.auxiliary_exams.items:
        if _norm(item.name):
            facts.add(f"aux:{_norm(item.name)}")
    return facts


def category(fact: str) -> str:
    return fact.split(":", 1)[0]


def _validate_clean(records: list[tuple[str, object, object]]) -> tuple[int, list[dict]]:
    validator = get_rule_validator()
    false_positive_cases = []
    for case_id, dialogue, extraction in records:
        report = validator.validate(dialogue, extraction, render_emr(extraction))
        critical_major = [issue for issue in report.issues if issue.severity in {"critical", "major"}]
        if critical_major:
            false_positive_cases.append(
                {
                    "id": case_id,
                    "issues": [issue.model_dump() for issue in critical_major],
                }
            )
    return len(false_positive_cases), false_positive_cases


def _validate_injections(records: list[tuple[str, object, object]]) -> dict:
    validator = get_rule_validator()
    results = {
        "fake_drug": {"total": 0, "detected": 0},
        "wrong_dose": {"total": 0, "detected": 0},
        "fake_allergy": {"total": 0, "detected": 0},
    }
    for case_id, dialogue, gold in records:
        fake = gold.model_copy(deep=True)
        fake.past_history.medications.append(
            Medication(name="替格瑞洛", dose="90mg", frequency="bid", evidence=[])
        )
        report = validator.validate(dialogue, fake, render_emr(fake))
        results["fake_drug"]["total"] += 1
        if any(
            issue.type in {"drug_not_in_source", "negation_conflict"}
            for issue in report.issues
        ):
            results["fake_drug"]["detected"] += 1

        if gold.past_history.medications:
            wrong = gold.model_copy(deep=True)
            wrong.past_history.medications[0].dose = "999mg"
            report = validator.validate(dialogue, wrong, render_emr(wrong))
            results["wrong_dose"]["total"] += 1
            if any(issue.type == "dose_not_in_source" for issue in report.issues):
                results["wrong_dose"]["detected"] += 1

        allergy = gold.model_copy(deep=True)
        allergy.past_history.allergies.append("磺胺")
        report = validator.validate(dialogue, allergy, render_emr(allergy))
        results["fake_allergy"]["total"] += 1
        if any(issue.type == "allergy_not_in_source" for issue in report.issues):
            results["fake_allergy"]["detected"] += 1
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["auto", "mock", "llm"], default="auto")
    args = parser.parse_args()

    settings = get_settings()
    use_mock = args.mode == "mock" or (args.mode == "auto" and settings.is_mock)
    if args.mode == "llm" and settings.is_mock:
        raise SystemExit("LLM 模式需要配置 LLM_API_KEY（当前仍是 mock 模式）")
    print(f"抽取模式：{'mock 规则抽取' if use_mock else settings.provider_label}")

    manifest = json.loads((EVAL_DIR / "manifest.json").read_text(encoding="utf-8"))
    all_gold: set[str] = set()
    all_pred: set[str] = set()
    by_category: dict[str, dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    failures: list[dict] = []
    records = []
    subset_counts = {
        "template": {"tp": 0, "fp": 0, "fn": 0},
        "hard": {"tp": 0, "fp": 0, "fn": 0},
    }

    for item in manifest:
        case_id = item["id"]
        dialogue_text = (EVAL_DIR / item["dialogue"]).read_text(encoding="utf-8")
        gold = EMRExtraction.model_validate_json(
            (EVAL_DIR / item["gold"]).read_text(encoding="utf-8")
        )
        dialogue = parse_dialogue(dialogue_text)
        predicted = mock_extract(dialogue) if use_mock else extract_emr(dialogue)
        records.append((case_id, dialogue, gold))

        gold_facts = flatten(gold)
        pred_facts = flatten(predicted)
        all_gold |= gold_facts
        all_pred |= pred_facts
        tp = gold_facts & pred_facts
        fp = pred_facts - gold_facts
        fn = gold_facts - pred_facts
        subset = "hard" if item.get("hard") else "template"
        subset_counts[subset]["tp"] += len(tp)
        subset_counts[subset]["fp"] += len(fp)
        subset_counts[subset]["fn"] += len(fn)
        for fact in tp:
            by_category[category(fact)]["tp"] += 1
        for fact in fp:
            by_category[category(fact)]["fp"] += 1
        for fact in fn:
            by_category[category(fact)]["fn"] += 1
        if fn or fp:
            failures.append(
                {
                    "id": case_id,
                    "scenario": item["label"],
                    "hard": bool(item.get("hard")),
                    "missing": sorted(fn),
                    "extra": sorted(fp),
                }
            )

    precision = len(all_gold & all_pred) / len(all_pred) if all_pred else 0.0
    recall = len(all_gold & all_pred) / len(all_gold) if all_gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    print("\n[字段级抽取]")
    print(f"gold facts={len(all_gold)}, pred facts={len(all_pred)}")
    print(f"Precision={precision:.3f}, Recall={recall:.3f}, F1={f1:.3f}")
    for name, counts in subset_counts.items():
        subset_p = counts["tp"] / (counts["tp"] + counts["fp"]) if counts["tp"] + counts["fp"] else 0.0
        subset_r = counts["tp"] / (counts["tp"] + counts["fn"]) if counts["tp"] + counts["fn"] else 0.0
        subset_f = 2 * subset_p * subset_r / (subset_p + subset_r) if subset_p + subset_r else 0.0
        print(f"- {name} 子集：P={subset_p:.3f} R={subset_r:.3f} F1={subset_f:.3f}")
    print("\n分类指标：")
    for name, counts in sorted(by_category.items()):
        cat_p = counts["tp"] / (counts["tp"] + counts["fp"]) if counts["tp"] + counts["fp"] else 0.0
        cat_r = counts["tp"] / (counts["tp"] + counts["fn"]) if counts["tp"] + counts["fn"] else 0.0
        cat_f = 2 * cat_p * cat_r / (cat_p + cat_r) if cat_p + cat_r else 0.0
        print(
            f"- {name:12s} P={cat_p:.3f} R={cat_r:.3f} F1={cat_f:.3f} "
            f"(tp={counts['tp']}, fp={counts['fp']}, fn={counts['fn']})"
        )

    fp_cases, fp_details = _validate_clean(records)
    injections = _validate_injections(records)
    print("\n[校验 Agent]")
    print(f"clean 记录误报：{fp_cases}/{len(records)}")
    for name, counts in injections.items():
        rate = counts["detected"] / counts["total"] if counts["total"] else 0.0
        print(f"- {name}: 拦截 {counts['detected']}/{counts['total']} = {rate:.1%}")

    report_lines = [
        "# 评测失败案例（自动生成）",
        "",
        f"- 抽取模式：`{'mock' if use_mock else settings.provider_label}`",
        f"- 样本数：{len(manifest)}",
        f"- 字段级 Precision / Recall / F1：{precision:.3f} / {recall:.3f} / {f1:.3f}",
        f"- clean 记录误报：{fp_cases}/{len(records)}",
        "",
        (
            "> 说明：mock 模式使用与模板相近的规则抽取，分数是合成数据上的上限参考，"
            "不代表真实临床性能。配置 DeepSeek 后用 `--mode llm` 跑真实抽取指标。"
        ),
        "> 第 5 组变体是口语化挑战集（同义症状/品牌药名/后缀否定/家属称谓/检查别名）。",
        "",
    ]
    for name, counts in injections.items():
        rate = counts["detected"] / counts["total"] if counts["total"] else 0.0
        report_lines.append(f"- {name} 拦截率：{counts['detected']}/{counts['total']} = {rate:.1%}")
    report_lines.extend(["", "## 抽取失败案例", ""])
    for failure in failures:
        report_lines.append(f"### {failure['id']} · {failure['scenario']}")
        if failure["missing"]:
            report_lines.append("- 漏抽：" + "、".join(f"`{item}`" for item in failure["missing"]))
        if failure["extra"]:
            report_lines.append("- 多抽：" + "、".join(f"`{item}`" for item in failure["extra"]))
        report_lines.append("")
    if fp_details:
        report_lines.extend(["## 校验误报", ""])
        for item in fp_details:
            report_lines.append(f"- {item['id']}：{json.dumps(item['issues'], ensure_ascii=False)}")
    report_path = EVAL_DIR / "report_failure_cases.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"\n失败案例报告：{report_path}")


if __name__ == "__main__":
    main()
