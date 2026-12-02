import time

from med_agent.schemas.emr import Medication
from med_agent.tools.base import run_tool
from med_agent.tools.drug_interactions import DrugInteractionTool, get_drug_interaction_tool
from med_agent.tools.icd10 import ICD10Tool, get_icd10_tool


def test_icd10_mapping_and_manual_fallback():
    tool = get_icd10_tool()
    result = tool.lookup(["高血压", "一个不存在的诊断"])
    assert result.status == "ok"
    assert result.data[0].code == "I10"
    assert any(item.status == "needs_manual_coding" for item in result.data[1:])


def test_icd10_empty_and_broken_table(tmp_path):
    assert get_icd10_tool().lookup([]).status == "empty"

    bad = tmp_path / "bad_icd.yaml"
    bad.write_text("terms:\n  - code: BAD\n    name: 测试\n", encoding="utf-8")
    tool = ICD10Tool(bad)
    result = tool.lookup(["高血压"])
    assert result.status == "error"


def test_icd10_invalid_response(monkeypatch):
    tool = get_icd10_tool()
    monkeypatch.setattr(
        tool,
        "_lookup",
        lambda terms: [{"term": "x", "status": "mapped", "code": "BAD"}],
    )
    result = tool.lookup(["x"])
    assert result.status == "invalid_response"


def test_run_tool_timeout():
    result = run_tool(lambda: time.sleep(0.2) or ["x"], timeout_seconds=0.01)
    assert result.status == "timeout"


def test_drug_interaction_tool_finds_pair():
    tool = get_drug_interaction_tool()
    result = tool.check(
        [Medication(name="阿司匹林"), Medication(name="华法林")]
    )
    assert result.status == "ok"
    findings = result.data["findings"]
    assert findings and findings[0].severity == "major"
    assert set(findings[0].drugs) == {"阿司匹林", "华法林"}


def test_drug_interaction_tool_empty_and_broken_table(tmp_path):
    assert get_drug_interaction_tool().check([Medication(name="阿司匹林")]).status == "empty"

    bad = tmp_path / "bad_interactions.yaml"
    bad.write_text(
        "interactions:\n  - drugs: [阿司匹林]\n    severity: major\n",
        encoding="utf-8",
    )
    tool = DrugInteractionTool(bad)
    assert tool.check([Medication(name="阿司匹林"), Medication(name="华法林")]).status == "error"


def test_drug_interaction_invalid_response(monkeypatch):
    tool = get_drug_interaction_tool()
    monkeypatch.setattr(
        tool,
        "_check",
        lambda medications: {
            "findings": [{"drugs": ["a", "b"], "severity": "bad"}],
            "checked_pairs": 1,
        },
    )
    result = tool.check([Medication(name="阿司匹林"), Medication(name="华法林")])
    assert result.status == "invalid_response"
