from types import SimpleNamespace

from med_agent.context import (
    collect_strings,
    collect_turns,
    estimate_tokens,
    select_dialogue_turns,
)
from med_agent.extraction import prepare_dialogue_for_extraction
from med_agent.graph import emr_graph
from med_agent.schemas.dialogue import Dialogue, DialogueTurn, parse_dialogue
from med_agent.schemas.emr import EMRExtraction
from med_agent.schemas.validation import LLMValidationResult
from med_agent.templates import render_emr
from med_agent.validation.context import select_validation_dialogue
from med_agent.validation.engine import get_rule_validator

DIALOGUE_TEXT = """医生：您好，请坐。
患者：我最近一个月胸闷、心慌，活动后加重。
医生：以前有高血压、糖尿病吗？
患者：有高血压，没有糖尿病。
医生：今天天气不错。
患者：是的，孩子最近考试。
医生：平时吃什么药？
患者：阿司匹林肠溶片 100mg，每天一次。
"""


def test_estimate_tokens_handles_cjk_and_ascii():
    assert estimate_tokens("") == 0
    assert estimate_tokens("高血压") == 3
    assert estimate_tokens("hello world") == 3


def test_select_dialogue_turns_drops_irrelevant_and_keeps_evidence():
    dialogue = parse_dialogue(DIALOGUE_TEXT)
    selection = select_dialogue_turns(
        dialogue,
        ["胸闷", "高血压", "阿司匹林"],
        keep_turns=[3],
        max_chars=1000,
        max_turns=10,
    )
    assert 3 in selection.turns
    assert 5 not in selection.turns  # 天气寒暄
    assert 6 not in selection.turns  # 孩子考试
    assert selection.compressed is True
    assert "[3] 医生：以前有高血压、糖尿病吗？" in selection.text


def test_select_dialogue_turns_includes_adjacent_turns():
    dialogue = parse_dialogue(DIALOGUE_TEXT)
    selection = select_dialogue_turns(
        dialogue,
        ["阿司匹林"],
        max_chars=2000,
        max_turns=5,
        include_neighbors=1,
    )
    assert 8 in selection.turns
    assert 7 in selection.turns  # 上一句“平时吃什么药？”


def test_evidence_turn_is_kept_even_over_budget():
    long_answer = "高血压" * 100
    dialogue = Dialogue(
        raw_text="",
        turns=[
            DialogueTurn(turn=1, speaker="医生", text="以前有什么病？"),
            DialogueTurn(turn=2, speaker="患者", text=long_answer),
        ],
    )
    selection = select_dialogue_turns(
        dialogue,
        ["高血压"],
        keep_turns=[2],
        max_chars=10,
        max_turns=2,
    )
    assert selection.turns == [2]
    assert long_answer in selection.text


def test_prepare_dialogue_for_extraction_compresses_long_dialogue():
    lines: list[str] = []
    for index in range(60):
        lines.append(f"医生：今天感觉怎么样？第{index}次随访。")
        lines.append("患者：还好。")
    lines.append("患者：我每天吃阿司匹林肠溶片 100mg。")
    dialogue = parse_dialogue("\n".join(lines))

    prepared = prepare_dialogue_for_extraction(dialogue, max_chars=600, max_turns=10)
    assert prepared.compressed is True
    assert prepared.context_chars < prepared.dialogue_chars
    assert "阿司匹林" in prepared.text
    assert "未列出的轮次未提供给模型" in prepared.text


def test_prepare_dialogue_keeps_short_dialogue_intact():
    dialogue = parse_dialogue(DIALOGUE_TEXT)
    prepared = prepare_dialogue_for_extraction(dialogue, max_chars=10_000)
    assert prepared.compressed is False
    assert prepared.text == dialogue.render_with_turns()


def test_collect_turns_and_strings_from_extraction(sample_extraction):
    turns = collect_turns(sample_extraction)
    assert turns
    assert all(isinstance(turn, int) for turn in turns)
    strings = collect_strings(sample_extraction)
    assert any("阿司匹林" in value for value in strings)


def test_validation_selection_keeps_all_evidence_turns(
    sample_dialogue_text, sample_extraction
):
    dialogue = parse_dialogue(sample_dialogue_text)
    report = get_rule_validator().validate(
        dialogue, sample_extraction, render_emr(sample_extraction)
    )
    selection = select_validation_dialogue(
        dialogue,
        sample_extraction,
        report,
        max_chars=800,
        max_turns=6,
    )
    evidence_turns = set(collect_turns(sample_extraction))
    assert evidence_turns
    assert evidence_turns <= set(selection.turns)
    assert selection.context_chars <= selection.dialogue_chars


def _long_dialogue_with_medication() -> Dialogue:
    lines: list[str] = []
    for index in range(100):
        lines.append(f"医生：今天感觉怎么样？第{index}次随访。")
        lines.append("患者：还好。")
    lines.append("医生：平时吃什么药？")
    lines.append("患者：阿司匹林肠溶片 100mg，每天一次。")
    return parse_dialogue("\n".join(lines))


def test_extract_emr_uses_compressed_prompt(monkeypatch):
    captured: dict[str, str] = {}

    def fake_structured(schema, system_prompt, user_prompt):
        captured["user"] = user_prompt
        return EMRExtraction()

    monkeypatch.setattr(
        "med_agent.extraction.get_settings",
        lambda: SimpleNamespace(
            is_mock=False,
            extraction_max_context_chars=500,
            extraction_max_context_turns=5,
        ),
    )
    monkeypatch.setattr("med_agent.extraction.structured_call", fake_structured)

    from med_agent.extraction import extract_emr

    extract_emr(_long_dialogue_with_medication(), memory_context="（无）")
    assert "阿司匹林肠溶片" in captured["user"]
    assert "未列出的轮次未提供给模型" in captured["user"]
    assert "第0次随访" not in captured["user"]


def test_validate_llm_node_compresses_long_dialogue(monkeypatch):
    dialogue = _long_dialogue_with_medication()
    extraction = EMRExtraction.model_validate(
        {
            "past_history": {
                "medications": [
                    {
                        "name": "阿司匹林肠溶片",
                        "dose": "100mg",
                        "frequency": "每天一次",
                        "evidence": [
                            {
                                "quote": "阿司匹林肠溶片 100mg，每天一次",
                                "turn": 202,
                            }
                        ],
                    }
                ]
            },
            "confidence": {"past_history.medications[0].name": 0.9},
        }
    )
    record = render_emr(extraction)
    report = get_rule_validator().validate(dialogue, extraction, record)
    captured: dict[str, str] = {}

    def fake_structured(schema, system_prompt, user_prompt):
        captured["user"] = user_prompt
        return LLMValidationResult(issues=[])

    monkeypatch.setattr(
        "med_agent.graph.emr_graph.get_settings",
        lambda: SimpleNamespace(
            is_mock=False,
            validator_max_context_chars=500,
            validator_max_context_turns=5,
            provider_label="fake",
            llm_model="fake-llm",
        ),
    )
    monkeypatch.setattr("med_agent.graph.emr_graph.structured_call", fake_structured)

    result = emr_graph._validate_llm_node(
        {
            "dialogue": dialogue,
            "extraction": extraction,
            "record_markdown": record,
            "validation": report,
            "memory_context": "",
        }
    )
    assert "阿司匹林肠溶片" in captured["user"]
    assert "未列出的轮次未提供给模型" in captured["user"]
    assert "上下文压缩至 2/202 轮" in result["trace"][0]["detail"]
