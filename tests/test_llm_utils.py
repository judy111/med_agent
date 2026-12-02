from types import SimpleNamespace

import pytest

from med_agent.llm import PromptBudgetError, ensure_prompt_budget, extract_json_object


def test_extract_json_from_code_fence():
    assert extract_json_object('```json\n{"a": 1, "b": "x"}\n```') == {"a": 1, "b": "x"}


def test_extract_json_with_nested_braces_and_quotes():
    text = '前缀 {"a": {"b": "}"}, "c": [1,2,3]} 后缀'
    assert extract_json_object(text) == {"a": {"b": "}"}, "c": [1, 2, 3]}


def test_prompt_budget_raises_before_model_call(monkeypatch):
    monkeypatch.setattr(
        "med_agent.llm.get_settings",
        lambda: SimpleNamespace(llm_max_prompt_tokens=10),
    )
    with pytest.raises(PromptBudgetError):
        ensure_prompt_budget("这是一段很长的系统提示", "这是一段很长的用户提示")


def test_prompt_budget_can_be_disabled(monkeypatch):
    monkeypatch.setattr(
        "med_agent.llm.get_settings",
        lambda: SimpleNamespace(llm_max_prompt_tokens=0),
    )
    assert ensure_prompt_budget("x" * 1000, "y" * 1000) > 0
