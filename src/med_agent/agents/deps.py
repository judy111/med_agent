"""L1 协调层依赖注入。

协调器不直接 import 业务函数，而是通过 AgentDeps 获取。这样：
- 测试可以替换任意工具；
- ``emr_graph`` 中的 monkeypatch 接缝仍然有效；
- 协调器本身可以脱离 LangGraph 单测。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..config import Settings


@dataclass(frozen=True)
class AgentDeps:
    settings: Settings
    extract_emr: Callable[..., Any]
    extract_targeted: Callable[..., Any]
    prepare_dialogue_for_extraction: Callable[..., Any]
    get_rule_validator: Callable[[], Any]
    get_drug_interaction_tool: Callable[[], Any]
    get_icd10_tool: Callable[[], Any]
    get_memory_store: Callable[[], Any]
    get_review_queue: Callable[[], Any]
    structured_call: Callable[..., Any]
    render_emr: Callable[..., str]
    select_context: Callable[..., Any]
    merge_section: Callable[..., Any]
    section_for_field: Callable[..., str | None]
    current_section_payload: Callable[..., dict]
    select_validation_dialogue: Callable[..., Any]
    get_retriever: Callable[[], Any] | None = None
