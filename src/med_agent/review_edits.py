"""复核阶段的抽取字段修正。

医生只改结构化字段；修改在 dict 层应用，最后用 EMRExtraction 重新校验，
避免绕过 Pydantic 的类型约束。病历 markdown 由调用方决定是否重新渲染。
"""

from __future__ import annotations

import copy
import re
from typing import Any

from pydantic import ValidationError

from .schemas.emr import EMRExtraction
from .schemas.review import ReviewFieldChange, ReviewFieldUpdate

EDITABLE_ROOTS = {
    "patient",
    "chief_complaint",
    "present_illness",
    "past_history",
    "personal_history",
    "family_history",
    "physical_exam",
    "auxiliary_exams",
}
MAX_FIELD_UPDATES = 100

_SEGMENT_RE = re.compile(r"([A-Za-z_]+)(?:\[(\d+)\])?")
_MISSING = object()


class ReviewEditError(ValueError):
    """字段路径或值不合法。"""


def _parse_path(field: str) -> list[tuple[str, int | None]]:
    if not field or len(field) > 200:
        raise ReviewEditError("字段路径为空或过长。")
    segments: list[tuple[str, int | None]] = []
    for raw in field.split("."):
        match = _SEGMENT_RE.fullmatch(raw)
        if match is None:
            raise ReviewEditError(f"无法解析字段路径：{field}")
        index = int(match.group(2)) if match.group(2) is not None else None
        segments.append((match.group(1), index))
    if not segments or segments[0][0] not in EDITABLE_ROOTS:
        raise ReviewEditError(f"不允许修改该字段：{field}")
    return segments


def _parent_of(data: Any, segments: list[tuple[str, int | None]], field: str) -> Any:
    current = data
    for name, index in segments[:-1]:
        if not isinstance(current, dict) or name not in current:
            raise ReviewEditError(f"字段不存在：{field}")
        current = current[name]
        if index is not None:
            if not isinstance(current, list) or index >= len(current):
                raise ReviewEditError(f"列表下标越界：{field}")
            current = current[index]
    return current


def _apply_one(
    data: Any,
    update: ReviewFieldUpdate,
) -> ReviewFieldChange:
    segments = _parse_path(update.field)
    name, index = segments[-1]
    parent = _parent_of(data, segments, update.field)

    if index is None:
        if not isinstance(parent, dict) or name not in parent:
            raise ReviewEditError(f"字段不存在：{update.field}")
        old_value = parent[name]
        if update.op == "remove":
            del parent[name]
            return ReviewFieldChange(
                field=update.field, operation="remove", old_value=old_value
            )
        parent[name] = update.value
        return ReviewFieldChange(
            field=update.field,
            operation="set",
            old_value=old_value,
            new_value=update.value,
        )

    if not isinstance(parent, dict) or name not in parent:
        raise ReviewEditError(f"字段不存在：{update.field}")
    values = parent[name]
    if not isinstance(values, list) or index >= len(values):
        raise ReviewEditError(f"列表下标越界：{update.field}")
    old_value = values[index]
    if update.op == "remove":
        values.pop(index)
        return ReviewFieldChange(
            field=update.field, operation="remove", old_value=old_value
        )
    values[index] = update.value
    return ReviewFieldChange(
        field=update.field,
        operation="set",
        old_value=old_value,
        new_value=update.value,
    )


def apply_field_updates(
    extraction: EMRExtraction,
    updates: list[ReviewFieldUpdate],
) -> tuple[EMRExtraction, list[ReviewFieldChange]]:
    """应用字段修正并重新校验；失败抛 ReviewEditError。"""
    if len(updates) > MAX_FIELD_UPDATES:
        raise ReviewEditError(f"单次最多修改 {MAX_FIELD_UPDATES} 个字段。")
    data = copy.deepcopy(extraction.model_dump(mode="json"))
    changes: list[ReviewFieldChange] = []

    # set 先应用；remove 按列表下标倒序，避免前面的删除导致后面的下标漂移。
    def removal_key(item: ReviewFieldUpdate) -> tuple[str, int]:
        segments = _parse_path(item.field)
        index = segments[-1][1] or 0
        return (item.field.rsplit(".", 1)[0], -index)

    sets = [item for item in updates if item.op == "set"]
    removals = [item for item in updates if item.op == "remove"]
    removals.sort(key=removal_key)
    for update in [*sets, *removals]:
        changes.append(_apply_one(data, update))

    try:
        reviewed = EMRExtraction.model_validate(data)
    except ValidationError as exc:
        first = exc.errors()[0]
        location = ".".join(str(part) for part in first.get("loc", ()))
        raise ReviewEditError(
            f"字段修改后不符合抽取结构：{location} {first.get('msg', '')}"
        ) from exc
    return reviewed, changes
