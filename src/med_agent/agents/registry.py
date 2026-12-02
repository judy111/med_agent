"""工具注册表。

只做能力声明与查找，不负责执行。协调层通过名字声明依赖，
测试可以断言某个能力是否注册、风险等级是否合理。
"""

from __future__ import annotations

from .contracts import RiskLevel, ToolSpec


class ToolRegistry:
    def __init__(self) -> None:
        self._specs: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> ToolSpec:
        if spec.name in self._specs:
            raise ValueError(f"工具已注册：{spec.name}")
        self._specs[spec.name] = spec
        return spec

    def get(self, name: str) -> ToolSpec | None:
        return self._specs.get(name)

    def require(self, name: str) -> ToolSpec:
        spec = self.get(name)
        if spec is None:
            raise KeyError(f"工具未注册：{name}")
        return spec

    def names(self) -> list[str]:
        return sorted(self._specs)

    def by_risk(self, risk: RiskLevel) -> list[ToolSpec]:
        return [spec for spec in self._specs.values() if spec.risk == risk]

    def __len__(self) -> int:
        return len(self._specs)


DEFAULT_REGISTRY = ToolRegistry()


def register_tool(spec: ToolSpec) -> ToolSpec:
    return DEFAULT_REGISTRY.register(spec)
