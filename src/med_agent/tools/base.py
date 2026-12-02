"""工具调用的统一失败分支：超时、空结果、格式错误、异常。"""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from typing import Any

from pydantic import BaseModel, ConfigDict

from ..schemas.tools import ToolStatus


class ToolResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    status: ToolStatus
    data: Any = None
    message: str = ""
    latency_ms: float = 0.0


def run_tool(
    func: Callable[[], Any],
    *,
    timeout_seconds: float = 2.0,
    empty_check: Callable[[Any], bool] | None = None,
    validate: Callable[[Any], Any] | None = None,
) -> ToolResult:
    """执行一个本地工具，并把所有失败形态转成可编排的 ToolResult。"""
    started = time.perf_counter()
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(func)
    try:
        raw = future.result(timeout=timeout_seconds)
    except FuturesTimeoutError:
        future.cancel()
        return ToolResult(
            status="timeout",
            message=f"工具执行超时（>{timeout_seconds}s）",
            latency_ms=round((time.perf_counter() - started) * 1000, 1),
        )
    except Exception as exc:  # noqa: BLE001 - 工具边界必须兜住所有异常
        return ToolResult(
            status="error",
            message=f"工具执行失败：{exc}",
            latency_ms=round((time.perf_counter() - started) * 1000, 1),
        )
    finally:
        executor.shutdown(wait=False, cancel_futures=True)

    latency = round((time.perf_counter() - started) * 1000, 1)
    if raw is None or (empty_check is not None and empty_check(raw)):
        return ToolResult(status="empty", data=raw, message="工具返回空结果", latency_ms=latency)

    if validate is not None:
        try:
            data = validate(raw)
        except Exception as exc:  # noqa: BLE001
            return ToolResult(
                status="invalid_response",
                data=raw,
                message=f"工具返回格式不合法：{exc}",
                latency_ms=latency,
            )
    else:
        data = raw
    return ToolResult(status="ok", data=data, latency_ms=latency)
