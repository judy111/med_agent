"""OpenAI 兼容模型适配层。

DeepSeek 开发环境和医院内网模型都走 OpenAI 兼容协议，只是 base_url /
model 不同。业务代码只依赖这里的 get_chat_model / structured_call。
"""

from __future__ import annotations

import json
import logging
from functools import lru_cache

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from .config import get_settings
from .context import estimate_tokens

logger = logging.getLogger(__name__)


class LLMUnavailableError(RuntimeError):
    """没有可用的模型客户端。"""


class PromptBudgetError(ValueError):
    """提示词预估 token 超过配置预算。"""


def ensure_prompt_budget(system_prompt: str, user_prompt: str) -> int:
    """调用前做一次保守 token 预算检查，避免把超长 prompt 发给模型。

    返回估算值，便于日志和测试。``LLM_MAX_PROMPT_TOKENS <= 0`` 时不限制。
    """
    limit = get_settings().llm_max_prompt_tokens
    estimated = estimate_tokens(system_prompt) + estimate_tokens(user_prompt)
    if limit > 0 and estimated > limit:
        raise PromptBudgetError(
            f"提示词预估 {estimated} tokens，超过上限 {limit}。"
            "请缩小对话/检索片段，或调大 LLM_MAX_PROMPT_TOKENS。"
        )
    return estimated


@lru_cache(maxsize=1)
def get_chat_model() -> ChatOpenAI | None:
    settings = get_settings()
    if settings.is_mock:
        return None
    # 内网模型可能不校验 Key，但 OpenAI SDK 要求非空字符串。
    api_key = settings.llm_api_key or "not-needed"
    return ChatOpenAI(
        model=settings.llm_model,
        api_key=api_key,
        base_url=settings.llm_base_url,
        temperature=settings.llm_temperature,
        timeout=settings.llm_timeout,
        max_tokens=settings.llm_max_tokens,
        max_retries=2,
    )


def require_chat_model() -> ChatOpenAI:
    model = get_chat_model()
    if model is None:
        raise LLMUnavailableError(
            "当前处于离线演示模式，未配置真实模型。请设置 LLM_API_KEY 后再试。"
        )
    return model


def message_text(message: object) -> str:
    """兼容 LangChain 新旧的 content 结构。"""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    return str(content)


def extract_json_object(text: str) -> dict:
    """从模型输出中提取第一个完整的 JSON 对象。"""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].lstrip()
    start = cleaned.find("{")
    if start == -1:
        raise ValueError("模型输出中没有 JSON 对象")
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(cleaned)):
        char = cleaned[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return json.loads(cleaned[start : index + 1])
    raise ValueError("模型输出中的 JSON 不完整")


def structured_call[T: BaseModel](
    schema: type[T],
    system_prompt: str,
    user_prompt: str,
) -> T:
    """优先使用 Function Calling 的结构化输出，失败时回退到 JSON 文本解析。"""
    model = require_chat_model()
    ensure_prompt_budget(system_prompt, user_prompt)
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    try:
        structured = model.with_structured_output(
            schema, method="function_calling", strict=False
        )
        result = structured.invoke(messages)
        if isinstance(result, schema):
            return result
        if isinstance(result, dict):
            return schema.model_validate(result)
        return schema.model_validate(result)
    except Exception as exc:  # noqa: BLE001 - 回退路径需要兜住供应商差异
        logger.warning("Function Calling 结构化输出失败，回退到 JSON 文本解析: %s", exc)

    schema_text = json.dumps(schema.model_json_schema(), ensure_ascii=False)
    fallback_system = (
        f"{system_prompt}\n\n"
        "你必须只输出一个 JSON 对象，不要输出 Markdown 代码块或任何解释。"
        f"JSON 必须符合以下 JSON Schema：\n{schema_text}"
    )
    ensure_prompt_budget(fallback_system, user_prompt)
    response = model.invoke(
        [SystemMessage(content=fallback_system), HumanMessage(content=user_prompt)]
    )
    data = extract_json_object(message_text(response))
    return schema.model_validate(data)


def plain_text_call(system_prompt: str, user_prompt: str, *, max_tokens: int = 512) -> str:
    model = require_chat_model()
    ensure_prompt_budget(system_prompt, user_prompt)
    response = model.invoke(
        [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)],
        max_tokens=max_tokens,
    )
    return message_text(response).strip()


@lru_cache(maxsize=1)
def get_embedding_model():
    """可选的 OpenAI 兼容 embedding 客户端；未配置返回 None。"""
    settings = get_settings()
    if not settings.dense_embeddings_enabled:
        return None
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.embedding_api_key or "not-needed",
        base_url=settings.embedding_base_url,
        check_embedding_ctx_length=False,
        request_timeout=min(settings.llm_timeout, 30.0),
        max_retries=1,
    )
