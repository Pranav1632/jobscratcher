"""Gemini LLM factory and resilient structured-output invocation helpers."""

from __future__ import annotations

import logging
from typing import Any, TypeVar

from langchain_core.messages import BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, ValidationError
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from app.config import get_settings

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class LLMInvocationError(RuntimeError):
    """Raised when an LLM call fails after retries or returns unparseable output."""


def _is_transient_llm_error(exc: BaseException) -> bool:
    """Identify transient rate-limit or network errors worth retrying."""
    msg = str(exc).lower()
    transient_markers = ("429", "resourceexhausted", "rate limit", "quota", "503", "500", "timeout", "unavailable")
    return any(marker in msg for marker in transient_markers)


def get_chat_model(temperature: float = 0.0) -> ChatGoogleGenerativeAI:
    """Construct the Gemini chat model configured via environment settings."""
    settings = get_settings(require_keys=True)
    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.google_api_key,
        temperature=temperature,
        max_retries=2,
    )


def invoke_structured_with_retry(
    llm: Any,
    schema: type[T],
    messages: list[BaseMessage],
) -> T:
    """Invoke `llm.with_structured_output(schema)` with retry on transient/validation errors."""

    @retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        retry=retry_if_exception(
            lambda e: isinstance(e, (ValidationError, ValueError)) or _is_transient_llm_error(e)
        ),
    )
    def _run() -> T:
        structured_llm = llm.with_structured_output(schema)
        result = structured_llm.invoke(messages)
        if result is None:
            raise ValueError(f"LLM returned None for schema {schema.__name__}.")
        if isinstance(result, schema):
            return result
        return schema.model_validate(result)

    try:
        return _run()
    except Exception as exc:
        logger.warning("Structured LLM call failed for %s: %s", schema.__name__, exc)
        raise LLMInvocationError(f"Structured output failed for {schema.__name__}: {exc}") from exc
