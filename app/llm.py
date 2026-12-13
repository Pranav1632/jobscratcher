"""Gemini LLM factory and resilient structured-output invocation helpers."""

from __future__ import annotations

import logging
from typing import Any, TypeVar

from langchain_core.messages import BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, ValidationError
from tenacity import (
    RetryCallState,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from app.config import get_settings
from app.tracing import emit_trace

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class LLMInvocationError(RuntimeError):
    """Raised when an LLM call fails after retries or returns unparseable output."""


def _is_transient_llm_error(exc: BaseException) -> bool:
    """Identify transient rate-limit, overload (503), or network errors worth retrying."""
    msg = str(exc).lower()
    transient_markers = (
        "429",
        "resourceexhausted",
        "rate limit",
        "quota",
        "503",
        "500",
        "timeout",
        "unavailable",
        "getaddrinfo",
        "connection",
        "ssl",
        "eof",
        "reset",
    )
    return any(marker in msg for marker in transient_markers)


def get_chat_model(
    temperature: float | None = None,
    model_name: str | None = None,
    api_key: str | None = None,
) -> ChatGoogleGenerativeAI:
    """Construct the Gemini chat model configured via environment settings."""
    settings = get_settings(require_keys=True)
    chosen = (model_name or settings.gemini_model).strip()
    chosen_key = (api_key or settings.google_api_key).strip()
    kwargs: dict[str, Any] = {
        "model": chosen,
        "google_api_key": chosen_key,
        "timeout": settings.request_timeout_seconds,
        "max_retries": 1,
    }
    if temperature is not None:
        kwargs["temperature"] = temperature
    return ChatGoogleGenerativeAI(**kwargs)


def _invoke_once_with_retry(
    llm: Any,
    schema: type[T],
    messages: list[BaseMessage],
    node_name: str,
    model_label: str,
) -> T:
    def _on_retry_sleep(retry_state: RetryCallState) -> None:
        exc = retry_state.outcome.exception() if retry_state.outcome else None
        emit_trace(
            "retry",
            f"Retrying {model_label} ({schema.__name__}) attempt {retry_state.attempt_number}/2",
            node=node_name,
            detail=str(exc)[:140] if exc else "transient error",
        )

    @retry(
        reraise=True,
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=1, max=4),
        before_sleep=_on_retry_sleep,
        retry=retry_if_exception(
            lambda e: isinstance(e, (ValidationError, ValueError)) or _is_transient_llm_error(e)
        ),
    )
    def _run() -> T:
        human_preview = ""
        for msg in reversed(messages):
            if getattr(msg, "content", None):
                human_preview = str(msg.content).replace("\n", " | ")[:220]
                break
        emit_trace(
            "llm",
            f"Calling {model_label} for {schema.__name__}...",
            node=node_name,
            detail=f"REQ schema={schema.__name__} | input={human_preview}" if human_preview else None,
        )
        structured_llm = llm.with_structured_output(schema)
        result = structured_llm.invoke(messages)
        if result is None:
            raise ValueError(f"LLM returned None for schema {schema.__name__}.")
        validated = result if isinstance(result, schema) else schema.model_validate(result)
        emit_trace(
            "llm",
            f"{model_label} returned {schema.__name__}",
            node=node_name,
            detail=f"RES {validated.model_dump_json()[:260]}",
        )
        return validated

    return _run()


def invoke_structured_with_retry(
    llm: Any,
    schema: type[T],
    messages: list[BaseMessage],
    node_name: str = "",
) -> T:
    """Invoke structured output with retry, fallback model, and fallback API key support."""
    settings = get_settings(require_keys=False)
    primary_label = str(getattr(llm, "model", None) or settings.gemini_model).replace("models/", "")

    try:
        return _invoke_once_with_retry(llm, schema, messages, node_name, primary_label)
    except Exception as primary_exc:
        last_exc: Exception = primary_exc
        if isinstance(llm, ChatGoogleGenerativeAI):
            attempts: list[tuple[str, str, str]] = []
            fb_model = settings.gemini_fallback_model
            if fb_model and fb_model != primary_label:
                attempts.append((fb_model, settings.google_api_key, f"fallback model {fb_model}"))
            fb_key = settings.google_api_key_fallback
            if fb_key and fb_key != settings.google_api_key:
                attempts.append((settings.gemini_model, fb_key, f"fallback API key ({settings.gemini_model})"))
                if fb_model and fb_model != settings.gemini_model:
                    attempts.append((fb_model, fb_key, f"fallback API key ({fb_model})"))

            for model_id, key_val, desc in attempts:
                emit_trace(
                    "retry",
                    f"Switching to {desc}...",
                    node=node_name,
                    detail=str(last_exc)[:120],
                )
                try:
                    fb_llm = get_chat_model(model_name=model_id, api_key=key_val)
                    return _invoke_once_with_retry(fb_llm, schema, messages, node_name, model_id)
                except Exception as fb_exc:
                    last_exc = fb_exc

        logger.warning("Structured LLM call failed for %s: %s", schema.__name__, last_exc)
        emit_trace(
            "warn",
            f"Gemini {schema.__name__} failed; activating deterministic fallback",
            node=node_name,
            detail=str(last_exc)[:160],
        )
        raise LLMInvocationError(f"Structured output failed for {schema.__name__}: {last_exc}") from last_exc
