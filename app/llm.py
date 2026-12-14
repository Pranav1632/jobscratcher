"""Gemini LLM factory and resilient structured-output invocation helpers."""

from __future__ import annotations

import inspect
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
from app.telemetry import record_llm_usage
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


def extract_usage_from_message(msg: Any) -> tuple[int, int] | None:
    """Extract (input_tokens, output_tokens) from a LangChain AIMessage if present."""
    if msg is None:
        return None
    usage = getattr(msg, "usage_metadata", None)
    if isinstance(usage, dict):
        in_tok = usage.get("input_tokens")
        out_tok = usage.get("output_tokens")
        if in_tok is not None or out_tok is not None:
            return int(in_tok or 0), int(out_tok or 0)
    resp_meta = getattr(msg, "response_metadata", None)
    if isinstance(resp_meta, dict):
        tok = resp_meta.get("token_usage") or resp_meta.get("usage_metadata")
        if isinstance(tok, dict):
            in_tok = tok.get("prompt_token_count") or tok.get("input_tokens") or tok.get("prompt_tokens")
            out_tok = tok.get("candidates_token_count") or tok.get("output_tokens") or tok.get("completion_tokens")
            if in_tok is not None or out_tok is not None:
                return int(in_tok or 0), int(out_tok or 0)
    return None


def _supports_include_raw(llm: Any) -> bool:
    if isinstance(llm, ChatGoogleGenerativeAI):
        return True
    try:
        sig = inspect.signature(llm.with_structured_output)
        return "include_raw" in sig.parameters
    except Exception:
        return False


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
        use_raw = _supports_include_raw(llm)
        if use_raw:
            structured_llm = llm.with_structured_output(schema, include_raw=True)
            raw_bundle = structured_llm.invoke(messages)
            if isinstance(raw_bundle, dict) and "parsed" in raw_bundle:
                if raw_bundle.get("parsing_error") is not None and raw_bundle.get("parsed") is None:
                    raise ValueError(f"Structured output parsing failed: {raw_bundle['parsing_error']}")
                result = raw_bundle.get("parsed")
                raw_msg = raw_bundle.get("raw")
            else:
                result = raw_bundle
                raw_msg = None
        else:
            structured_llm = llm.with_structured_output(schema)
            result = structured_llm.invoke(messages)
            raw_msg = None

        if result is None:
            raise ValueError(f"LLM returned None for schema {schema.__name__}.")
        validated = result if isinstance(result, schema) else schema.model_validate(result)

        usage = extract_usage_from_message(raw_msg)
        if usage is not None:
            record_llm_usage(model_label, usage[0], usage[1], is_estimated=False)
        else:
            prompt_chars = sum(len(str(getattr(m, "content", ""))) for m in messages)
            out_chars = len(validated.model_dump_json())
            record_llm_usage(
                model_label,
                max(1, prompt_chars // 4),
                max(1, out_chars // 4),
                is_estimated=True,
            )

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
            fallback_keys = settings.google_api_fallback_keys or (
                (settings.google_api_key_fallback,) if settings.google_api_key_fallback else ()
            )
            for key_idx, fb_key in enumerate(fallback_keys, start=1):
                if not fb_key or fb_key == settings.google_api_key:
                    continue
                attempts.append(
                    (settings.gemini_model, fb_key, f"fallback API key #{key_idx} ({settings.gemini_model})")
                )
                if fb_model and fb_model != settings.gemini_model:
                    attempts.append((fb_model, fb_key, f"fallback API key #{key_idx} ({fb_model})"))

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
