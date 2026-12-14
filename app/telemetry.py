"""Thread-safe per-run LLM token, external API call, cache hit, and cost metering."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

from langgraph.config import get_config

# Approximate USD per 1M tokens (input, output) for cost transparency in RunNotes.
_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.075, 0.30),
    "gemini-3.5-flash": (0.15, 0.60),
    "gemini-3.8-flash": (0.15, 0.60),
    "gemini-2.5-flash-lite": (0.075, 0.30),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-embedding-001": (0.02, 0.0),
}
_DEFAULT_PRICING = (0.15, 0.60)


def _current_thread_key(thread_id: str | None = None) -> str:
    if thread_id and str(thread_id).strip():
        return str(thread_id).strip()
    try:
        cfg = get_config()
        if isinstance(cfg, dict):
            tid = (cfg.get("configurable") or {}).get("thread_id")
            if tid and str(tid).strip():
                return str(tid).strip()
    except Exception:
        pass
    return "__default__"


def estimate_model_cost_usd(model_name: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate USD cost for a Gemini call using public per-1M token tier rates."""
    clean = (model_name or "").lower().replace("models/", "").strip()
    in_rate, out_rate = _DEFAULT_PRICING
    for key, rates in _MODEL_PRICING_PER_1M.items():
        if key in clean:
            in_rate, out_rate = rates
            break
    cost = (max(0, input_tokens) / 1_000_000.0) * in_rate + (
        max(0, output_tokens) / 1_000_000.0
    ) * out_rate
    return round(cost, 6)


@dataclass
class _RunAccumulator:
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    exact_calls: int = 0
    estimated_calls: int = 0
    cache_hits: int = 0
    external_api_calls: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        if self.exact_calls > 0 and self.estimated_calls == 0:
            mode = "exact"
        elif self.exact_calls > 0 and self.estimated_calls > 0:
            mode = "mixed"
        elif self.estimated_calls > 0:
            mode = "estimated"
        else:
            mode = "none"
        return {
            "llm_calls": self.llm_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.input_tokens + self.output_tokens,
            "estimated_cost_usd": round(self.estimated_cost_usd, 6),
            "external_api_calls": dict(self.external_api_calls),
            "cache_hits": self.cache_hits,
            "token_tracking_mode": mode,
        }


_LOCK = threading.RLock()
_RUNS: dict[str, _RunAccumulator] = {}


def reset_run_telemetry(thread_id: str | None = None) -> None:
    """Clear accumulated telemetry for a fresh run."""
    key = _current_thread_key(thread_id)
    with _LOCK:
        _RUNS[key] = _RunAccumulator()


def record_llm_usage(
    model_name: str,
    input_tokens: int,
    output_tokens: int,
    *,
    is_estimated: bool = False,
    thread_id: str | None = None,
) -> None:
    """Accumulate LLM call count, token usage, and estimated USD cost for the active thread."""
    key = _current_thread_key(thread_id)
    in_tok = max(0, int(input_tokens))
    out_tok = max(0, int(output_tokens))
    cost = estimate_model_cost_usd(model_name, in_tok, out_tok)
    with _LOCK:
        acc = _RUNS.setdefault(key, _RunAccumulator())
        acc.llm_calls += 1
        acc.input_tokens += in_tok
        acc.output_tokens += out_tok
        acc.estimated_cost_usd += cost
        if is_estimated:
            acc.estimated_calls += 1
        else:
            acc.exact_calls += 1


def record_api_call(
    provider: str,
    *,
    cache_hit: bool = False,
    thread_id: str | None = None,
) -> None:
    """Record an external API call or SQLite cache hit for the active thread."""
    key = _current_thread_key(thread_id)
    clean_prov = (provider or "unknown").strip().lower()
    with _LOCK:
        acc = _RUNS.setdefault(key, _RunAccumulator())
        if cache_hit:
            acc.cache_hits += 1
        else:
            acc.external_api_calls[clean_prov] = acc.external_api_calls.get(clean_prov, 0) + 1


def get_run_telemetry(thread_id: str | None = None) -> dict[str, Any]:
    """Return a snapshot dict of token, API, cache, and cost metrics for the active thread."""
    key = _current_thread_key(thread_id)
    with _LOCK:
        acc = _RUNS.get(key)
        return acc.to_dict() if acc is not None else _RunAccumulator().to_dict()
