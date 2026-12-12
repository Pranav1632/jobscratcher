"""Cleaning node: deduplicates postings and normalizes salaries."""

from __future__ import annotations

from typing import Any

from app.state import AgentState
from app.tracing import emit_trace
from app.utils.deduplication import deduplicate_jobs
from app.utils.salary import normalize_salaries


def clean_and_dedupe(state: AgentState) -> dict[str, Any]:
    """Deduplicate accumulated raw postings and normalize all salary figures."""
    raw_jobs = list(state.get("raw_jobs") or [])
    target_currency = str(state.get("currency") or "USD").upper()
    emit_trace("step", f"Deduplicating {len(raw_jobs)} raw posting(s) & normalizing {target_currency} pay...", node="clean_and_dedupe")

    unique_jobs = deduplicate_jobs(raw_jobs)
    normalized_salaries, salary_notes = normalize_salaries(unique_jobs, target_currency=target_currency)

    return {
        "unique_jobs": unique_jobs,
        "normalized_salaries": normalized_salaries,
        "assumptions": salary_notes,
    }
