"""Typed LangGraph state schema for the Talent Market Scout Agent."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


def _merge_unique_strs(existing: list[str], incoming: list[str]) -> list[str]:
    """Append strings while preserving order and removing exact duplicates."""
    seen = set(existing or [])
    merged = list(existing or [])
    for item in incoming or []:
        if item and item not in seen:
            seen.add(item)
            merged.append(item)
    return merged


class AgentState(TypedDict, total=False):
    """Shared state passed across every LangGraph node and conditional edge."""

    # 1. Raw request & parsed hiring parameters
    raw_request: str
    user_id: str
    role: str
    location: str
    country: str  # ISO 3166-1 alpha-2 lowercase, e.g. 'us', 'in', 'ca', 'gb'
    experience: str | None
    work_mode: str | None  # 'remote' | 'onsite' | 'hybrid' | None
    currency: str  # 'USD', 'INR', 'CAD', 'GBP', etc.
    date_range_days: int
    remembered_preferences: dict[str, Any]

    # 2. Human-in-the-loop clarification
    is_clear: bool
    clarity_reason: str
    clarifying_questions: list[str]
    qa_history: list[dict[str, str]]
    strict_clarify: bool
    require_plan_approval: bool
    include_startups: bool
    full_search: bool
    plan_approved: bool

    # 3. Search planning & retries
    search_plan: dict[str, Any]
    tried_queries: Annotated[list[str], _merge_unique_strs]
    retry_count: int
    target_postings: int

    # 4. Fetching & cleaning
    raw_jobs: Annotated[list[dict[str, Any]], operator.add]
    unique_jobs: list[dict[str, Any]]
    normalized_salaries: list[dict[str, Any]]
    web_benchmarks: Annotated[list[dict[str, Any]], operator.add]
    api_errors: Annotated[list[str], _merge_unique_strs]

    # 5. Parallel batch analysis (Send API) & aggregation
    batch_extractions: Annotated[list[dict[str, Any]], operator.add]
    aggregated_metrics: dict[str, Any]
    assumptions: Annotated[list[str], _merge_unique_strs]

    # 6. Final structured output
    brief_json: dict[str, Any]
    brief_markdown: str


class BatchAnalysisInput(TypedDict, total=False):
    """Payload sent to each parallel `analyze_batch` worker via LangGraph Send API."""

    batch_id: int
    role: str
    location: str
    experience: str | None
    jobs_slice: list[dict[str, Any]]
