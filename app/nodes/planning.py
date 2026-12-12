"""Search planning and broadening nodes."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from app.config import get_settings
from app.llm import get_chat_model, invoke_structured_with_retry
from app.schemas.pipeline import SearchPlan
from app.state import AgentState
from app.tracing import emit_trace

logger = logging.getLogger(__name__)


def _fallback_initial_plan(state: AgentState) -> dict[str, Any]:
    role = (state.get("role") or "Software Engineer").strip()
    location = (state.get("location") or "United States").strip()
    country = (state.get("country") or "us").lower()[:2]
    work_mode = state.get("work_mode")
    return {
        "primary_query": f"{role} in {location}",
        "alternative_queries": [f"Senior {role} in {location}"],
        "country": country,
        "date_posted": "month",
        "remote_jobs_only": work_mode == "remote",
        "target_postings": get_settings(require_keys=False).min_postings_threshold,
        "rationale": "Fallback deterministic search plan.",
    }


def plan_search(state: AgentState, llm: Any | None = None) -> dict[str, Any]:
    """Create an initial query expansion plan from clarified hiring requirements."""
    settings = get_settings(require_keys=False)
    role = (state.get("role") or "").strip()
    location = (state.get("location") or "").strip()
    country = (state.get("country") or "us").lower()[:2]
    work_mode = state.get("work_mode")
    emit_trace("step", f"Planning search queries for '{role}' in '{location}'...", node="plan_search")

    try:
        model = llm or get_chat_model(temperature=0.0)
        plan = invoke_structured_with_retry(
            model,
            SearchPlan,
            [
                SystemMessage(
                    content=(
                        "Create a concise job search plan for JSearch API. "
                        "Produce 1 primary_query ('<Role> in <Location>') and 1-2 closely related alternative_queries "
                        "(e.g. adjacent title variants). Keep queries clean and concise to conserve API quota."
                    )
                ),
                HumanMessage(
                    content=(
                        f"Role: {role}\nLocation: {location}\nCountry: {country}\n"
                        f"Experience: {state.get('experience')}\nWork mode: {work_mode}\n"
                        f"Date range days: {state.get('date_range_days', 30)}"
                    )
                ),
            ],
            node_name="plan_search",
        )
        return {
            "search_plan": plan.model_dump(),
            "target_postings": max(settings.min_postings_threshold, plan.target_postings),
            "retry_count": 0,
        }
    except Exception as exc:
        logger.warning("plan_search LLM failed, using deterministic fallback: %s", exc)
        return {
            "search_plan": _fallback_initial_plan(state),
            "target_postings": settings.min_postings_threshold,
            "retry_count": 0,
            "assumptions": [f"Search planning used deterministic fallback: {exc}"],
        }


def broaden_search(state: AgentState, llm: Any | None = None) -> dict[str, Any]:
    """Broaden queries and date window when too few unique postings were found (max 2 retries)."""
    retry_count = int(state.get("retry_count") or 0) + 1
    tried = list(state.get("tried_queries") or [])
    role = (state.get("role") or "Software Engineer").strip()
    location = (state.get("location") or "United States").strip()
    country = (state.get("country") or "us").lower()[:2]

    try:
        model = llm or get_chat_model(temperature=0.2)
        plan = invoke_structured_with_retry(
            model,
            SearchPlan,
            [
                SystemMessage(
                    content=(
                        "Previous searches returned too few unique job postings. "
                        "Generate 1-2 BROADER search queries that have NOT been tried yet. "
                        "Broaden by using more general job titles, expanding a city to its metro/state/country, "
                        "and setting date_posted='all' and remote_jobs_only=False."
                    )
                ),
                HumanMessage(
                    content=(
                        f"Role: {role}\nLocation: {location}\nCountry: {country}\n"
                        f"Retry attempt: {retry_count}\n"
                        f"Unique postings found so far: {len(state.get('unique_jobs') or [])}\n"
                        f"Already tried queries (DO NOT REPEAT): {tried}"
                    )
                ),
            ],
        )
        plan_dict = plan.model_dump()
        plan_dict["date_posted"] = "all"
        plan_dict["remote_jobs_only"] = False
        # Guarantee at least one untried broadened query even if the LLM repeated an old one
        tried_set = set(tried)
        candidates = [plan_dict.get("primary_query", ""), *(plan_dict.get("alternative_queries") or [])]
        if not any(q and q not in tried_set for q in candidates):
            broad_role = role.replace("Senior ", "").replace("Junior ", "").replace("Lead ", "").strip() or role
            broad_loc = location.split(",")[-1].strip() if "," in location else location
            fallback_q = f"{broad_role} jobs" if f"{broad_role} in {broad_loc}" in tried_set else f"{broad_role} in {broad_loc}"
            if fallback_q in tried_set:
                fallback_q = f"{broad_role} {retry_count}"
            plan_dict["primary_query"] = fallback_q
        return {
            "search_plan": plan_dict,
            "retry_count": retry_count,
            "assumptions": [
                f"Broadened search (retry {retry_count}/2) because initial results were below threshold."
            ],
        }
    except Exception as exc:
        logger.warning("broaden_search LLM failed, using deterministic broadening: %s", exc)
        # Deterministic broadening: strip seniority adjectives or broaden location to country
        broad_role = role.replace("Senior ", "").replace("Junior ", "").replace("Lead ", "").strip()
        broad_loc = location.split(",")[-1].strip() if "," in location else location
        candidate = f"{broad_role} jobs" if f"{broad_role} in {broad_loc}" in tried else f"{broad_role} in {broad_loc}"
        return {
            "search_plan": {
                "primary_query": candidate,
                "alternative_queries": [f"{broad_role}"],
                "country": country,
                "date_posted": "all",
                "remote_jobs_only": False,
                "target_postings": int(state.get("target_postings") or 10),
                "rationale": "Deterministic broadened fallback.",
            },
            "retry_count": retry_count,
            "assumptions": [
                f"Broadened search deterministically (retry {retry_count}/2) after planner error: {exc}"
            ],
        }
