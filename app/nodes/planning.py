"""Search planning and broadening nodes."""

from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from app.config import get_settings
from app.llm import get_chat_model, invoke_structured_with_retry
from app.schemas.pipeline import SearchPlan
from app.state import AgentState
from app.tracing import emit_trace

logger = logging.getLogger(__name__)


def _with_startup_variant(plan_dict: dict[str, Any], role: str, location: str, include_startups: bool) -> dict[str, Any]:
    """Ensure at least one startup-focused query is included when startup coverage is requested."""
    if not include_startups:
        return plan_dict
    clean_role = (role or "Software Engineer").strip()
    clean_loc = (location or "").strip()
    startup_q = f"{clean_role} startup {clean_loc}".strip() if clean_loc else f"{clean_role} startup"
    alts = [str(q).strip() for q in (plan_dict.get("alternative_queries") or []) if str(q).strip()]
    if startup_q.lower() not in {q.lower() for q in [plan_dict.get("primary_query", ""), *alts]}:
        # Keep total planned queries compact (1 primary + up to 2 alternatives)
        alts = [startup_q, *alts][:2]
    plan_dict["alternative_queries"] = alts
    return plan_dict


def _fallback_initial_plan(state: AgentState) -> dict[str, Any]:
    role = (state.get("role") or "Software Engineer").strip()
    location = (state.get("location") or "United States").strip()
    country = (state.get("country") or "us").lower()[:2]
    work_mode = state.get("work_mode")
    plan = {
        "primary_query": f"{role} in {location}",
        "alternative_queries": [f"Senior {role} in {location}"],
        "country": country,
        "date_posted": "month",
        "remote_jobs_only": work_mode == "remote",
        "target_postings": get_settings(require_keys=False).min_postings_threshold,
        "rationale": "Fallback deterministic search plan.",
    }
    return _with_startup_variant(plan, role, location, bool(state.get("include_startups", False)))


def plan_search(state: AgentState, llm: Any | None = None) -> dict[str, Any]:
    """Create an initial query expansion plan from clarified hiring requirements."""
    settings = get_settings(require_keys=False)
    role = (state.get("role") or "").strip()
    location = (state.get("location") or "").strip()
    country = (state.get("country") or "us").lower()[:2]
    work_mode = state.get("work_mode")
    full_search = bool(state.get("full_search", False))
    include_startups = True if full_search else bool(state.get("include_startups", False))
    min_target = max(20, settings.min_postings_threshold) if full_search else settings.min_postings_threshold
    emit_trace("step", f"Planning search queries for '{role}' in '{location}'...", node="plan_search")

    try:
        model = llm or get_chat_model(temperature=0.0)
        startup_hint = (
            " Include one startup-targeted query variant (e.g. '<Role> startup <Location>') in alternative_queries."
            if include_startups
            else ""
        )
        plan = invoke_structured_with_retry(
            model,
            SearchPlan,
            [
                SystemMessage(
                    content=(
                        "Create a concise job search plan for the JSearch API. "
                        "Produce 1 `primary_query` ('<Role> in <Location>') and 1-2 closely related `alternative_queries` "
                        "(adjacent title variants). Use clean natural phrases without boolean operators (no OR/AND/quotes). "
                        "Set `remote_jobs_only=True` ONLY when work_mode is explicitly 'remote'. "
                        "Map `date_range_days` to `date_posted`: <=1->'today', <=3->'3days', <=7->'week', <=30->'month', >30->'all'."
                        + startup_hint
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
        plan_dict = _with_startup_variant(plan.model_dump(), role, location, include_startups)
        if not full_search and state.get("require_plan_approval") and not state.get("plan_approved"):
            queries_preview = [plan_dict.get("primary_query", ""), *(plan_dict.get("alternative_queries") or [])]
            emit_trace(
                "step",
                "Paused at HITL Stop #2: awaiting search plan approval",
                node="approve_plan",
                detail=f"Planned queries={json.dumps([q for q in queries_preview if q])} | date_posted={plan_dict.get('date_posted')}",
            )
        return {
            "search_plan": plan_dict,
            "target_postings": max(min_target, plan.target_postings),
            "retry_count": 0,
        }
    except Exception as exc:
        logger.warning("plan_search LLM failed, using deterministic fallback: %s", exc)
        return {
            "search_plan": _fallback_initial_plan(state),
            "target_postings": min_target,
            "retry_count": 0,
            "assumptions": [f"Search planning used deterministic fallback: {exc}"],
        }


def approve_plan(state: AgentState) -> dict[str, Any]:
    """Optional HITL stop #2: allow user to approve or customize the search plan before API fetching."""
    plan = dict(state.get("search_plan") or {})

    resume_payload = interrupt(
        {
            "type": "approve_plan",
            "reason": "Review, edit, or approve the planned search queries before calling external job APIs.",
            "questions": [
                "Approve these planned queries as-is, or enter comma-separated custom search queries to override:"
            ],
            "search_plan": plan,
        }
    )

    updated_plan = dict(plan)
    note = "Approved planned search queries."
    raw_text = ""

    if isinstance(resume_payload, dict):
        if isinstance(resume_payload.get("primary_query"), str) and resume_payload["primary_query"].strip():
            updated_plan["primary_query"] = resume_payload["primary_query"].strip()
        if isinstance(resume_payload.get("alternative_queries"), list):
            updated_plan["alternative_queries"] = [
                str(q).strip() for q in resume_payload["alternative_queries"] if str(q).strip()
            ]
        if resume_payload.get("date_posted"):
            updated_plan["date_posted"] = str(resume_payload["date_posted"]).strip()
        if "remote_jobs_only" in resume_payload:
            updated_plan["remote_jobs_only"] = bool(resume_payload["remote_jobs_only"])
        raw_text = json.dumps(resume_payload)
        note = f"Updated search plan from structured review: primary='{updated_plan.get('primary_query')}'."
    else:
        raw_text = str(resume_payload or "").strip()
        low = raw_text.lower()
        if low not in {"", "approve", "approved", "ok", "yes", "y", "go", "proceed"}:
            # Try JSON first, else split comma/newline-separated custom queries
            parsed_json: dict[str, Any] | None = None
            if raw_text.startswith("{"):
                try:
                    candidate = json.loads(raw_text)
                    if isinstance(candidate, dict):
                        parsed_json = candidate
                except ValueError:
                    parsed_json = None
            if parsed_json is not None:
                if isinstance(parsed_json.get("primary_query"), str) and parsed_json["primary_query"].strip():
                    updated_plan["primary_query"] = parsed_json["primary_query"].strip()
                if isinstance(parsed_json.get("alternative_queries"), list):
                    updated_plan["alternative_queries"] = [
                        str(q).strip() for q in parsed_json["alternative_queries"] if str(q).strip()
                    ]
                if parsed_json.get("date_posted"):
                    updated_plan["date_posted"] = str(parsed_json["date_posted"]).strip()
                if "remote_jobs_only" in parsed_json:
                    updated_plan["remote_jobs_only"] = bool(parsed_json["remote_jobs_only"])
                note = f"User edited search plan: primary='{updated_plan.get('primary_query')}'."
            else:
                custom_queries = [q.strip() for q in raw_text.replace("\n", ",").split(",") if q.strip()]
                if custom_queries:
                    updated_plan["primary_query"] = custom_queries[0]
                    updated_plan["alternative_queries"] = custom_queries[1:3]
                    note = f"User customized queries: {custom_queries[:3]}"

    qa_history = list(state.get("qa_history") or [])
    qa_history.append(
        {
            "question": "Approve or customize search plan queries",
            "answer": raw_text or "Approved",
        }
    )
    emit_trace("done", note, node="approve_plan")

    return {
        "search_plan": updated_plan,
        "plan_approved": True,
        "qa_history": qa_history,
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
            node_name="broaden_search",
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
