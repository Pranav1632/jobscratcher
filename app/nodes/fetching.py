"""Fetching node: binds the JSearch @tool to Gemini so the model drives tool calls."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from app.config import get_settings
from app.llm import get_chat_model
from app.state import AgentState
from app.tools.jobs_api import search_jobs_jsearch
from app.tracing import emit_trace

logger = logging.getLogger(__name__)


def fetch_postings(state: AgentState, llm: Any | None = None) -> dict[str, Any]:
    """Bind `search_jobs_jsearch` to the LLM, let it emit tool calls, and execute them safely."""
    settings = get_settings(require_keys=False)
    plan = state.get("search_plan") or {}
    tried = set(state.get("tried_queries") or [])

    primary_query = str(plan.get("primary_query") or f"{state.get('role', '')} in {state.get('location', '')}").strip()
    alt_queries = [str(q).strip() for q in (plan.get("alternative_queries") or []) if str(q).strip()]
    planned_queries = [q for q in [primary_query, *alt_queries] if q and q not in tried][:2]

    country = str(plan.get("country") or state.get("country") or "us").lower()[:2]
    date_posted = str(plan.get("date_posted") or "month")
    remote_only = bool(plan.get("remote_jobs_only", False))

    tool_calls_to_run: list[dict[str, Any]] = []
    emit_trace("step", f"Preparing tool calls for {len(planned_queries)} planned query(s)...", node="fetch_postings")

    if planned_queries:
        try:
            emit_trace("llm", "Asking Gemini to bind and emit JSearch @tool calls...", node="fetch_postings")
            model = llm or get_chat_model(temperature=0.0)
            model_with_tools = model.bind_tools([search_jobs_jsearch])
            ai_msg = model_with_tools.invoke(
                [
                    SystemMessage(
                        content=(
                            "You are executing a job search plan. Call `search_jobs_jsearch` for the planned "
                            "queries below that have not been tried yet. Do not repeat already-tried queries."
                        )
                    ),
                    HumanMessage(
                        content=(
                            f"Queries to run: {planned_queries}\n"
                            f"Country: {country}\n"
                            f"date_posted: {date_posted}\n"
                            f"num_pages: {settings.jsearch_num_pages}\n"
                            f"remote_jobs_only: {remote_only}"
                        )
                    ),
                ]
            )
            raw_tool_calls = getattr(ai_msg, "tool_calls", None) or []
            for tc in raw_tool_calls:
                args = tc.get("args") if isinstance(tc, dict) else getattr(tc, "args", None)
                if isinstance(args, dict) and str(args.get("query") or "").strip():
                    tool_calls_to_run.append(args)
        except Exception as exc:
            logger.warning("Model tool-call generation failed, using planned queries directly: %s", exc)

    # Deterministic fallback if model returned no tool calls or errored
    if not tool_calls_to_run and planned_queries:
        tool_calls_to_run = [
            {
                "query": q,
                "country": country,
                "date_posted": date_posted,
                "page": 1,
                "num_pages": settings.jsearch_num_pages,
                "remote_jobs_only": remote_only,
            }
            for q in planned_queries
        ]

    fetched_jobs: list[dict[str, Any]] = []
    newly_tried: list[str] = []
    errors: list[str] = []

    for args in tool_calls_to_run:
        q = str(args.get("query") or "").strip()
        if not q or q in tried or q in newly_tried:
            continue
        newly_tried.append(q)
        try:
            res = search_jobs_jsearch.invoke(args)
            if isinstance(res, dict):
                if res.get("error"):
                    errors.append(str(res["error"]))
                jobs = res.get("jobs") or []
                if isinstance(jobs, list):
                    fetched_jobs.extend(jobs)
            else:
                errors.append(f"Unexpected return type from search_jobs_jsearch for '{q}'.")
        except Exception as exc:
            msg = f"Tool execution error for query '{q}': {exc}"
            logger.exception(msg)
            errors.append(msg)

    return {
        "raw_jobs": fetched_jobs,
        "tried_queries": newly_tried,
        "api_errors": errors,
    }
