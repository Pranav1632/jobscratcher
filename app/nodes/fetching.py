"""Fetching node: binds JSearch (plus Adzuna & Tavily/Exa fallbacks) to Gemini."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from app.config import get_settings
from app.llm import extract_usage_from_message, get_chat_model
from app.state import AgentState
from app.telemetry import record_llm_usage
from app.tools.jobs_api import (
    search_adzuna_jobs,
    search_ats_jobs,
    search_jobs_jsearch,
    search_market_benchmarks,
)
from app.tracing import emit_trace

logger = logging.getLogger(__name__)


def fetch_postings(state: AgentState, llm: Any | None = None) -> dict[str, Any]:
    """Bind `search_jobs_jsearch` to the LLM, run tool calls, and invoke fallbacks if needed."""
    settings = get_settings(require_keys=False)
    plan = state.get("search_plan") or {}
    tried = set(state.get("tried_queries") or [])

    role = str(state.get("role") or "").strip()
    location = str(state.get("location") or "").strip()
    primary_query = str(plan.get("primary_query") or f"{role} in {location}").strip()
    alt_queries = [str(q).strip() for q in (plan.get("alternative_queries") or []) if str(q).strip()]
    planned_queries = [q for q in [primary_query, *alt_queries] if q and q not in tried][:2]

    country = str(plan.get("country") or state.get("country") or "us").lower()[:2]
    date_posted = str(plan.get("date_posted") or "month")
    remote_only = bool(plan.get("remote_jobs_only", False))
    full_search = bool(state.get("full_search", False))
    desired_num_pages = max(2, settings.jsearch_num_pages) if full_search else settings.jsearch_num_pages

    tool_calls_to_run: list[dict[str, Any]] = []
    emit_trace("step", f"Preparing tool calls for {len(planned_queries)} planned query(s)...", node="fetch_postings")

    if planned_queries:
        try:
            emit_trace("llm", "Asking Gemini to bind and emit JSearch @tool calls...", node="fetch_postings")
            model = llm or get_chat_model()
            try:
                model_with_tools = model.bind_tools([search_jobs_jsearch])
                ai_msg = model_with_tools.invoke(
                    [
                        SystemMessage(
                            content=(
                                "You are executing a job search plan. Call `search_jobs_jsearch` once for each planned "
                                "query listed below, passing the exact `country`, `date_posted`, `num_pages`, and `remote_jobs_only` parameters. "
                                "Do not repeat already-tried queries and do not reply with prose."
                            )
                        ),
                        HumanMessage(
                            content=(
                                f"Queries to run: {planned_queries}\n"
                                f"Country: {country}\n"
                                f"date_posted: {date_posted}\n"
                                f"num_pages: {desired_num_pages}\n"
                                f"remote_jobs_only: {remote_only}"
                            )
                        ),
                    ]
                )
            except Exception as primary_exc:
                if llm is None:
                    fallbacks: list[tuple[str, str, str]] = []
                    if settings.gemini_fallback_model:
                        fallbacks.append((settings.gemini_fallback_model, settings.google_api_key, settings.gemini_fallback_model))
                    fb_keys = settings.google_api_fallback_keys or (
                        (settings.google_api_key_fallback,) if settings.google_api_key_fallback else ()
                    )
                    for idx_k, fb_key in enumerate(fb_keys, start=1):
                        if fb_key and fb_key != settings.google_api_key:
                            fallbacks.append((settings.gemini_model, fb_key, f"fallback key #{idx_k} ({settings.gemini_model})"))

                    ai_msg = None
                    last_err: Exception = primary_exc
                    for fb_model_name, fb_key, label in fallbacks:
                        emit_trace(
                            "retry",
                            f"Tool-binding falling back to {label}",
                            node="fetch_postings",
                            detail=str(last_err)[:120],
                        )
                        try:
                            fb_model = get_chat_model(model_name=fb_model_name, api_key=fb_key)
                            ai_msg = fb_model.bind_tools([search_jobs_jsearch]).invoke(
                                [
                                    SystemMessage(
                                        content=(
                                            "Call `search_jobs_jsearch` once for each planned query listed below with exact parameters."
                                        )
                                    ),
                                    HumanMessage(
                                        content=(
                                            f"Queries to run: {planned_queries}\nCountry: {country}\n"
                                            f"date_posted: {date_posted}\nnum_pages: {desired_num_pages}\n"
                                            f"remote_jobs_only: {remote_only}"
                                        )
                                    ),
                                ]
                            )
                            break
                        except Exception as fb_exc:
                            last_err = fb_exc
                    if ai_msg is None:
                        raise last_err
                else:
                    raise primary_exc

            usage = extract_usage_from_message(ai_msg)
            if usage is not None:
                model_label = str(getattr(model, "model", None) or settings.gemini_model)
                record_llm_usage(model_label, usage[0], usage[1], is_estimated=False)

            raw_tool_calls = getattr(ai_msg, "tool_calls", None) or []
            for tc in raw_tool_calls:
                args = tc.get("args") if isinstance(tc, dict) else getattr(tc, "args", None)
                if isinstance(args, dict) and str(args.get("query") or "").strip():
                    if full_search:
                        args = {**args, "num_pages": desired_num_pages}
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
                "num_pages": desired_num_pages,
                "remote_jobs_only": remote_only,
            }
            for q in planned_queries
        ]

    fetched_jobs: list[dict[str, Any]] = []
    newly_tried: list[str] = []
    errors: list[str] = []
    assumptions: list[str] = []

    if tool_calls_to_run:
        emit_trace(
            "info",
            f"Prepared {len(tool_calls_to_run)} @tool invocation(s)",
            node="fetch_postings",
            detail=f"Args: {json.dumps(tool_calls_to_run)}",
        )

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

    # Secondary fallback / co-primary supplementation: Adzuna Jobs API
    target_threshold = int(state.get("target_postings") or settings.min_postings_threshold)
    if (len(fetched_jobs) < target_threshold or full_search) and settings.adzuna_app_id and settings.adzuna_app_key:
        what_q = role or primary_query
        had_jsearch = len(fetched_jobs) > 0
        try:
            adz_res = search_adzuna_jobs.invoke(
                {"what": what_q, "where": location, "country": country, "max_days_old": 30, "page": 1}
            )
            if isinstance(adz_res, dict):
                if adz_res.get("error"):
                    errors.append(str(adz_res["error"]))
                adz_jobs = adz_res.get("jobs") or []
                if adz_jobs:
                    fetched_jobs.extend(adz_jobs)
                    assumptions.append(
                        f"Supplemented JSearch results ({len(fetched_jobs) - len(adz_jobs)} postings) with {len(adz_jobs)} Adzuna postings."
                        if had_jsearch
                        else "Used Adzuna API as secondary jobs fallback after JSearch returned 0 postings."
                    )
        except Exception as exc:
            errors.append(f"Adzuna fallback failed: {exc}")

    # Native ATS connectors (Greenhouse / Lever / Ashby) when startup boards or full search enabled
    retry_count = int(state.get("retry_count") or 0)
    if (
        (state.get("include_startups") or full_search)
        and settings.enable_ats_connectors
        and retry_count == 0
    ):
        try:
            ats_res = search_ats_jobs.invoke(
                {"role": role or primary_query, "location": location, "country": country, "max_postings": 15}
            )
            if isinstance(ats_res, dict):
                ats_jobs = ats_res.get("jobs") or []
                boards_queried = int(ats_res.get("boards_queried") or 0)
                if ats_jobs:
                    fetched_jobs.extend(ats_jobs)
                    assumptions.append(
                        f"Queried {boards_queried} native ATS board(s) (Greenhouse/Lever/Ashby) and added {len(ats_jobs)} structured startup posting(s) into unique_jobs."
                    )
        except Exception as exc:
            logger.warning("Native ATS connector skipped due to error: %s", exc)

    # Secondary enrichment: Tavily / Exa public salary benchmarks (when missing salaries) and startup boards (always when enabled)
    benchmarks: list[dict[str, Any]] = []
    has_benchmarks = bool(state.get("web_benchmarks"))
    if not has_benchmarks and (settings.tavily_api_key or settings.exa_api_key):
        has_any_salary = any(
            j.get("job_min_salary") is not None or j.get("job_max_salary") is not None
            for j in fetched_jobs
        )
        current_year = datetime.now(timezone.utc).year
        if not fetched_jobs or not has_any_salary:
            try:
                bench_res = search_market_benchmarks.invoke(
                    {"query": f"{role} salary and hiring demand in {location} {current_year}", "max_results": 3}
                )
                if isinstance(bench_res, dict) and bench_res.get("results"):
                    benchmarks.extend(bench_res["results"])
                    src = bench_res.get("source") or "web"
                    assumptions.append(
                        f"Included external web benchmarks via {src} (tagged Low directional confidence; snippets only, not counted as job postings)."
                    )
            except Exception as exc:
                logger.warning("Benchmark search skipped due to error: %s", exc)

        if state.get("include_startups") or full_search:
            try:
                startup_res = search_market_benchmarks.invoke(
                    {
                        "query": f"{role} hiring startup jobs {location}",
                        "max_results": 3,
                        "include_domains": [
                            "wellfound.com",
                            "ycombinator.com",
                            "cutshort.io",
                            "instahyre.com",
                            "boards.greenhouse.io",
                            "jobs.lever.co",
                            "jobs.ashbyhq.com",
                        ],
                    }
                )
                if isinstance(startup_res, dict) and startup_res.get("results"):
                    benchmarks.extend(startup_res["results"])
                    assumptions.append(
                        "Queried startup ATS & startup boards (Wellfound/YC/Greenhouse/Lever/Ashby/Cutshort) as web snippets (not counted in structured posting volume)."
                    )
            except Exception as exc:
                logger.warning("Startup web benchmark search skipped due to error: %s", exc)

    out: dict[str, Any] = {
        "raw_jobs": fetched_jobs,
        "tried_queries": newly_tried,
        "api_errors": errors,
    }
    if benchmarks:
        out["web_benchmarks"] = benchmarks
    if assumptions:
        out["assumptions"] = assumptions
    return out
