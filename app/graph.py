"""LangGraph StateGraph orchestration for the Talent Market Scout Agent."""

from __future__ import annotations

from functools import partial
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore
from langgraph.types import Send

from app.config import get_settings
from app.persistence import create_checkpointer, create_store
from app.nodes.analysis import aggregate_metrics, analyze_batch
from app.nodes.clarification import clarify_user
from app.nodes.cleaning import clean_and_dedupe
from app.nodes.fetching import fetch_postings
from app.nodes.intake import intake_request
from app.nodes.planning import approve_plan, broaden_search, plan_search
from app.nodes.reporting import write_brief
from app.state import AgentState, BatchAnalysisInput


def route_clarity(state: AgentState) -> str:
    """Conditional edge 1: pause for clarification when ambiguous, else plan search."""
    return "plan_search" if state.get("is_clear") else "clarify_user"


def route_after_plan(state: AgentState) -> str:
    """Optional HITL gate #2: pause for user plan approval before calling external job APIs."""
    if state.get("full_search"):
        return "fetch_postings"
    if state.get("require_plan_approval") and not state.get("plan_approved"):
        return "approve_plan"
    return "fetch_postings"


def route_volume_or_dispatch(state: AgentState) -> str | list[Send]:
    """Conditional edge 2: broaden if too few postings (<=2 retries), else fan out batches via Send."""
    settings = get_settings(require_keys=False)
    unique_jobs = state.get("unique_jobs") or []
    retry_count = int(state.get("retry_count") or 0)
    threshold = int(state.get("target_postings") or settings.min_postings_threshold)
    threshold = max(1, threshold)

    if len(unique_jobs) < threshold and retry_count < settings.max_broaden_retries:
        return "broaden_search"

    if not unique_jobs:
        return "aggregate_metrics"

    batch_size = max(1, settings.analysis_batch_size)
    role = str(state.get("role") or "")
    location = str(state.get("location") or "")
    experience = state.get("experience")

    sends: list[Send] = []
    for batch_idx, start in enumerate(range(0, len(unique_jobs), batch_size)):
        payload: BatchAnalysisInput = {
            "batch_id": batch_idx,
            "role": role,
            "location": location,
            "experience": experience,
            "jobs_slice": unique_jobs[start : start + batch_size],
        }
        sends.append(Send("analyze_batch", payload))

    return sends


def build_graph(
    llm: Any | None = None,
    checkpointer: Any | None = None,
    store: BaseStore | None = None,
):
    """Compile the Talent Market Scout LangGraph workflow."""
    builder = StateGraph(AgentState)

    builder.add_node("intake_request", partial(intake_request, llm=llm))
    builder.add_node("clarify_user", partial(clarify_user, llm=llm))
    builder.add_node("plan_search", partial(plan_search, llm=llm))
    builder.add_node("approve_plan", approve_plan)
    builder.add_node("fetch_postings", partial(fetch_postings, llm=llm))
    builder.add_node("clean_and_dedupe", clean_and_dedupe)
    builder.add_node("broaden_search", partial(broaden_search, llm=llm))
    builder.add_node("analyze_batch", partial(analyze_batch, llm=llm))
    builder.add_node("aggregate_metrics", aggregate_metrics)
    builder.add_node("write_brief", partial(write_brief, llm=llm))

    builder.add_edge(START, "intake_request")
    builder.add_conditional_edges(
        "intake_request",
        route_clarity,
        {"plan_search": "plan_search", "clarify_user": "clarify_user"},
    )
    builder.add_edge("clarify_user", "plan_search")
    builder.add_conditional_edges(
        "plan_search",
        route_after_plan,
        {"approve_plan": "approve_plan", "fetch_postings": "fetch_postings"},
    )
    builder.add_edge("approve_plan", "fetch_postings")
    builder.add_edge("fetch_postings", "clean_and_dedupe")
    builder.add_conditional_edges(
        "clean_and_dedupe",
        route_volume_or_dispatch,
        ["broaden_search", "analyze_batch", "aggregate_metrics"],
    )
    builder.add_edge("broaden_search", "fetch_postings")
    builder.add_edge("analyze_batch", "aggregate_metrics")
    builder.add_edge("aggregate_metrics", "write_brief")
    builder.add_edge("write_brief", END)

    return builder.compile(
        checkpointer=checkpointer or create_checkpointer(),
        store=store or create_store(),
    )
