"""FastAPI bridge exposing the LangGraph Talent Market Scout Agent (sync + SSE streaming)."""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from typing import Any, Iterator, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from langgraph.types import Command
from pydantic import BaseModel, Field

from app.config import ConfigurationError, get_settings
from app.graph import build_graph
from app.memory import clear_user_preferences, get_default_store, load_user_preferences

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Talent Market Scout API",
    description="LangGraph human-in-the-loop API for the Next.js Talent Market Scout UI.",
    version="1.1.0",
)

_allowed_origins = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]
if extra_origin := os.getenv("FRONTEND_ORIGIN", "").strip():
    _allowed_origins.append(extra_origin)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Shared compiled graph with MemorySaver so paused threads resume across HTTP requests
_GRAPH = build_graph()

_NODE_LABELS: dict[str, str] = {
    "intake_request": "Intake & Ambiguity Check",
    "clarify_user": "Human Clarification",
    "plan_search": "Search Planning",
    "fetch_postings": "Fetching Jobs (JSearch @tool)",
    "clean_and_dedupe": "Cleaning & Deduplication",
    "broaden_search": "Broadening Search",
    "analyze_batch": "Parallel Batch Analysis",
    "aggregate_metrics": "Pandas Metric Aggregation",
    "write_brief": "Structured Brief Synthesis",
}


def get_graph():
    """Return the active LangGraph runnable (patchable in tests)."""
    return _GRAPH


class StartRunRequest(BaseModel):
    request: str = Field(..., min_length=1, description="Natural-language hiring request.")
    user_id: str = Field(
        default="default",
        description="User/recruiter identifier for LangGraph Store long-term preferences.",
    )
    strict_clarify: bool = Field(
        default=False,
        description="Ask about missing experience/work mode even when role and city are specified.",
    )
    require_plan_approval: bool = Field(
        default=False,
        description="Pause at HITL Stop #2 after search planning to review/edit queries before API calls.",
    )
    include_startups: bool = Field(
        default=False,
        description="Include startup-targeted queries and startup job boards alongside enterprise postings.",
    )


class ResumeRunRequest(BaseModel):
    answer: str = Field(default="", description="Clarifying answer or plan override from the user.")


class RunResponse(BaseModel):
    status: Literal["paused", "completed"]
    thread_id: str
    pause_type: Literal["clarify", "approve_plan"] | None = None
    search_plan: dict[str, Any] | None = None
    questions: list[str] = Field(default_factory=list)
    reason: str | None = None
    brief_json: dict[str, Any] | None = None
    brief_markdown: str | None = None


def _extract_interrupt_fields(
    interrupt_items: Any,
) -> tuple[list[str], str | None, Literal["clarify", "approve_plan"], dict[str, Any] | None]:
    items = list(interrupt_items) if interrupt_items else []
    if not items:
        return [], None, "clarify", None
    first = items[0]
    payload = getattr(first, "value", first) if not isinstance(first, dict) else first.get("value", first)
    questions: list[str] = []
    reason: str | None = None
    pause_type: Literal["clarify", "approve_plan"] = "clarify"
    search_plan: dict[str, Any] | None = None
    if isinstance(payload, dict):
        questions = [str(q) for q in (payload.get("questions") or [])]
        reason = str(payload.get("reason")) if payload.get("reason") else None
        if payload.get("type") == "approve_plan":
            pause_type = "approve_plan"
        if isinstance(payload.get("search_plan"), dict):
            search_plan = payload.get("search_plan")
    elif payload is not None:
        questions = [str(payload)]
    return questions, reason, pause_type, search_plan


def _format_graph_output(thread_id: str, state: dict[str, Any]) -> RunResponse:
    interrupt_items = state.get("__interrupt__") or []
    if interrupt_items:
        questions, reason, pause_type, search_plan = _extract_interrupt_fields(interrupt_items)
        return RunResponse(
            status="paused",
            thread_id=thread_id,
            pause_type=pause_type,
            search_plan=search_plan,
            questions=questions,
            reason=reason,
        )

    return RunResponse(
        status="completed",
        thread_id=thread_id,
        brief_json=state.get("brief_json"),
        brief_markdown=state.get("brief_markdown"),
    )


def _summarize_node_update(node_name: str, update: Any) -> str:
    if not isinstance(update, dict):
        return "Completed"
    if node_name == "intake_request":
        if update.get("is_clear"):
            return f"Clear ({update.get('role', '')} in {update.get('location', '')})"
        return "Ambiguous — pausing for user clarification"
    if node_name == "clarify_user":
        return f"Updated role: {update.get('role', '')} ({update.get('location', '')})"
    if node_name == "plan_search":
        plan = update.get("search_plan") or {}
        return f"Query: {plan.get('primary_query', '')}"
    if node_name == "approve_plan":
        plan = update.get("search_plan") or {}
        return f"Approved: {plan.get('primary_query', '')}"
    if node_name == "broaden_search":
        return f"Retry {update.get('retry_count', 1)}/2"
    if node_name == "fetch_postings":
        count = len(update.get("raw_jobs") or [])
        errs = len(update.get("api_errors") or [])
        return f"Fetched {count} posting(s)" + (f" ({errs} API warning)" if errs else "")
    if node_name == "clean_and_dedupe":
        return f"{len(update.get('unique_jobs') or [])} unique postings retained"
    if node_name == "analyze_batch":
        return f"Extracted skills for {len(update.get('batch_extractions') or [])} postings"
    if node_name == "aggregate_metrics":
        metrics = update.get("aggregated_metrics") or {}
        return f"Analysed {metrics.get('total_postings', 0)} postings"
    if node_name == "write_brief":
        return "JSON & Markdown brief ready"
    return "Completed"


def _sse_event(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _stream_graph_execution(
    graph: Any,
    input_payload: Any,
    thread_id: str,
    user_id: str = "default",
) -> Iterator[str]:
    config = {"configurable": {"thread_id": thread_id, "user_id": user_id}}
    started_at = time.perf_counter()
    yield _sse_event("started", {"thread_id": thread_id})

    interrupt_items: Any = None
    try:
        for item in graph.stream(input_payload, config=config, stream_mode=["updates", "custom"]):
            if isinstance(item, tuple) and len(item) == 2:
                mode, chunk = item
            else:
                mode, chunk = "updates", item

            elapsed_ms = int((time.perf_counter() - started_at) * 1000)

            if mode == "custom" and isinstance(chunk, dict):
                yield _sse_event(
                    "trace",
                    {
                        "kind": str(chunk.get("kind") or "info"),
                        "node": str(chunk.get("node") or ""),
                        "message": str(chunk.get("message") or ""),
                        "detail": str(chunk.get("detail") or ""),
                        "elapsed_ms": elapsed_ms,
                    },
                )
                continue

            if not isinstance(chunk, dict):
                continue
            if "__interrupt__" in chunk:
                interrupt_items = chunk["__interrupt__"]
                continue
            for node_name, node_update in chunk.items():
                yield _sse_event(
                    "node",
                    {
                        "node": node_name,
                        "label": _NODE_LABELS.get(node_name, node_name),
                        "detail": _summarize_node_update(node_name, node_update),
                        "elapsed_ms": elapsed_ms,
                    },
                )

        snapshot = graph.get_state(config)
        values = dict(snapshot.values) if snapshot and snapshot.values else {}
        if interrupt_items:
            values["__interrupt__"] = interrupt_items
        elif snapshot and getattr(snapshot, "tasks", None):
            task_interrupts = [
                intr
                for task in snapshot.tasks
                for intr in (getattr(task, "interrupts", None) or [])
            ]
            if task_interrupts:
                values["__interrupt__"] = task_interrupts

        final_resp = _format_graph_output(thread_id, values)
        event_name = "paused" if final_resp.status == "paused" else "completed"
        yield _sse_event(event_name, final_resp.model_dump())
    except Exception as exc:
        logger.exception("Error streaming run on thread %s", thread_id)
        yield _sse_event("error", {"detail": f"Agent execution failed: {exc}", "thread_id": thread_id})


@app.get("/health")
@app.get("/api/health")
def health() -> dict[str, str]:
    """Liveness check endpoint."""
    return {"status": "ok"}


@app.get("/api/preferences")
def get_preferences(user_id: str = "default") -> dict[str, Any]:
    """Return remembered recruiter preferences from LangGraph Store."""
    clean_uid = (user_id or "default").strip() or "default"
    store = getattr(get_graph(), "store", None) or get_default_store()
    return {"user_id": clean_uid, "preferences": load_user_preferences(store, clean_uid)}


@app.delete("/api/preferences")
def reset_preferences(user_id: str = "default") -> dict[str, Any]:
    """Clear remembered recruiter preferences from LangGraph Store."""
    clean_uid = (user_id or "default").strip() or "default"
    store = getattr(get_graph(), "store", None) or get_default_store()
    clear_user_preferences(store, clean_uid)
    return {"user_id": clean_uid, "preferences": {}}


def _build_initial_state(body: StartRunRequest) -> dict[str, Any]:
    return {
        "raw_request": body.request.strip(),
        "user_id": (body.user_id or "default").strip() or "default",
        "strict_clarify": body.strict_clarify,
        "require_plan_approval": body.require_plan_approval,
        "include_startups": body.include_startups,
    }


@app.post("/api/runs", response_model=RunResponse)
def start_run(body: StartRunRequest) -> RunResponse:
    """Start a new Talent Market Scout graph run on a fresh thread_id."""
    request_text = body.request.strip()
    if not request_text:
        raise HTTPException(status_code=400, detail="Hiring request cannot be empty.")

    try:
        get_settings(require_keys=True)
    except ConfigurationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    thread_id = str(uuid.uuid4())
    clean_uid = (body.user_id or "default").strip() or "default"
    config = {"configurable": {"thread_id": thread_id, "user_id": clean_uid}}

    try:
        state = get_graph().invoke(_build_initial_state(body), config=config)
        return _format_graph_output(thread_id, state)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Error starting run on thread %s", thread_id)
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {exc}") from exc


@app.post("/api/runs/stream")
def start_run_stream(body: StartRunRequest) -> StreamingResponse:
    """Stream live LangGraph node updates via Server-Sent Events (SSE)."""
    request_text = body.request.strip()
    if not request_text:
        raise HTTPException(status_code=400, detail="Hiring request cannot be empty.")

    try:
        get_settings(require_keys=True)
    except ConfigurationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    thread_id = str(uuid.uuid4())
    clean_uid = (body.user_id or "default").strip() or "default"
    return StreamingResponse(
        _stream_graph_execution(get_graph(), _build_initial_state(body), thread_id, user_id=clean_uid),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )


@app.post("/api/runs/{thread_id}/resume", response_model=RunResponse)
def resume_run(thread_id: str, body: ResumeRunRequest) -> RunResponse:
    """Resume a paused HITL run using LangGraph Command(resume=...)."""
    try:
        get_settings(require_keys=True)
    except ConfigurationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    graph = get_graph()
    config = {"configurable": {"thread_id": thread_id}}

    try:
        snapshot = graph.get_state(config)
        if not snapshot or not snapshot.values:
            raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found or expired.")

        state = graph.invoke(Command(resume=body.answer.strip()), config=config)
        return _format_graph_output(thread_id, state)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Error resuming run on thread %s", thread_id)
        raise HTTPException(status_code=500, detail=f"Failed to resume run: {exc}") from exc


@app.post("/api/runs/{thread_id}/resume/stream")
def resume_run_stream(thread_id: str, body: ResumeRunRequest) -> StreamingResponse:
    """Resume a paused HITL run and stream subsequent LangGraph node updates via SSE."""
    try:
        get_settings(require_keys=True)
    except ConfigurationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    graph = get_graph()
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = graph.get_state(config)
    if not snapshot or not snapshot.values:
        raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found or expired.")

    return StreamingResponse(
        _stream_graph_execution(graph, Command(resume=body.answer.strip()), thread_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )
