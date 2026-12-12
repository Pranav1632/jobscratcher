"""FastAPI bridge exposing the LangGraph Talent Market Scout Agent to the Next.js frontend."""

from __future__ import annotations

import logging
import os
import uuid
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langgraph.types import Command
from pydantic import BaseModel, Field

from app.config import ConfigurationError, get_settings
from app.graph import build_graph

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Talent Market Scout API",
    description="LangGraph human-in-the-loop API for the Next.js Talent Market Scout UI.",
    version="1.0.0",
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


def get_graph():
    """Return the active LangGraph runnable (patchable in tests)."""
    return _GRAPH


class StartRunRequest(BaseModel):
    request: str = Field(..., min_length=1, description="Natural-language hiring request.")


class ResumeRunRequest(BaseModel):
    answer: str = Field(default="", description="Clarifying answer from the user.")


class RunResponse(BaseModel):
    status: Literal["paused", "completed"]
    thread_id: str
    questions: list[str] = Field(default_factory=list)
    reason: str | None = None
    brief_json: dict[str, Any] | None = None
    brief_markdown: str | None = None


def _format_graph_output(thread_id: str, state: dict[str, Any]) -> RunResponse:
    interrupt_items = state.get("__interrupt__") or []
    if interrupt_items:
        first = interrupt_items[0]
        payload = getattr(first, "value", first) if not isinstance(first, dict) else first.get("value", first)
        questions: list[str] = []
        reason: str | None = None
        if isinstance(payload, dict):
            questions = [str(q) for q in (payload.get("questions") or [])]
            reason = str(payload.get("reason")) if payload.get("reason") else None
        elif payload is not None:
            questions = [str(payload)]
        return RunResponse(
            status="paused",
            thread_id=thread_id,
            questions=questions,
            reason=reason,
        )

    return RunResponse(
        status="completed",
        thread_id=thread_id,
        brief_json=state.get("brief_json"),
        brief_markdown=state.get("brief_markdown"),
    )


@app.get("/api/health")
def health() -> dict[str, str]:
    """Liveness check endpoint."""
    return {"status": "ok"}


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
    config = {"configurable": {"thread_id": thread_id}}

    try:
        state = get_graph().invoke({"raw_request": request_text}, config=config)
        return _format_graph_output(thread_id, state)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Error starting run on thread %s", thread_id)
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {exc}") from exc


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
