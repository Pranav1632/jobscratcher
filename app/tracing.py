"""Live execution tracing utility backed by LangGraph's custom stream writer."""

from __future__ import annotations

from typing import Any

from langgraph.config import get_stream_writer


def emit_trace(
    kind: str,
    message: str,
    node: str = "",
    detail: str = "",
) -> None:
    """Emit a real-time custom trace event during `graph.stream(..., stream_mode=['updates', 'custom'])`.

    Safe no-op when called outside a streaming LangGraph execution (e.g. `graph.invoke` or unit tests).
    """
    try:
        writer = get_stream_writer()
        payload: dict[str, Any] = {
            "kind": kind,
            "node": node,
            "message": message,
            "detail": detail,
        }
        writer(payload)
    except Exception:
        # Outside a LangGraph stream context, silently skip
        return
