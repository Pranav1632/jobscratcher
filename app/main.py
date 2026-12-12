"""CLI entrypoint for running the Talent Market Scout Agent end-to-end."""

from __future__ import annotations

import argparse
import json
import re
import sys
import uuid
from pathlib import Path
from typing import Any

from langgraph.types import Command

from app.config import ConfigurationError, get_settings
from app.graph import build_graph


def _slugify(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", (text or "brief").lower()).strip("_")
    return cleaned[:48] or "brief"


def run_agent_interactive(
    request_text: str,
    output_dir: Path | None = None,
    output_name: str | None = None,
) -> dict[str, Any]:
    """Run the compiled LangGraph workflow, handling HITL interrupts via stdin."""
    get_settings(require_keys=True)
    graph = build_graph()
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    state = graph.invoke({"raw_request": request_text}, config=config)

    while "__interrupt__" in state and state["__interrupt__"]:
        interrupt_items = state["__interrupt__"]
        first = interrupt_items[0]
        payload = getattr(first, "value", first) if not isinstance(first, dict) else first.get("value", first)

        print("\n[Clarification Needed]")
        if isinstance(payload, dict):
            if payload.get("reason"):
                print(f"Reason: {payload['reason']}")
            for idx, q in enumerate(payload.get("questions") or [], start=1):
                print(f"  {idx}. {q}")
        else:
            print(f"  {payload}")

        try:
            user_answer = input("\nYour answer: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nInput cancelled; proceeding with default fallback.")
            user_answer = ""

        state = graph.invoke(Command(resume=user_answer), config=config)

    brief_json = state.get("brief_json") or {}
    brief_md = state.get("brief_markdown") or ""

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = output_name or _slugify(f"{brief_json.get('role', '')}_{brief_json.get('location', '')}")
        json_path = output_dir / f"{stem}.json"
        md_path = output_dir / f"{stem}.md"
        json_path.write_text(json.dumps(brief_json, indent=2), encoding="utf-8")
        md_path.write_text(brief_md, encoding="utf-8")
        print(f"\nSaved JSON -> {json_path}")
        print(f"Saved Markdown -> {md_path}")

    return state


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent (Phase 1)")
    parser.add_argument("request", nargs="*", help="Hiring request, e.g. 'Data Analyst, Bangalore'")
    parser.add_argument("--out-dir", default="samples", help="Directory to save JSON and Markdown briefs.")
    parser.add_argument("--name", default=None, help="Optional output filename stem.")
    args = parser.parse_args(argv)

    request_text = " ".join(args.request).strip()
    if not request_text:
        try:
            request_text = input("Enter hiring request (e.g. 'Data Analyst, Bangalore'): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAborted.", file=sys.stderr)
            return 1

    try:
        final_state = run_agent_interactive(
            request_text=request_text,
            output_dir=Path(args.out_dir) if args.out_dir else None,
            output_name=args.name,
        )
    except ConfigurationError as exc:
        print(f"[Configuration Error] {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"[Fatal Error] Agent execution failed: {exc}", file=sys.stderr)
        return 1

    print("\n" + "=" * 60)
    print(final_state.get("brief_markdown") or "No brief generated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
