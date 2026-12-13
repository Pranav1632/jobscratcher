"""Human-in-the-loop clarification node using LangGraph interrupt()."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from app.llm import get_chat_model, invoke_structured_with_retry
from app.memory import resolve_user_id, save_user_preferences
from app.state import AgentState

logger = logging.getLogger(__name__)

_VAGUE_ANSWERS = {"", "any", "anything", "whatever", "not sure", "don't know", "idk", "skip", "na", "n/a", "none"}


class ClarifiedFields(BaseModel):
    """Refined hiring parameters after incorporating the user's clarification."""

    role: str = Field(..., description="Refined specific job role.")
    location: str = Field(..., description="Refined location.")
    country: str = Field(default="us", description="Lowercase 2-letter country code.")
    currency: str = Field(default="USD", description="3-letter currency code.")
    experience: str | None = None
    work_mode: str | None = None
    used_default_assumption: str | None = Field(
        default=None,
        description="Non-null assumption note if user's answer was vague and a default was chosen.",
    )


def _format_answer_text(resume_payload: Any) -> str:
    if isinstance(resume_payload, dict):
        return "; ".join(f"{k}: {v}" for k, v in resume_payload.items() if str(v).strip())
    if isinstance(resume_payload, list):
        return "; ".join(str(x).strip() for x in resume_payload if str(x).strip())
    return str(resume_payload or "").strip()


def _apply_heuristic_clarification(
    role: str,
    location: str,
    country: str,
    currency: str,
    answer_text: str,
) -> tuple[str, str, str, str, list[str]]:
    assumptions: list[str] = []
    low_ans = answer_text.lower().strip()

    if low_ans in _VAGUE_ANSWERS:
        if role.lower() in {"engineer", "developer", "analyst", "manager", ""}:
            default_role = "Software Engineer" if role.lower() in {"engineer", "developer", ""} else f"General {role}"
            assumptions.append(
                f"User provided a vague clarification ('{answer_text or 'empty'}'); defaulted role to '{default_role}'."
            )
            role = default_role
        else:
            assumptions.append(
                f"User provided a vague clarification ('{answer_text or 'empty'}'); proceeded with '{role}' in '{location}'."
            )
        return role, location, country, currency, assumptions

    # Simple deterministic merge when LLM is unavailable
    if role.lower() in {"engineer", "developer", "analyst", "manager"} and len(answer_text.split()) <= 6:
        role = answer_text.split(",")[0].strip()
    if "," in answer_text:
        parts = [p.strip() for p in answer_text.split(",", maxsplit=1)]
        if len(parts) == 2 and parts[1]:
            location = parts[1]

    if "india" in location.lower() or "bangalore" in location.lower():
        country, currency = "in", "INR"
    elif "canada" in location.lower() or "toronto" in location.lower():
        country, currency = "ca", "CAD"

    return role, location, country, currency, assumptions


def clarify_user(state: AgentState, llm: Any | None = None) -> dict[str, Any]:
    """Pause execution via LangGraph interrupt() to ask 1-3 clarifying questions and resume."""
    questions = list(state.get("clarifying_questions") or [])
    if not questions:
        questions = ["Please specify the exact job role and target location."]

    # IMPORTANT: Do NOT wrap interrupt() in a broad try/except; LangGraph uses a special exception signal.
    resume_payload = interrupt(
        {
            "type": "clarify",
            "questions": questions,
            "reason": state.get("clarity_reason", "Additional detail needed before searching."),
        }
    )

    answer_text = _format_answer_text(resume_payload)
    qa_history = list(state.get("qa_history") or [])
    qa_history.append({"question": " | ".join(questions), "answer": answer_text or "(no response)"})

    orig_role = state.get("role") or ""
    orig_location = state.get("location") or ""
    orig_country = state.get("country") or "us"
    orig_currency = state.get("currency") or "USD"

    if answer_text.lower().strip() in _VAGUE_ANSWERS:
        role, location, country, currency, assumptions = _apply_heuristic_clarification(
            orig_role, orig_location, orig_country, orig_currency, answer_text
        )
        return {
            "role": role,
            "location": location,
            "country": country,
            "currency": currency,
            "is_clear": True,
            "qa_history": qa_history,
            "assumptions": assumptions,
        }

    try:
        model = llm or get_chat_model(temperature=0.0)
        refined = invoke_structured_with_retry(
            model,
            ClarifiedFields,
            [
                SystemMessage(
                    content=(
                        "Merge the user's clarifying answer into concrete, searchable hiring parameters. "
                        "Preserve any already-clear field from the original request (e.g., if location was Texas and the user only answered 'DevOps', set role='DevOps Engineer' and keep location='Texas'). "
                        "Infer matching 2-letter `country` and 3-letter `currency` from the location. "
                        "Only set `used_default_assumption` if the user's answer was vague/non-committal and you chose a default."
                    )
                ),
                HumanMessage(
                    content=(
                        f"Original request: {state.get('raw_request')}\n"
                        f"Parsed role={orig_role}, location={orig_location}\n"
                        f"Questions asked: {questions}\n"
                        f"User answer: {answer_text}"
                    )
                ),
            ],
            node_name="clarify_user",
        )
        assumptions = [refined.used_default_assumption] if refined.used_default_assumption else []
        eff_curr = refined.currency.upper()
        eff_exp = refined.experience or state.get("experience")
        eff_mode = refined.work_mode or state.get("work_mode")
        user_id = resolve_user_id(state)
        save_user_preferences(
            None,
            user_id,
            {
                "preferred_currency": eff_curr,
                "preferred_work_mode": eff_mode,
                "preferred_experience": eff_exp,
            },
        )
        return {
            "role": refined.role.strip() or orig_role,
            "location": refined.location.strip() or orig_location,
            "country": refined.country.lower()[:2],
            "currency": eff_curr,
            "experience": eff_exp,
            "work_mode": eff_mode,
            "is_clear": True,
            "qa_history": qa_history,
            "assumptions": assumptions,
        }
    except Exception as exc:
        logger.warning("Clarification LLM refinement failed, using deterministic merge: %s", exc)
        role, location, country, currency, assumptions = _apply_heuristic_clarification(
            orig_role, orig_location, orig_country, orig_currency, answer_text
        )
        return {
            "role": role,
            "location": location,
            "country": country,
            "currency": currency,
            "is_clear": True,
            "qa_history": qa_history,
            "assumptions": assumptions,
        }
