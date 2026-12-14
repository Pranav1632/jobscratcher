"""Human-in-the-loop clarification node using LangGraph interrupt()."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from app.llm import get_chat_model, invoke_structured_with_retry
from app.memory import resolve_user_id, save_user_preferences
from app.nodes.intake import (
    _BROAD_LOCATIONS,
    _ambiguity_guard_questions,
    _is_ambiguous_role_text,
    _match_location_defaults,
    _split_role_and_location,
    _validate_country_code,
)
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
        if _is_ambiguous_role_text(role):
            default_role = "Software Engineer" if role.lower() in {"engineer", "developer", ""} else f"General {role}".strip()
            assumptions.append(
                f"User provided a vague clarification ('{answer_text or 'empty'}'); defaulted role to '{default_role}'."
            )
            role = default_role
        if not (location or "").strip():
            location = "United States"
            country = "us"
            currency = "USD"
            assumptions.append(
                f"User provided a vague clarification ('{answer_text or 'empty'}'); defaulted missing location to '{location}'."
            )
        elif location.lower().strip() in _BROAD_LOCATIONS:
            assumptions.append(
                f"User provided a vague clarification ('{answer_text or 'empty'}'); proceeded across broad region '{location}'."
            )
        elif not assumptions:
            assumptions.append(
                f"User provided a vague clarification ('{answer_text or 'empty'}'); proceeded with '{role}' in '{location}'."
            )
        return role, location, country, currency, assumptions

    # Deterministic merge using intake's role/location splitter when LLM is unavailable
    parsed_role, parsed_loc = _split_role_and_location(answer_text)
    if parsed_loc:
        if parsed_role and (_is_ambiguous_role_text(role) or not _is_ambiguous_role_text(parsed_role)):
            role = parsed_role
        location = parsed_loc
    elif parsed_role and _is_ambiguous_role_text(role) and len(parsed_role.split()) <= 6:
        # Check if answer itself is a known location rather than a role
        loc_cc, loc_curr, matched_loc = _match_location_defaults(parsed_role)
        if matched_loc is not None and not _is_ambiguous_role_text(role):
            location = parsed_role
            country = loc_cc or country
            currency = loc_curr or currency
        else:
            role = parsed_role

    matched_cc, matched_curr, matched_key = _match_location_defaults(location)
    if matched_key is not None:
        country = matched_cc or country
        currency = matched_curr or currency

    return role, location, country, currency, assumptions


def _merge_clarification_answer(
    state: AgentState,
    questions: list[str],
    answer_text: str,
    orig_role: str,
    orig_location: str,
    orig_country: str,
    orig_currency: str,
    llm: Any | None,
) -> tuple[str, str, str, str, str | None, str | None, list[str]]:
    if answer_text.lower().strip() in _VAGUE_ANSWERS:
        role, location, country, currency, assumptions = _apply_heuristic_clarification(
            orig_role, orig_location, orig_country, orig_currency, answer_text
        )
        return role, location, country, currency, state.get("experience"), state.get("work_mode"), assumptions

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
        role = refined.role.strip() or orig_role
        location = refined.location.strip() or orig_location
        country = _validate_country_code(refined.country, location)
        _, loc_curr, matched_loc = _match_location_defaults(location)
        eff_curr = loc_curr if matched_loc else (refined.currency.upper() or orig_currency)
        eff_exp = refined.experience or state.get("experience")
        eff_mode = refined.work_mode or state.get("work_mode")
        assumptions = [refined.used_default_assumption] if refined.used_default_assumption else []
        return role, location, country, eff_curr, eff_exp, eff_mode, assumptions
    except Exception as exc:
        logger.warning("Clarification LLM refinement failed, using deterministic merge: %s", exc)
        role, location, country, currency, assumptions = _apply_heuristic_clarification(
            orig_role, orig_location, orig_country, orig_currency, answer_text
        )
        return role, location, country, currency, state.get("experience"), state.get("work_mode"), assumptions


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

    role, location, country, eff_curr, eff_exp, eff_mode, assumptions = _merge_clarification_answer(
        state, questions, answer_text, orig_role, orig_location, orig_country, orig_currency, llm
    )

    # Re-validate resolved parameters for non-vague partial answers (at most 1 follow-up interrupt)
    if answer_text.lower().strip() not in _VAGUE_ANSWERS:
        _, _, matched_key = _match_location_defaults(location)
        remaining_questions = _ambiguity_guard_questions(role, location, matched_key)
        if remaining_questions:
            followup_payload = interrupt(
                {
                    "type": "clarify",
                    "questions": remaining_questions,
                    "reason": "Some core role or location details are still broad; please confirm or skip to proceed with broad scope.",
                }
            )
            followup_text = _format_answer_text(followup_payload)
            qa_history.append(
                {"question": " | ".join(remaining_questions), "answer": followup_text or "(no response)"}
            )
            role, location, country, eff_curr, eff_exp, eff_mode, followup_assumptions = _merge_clarification_answer(
                state, remaining_questions, followup_text, role, location, country, eff_curr, llm
            )
            assumptions.extend(followup_assumptions)
            # If still broad after follow-up, record an explicit scope assumption
            _, _, post_key = _match_location_defaults(location)
            still_missing = _ambiguity_guard_questions(role, location, post_key)
            if still_missing and not followup_assumptions:
                assumptions.append(
                    f"Proceeded with '{role}' in '{location}' after follow-up clarification."
                )

    user_id = resolve_user_id(state)
    save_user_preferences(
        None,
        user_id,
        {
            "preferred_currency": eff_curr,
            "preferred_work_mode": eff_mode,
            "preferred_experience": eff_exp,
            "include_startups": state.get("include_startups"),
        },
    )
    return {
        "role": role,
        "location": location,
        "country": country,
        "currency": eff_curr,
        "experience": eff_exp,
        "work_mode": eff_mode,
        "is_clear": True,
        "qa_history": qa_history,
        "assumptions": assumptions,
    }
