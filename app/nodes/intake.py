"""Intake node: extracts structured hiring parameters and detects ambiguity."""

from __future__ import annotations

import logging
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from app.llm import LLMInvocationError, get_chat_model, invoke_structured_with_retry
from app.schemas.pipeline import IntakeResult
from app.state import AgentState

logger = logging.getLogger(__name__)

_AMBIGUOUS_ROLES = {"engineer", "developer", "analyst", "manager", "consultant", "specialist", "associate", "intern"}
_COUNTRY_DEFAULTS = {
    "india": ("in", "INR"),
    "bangalore": ("in", "INR"),
    "bengaluru": ("in", "INR"),
    "mumbai": ("in", "INR"),
    "hyderabad": ("in", "INR"),
    "delhi": ("in", "INR"),
    "pune": ("in", "INR"),
    "chennai": ("in", "INR"),
    "canada": ("ca", "CAD"),
    "toronto": ("ca", "CAD"),
    "vancouver": ("ca", "CAD"),
    "montreal": ("ca", "CAD"),
    "uk": ("gb", "GBP"),
    "london": ("gb", "GBP"),
    "texas": ("us", "USD"),
    "california": ("us", "USD"),
    "new york": ("us", "USD"),
    "austin": ("us", "USD"),
    "seattle": ("us", "USD"),
    "chicago": ("us", "USD"),
    "usa": ("us", "USD"),
    "us": ("us", "USD"),
}

_INTAKE_SYSTEM_PROMPT = """You are an intake parser for a recruiting market intelligence agent.
Extract the hiring parameters from the user's request and decide whether it is clear enough to search right away.

Rules for `is_clear`:
- Set `is_clear = True` when BOTH the specific job role AND a searchable location are clear (for example: "Data Analyst, Bangalore" or "Senior Backend Engineer in Austin, TX"). Do NOT pause merely because optional details like remote/onsite or experience level are omitted.
- Set `is_clear = False` if:
  1) The request is empty or generic (e.g., "help me hire").
  2) The role is too broad to search accurately (e.g., "Engineer", "Developer", "Analyst", "Manager" with no specialty).
  3) The location is missing or overly broad without clarification (e.g., a large state like "Texas" without specifying a city or confirming statewide search).
- When `is_clear = False`, provide 1 to 3 concise, targeted `clarifying_questions`. When `is_clear = True`, return an empty list."""


def _heuristic_intake(raw_request: str) -> dict[str, Any]:
    """Deterministic fallback parser used if the LLM intake call fails."""
    text = (raw_request or "").strip()
    if not text:
        return {
            "role": "",
            "location": "",
            "country": "us",
            "experience": None,
            "work_mode": None,
            "currency": "USD",
            "date_range_days": 30,
            "is_clear": False,
            "clarity_reason": "Hiring request is empty.",
            "clarifying_questions": ["What specific job role and location would you like me to research?"],
        }

    parts = [p.strip() for p in re.split(r"[,|\n]+|\bin\b", text, maxsplit=1, flags=re.IGNORECASE) if p.strip()]
    role = parts[0] if parts else text
    location = parts[1] if len(parts) > 1 else ""

    country, currency = ("us", "USD")
    low_loc = location.lower()
    for key, pair in _COUNTRY_DEFAULTS.items():
        if key in low_loc:
            country, currency = pair
            break

    questions: list[str] = []
    if role.lower() in _AMBIGUOUS_ROLES or len(role.split()) == 0:
        questions.append(f"Which specific discipline or title do you mean by '{role}' (e.g., Software, Data, Civil)?")
    if not location:
        questions.append("Which city, state, or country should I search?")
    elif low_loc in {"texas", "california", "india", "usa", "us", "canada"}:
        questions.append(f"Should I search across all of {location} or focus on a specific city/metro?")

    return {
        "role": role,
        "location": location or "United States",
        "country": country,
        "experience": None,
        "work_mode": None,
        "currency": currency,
        "date_range_days": 30,
        "is_clear": len(questions) == 0,
        "clarity_reason": "Heuristic fallback intake assessment.",
        "clarifying_questions": questions[:3],
    }


def intake_request(state: AgentState, llm: Any | None = None) -> dict[str, Any]:
    """Parse raw hiring request into typed state fields and determine if clarification is needed."""
    raw_request = str(state.get("raw_request") or "").strip()

    if not raw_request or len(raw_request) < 3:
        return {
            "role": "",
            "location": "",
            "country": state.get("country") or "us",
            "experience": None,
            "work_mode": None,
            "currency": state.get("currency") or "USD",
            "date_range_days": 30,
            "is_clear": False,
            "clarity_reason": "Hiring request was empty or too short.",
            "clarifying_questions": ["What specific job role and location are you hiring for?"],
            "qa_history": list(state.get("qa_history") or []),
            "retry_count": 0,
        }

    try:
        model = llm or get_chat_model(temperature=0.0)
        parsed = invoke_structured_with_retry(
            model,
            IntakeResult,
            [
                SystemMessage(content=_INTAKE_SYSTEM_PROMPT),
                HumanMessage(content=f"Hiring request: {raw_request}"),
            ],
        )
        questions = parsed.clarifying_questions[:3] if not parsed.is_clear else []
        if not parsed.is_clear and not questions:
            questions = [f"Could you clarify the exact job title and target location for '{raw_request}'?"]

        return {
            "role": parsed.role.strip(),
            "location": parsed.location.strip(),
            "country": parsed.country.lower()[:2],
            "experience": parsed.experience,
            "work_mode": parsed.work_mode,
            "currency": parsed.currency.upper(),
            "date_range_days": parsed.date_range_days,
            "is_clear": parsed.is_clear,
            "clarity_reason": parsed.clarity_reason,
            "clarifying_questions": questions,
            "qa_history": list(state.get("qa_history") or []),
            "retry_count": 0,
        }
    except (LLMInvocationError, Exception) as exc:
        logger.warning("Intake LLM failed, using heuristic fallback: %s", exc)
        fallback = _heuristic_intake(raw_request)
        fallback["qa_history"] = list(state.get("qa_history") or [])
        fallback["retry_count"] = 0
        fallback["assumptions"] = [f"Intake fell back to heuristic parser due to LLM error: {exc}"]
        return fallback
