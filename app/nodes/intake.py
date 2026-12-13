"""Intake node: extracts structured hiring parameters and detects ambiguity."""

from __future__ import annotations

import logging
import re
from difflib import get_close_matches
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from app.llm import LLMInvocationError, get_chat_model, invoke_structured_with_retry
from app.memory import load_user_preferences, resolve_user_id
from app.schemas.pipeline import IntakeResult
from app.state import AgentState
from app.tracing import emit_trace

logger = logging.getLogger(__name__)

_AMBIGUOUS_ROLES = {
    "engineer",
    "developer",
    "analyst",
    "manager",
    "consultant",
    "specialist",
    "associate",
    "intern",
    "architect",
    "designer",
    "lead",
    "tech",
    "hiring",
    "jobs",
    "role",
    "someone",
}

_SENIORITY_PREFIXES = {
    "senior",
    "sr",
    "sr.",
    "junior",
    "jr",
    "jr.",
    "lead",
    "principal",
    "staff",
    "associate",
    "entry",
    "mid",
    "it",
    "tech",
}

_BROAD_LOCATIONS = {
    "texas",
    "california",
    "florida",
    "new york state",
    "india",
    "usa",
    "us",
    "united states",
    "canada",
    "uk",
    "united kingdom",
    "australia",
    "karnataka",
    "maharashtra",
}

_COUNTRY_DEFAULTS = {
    "india": ("in", "INR"),
    "bangalore": ("in", "INR"),
    "bengaluru": ("in", "INR"),
    "mumbai": ("in", "INR"),
    "hyderabad": ("in", "INR"),
    "delhi": ("in", "INR"),
    "pune": ("in", "INR"),
    "chennai": ("in", "INR"),
    "karnataka": ("in", "INR"),
    "maharashtra": ("in", "INR"),
    "canada": ("ca", "CAD"),
    "toronto": ("ca", "CAD"),
    "vancouver": ("ca", "CAD"),
    "montreal": ("ca", "CAD"),
    "uk": ("gb", "GBP"),
    "united kingdom": ("gb", "GBP"),
    "london": ("gb", "GBP"),
    "australia": ("au", "AUD"),
    "sydney": ("au", "AUD"),
    "texas": ("us", "USD"),
    "california": ("us", "USD"),
    "florida": ("us", "USD"),
    "new york": ("us", "USD"),
    "austin": ("us", "USD"),
    "dallas": ("us", "USD"),
    "houston": ("us", "USD"),
    "seattle": ("us", "USD"),
    "chicago": ("us", "USD"),
    "usa": ("us", "USD"),
    "united states": ("us", "USD"),
    "us": ("us", "USD"),
}

_INTAKE_SYSTEM_PROMPT = """You are an intake parser for a recruiting market intelligence agent.
Extract the hiring parameters from the user's request and decide whether it is clear enough to search right away.

Normalization rules:
- Correct obvious spelling typos in extracted `role` and `location` (e.g., "Engeneer in Bengluru" -> location="Bengaluru", role="Engineer").
- Infer the 2-letter lowercase `country` ('in', 'us', 'ca', 'gb', 'au') and matching 3-letter `currency` ('INR', 'USD', 'CAD', 'GBP', 'AUD') from the location.

Rules for `is_clear`:
- Set `is_clear = True` ONLY when BOTH a specific job role AND a specific searchable location (city/metro or explicit 'Remote') are clear:
  * Clear examples: "Data Analyst, Bangalore", "Software Engineer in Bengaluru", "Senior Backend Engineer in Austin, TX", "DevOps Engineer, Remote US".
  * Do NOT pause on clear role+city requests merely because optional details like work_mode or experience are omitted.
- Set `is_clear = False` whenever ANY of the following is vague or missing:
  1) Empty or generic request ("help me hire", "looking for tech talent", "need someone for analytics").
  2) Role is broad/unspecified even with seniority modifiers ("Engineer", "Senior Engineer", "Developer", "Lead Developer", "Analyst", "Manager", "Consultant", "Intern").
  3) Location is missing ("Software Engineer", "Data Analyst") OR is a whole state/country without a city or remote confirmation ("Texas", "California", "India", "USA", "Canada").
- When `is_clear = False`, provide 1 to 3 concise, targeted `clarifying_questions` asking about the vague/missing part (and optionally work mode or experience). When `is_clear = True`, return an empty list."""


def _is_ambiguous_role_text(role: str) -> bool:
    tokens = [t.lower() for t in re.findall(r"[a-zA-Z]+", role or "")]
    if not tokens:
        return True
    meaningful = [t for t in tokens if t not in _SENIORITY_PREFIXES]
    if not meaningful:
        return True
    if len(meaningful) == 1:
        core = meaningful[0]
        if core in _AMBIGUOUS_ROLES:
            return True
        if get_close_matches(core, list(_AMBIGUOUS_ROLES), n=1, cutoff=0.80):
            return True
    return False


def _match_location_defaults(location: str) -> tuple[str, str, str | None]:
    low_loc = (location or "").lower().strip()
    if not low_loc:
        return "us", "USD", None

    for key, pair in _COUNTRY_DEFAULTS.items():
        if key in low_loc:
            return pair[0], pair[1], key

    tokens = [low_loc, *re.findall(r"[a-z]+", low_loc)]
    for tok in tokens:
        matches = get_close_matches(tok, list(_COUNTRY_DEFAULTS.keys()), n=1, cutoff=0.78)
        if matches:
            key = matches[0]
            return _COUNTRY_DEFAULTS[key][0], _COUNTRY_DEFAULTS[key][1], key

    return "us", "USD", None


def _split_role_and_location(text: str) -> tuple[str, str]:
    parts = [
        p.strip()
        for p in re.split(r"[,|\n]+|\b(?:in|at)\b", text, maxsplit=1, flags=re.IGNORECASE)
        if p.strip()
    ]
    if len(parts) > 1:
        return parts[0], parts[1]

    # Handle space-separated inputs without comma/'in', e.g. "Engineer Texas" or "Data Analyst Bangalore"
    words = text.split()
    if len(words) >= 2:
        for split_idx in range(len(words) - 1, 0, -1):
            candidate_loc = " ".join(words[split_idx:])
            _, _, matched_key = _match_location_defaults(candidate_loc)
            if matched_key is not None or candidate_loc.lower() == "remote":
                return " ".join(words[:split_idx]), candidate_loc
    return text, ""


def _ambiguity_guard_questions(
    role: str,
    location: str,
    matched_loc_key: str | None,
    *,
    experience: str | None = None,
    work_mode: str | None = None,
    strict_clarify: bool = False,
) -> list[str]:
    """Deterministic guard catching broad roles, missing locations, or optional strict HITL fields."""
    questions: list[str] = []
    if _is_ambiguous_role_text(role):
        questions.append(
            f"Which specific discipline or job title do you mean by '{role or 'this role'}' (e.g., Software Engineer, Data Analyst, DevOps Engineer)?"
        )

    low_loc = (location or "").lower().strip()
    if not low_loc or low_loc in {"unknown", "not specified", "n/a", "anywhere"}:
        questions.append("Which city, state, or country (or Remote) should I search?")
    elif (matched_loc_key or low_loc) in _BROAD_LOCATIONS and "," not in low_loc and "remote" not in low_loc:
        questions.append(
            f"'{location}' is a broad region — should I search across all of {location} or focus on a specific city/metro?"
        )

    if strict_clarify:
        if not work_mode:
            questions.append("What work arrangement should I focus on (Remote, Hybrid, On-site, or All)?")
        if not experience:
            questions.append("What target experience range are you hiring for (e.g., 0–2, 2–5, or 5+ years)?")

    return questions[:3]


def _heuristic_intake(raw_request: str, strict_clarify: bool = False) -> dict[str, Any]:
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

    role, location = _split_role_and_location(text)
    country, currency, matched_loc_key = _match_location_defaults(location)
    work_mode = "remote" if "remote" in location.lower() else None
    questions = _ambiguity_guard_questions(
        role,
        location,
        matched_loc_key,
        experience=None,
        work_mode=work_mode,
        strict_clarify=strict_clarify,
    )

    return {
        "role": role,
        "location": location,
        "country": country,
        "experience": None,
        "work_mode": work_mode,
        "currency": currency,
        "date_range_days": 30,
        "is_clear": len(questions) == 0,
        "clarity_reason": (
            "Heuristic fallback detected missing or broad hiring details."
            if questions
            else "Heuristic fallback intake assessment."
        ),
        "clarifying_questions": questions,
    }


def _apply_long_term_preferences(
    *,
    location: str,
    matched_loc_key: str | None,
    experience: str | None,
    work_mode: str | None,
    currency: str,
    prefs: dict[str, Any],
) -> tuple[str | None, str | None, str, list[str]]:
    """Inherit saved LangGraph Store preferences for unspecified fields without overriding explicit location currency."""
    if not prefs:
        return experience, work_mode, currency, []

    applied: list[str] = []
    if not work_mode and prefs.get("preferred_work_mode"):
        work_mode = str(prefs["preferred_work_mode"])
        applied.append(f"work_mode={work_mode}")
    if not experience and prefs.get("preferred_experience"):
        experience = str(prefs["preferred_experience"])
        applied.append(f"experience={experience}")
    # Apply stored currency only if location didn't explicitly dictate a country currency (e.g. 'remote' or blank)
    if (not matched_loc_key or "remote" in location.lower()) and prefs.get("preferred_currency"):
        currency = str(prefs["preferred_currency"]).upper()
        applied.append(f"currency={currency}")

    notes = (
        [f"Applied remembered preferences from LangGraph Store ({', '.join(applied)})."]
        if applied
        else []
    )
    return experience, work_mode, currency, notes


def intake_request(state: AgentState, llm: Any | None = None) -> dict[str, Any]:
    """Parse raw hiring request into typed state fields and determine if clarification is needed."""
    raw_request = str(state.get("raw_request") or "").strip()
    strict_clarify = bool(state.get("strict_clarify", False))
    user_id = resolve_user_id(state)
    prefs = load_user_preferences(None, user_id)
    if prefs:
        emit_trace(
            "info",
            f"Loaded LangGraph Store preferences for '{user_id}'",
            node="intake_request",
            detail=f"Stored prefs={prefs}",
        )

    emit_trace("step", f"Parsing hiring request: '{raw_request[:80]}'", node="intake_request")

    if not raw_request or len(raw_request) < 3:
        return {
            "user_id": user_id,
            "role": "",
            "location": "",
            "country": state.get("country") or "us",
            "experience": prefs.get("preferred_experience"),
            "work_mode": prefs.get("preferred_work_mode"),
            "currency": str(prefs.get("preferred_currency") or state.get("currency") or "USD").upper(),
            "date_range_days": 30,
            "remembered_preferences": prefs,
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
            node_name="intake_request",
        )
        role = parsed.role.strip()
        location = parsed.location.strip()
        _, _, matched_loc_key = _match_location_defaults(location)
        eff_exp, eff_mode, eff_curr, pref_notes = _apply_long_term_preferences(
            location=location,
            matched_loc_key=matched_loc_key,
            experience=parsed.experience,
            work_mode=parsed.work_mode,
            currency=parsed.currency.upper(),
            prefs=prefs,
        )
        guard_questions = _ambiguity_guard_questions(
            role,
            location,
            matched_loc_key,
            experience=eff_exp,
            work_mode=eff_mode,
            strict_clarify=strict_clarify,
        )

        is_clear = parsed.is_clear and len(guard_questions) == 0
        questions = list(parsed.clarifying_questions or [])
        if not is_clear:
            for q in guard_questions:
                if q not in questions:
                    questions.append(q)
            questions = questions[:3] or [
                f"Could you clarify the exact job title and target location for '{raw_request}'?"
            ]
        else:
            questions = []

        out: dict[str, Any] = {
            "user_id": user_id,
            "role": role,
            "location": location,
            "country": parsed.country.lower()[:2],
            "experience": eff_exp,
            "work_mode": eff_mode,
            "currency": eff_curr,
            "date_range_days": parsed.date_range_days,
            "remembered_preferences": prefs,
            "is_clear": is_clear,
            "clarity_reason": parsed.clarity_reason
            if parsed.is_clear == is_clear
            else "Additional role, location, or hiring preference details will sharpen the market scout search.",
            "clarifying_questions": questions,
            "qa_history": list(state.get("qa_history") or []),
            "retry_count": 0,
        }
        if pref_notes:
            out["assumptions"] = pref_notes
        return out
    except (LLMInvocationError, Exception) as exc:
        logger.warning("Intake LLM failed, using heuristic fallback: %s", exc)
        fallback = _heuristic_intake(raw_request, strict_clarify=strict_clarify)
        _, _, matched_loc_key = _match_location_defaults(fallback.get("location", ""))
        eff_exp, eff_mode, eff_curr, pref_notes = _apply_long_term_preferences(
            location=fallback.get("location", ""),
            matched_loc_key=matched_loc_key,
            experience=fallback.get("experience"),
            work_mode=fallback.get("work_mode"),
            currency=fallback.get("currency", "USD"),
            prefs=prefs,
        )
        questions = _ambiguity_guard_questions(
            fallback.get("role", ""),
            fallback.get("location", ""),
            matched_loc_key,
            experience=eff_exp,
            work_mode=eff_mode,
            strict_clarify=strict_clarify,
        )
        fallback["user_id"] = user_id
        fallback["experience"] = eff_exp
        fallback["work_mode"] = eff_mode
        fallback["currency"] = eff_curr
        fallback["remembered_preferences"] = prefs
        fallback["clarifying_questions"] = questions
        fallback["is_clear"] = len(questions) == 0
        fallback["qa_history"] = list(state.get("qa_history") or [])
        fallback["retry_count"] = 0
        fallback["assumptions"] = [
            f"Intake fell back to heuristic parser due to LLM error: {exc}",
            *pref_notes,
        ]
        return fallback
