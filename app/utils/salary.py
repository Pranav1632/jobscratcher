"""Salary parsing and normalization across hourly, monthly, annual, and regional formats."""

from __future__ import annotations

import math
import re
from typing import Any

# Conservative approximate FX rates to USD for deterministic cross-currency normalization
_TO_USD_RATE: dict[str, float] = {
    "USD": 1.0,
    "CAD": 0.72,
    "GBP": 1.27,
    "EUR": 1.08,
    "AUD": 0.65,
    "SGD": 0.74,
    "AED": 0.272,
    "PKR": 0.0036,
    "INR": 0.0118,  # ~85 INR per USD
}

_PERIOD_MULTIPLIER: dict[str, float] = {
    "YEAR": 1.0,
    "YEARLY": 1.0,
    "ANNUAL": 1.0,
    "ANNUALLY": 1.0,
    "YR": 1.0,
    "MONTH": 12.0,
    "MONTHLY": 12.0,
    "MO": 12.0,
    "WEEK": 52.0,
    "WEEKLY": 52.0,
    "WK": 52.0,
    "DAY": 260.0,
    "DAILY": 260.0,
    "HOUR": 2080.0,
    "HOURLY": 2080.0,
    "HR": 2080.0,
}

_USD_LPA_REGEX = re.compile(
    r"(?:₹|rs\.?|inr)\s*([\d,.]+)\s*(?:-|to|–)\s*(?:₹|rs\.?|inr)?\s*([\d,.]+)\s*lpa\b",
    re.IGNORECASE,
)
_SINGLE_LPA_REGEX = re.compile(
    r"(?:₹|rs\.?|inr)\s*([\d,.]+)\s*lpa\b",
    re.IGNORECASE,
)
_DOLLAR_RANGE_REGEX = re.compile(
    r"\$\s*([\d,.]+)\s*(k)?\s*(?:-|to|–)\s*\$?\s*([\d,.]+)\s*(k)?\s*"
    r"(?:/\s*(hr|hour|day|wk|week|yr|year|mo|month)"
    r"|per\s+(hour|day|week|year|month)"
    r"|a\s+(year|month|week|day|hour))?",
    re.IGNORECASE,
)

_SINGLE_DOLLAR_REGEX = re.compile(
    r"\$\s*([\d,.]+)\s*(k)?\s*"
    r"(?:/\s*(hr|hour|day|wk|week|yr|year|mo|month)"
    r"|per\s+(hour|day|week|year|month)"
    r"|a\s+(year|month|week|day|hour))",
    re.IGNORECASE,
)

_SALARY_CONTEXT_RE = re.compile(
    r"\b(salary|compensation|pay|wage|rate|base|ote|package|remuneration)\b",
    re.IGNORECASE,
)


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(str(val).replace(",", "").strip())
        if not math.isfinite(num) or num <= 0:
            return None
        return num
    except (ValueError, TypeError):
        return None


def _convert_currency(amount: float, from_currency: str, to_currency: str) -> float | None:
    src = (from_currency or "").upper().strip()
    dst = (to_currency or "USD").upper().strip()
    if src == dst:
        return amount
    if src not in _TO_USD_RATE or dst not in _TO_USD_RATE:
        return None
    usd_val = amount * _TO_USD_RATE[src]
    return usd_val / _TO_USD_RATE[dst]


def _extract_salary_from_text(text: str, default_currency: str) -> tuple[float, float, str, str] | None:
    """Fallback regex extraction when JSearch structured salary fields are absent."""
    if not text:
        return None

    m_lpa = _USD_LPA_REGEX.search(text)
    if m_lpa:
        lo = _safe_float(m_lpa.group(1))
        hi = _safe_float(m_lpa.group(2))
        if lo and hi:
            return (lo * 100_000, hi * 100_000, "INR", "YEAR")

    m_single_lpa = _SINGLE_LPA_REGEX.search(text)
    if m_single_lpa:
        val = _safe_float(m_single_lpa.group(1))
        if val:
            return (val * 100_000, val * 100_000, "INR", "YEAR")

    m_usd = _DOLLAR_RANGE_REGEX.search(text)
    if m_usd:
        lo = _safe_float(m_usd.group(1))
        hi = _safe_float(m_usd.group(3))
        if lo and hi:
            lo_k = bool(m_usd.group(2))
            hi_k = bool(m_usd.group(4))
            raw_period = (m_usd.group(5) or m_usd.group(6) or m_usd.group(7) or "").upper()

            if lo_k and hi_k:
                lo *= 1000
                hi *= 1000
            elif hi_k and not lo_k and lo < 1000:
                lo *= 1000
                hi *= 1000
            elif hi_k:
                hi *= 1000
            elif lo_k and not hi_k:
                lo *= 1000
                # Handle shorthand like "$50k - 80" when annual/unspecified, but reject mixed periods
                if raw_period in {"", "YEAR", "YR", "ANNUAL", "ANNUALLY"} and hi < 1000 and (hi * 1000) >= lo:
                    hi *= 1000
                elif hi < 1000:
                    return None

            if not raw_period:
                # Require k-suffix or large annual figure with salary context to avoid false JD numbers
                if not (lo_k or hi_k) and not (lo >= 20_000 and _SALARY_CONTEXT_RE.search(text)):
                    return None
                raw_period = "YEAR"

            curr = default_currency if default_currency in {"USD", "CAD", "AUD"} else "USD"
            return (lo, hi, curr, raw_period)

    m_single_usd = _SINGLE_DOLLAR_REGEX.search(text)
    if m_single_usd:
        val = _safe_float(m_single_usd.group(1))
        if val:
            if m_single_usd.group(2):
                val *= 1000
            raw_period = (m_single_usd.group(3) or m_single_usd.group(4) or m_single_usd.group(5) or "").upper()
            curr = default_currency if default_currency in {"USD", "CAD", "AUD"} else "USD"
            return (val, val, curr, raw_period)

    return None


def normalize_job_salary(
    job: dict[str, Any],
    target_currency: str = "USD",
) -> dict[str, Any]:
    """Normalize a single job's pay to annual `target_currency`.

    Returns a dict with:
    - `has_salary`: bool
    - `annual_min`: float | None
    - `annual_max`: float | None
    - `annual_midpoint`: float | None
    - `currency`: str
    - `assumed_conversion`: str | None (e.g. hourly->annual or FX note)
    """
    target_curr = (target_currency or "USD").upper().strip()
    if not isinstance(job, dict):
        return {
            "has_salary": False,
            "annual_min": None,
            "annual_max": None,
            "annual_midpoint": None,
            "currency": target_curr,
            "assumed_conversion": None,
        }

    min_val = _safe_float(job.get("job_min_salary"))
    max_val = _safe_float(job.get("job_max_salary"))
    raw_curr = str(job.get("job_salary_currency") or "").upper().strip()
    raw_period = str(job.get("job_salary_period") or "").upper().strip()

    if min_val is None and max_val is None:
        text = f"{job.get('job_title') or ''} {job.get('job_description') or ''}"
        extracted = _extract_salary_from_text(text, target_curr)
        if extracted is None:
            return {
                "has_salary": False,
                "annual_min": None,
                "annual_max": None,
                "annual_midpoint": None,
                "currency": target_curr,
                "assumed_conversion": None,
            }
        ext_min, ext_max, ext_curr, ext_period = extracted
        # Prevent dollar amounts mentioned in Indian JDs (e.g. "$250M revenue") from converting to INR pay
        job_country = str(job.get("job_country") or "").upper().strip()
        if target_curr == "INR" and ext_curr == "USD" and job_country in {"IN", ""}:
            return {
                "has_salary": False,
                "annual_min": None,
                "annual_max": None,
                "annual_midpoint": None,
                "currency": target_curr,
                "assumed_conversion": None,
            }
        min_val, max_val, raw_curr, raw_period = ext_min, ext_max, ext_curr, ext_period

    if min_val is None:
        min_val = max_val
    if max_val is None:
        max_val = min_val
    if min_val is None or max_val is None:
        return {
            "has_salary": False,
            "annual_min": None,
            "annual_max": None,
            "annual_midpoint": None,
            "currency": target_curr,
            "assumed_conversion": None,
        }

    if min_val > max_val:
        min_val, max_val = max_val, min_val

    if not raw_curr:
        country = str(job.get("job_country") or "").upper().strip()
        raw_curr = {"IN": "INR", "CA": "CAD", "GB": "GBP", "AU": "AUD"}.get(country, target_curr)

    if not raw_period:
        # Heuristic: values <= 300 in USD/CAD/GBP/EUR are hourly; otherwise annual
        raw_period = "HOUR" if max_val <= 300 and raw_curr != "INR" else "YEAR"

    mult = _PERIOD_MULTIPLIER.get(raw_period)
    if mult is None:
        return {
            "has_salary": False,
            "annual_min": None,
            "annual_max": None,
            "annual_midpoint": None,
            "currency": target_curr,
            "assumed_conversion": f"Skipped unrecognized salary period '{raw_period}'.",
        }

    annual_min = min_val * mult
    annual_max = max_val * mult

    notes: list[str] = []
    if raw_period in {"HOUR", "HOURLY", "HR"}:
        notes.append("Hourly pay annualized assuming 2,080 hours/year.")
    elif raw_period in {"MONTH", "MONTHLY", "MO"}:
        notes.append("Monthly pay annualized assuming 12 months/year.")
    elif raw_period in {"WEEK", "WEEKLY", "WK"}:
        notes.append("Weekly pay annualized assuming 52 weeks/year.")
    elif raw_period in {"DAY", "DAILY"}:
        notes.append("Daily pay annualized assuming 260 workdays/year.")

    converted_min = _convert_currency(annual_min, raw_curr, target_curr)
    converted_max = _convert_currency(annual_max, raw_curr, target_curr)
    if converted_min is None or converted_max is None:
        return {
            "has_salary": False,
            "annual_min": None,
            "annual_max": None,
            "annual_midpoint": None,
            "currency": target_curr,
            "assumed_conversion": f"Skipped unsupported currency '{raw_curr}'.",
        }

    if raw_curr != target_curr:
        notes.append(f"Converted {raw_curr} to {target_curr} using approximate FX rate.")

    usd_equiv_min = _convert_currency(annual_min, raw_curr, "USD")
    usd_equiv_max = _convert_currency(annual_max, raw_curr, "USD")
    if usd_equiv_min is not None and usd_equiv_max is not None:
        if usd_equiv_min < 1_000 or usd_equiv_max > 2_000_000:
            return {
                "has_salary": False,
                "annual_min": None,
                "annual_max": None,
                "annual_midpoint": None,
                "currency": target_curr,
                "assumed_conversion": f"Skipped implausible annualized salary outlier ({raw_curr} {annual_min:,.0f}-{annual_max:,.0f}).",
            }

    midpoint = (converted_min + converted_max) / 2.0
    return {
        "has_salary": True,
        "annual_min": round(converted_min, 2),
        "annual_max": round(converted_max, 2),
        "annual_midpoint": round(midpoint, 2),
        "currency": target_curr,
        "assumed_conversion": " ".join(notes) if notes else None,
    }


def normalize_salaries(
    jobs: list[dict[str, Any]],
    target_currency: str = "USD",
) -> tuple[list[dict[str, Any]], list[str]]:
    """Normalize salaries across all jobs and return (records, unique_assumptions)."""
    records: list[dict[str, Any]] = []
    notes_seen: set[str] = set()
    notes: list[str] = []

    for job in jobs:
        norm = normalize_job_salary(job, target_currency=target_currency)
        records.append(norm)
        note = norm.get("assumed_conversion")
        if note and note not in notes_seen:
            notes_seen.add(note)
            notes.append(note)

    return records, notes
