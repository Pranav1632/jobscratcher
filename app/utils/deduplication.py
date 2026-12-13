"""Job posting deduplication utilities (exact + seniority-safe fuzzy matching)."""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any
from urllib.parse import urlparse

try:
    from rapidfuzz import fuzz as _rf_fuzz
except ImportError:  # pragma: no cover
    _rf_fuzz = None


def _similarity_ratio(a: str, b: str) -> float:
    """Return normalized [0.0, 1.0] similarity using RapidFuzz when available."""
    if _rf_fuzz is not None:
        return float(_rf_fuzz.ratio(a, b)) / 100.0
    return SequenceMatcher(None, a, b).ratio()

_LEGAL_SUFFIXES = {
    "inc",
    "incorporated",
    "ltd",
    "limited",
    "llc",
    "llp",
    "pvt",
    "private",
    "corp",
    "corporation",
    "co",
    "company",
    "plc",
    "gmbh",
}

_SENIORITY_TOKENS = {
    "senior",
    "sr",
    "junior",
    "jr",
    "lead",
    "principal",
    "staff",
    "intern",
    "internship",
    "entry",
    "associate",
    "i",
    "ii",
    "iii",
    "iv",
    "v",
}


def _norm_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).lower().strip()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", text)).strip()


def _norm_employer(value: Any) -> str:
    base = _norm_text(value)
    if not base:
        return ""
    tokens = [t for t in base.split() if t not in _LEGAL_SUFFIXES]
    return " ".join(tokens) if tokens else base


def _seniority_signature(norm_title: str) -> frozenset[str]:
    return frozenset(tok for tok in norm_title.split() if tok in _SENIORITY_TOKENS)


def _canonical_url(url: Any) -> str:
    if not url:
        return ""
    try:
        parsed = urlparse(str(url).strip())
        if not parsed.scheme or not parsed.netloc:
            return ""
        return f"{parsed.netloc.lower()}{parsed.path.rstrip('/').lower()}"
    except Exception:
        return ""


def _is_fuzzy_duplicate(
    title: str,
    employer: str,
    city: str,
    state: str,
    seen_entries: list[tuple[str, str, str, str, frozenset[str]]],
) -> bool:
    if not title or not employer:
        return False
    sig = _seniority_signature(title)
    title_nums = re.findall(r"\d+", title)
    emp_nums = re.findall(r"\d+", employer)
    for prev_title, prev_emp, prev_city, prev_state, prev_sig in seen_entries:
        # Never merge different seniority tiers (e.g. Data Analyst vs Senior Data Analyst)
        if sig != prev_sig:
            continue
        # Never fuzzy-merge entries that differ in numeric identifiers (e.g. Unit 1 vs Unit 2)
        if title_nums != re.findall(r"\d+", prev_title) or emp_nums != re.findall(r"\d+", prev_emp):
            continue
        # Require compatible city/state when both are present
        if city and prev_city and city != prev_city:
            continue
        if state and prev_state and state != prev_state:
            continue
        title_sim = _similarity_ratio(title, prev_title)
        if title_sim < 0.90:
            continue
        emp_sim = _similarity_ratio(employer, prev_emp)
        if emp_sim >= 0.85:
            return True
    return False


def deduplicate_jobs(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove duplicate job postings across multi-query fetches.

    Deduplication order:
    1. Exact non-empty `job_id`
    2. Canonicalized `job_apply_link` (host + path without tracking params)
    3. Normalized `(job_title, employer_without_legal_suffix, job_city, job_state)`
    4. Seniority-safe fuzzy `(title, employer)` match within the same city/state
    """
    if not jobs:
        return []

    seen_ids: set[str] = set()
    seen_urls: set[str] = set()
    seen_fingerprints: set[tuple[str, str, str, str]] = set()
    seen_fuzzy: list[tuple[str, str, str, str, frozenset[str]]] = []
    unique: list[dict[str, Any]] = []

    for job in jobs:
        if not isinstance(job, dict):
            continue

        job_id = str(job.get("job_id") or "").strip()
        if job_id and job_id in seen_ids:
            continue

        canon_url = _canonical_url(job.get("job_apply_link"))
        if canon_url and canon_url in seen_urls:
            continue

        title = _norm_text(job.get("job_title"))
        employer = _norm_employer(job.get("employer_name"))
        city = _norm_text(job.get("job_city"))
        state = _norm_text(job.get("job_state"))
        fingerprint = (title, employer, city, state)

        if title and employer:
            if fingerprint in seen_fingerprints:
                continue
            if _is_fuzzy_duplicate(title, employer, city, state, seen_fuzzy):
                continue

        if job_id:
            seen_ids.add(job_id)
        if canon_url:
            seen_urls.add(canon_url)
        if title and employer:
            seen_fingerprints.add(fingerprint)
            seen_fuzzy.append((title, employer, city, state, _seniority_signature(title)))

        unique.append(job)

    return unique
