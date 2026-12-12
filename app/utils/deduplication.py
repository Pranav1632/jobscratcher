"""Job posting deduplication utilities."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse


def _norm_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).lower().strip()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", text)).strip()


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


def deduplicate_jobs(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove duplicate job postings across multi-query fetches.

    Deduplication order:
    1. Exact non-empty `job_id`
    2. Canonicalized `job_apply_link` (host + path without tracking params)
    3. Normalized `(job_title, employer_name, job_city, job_state)` fingerprint
    """
    if not jobs:
        return []

    seen_ids: set[str] = set()
    seen_urls: set[str] = set()
    seen_fingerprints: set[tuple[str, str, str, str]] = set()
    unique: list[dict[str, Any]] = []

    for job in jobs:
        if not isinstance(job, dict):
            continue

        job_id = str(job.get("job_id") or "").strip()
        if job_id:
            if job_id in seen_ids:
                continue

        canon_url = _canonical_url(job.get("job_apply_link"))
        if canon_url and canon_url in seen_urls:
            continue

        title = _norm_text(job.get("job_title"))
        employer = _norm_text(job.get("employer_name"))
        city = _norm_text(job.get("job_city"))
        state = _norm_text(job.get("job_state"))
        fingerprint = (title, employer, city, state)

        if title and employer and fingerprint in seen_fingerprints:
            continue

        if job_id:
            seen_ids.add(job_id)
        if canon_url:
            seen_urls.add(canon_url)
        if title and employer:
            seen_fingerprints.add(fingerprint)

        unique.append(job)

    return unique
