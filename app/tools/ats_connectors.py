"""Native public JSON ATS connectors (Greenhouse, Lever, Ashby) for structured startup postings."""

from __future__ import annotations

import concurrent.futures
import contextvars
import logging
import re
from datetime import datetime, timezone
from typing import Any

import httpx

from app.cache import get_jobs_cache
from app.config import get_settings
from app.telemetry import record_api_call
from app.tracing import emit_trace

logger = logging.getLogger(__name__)

_COUNTRY_LOCATION_HINTS: dict[str, tuple[str, ...]] = {
    "in": ("india", "bangalore", "bengaluru", "hyderabad", "pune", "mumbai", "delhi", "gurgaon", "gurugram", "noida", "chennai"),
    "us": ("united states", "usa", "us", "austin", "san francisco", "new york", "seattle", "boston", "chicago", "texas", "california", "remote - us", "us remote"),
    "gb": ("united kingdom", "uk", "london", "manchester", "edinburgh"),
    "ca": ("canada", "toronto", "vancouver", "montreal", "ottawa"),
    "de": ("germany", "berlin", "munich", "hamburg", "frankfurt"),
    "sg": ("singapore",),
    "au": ("australia", "sydney", "melbourne"),
    "ie": ("ireland", "dublin"),
}


def _strip_html(raw: str) -> str:
    text = re.sub(r"<[^>]+>", " ", str(raw or ""))
    return re.sub(r"\s+", " ", text).strip()


def _matches_role_and_location(
    title: str,
    loc_text: str,
    is_remote: bool,
    role: str,
    location: str,
    country: str,
) -> bool:
    """Filter ATS board postings for relevance to the requested role and geography."""
    low_title = (title or "").lower()
    role_tokens = [t for t in re.findall(r"[a-z0-9]+", (role or "").lower()) if len(t) >= 2]
    if not role_tokens:
        return True

    # Require either the full phrase or at least half (min 1) of meaningful role tokens in title
    core_tokens = [t for t in role_tokens if t not in {"senior", "junior", "lead", "staff", "principal", "in", "for"}]
    check_tokens = core_tokens or role_tokens
    hits = sum(1 for tok in check_tokens if re.search(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])", low_title))
    if hits < max(1, (len(check_tokens) + 1) // 2):
        return False

    low_loc = (loc_text or "").lower()
    req_loc = (location or "").lower().strip()
    cc = (country or "").lower().strip()

    if is_remote and ("anywhere" in low_loc or "global" in low_loc or not cc or cc in low_loc):
        return True
    if req_loc:
        loc_tokens = [t for t in re.findall(r"[a-z0-9]+", req_loc) if len(t) >= 3]
        if any(tok in low_loc for tok in loc_tokens):
            return True
    if cc and cc in _COUNTRY_LOCATION_HINTS:
        if any(hint in low_loc for hint in _COUNTRY_LOCATION_HINTS[cc]):
            return True
        if is_remote and "remote" in low_loc and not any(
            other_cc != cc and any(h in low_loc for h in hints)
            for other_cc, hints in _COUNTRY_LOCATION_HINTS.items()
        ):
            return True
        return False
    return True


def _split_city_state(loc_text: str, country: str) -> tuple[str, str, str]:
    parts = [p.strip() for p in str(loc_text or "").split(",") if p.strip()]
    city = parts[0] if parts else ""
    state = parts[1] if len(parts) > 1 else ""
    return city[:80], state[:40], (country or "US").upper()[:2]


def _normalize_greenhouse(board: str, raw: dict[str, Any], country: str) -> dict[str, Any]:
    loc_name = str(((raw.get("location") or {}) if isinstance(raw.get("location"), dict) else {}).get("name") or "")
    city, state, cc = _split_city_state(loc_name, country)
    desc = _strip_html(str(raw.get("content") or ""))
    return {
        "job_id": f"gh_{board}_{raw.get('id') or ''}",
        "job_title": str(raw.get("title") or "").strip(),
        "employer_name": board.replace("-", " ").title(),
        "job_city": city,
        "job_state": state,
        "job_country": cc,
        "job_is_remote": "remote" in loc_name.lower(),
        "job_posted_at_datetime_utc": raw.get("updated_at") or raw.get("first_published"),
        "job_apply_link": str(raw.get("absolute_url") or "").strip(),
        "job_min_salary": None,
        "job_max_salary": None,
        "job_salary_currency": None,
        "job_salary_period": None,
        "job_required_skills": [],
        "job_description": desc[:2500],
        "source_provider": "greenhouse",
    }


def _normalize_lever(board: str, raw: dict[str, Any], country: str) -> dict[str, Any]:
    cats = raw.get("categories") if isinstance(raw.get("categories"), dict) else {}
    loc_name = str(cats.get("location") or raw.get("workplaceType") or "")
    city, state, cc = _split_city_state(loc_name, country)
    created_ms = raw.get("createdAt")
    posted_iso = None
    if isinstance(created_ms, (int, float)) and created_ms > 0:
        posted_iso = datetime.fromtimestamp(created_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    sal = raw.get("salaryRange") if isinstance(raw.get("salaryRange"), dict) else {}
    return {
        "job_id": f"lever_{board}_{raw.get('id') or ''}",
        "job_title": str(raw.get("text") or "").strip(),
        "employer_name": board.replace("-", " ").title(),
        "job_city": city,
        "job_state": state,
        "job_country": cc,
        "job_is_remote": "remote" in loc_name.lower() or str(raw.get("workplaceType") or "").lower() == "remote",
        "job_posted_at_datetime_utc": posted_iso,
        "job_apply_link": str(raw.get("hostedUrl") or "").strip(),
        "job_min_salary": sal.get("min"),
        "job_max_salary": sal.get("max"),
        "job_salary_currency": sal.get("currency"),
        "job_salary_period": "YEAR" if sal.get("interval") in (None, "per-year-salary", "year") else None,
        "job_required_skills": [],
        "job_description": str(raw.get("descriptionPlain") or _strip_html(str(raw.get("description") or "")))[:2500],
        "source_provider": "lever",
    }


def _normalize_ashby(board: str, raw: dict[str, Any], country: str) -> dict[str, Any]:
    loc_name = str(raw.get("location") or "")
    city, state, cc = _split_city_state(loc_name, country)
    comp = raw.get("compensation") if isinstance(raw.get("compensation"), dict) else {}
    summary_comps = comp.get("compensationTierSummary") or ""
    min_sal = max_sal = None
    sal_curr = None
    sal_period = None
    tiers = comp.get("summaryComponents") if isinstance(comp.get("summaryComponents"), list) else []
    for tier in tiers:
        if isinstance(tier, dict) and tier.get("compensationType") == "Salary":
            min_sal = tier.get("minValue")
            max_sal = tier.get("maxValue")
            sal_curr = tier.get("currencyCode")
            sal_period = "YEAR" if str(tier.get("interval") or "").lower().startswith("year") else None
            break

    desc = str(raw.get("descriptionPlain") or _strip_html(str(raw.get("descriptionHtml") or "")))
    if summary_comps and summary_comps not in desc:
        desc = f"{summary_comps}. {desc}"

    return {
        "job_id": f"ashby_{board}_{raw.get('id') or ''}",
        "job_title": str(raw.get("title") or "").strip(),
        "employer_name": board.replace("-", " ").title(),
        "job_city": city,
        "job_state": state,
        "job_country": cc,
        "job_is_remote": bool(raw.get("isRemote")) or "remote" in loc_name.lower(),
        "job_posted_at_datetime_utc": raw.get("publishedAt"),
        "job_apply_link": str(raw.get("jobUrl") or raw.get("applyUrl") or "").strip(),
        "job_min_salary": min_sal,
        "job_max_salary": max_sal,
        "job_salary_currency": sal_curr,
        "job_salary_period": sal_period,
        "job_required_skills": [],
        "job_description": desc[:2500],
        "source_provider": "ashby",
    }


def _fetch_single_board(
    provider: str,
    board: str,
    timeout_seconds: float,
    use_cache: bool,
    cache_ttl: int,
    db_path: str,
) -> list[dict[str, Any]]:
    cache_params = {"provider": provider, "board": board}
    if use_cache:
        cached = get_jobs_cache(db_path).get(f"ats_{provider}", cache_params, cache_ttl)
        if cached is not None and isinstance(cached.get("raw_jobs"), list):
            record_api_call("ats", cache_hit=True)
            return cached["raw_jobs"]

    urls = {
        "greenhouse": f"https://boards-api.greenhouse.io/v1/boards/{board}/jobs?content=true",
        "lever": f"https://api.lever.co/v0/postings/{board}?mode=json",
        "ashby": f"https://api.ashbyhq.com/posting-api/job-board/{board}?includeCompensation=true",
    }
    url = urls[provider]
    record_api_call("ats", cache_hit=False)

    with httpx.Client(timeout=min(timeout_seconds, 8.0)) as client:
        resp = client.get(url, headers={"Accept": "application/json", "User-Agent": "TalentMarketScout/1.0"})
        resp.raise_for_status()
        payload = resp.json()

    if provider == "greenhouse":
        raw_jobs = payload.get("jobs") if isinstance(payload, dict) else []
    elif provider == "lever":
        raw_jobs = payload if isinstance(payload, list) else []
    else:
        raw_jobs = payload.get("jobs") if isinstance(payload, dict) else []

    if not isinstance(raw_jobs, list):
        raw_jobs = []
    compact_raw = [j for j in raw_jobs if isinstance(j, dict)]
    if use_cache:
        get_jobs_cache(db_path).set(f"ats_{provider}", cache_params, {"raw_jobs": compact_raw})
    return compact_raw


def fetch_native_ats_postings(
    role: str,
    location: str = "",
    country: str = "us",
    max_postings: int = 15,
) -> dict[str, Any]:
    """Fetch and normalize matching structured postings from Greenhouse, Lever, and Ashby boards."""
    settings = get_settings(require_keys=False)
    if not settings.enable_ats_connectors:
        return {"jobs": [], "boards_queried": 0, "errors": []}

    board_specs: list[tuple[str, str]] = (
        [("greenhouse", b) for b in settings.ats_greenhouse_boards]
        + [("lever", b) for b in settings.ats_lever_boards]
        + [("ashby", b) for b in settings.ats_ashby_boards]
    )
    if not board_specs:
        return {"jobs": [], "boards_queried": 0, "errors": []}

    emit_trace(
        "tool",
        f"Querying {len(board_specs)} native ATS boards (Greenhouse/Lever/Ashby) for '{role}'...",
        node="fetch_postings",
        detail=f"Boards={board_specs[:8]}",
    )

    matched_jobs: list[dict[str, Any]] = []
    errors: list[str] = []

    def _run_one(spec: tuple[str, str]) -> tuple[str, str, list[dict[str, Any]]]:
        prov, b = spec
        raw_items = _fetch_single_board(
            prov,
            b,
            settings.request_timeout_seconds,
            settings.jobs_cache_enabled,
            settings.jobs_cache_ttl_seconds,
            settings.sqlite_db_path,
        )
        return prov, b, raw_items

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(6, len(board_specs))) as pool:
        future_map = {
            pool.submit(contextvars.copy_context().run, _run_one, spec): spec
            for spec in board_specs
        }
        for fut in concurrent.futures.as_completed(future_map):
            prov, b = future_map[fut]
            try:
                _, _, raw_items = fut.result()
            except Exception as exc:
                errors.append(f"ATS {prov}/{b}: {exc}")
                continue
            for item in raw_items:
                if prov == "greenhouse":
                    norm = _normalize_greenhouse(b, item, country)
                elif prov == "lever":
                    norm = _normalize_lever(b, item, country)
                else:
                    norm = _normalize_ashby(b, item, country)
                loc_str = f"{norm['job_city']} {norm['job_state']} {norm['job_country']}".strip()
                if _matches_role_and_location(
                    norm["job_title"],
                    loc_str,
                    bool(norm["job_is_remote"]),
                    role,
                    location,
                    country,
                ):
                    matched_jobs.append(norm)
                    if len(matched_jobs) >= max_postings:
                        break
            if len(matched_jobs) >= max_postings:
                break

    emit_trace(
        "tool",
        f"Native ATS boards returned {len(matched_jobs)} matching structured posting(s)",
        node="fetch_postings",
        detail=f"Queried={len(board_specs)} boards | matched={len(matched_jobs)}",
    )
    return {"jobs": matched_jobs[:max_postings], "boards_queried": len(board_specs), "errors": errors}
