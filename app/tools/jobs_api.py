"""OpenWebNinja JSearch API LangChain tool with retry and resilient error handling."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Literal

import httpx
from langchain_core.tools import tool
from tenacity import (
    RetryCallState,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.cache import get_jobs_cache
from app.config import ConfigurationError, get_settings
from app.telemetry import record_api_call
from app.tracing import emit_trace

logger = logging.getLogger(__name__)


class RetryableAPIError(RuntimeError):
    """Raised on transient HTTP status codes (429 / 5xx) so tenacity can retry."""


_SENSITIVE_PARAM_RE = re.compile(
    r"([?&](?:app_id|app_key|api_key|apikey|key|token)=)([^&\s'\"]+)",
    re.IGNORECASE,
)


def redact_secrets(text: str, *extra_secrets: str) -> str:
    """Redact API keys, Adzuna credentials, and sensitive URL query parameters from error text."""
    cleaned = str(text or "")
    cleaned = _SENSITIVE_PARAM_RE.sub(r"\1***", cleaned)
    try:
        settings = get_settings(require_keys=False)
        candidates = [
            settings.google_api_key,
            settings.google_api_key_fallback,
            *settings.google_api_fallback_keys,
            settings.openwebninja_api_key,
            settings.adzuna_app_id,
            settings.adzuna_app_key,
            settings.tavily_api_key,
            settings.exa_api_key,
            *extra_secrets,
        ]
    except Exception:
        candidates = list(extra_secrets)

    for secret in candidates:
        s = (secret or "").strip()
        if s and len(s) >= 4:
            cleaned = cleaned.replace(s, "***")
    return cleaned


def _compact_posting(raw: dict[str, Any]) -> dict[str, Any]:
    """Keep only fields needed for cleaning, salary normalization, and analysis."""
    description = str(raw.get("job_description") or "")
    return {
        "job_id": str(raw.get("job_id") or "").strip(),
        "job_title": str(raw.get("job_title") or "").strip(),
        "employer_name": str(raw.get("employer_name") or "Unknown").strip() or "Unknown",
        "job_city": str(raw.get("job_city") or "").strip(),
        "job_state": str(raw.get("job_state") or "").strip(),
        "job_country": str(raw.get("job_country") or "").strip(),
        "job_is_remote": bool(raw.get("job_is_remote", False)),
        "job_posted_at_datetime_utc": raw.get("job_posted_at_datetime_utc"),
        "job_apply_link": str(raw.get("job_apply_link") or "").strip(),
        "job_min_salary": raw.get("job_min_salary"),
        "job_max_salary": raw.get("job_max_salary"),
        "job_salary_currency": raw.get("job_salary_currency"),
        "job_salary_period": raw.get("job_salary_period"),
        "job_required_skills": raw.get("job_required_skills") or [],
        "source_provider": str(raw.get("source_provider") or "jsearch"),
        # Cap at 2500 chars for deterministic Python skill extraction; LLM sees 400 chars
        "job_description": description[:2500],
    }


def _execute_jsearch_request(
    endpoint: str,
    api_key: str,
    params: dict[str, Any],
    timeout_seconds: float,
) -> dict[str, Any]:
    """Perform a single JSearch GET request with automatic retry on transient errors."""

    def _on_retry_sleep(retry_state: RetryCallState) -> None:
        exc = retry_state.outcome.exception() if retry_state.outcome else None
        emit_trace(
            "retry",
            f"Retrying JSearch API (attempt {retry_state.attempt_number}/3)",
            node="fetch_postings",
            detail=redact_secrets(str(exc))[:140] if exc else "transient error",
        )

    @retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=6),
        before_sleep=_on_retry_sleep,
        retry=retry_if_exception_type(
            (RetryableAPIError, httpx.TimeoutException, httpx.ConnectError)
        ),
    )
    def _call() -> dict[str, Any]:
        with httpx.Client(timeout=timeout_seconds) as client:
            response = client.get(
                endpoint,
                params=params,
                headers={
                    "x-api-key": api_key,
                    "Accept": "application/json",
                    "User-Agent": "TalentMarketScout/1.0",
                },
            )
            if response.status_code == 429 or response.status_code >= 500:
                raise RetryableAPIError(
                    f"JSearch transient HTTP {response.status_code}: {response.text[:200]}"
                )
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise ValueError("Unexpected non-object JSON payload from JSearch API.")
            return payload

    return _call()


@tool("search_jobs_jsearch")
def search_jobs_jsearch(
    query: str,
    country: str = "us",
    date_posted: Literal["all", "today", "3days", "week", "month"] = "month",
    page: int = 1,
    num_pages: int = 1,
    remote_jobs_only: bool = False,
) -> dict[str, Any]:
    """Search real-time job postings using the OpenWebNinja JSearch API.

    Args:
        query: Search query including role and location, e.g. 'Data Analyst in Bangalore'.
        country: Lowercase 2-letter country code, e.g. 'us', 'ca', 'in', 'gb'.
        date_posted: Posting recency filter ('all', 'today', '3days', 'week', 'month').
        page: 1-based starting page number.
        num_pages: Number of pages to fetch (Phase 1 default is 1 to save quota).
        remote_jobs_only: Filter for remote jobs only when True.

    Returns:
        Dictionary containing normalized 'jobs' list, 'count', 'query', and optional 'error'.
    """
    clean_query = (query or "").strip()
    if not clean_query:
        return {"query": clean_query, "jobs": [], "count": 0, "error": "Empty search query."}

    try:
        settings = get_settings(require_keys=True)
    except ConfigurationError as exc:
        return {"query": clean_query, "jobs": [], "count": 0, "error": str(exc)}

    if not settings.openwebninja_api_key:
        return {
            "query": clean_query,
            "jobs": [],
            "count": 0,
            "error": "OPENWEBNINJA_API_KEY is not configured; falling back to secondary providers.",
        }

    effective_num_pages = max(1, min(int(num_pages or settings.jsearch_num_pages), 3))
    params: dict[str, Any] = {
        "query": clean_query,
        "page": str(max(1, page)),
        "num_pages": str(effective_num_pages),
        "country": (country or "us").lower()[:2],
        "date_posted": date_posted or "month",
    }
    if remote_jobs_only:
        params["remote_jobs_only"] = "true"

    try:
        if settings.jobs_cache_enabled:
            cached = get_jobs_cache(settings.sqlite_db_path).get("jsearch", params, settings.jobs_cache_ttl_seconds)
            if cached is not None and isinstance(cached.get("jobs"), list):
                record_api_call("jsearch", cache_hit=True)
                emit_trace(
                    "tool",
                    f"Cache HIT (JSearch): '{clean_query}' ({len(cached['jobs'])} postings)",
                    node="fetch_postings",
                    detail=f"CACHE HIT params={json.dumps(params)}",
                )
                return {
                    "query": clean_query,
                    "jobs": cached["jobs"],
                    "count": len(cached["jobs"]),
                    "error": None,
                    "cached": True,
                }

        emit_trace(
            "tool",
            f"GET JSearch: '{clean_query}' (country={params['country']}, date={params['date_posted']})",
            node="fetch_postings",
            detail=f"REQ GET {settings.jsearch_endpoint}\nParams: {json.dumps(params)}",
        )
        record_api_call("jsearch", cache_hit=False)
        payload = _execute_jsearch_request(
            endpoint=settings.jsearch_endpoint,
            api_key=settings.openwebninja_api_key,
            params=params,
            timeout_seconds=settings.request_timeout_seconds,
        )
        raw_list = payload.get("data")
        if raw_list is None:
            raw_list = []
        if not isinstance(raw_list, list):
            return {
                "query": clean_query,
                "jobs": [],
                "count": 0,
                "error": "JSearch API returned unexpected 'data' format.",
            }
        compact = [_compact_posting(item) for item in raw_list if isinstance(item, dict)]
        if settings.jobs_cache_enabled:
            get_jobs_cache(settings.sqlite_db_path).set("jsearch", params, {"jobs": compact})
        sample_preview = [
            f"{j.get('job_title', '?')} @ {j.get('employer_name', '?')} ({j.get('job_city') or j.get('job_country') or '?'})"
            for j in compact[:3]
        ]
        emit_trace(
            "tool",
            f"JSearch returned {len(compact)} posting(s) for '{clean_query}'",
            node="fetch_postings",
            detail=f"RES count={len(compact)} | status={payload.get('status', 'ok')} | sample={json.dumps(sample_preview)}",
        )
        return {"query": clean_query, "jobs": compact, "count": len(compact), "error": None}

    except RetryableAPIError as exc:
        msg = redact_secrets(f"JSearch API rate-limited or unavailable after retries for '{clean_query}': {exc}")
        logger.warning(msg)
        return {"query": clean_query, "jobs": [], "count": 0, "error": msg}
    except httpx.TimeoutException as exc:
        msg = redact_secrets(f"JSearch API request timed out for '{clean_query}': {exc}")
        logger.warning(msg)
        return {"query": clean_query, "jobs": [], "count": 0, "error": msg}
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code if exc.response is not None else "unknown"
        detail = ""
        if exc.response is not None:
            try:
                body = exc.response.json()
                if isinstance(body, dict):
                    err = body.get("error")
                    if isinstance(err, dict) and err.get("message"):
                        detail = f" ({err['message']})"
                    elif body.get("message"):
                        detail = f" ({body['message']})"
            except Exception:
                text = (exc.response.text or "").strip()[:160]
                if text:
                    detail = f" ({text})"
        msg = redact_secrets(f"JSearch API HTTP {status}{detail} for '{clean_query}': {exc}")
        logger.error(msg)
        return {"query": clean_query, "jobs": [], "count": 0, "error": msg}
    except httpx.HTTPError as exc:
        msg = redact_secrets(f"JSearch network error for '{clean_query}': {exc}")
        logger.error(msg)
        return {"query": clean_query, "jobs": [], "count": 0, "error": msg}
    except (ValueError, TypeError) as exc:
        msg = redact_secrets(f"Invalid response payload from JSearch API for '{clean_query}': {exc}")
        logger.error(msg)
        return {"query": clean_query, "jobs": [], "count": 0, "error": msg}
    except Exception as exc:
        msg = redact_secrets(f"Unexpected JSearch tool failure for '{clean_query}': {exc}")
        logger.exception(msg)
        return {"query": clean_query, "jobs": [], "count": 0, "error": msg}


def _compact_adzuna_posting(raw: dict[str, Any], country: str) -> dict[str, Any]:
    loc = raw.get("location") if isinstance(raw.get("location"), dict) else {}
    area = loc.get("area") if isinstance(loc.get("area"), list) else []
    company = raw.get("company") if isinstance(raw.get("company"), dict) else {}
    currency = {"in": "INR", "us": "USD", "ca": "CAD", "gb": "GBP", "au": "AUD"}.get(country, "USD")
    return {
        "job_id": f"adzuna_{raw.get('id') or ''}",
        "job_title": str(raw.get("title") or "").strip(),
        "employer_name": str(company.get("display_name") or "Unknown").strip() or "Unknown",
        "job_city": str(area[-1] if area else loc.get("display_name") or "").strip(),
        "job_state": str(area[1] if len(area) > 1 else "").strip(),
        "job_country": country.upper(),
        "job_is_remote": "remote" in str(raw.get("title") or "").lower(),
        "job_posted_at_datetime_utc": raw.get("created"),
        "job_apply_link": str(raw.get("redirect_url") or "").strip(),
        "job_min_salary": raw.get("salary_min"),
        "job_max_salary": raw.get("salary_max"),
        "job_salary_currency": currency,
        "job_salary_period": "YEAR",
        "job_required_skills": [],
        "source_provider": "adzuna",
        "job_description": str(raw.get("description") or "")[:2500],
    }


@tool("search_adzuna_jobs")
def search_adzuna_jobs(
    what: str,
    where: str = "",
    country: str = "us",
    max_days_old: int = 30,
    page: int = 1,
) -> dict[str, Any]:
    """Fallback jobs search using the Adzuna public API when ADZUNA_APP_ID/APP_KEY are configured."""
    settings = get_settings(require_keys=False)
    if not settings.adzuna_app_id or not settings.adzuna_app_key:
        return {"query": what, "jobs": [], "count": 0, "error": "Adzuna credentials not configured."}

    cc = (country or "us").lower()[:2]
    url = f"https://api.adzuna.com/v1/api/jobs/{cc}/search/{max(1, page)}"
    params: dict[str, Any] = {
        "app_id": settings.adzuna_app_id,
        "app_key": settings.adzuna_app_key,
        "what": what.strip(),
        "results_per_page": 20,
        "max_days_old": max(1, max_days_old),
    }
    if where.strip():
        params["where"] = where.strip()

    try:
        cache_key_params = {k: v for k, v in params.items() if k not in {"app_id", "app_key"}}
        cache_key_params["country"] = cc
        cache_key_params["page"] = max(1, page)
        if settings.jobs_cache_enabled:
            cached = get_jobs_cache(settings.sqlite_db_path).get("adzuna", cache_key_params, settings.jobs_cache_ttl_seconds)
            if cached is not None and isinstance(cached.get("jobs"), list):
                record_api_call("adzuna", cache_hit=True)
                emit_trace(
                    "tool",
                    f"Cache HIT (Adzuna): '{what}' ({len(cached['jobs'])} postings)",
                    node="fetch_postings",
                    detail=f"CACHE HIT params={json.dumps(cache_key_params)}",
                )
                return {"query": what, "jobs": cached["jobs"], "count": len(cached["jobs"]), "error": None, "cached": True}

        sanitized_params = {k: v for k, v in params.items() if k not in {"app_id", "app_key"}}
        emit_trace(
            "tool",
            f"Fallback GET Adzuna ({cc}): '{what}' in '{where}'",
            node="fetch_postings",
            detail=f"REQ GET {url}\nParams: {json.dumps(sanitized_params)}",
        )
        record_api_call("adzuna", cache_hit=False)
        with httpx.Client(timeout=settings.request_timeout_seconds) as client:
            resp = client.get(url, params=params, headers={"Accept": "application/json"})
            resp.raise_for_status()
            payload = resp.json()
        results = payload.get("results") or []
        jobs = [_compact_adzuna_posting(item, cc) for item in results if isinstance(item, dict)]
        if settings.jobs_cache_enabled:
            get_jobs_cache(settings.sqlite_db_path).set("adzuna", cache_key_params, {"jobs": jobs})
        sample_preview = [f"{j.get('job_title', '?')} @ {j.get('employer_name', '?')}" for j in jobs[:3]]
        emit_trace(
            "tool",
            f"Adzuna returned {len(jobs)} posting(s)",
            node="fetch_postings",
            detail=f"RES count={len(jobs)} | sample={json.dumps(sample_preview)}",
        )
        return {"query": what, "jobs": jobs, "count": len(jobs), "error": None}
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code if exc.response is not None else "unknown"
        msg = redact_secrets(
            f"Adzuna API HTTP {status} for '{what}'",
            settings.adzuna_app_id,
            settings.adzuna_app_key,
        )
        logger.warning(msg)
        return {"query": what, "jobs": [], "count": 0, "error": msg}
    except Exception as exc:
        msg = redact_secrets(
            f"Adzuna fallback error for '{what}': {exc}",
            settings.adzuna_app_id,
            settings.adzuna_app_key,
        )
        logger.warning(msg)
        return {"query": what, "jobs": [], "count": 0, "error": msg}


def _clean_web_snippet(text: str, max_len: int = 240) -> str:
    """Strip noisy scraped markdown tables/headings/UI labels and trim at a word boundary."""
    cleaned = str(text or "")
    # Remove markdown separator rows (|---|---|) and heading hashes (#, ##)
    cleaned = re.sub(r"(?m)^\s*\|?[\s:\-|]+\|\s*$", " ", cleaned)
    cleaned = re.sub(r"(?m)^#{1,6}\s+", "", cleaned)
    # Remove common scraped job-board DOM chrome like "skill iconPython", "company logo", "[...]"
    cleaned = re.sub(r"\bskill\s*icon(?=[a-zA-Z\s]|$)", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bcompany\s*logo(?=[a-zA-Z\s]|$)", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\[\s*\.\.\.\s*\]", " ", cleaned)
    cleaned = cleaned.replace("|", " · ")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) <= max_len:
        return cleaned
    cut = cleaned[:max_len].rsplit(" ", 1)[0].rstrip(" ,;:-·")
    return f"{cut}..." if cut else cleaned[:max_len]


@tool("search_market_benchmarks")
def search_market_benchmarks(
    query: str,
    max_results: int = 3,
    include_domains: list[str] | None = None,
) -> dict[str, Any]:
    """Search public web salary benchmarks or startup job boards via Tavily or Exa when configured."""
    settings = get_settings(require_keys=False)
    clean_q = (query or "").strip()
    if not clean_q:
        return {"results": [], "source": None, "error": "Empty benchmark query."}

    domains = [d.strip() for d in (include_domains or []) if isinstance(d, str) and d.strip()]
    bench_cache_params = {"query": clean_q, "max_results": max_results, "domains": domains}
    if settings.jobs_cache_enabled:
        cached_bench = get_jobs_cache(settings.sqlite_db_path).get(
            "web_benchmarks", bench_cache_params, settings.jobs_cache_ttl_seconds
        )
        if cached_bench is not None and isinstance(cached_bench.get("results"), list):
            record_api_call("web_benchmarks", cache_hit=True)
            return {
                "results": cached_bench["results"],
                "source": cached_bench.get("source"),
                "error": None,
                "cached": True,
            }

    if settings.tavily_api_key:
        try:
            tavily_req: dict[str, Any] = {
                "query": clean_q,
                "search_depth": "basic",
                "include_answer": True,
                "max_results": max(1, min(max_results, 5)),
            }
            if domains:
                tavily_req["include_domains"] = domains
            emit_trace(
                "tool",
                f"Web Search (Tavily): '{clean_q}'",
                node="fetch_postings",
                detail=f"REQ POST https://api.tavily.com/search\nBody: {json.dumps(tavily_req)}",
            )
            record_api_call("web_benchmarks", cache_hit=False)
            with httpx.Client(timeout=settings.request_timeout_seconds) as client:
                resp = client.post(
                    "https://api.tavily.com/search",
                    json={"api_key": settings.tavily_api_key, **tavily_req},
                )
                resp.raise_for_status()
                payload = resp.json()
            items: list[dict[str, str]] = []
            if payload.get("answer"):
                ans_clean = _clean_web_snippet(str(payload["answer"]), max_len=280)
                if ans_clean:
                    items.append(
                        {
                            "title": "Startup & Board Summary" if domains else "Market Salary Summary",
                            "url": "",
                            "snippet": ans_clean,
                            "source": "tavily-summary",
                        }
                    )
            for r in (payload.get("results") or []):
                if isinstance(r, dict):
                    snip = _clean_web_snippet(str(r.get("content") or ""), max_len=240)
                    title = str(r.get("title") or "").strip()
                    if snip or title:
                        items.append(
                            {
                                "title": title,
                                "url": str(r.get("url") or "").strip(),
                                "snippet": snip,
                                "source": "tavily",
                            }
                        )
            if items:
                if settings.jobs_cache_enabled:
                    get_jobs_cache(settings.sqlite_db_path).set(
                        "web_benchmarks", bench_cache_params, {"results": items, "source": "tavily"}
                    )
                emit_trace(
                    "tool",
                    f"Tavily returned {len(items)} item(s)",
                    node="fetch_postings",
                    detail=f"RES titles={json.dumps([i['title'][:60] for i in items[:3]])}",
                )
                return {"results": items, "source": "tavily", "error": None}
        except Exception as exc:
            logger.warning("Tavily benchmark search failed, trying Exa fallback: %s", redact_secrets(str(exc), settings.tavily_api_key))

    if settings.exa_api_key:
        try:
            exa_req: dict[str, Any] = {
                "query": clean_q,
                "numResults": max(1, min(max_results, 5)),
                "contents": {"text": {"maxCharacters": 320}},
            }
            if domains:
                exa_req["includeDomains"] = domains
            emit_trace(
                "tool",
                f"Web Search (Exa): '{clean_q}'",
                node="fetch_postings",
                detail=f"REQ POST https://api.exa.ai/search\nBody: {json.dumps(exa_req)}",
            )
            record_api_call("web_benchmarks", cache_hit=False)
            with httpx.Client(timeout=settings.request_timeout_seconds) as client:
                resp = client.post(
                    "https://api.exa.ai/search",
                    headers={"x-api-key": settings.exa_api_key, "Content-Type": "application/json"},
                    json=exa_req,
                )
                resp.raise_for_status()
                payload = resp.json()
            items = [
                {
                    "title": str(r.get("title") or "").strip(),
                    "url": str(r.get("url") or "").strip(),
                    "snippet": _clean_web_snippet(str(r.get("text") or ""), max_len=240),
                    "source": "exa",
                }
                for r in (payload.get("results") or [])
                if isinstance(r, dict)
            ]
            if items and settings.jobs_cache_enabled:
                get_jobs_cache(settings.sqlite_db_path).set(
                    "web_benchmarks", bench_cache_params, {"results": items, "source": "exa"}
                )
            emit_trace(
                "tool",
                f"Exa returned {len(items)} item(s)",
                node="fetch_postings",
                detail=f"RES titles={json.dumps([i['title'][:60] for i in items[:3]])}",
            )
            return {"results": items, "source": "exa", "error": None}
        except Exception as exc:
            safe_err = redact_secrets(str(exc), settings.exa_api_key)
            logger.warning("Exa benchmark search failed: %s", safe_err)
            return {"results": [], "source": "exa", "error": safe_err}

    return {"results": [], "source": None, "error": None}


@tool("search_ats_jobs")
def search_ats_jobs(
    role: str,
    location: str = "",
    country: str = "us",
    max_postings: int = 15,
) -> dict[str, Any]:
    """Search structured public Greenhouse, Lever, and Ashby ATS boards for startup postings."""
    from app.tools.ats_connectors import fetch_native_ats_postings

    return fetch_native_ats_postings(
        role=role,
        location=location,
        country=country,
        max_postings=max_postings,
    )
