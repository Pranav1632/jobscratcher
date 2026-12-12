"""OpenWebNinja JSearch API LangChain tool with retry and resilient error handling."""

from __future__ import annotations

import logging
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

from app.config import ConfigurationError, get_settings
from app.tracing import emit_trace

logger = logging.getLogger(__name__)


class RetryableAPIError(RuntimeError):
    """Raised on transient HTTP status codes (429 / 5xx) so tenacity can retry."""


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
            detail=str(exc)[:140] if exc else "transient error",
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

    effective_num_pages = max(1, min(num_pages or settings.jsearch_num_pages, settings.jsearch_num_pages))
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
        emit_trace(
            "tool",
            f"GET JSearch: '{clean_query}' (country={params['country']}, date={params['date_posted']})",
            node="fetch_postings",
        )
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
        emit_trace(
            "tool",
            f"JSearch returned {len(compact)} posting(s) for '{clean_query}'",
            node="fetch_postings",
        )
        return {"query": clean_query, "jobs": compact, "count": len(compact), "error": None}

    except RetryableAPIError as exc:
        msg = f"JSearch API rate-limited or unavailable after retries for '{clean_query}': {exc}"
        logger.warning(msg)
        return {"query": clean_query, "jobs": [], "count": 0, "error": msg}
    except httpx.TimeoutException as exc:
        msg = f"JSearch API request timed out for '{clean_query}': {exc}"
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
        msg = f"JSearch API HTTP {status}{detail} for '{clean_query}': {exc}"
        logger.error(msg)
        return {"query": clean_query, "jobs": [], "count": 0, "error": msg}
    except httpx.HTTPError as exc:
        msg = f"JSearch network error for '{clean_query}': {exc}"
        logger.error(msg)
        return {"query": clean_query, "jobs": [], "count": 0, "error": msg}
    except (ValueError, TypeError) as exc:
        msg = f"Invalid response payload from JSearch API for '{clean_query}': {exc}"
        logger.error(msg)
        return {"query": clean_query, "jobs": [], "count": 0, "error": msg}
    except Exception as exc:
        msg = f"Unexpected JSearch tool failure for '{clean_query}': {exc}"
        logger.exception(msg)
        return {"query": clean_query, "jobs": [], "count": 0, "error": msg}
