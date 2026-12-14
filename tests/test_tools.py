"""Failure-mode and retry tests for the OpenWebNinja JSearch @tool."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest

from app.tools import jobs_api


def _set_valid_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    monkeypatch.setenv("OPENWEBNINJA_API_KEY", "test-ninja-key")
    monkeypatch.setenv("JSEARCH_NUM_PAGES", "1")
    monkeypatch.setenv("REQUEST_TIMEOUT_SECONDS", "5")


def test_jsearch_missing_api_key_returns_structured_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    monkeypatch.setenv("GOOGLE_API_KEY_FALLBACK", "")
    monkeypatch.setenv("OPENWEBNINJA_API_KEY", "")
    monkeypatch.setenv("ADZUNA_APP_ID", "")
    monkeypatch.setenv("ADZUNA_APP_KEY", "")
    res = jobs_api.search_jobs_jsearch.invoke({"query": "Data Analyst in Bangalore"})
    assert res["count"] == 0
    assert res["jobs"] == []
    assert "Missing required API key" in res["error"]


def test_jsearch_empty_query_returns_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_valid_env(monkeypatch)
    res = jobs_api.search_jobs_jsearch.invoke({"query": "   "})
    assert res["count"] == 0
    assert "Empty search query" in res["error"]


def test_jsearch_success_compacts_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_valid_env(monkeypatch)

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "data": [
            {
                "job_id": "abc123",
                "job_title": "Data Analyst",
                "employer_name": "Acme Analytics",
                "job_city": "Bangalore",
                "job_state": "KA",
                "job_country": "IN",
                "job_description": "SQL and Python required. " * 200,
                "job_min_salary": 800000,
                "job_max_salary": 1200000,
                "job_salary_currency": "INR",
                "job_salary_period": "YEAR",
                "unused_giant_blob": {"huge": [1, 2, 3]},
            }
        ]
    }
    mock_response.raise_for_status = MagicMock()

    mock_client = MagicMock()
    mock_client.__enter__.return_value.get.return_value = mock_response
    monkeypatch.setattr(jobs_api.httpx, "Client", lambda **_: mock_client)

    res = jobs_api.search_jobs_jsearch.invoke({"query": "Data Analyst in Bangalore", "country": "in"})
    assert res["error"] is None
    assert res["count"] == 1
    job = res["jobs"][0]
    assert job["job_id"] == "abc123"
    assert "unused_giant_blob" not in job
    assert len(job["job_description"]) <= 2500


def test_jsearch_rate_limit_retries_then_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_valid_env(monkeypatch)

    resp_429 = MagicMock(status_code=429, text="Too Many Requests")
    resp_ok = MagicMock(status_code=200)
    resp_ok.raise_for_status = MagicMock()
    resp_ok.json.return_value = {"data": [{"job_id": "ok1", "job_title": "Data Analyst"}]}

    call_count = {"n": 0}

    def fake_get(*args: Any, **kwargs: Any) -> Any:
        call_count["n"] += 1
        return resp_429 if call_count["n"] == 1 else resp_ok

    mock_client = MagicMock()
    mock_client.__enter__.return_value.get.side_effect = fake_get
    monkeypatch.setattr(jobs_api.httpx, "Client", lambda **_: mock_client)

    res = jobs_api.search_jobs_jsearch.invoke({"query": "Data Analyst in Austin"})
    assert call_count["n"] == 2
    assert res["error"] is None
    assert res["count"] == 1


def test_jsearch_timeout_returns_graceful_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_valid_env(monkeypatch)

    mock_client = MagicMock()
    mock_client.__enter__.return_value.get.side_effect = httpx.ReadTimeout("Timed out")
    monkeypatch.setattr(jobs_api.httpx, "Client", lambda **_: mock_client)

    res = jobs_api.search_jobs_jsearch.invoke({"query": "Data Analyst in Austin"})
    assert res["count"] == 0
    assert "timed out" in res["error"].lower()


def test_jsearch_unauthorized_401_returns_http_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_valid_env(monkeypatch)

    req = httpx.Request("GET", "https://api.openwebninja.com/jsearch/search")
    resp = httpx.Response(401, request=req, text="Invalid API key")

    mock_resp = MagicMock(status_code=401, text="Invalid API key")
    mock_resp.raise_for_status.side_effect = httpx.HTTPStatusError("401", request=req, response=resp)

    mock_client = MagicMock()
    mock_client.__enter__.return_value.get.return_value = mock_resp
    monkeypatch.setattr(jobs_api.httpx, "Client", lambda **_: mock_client)

    res = jobs_api.search_jobs_jsearch.invoke({"query": "Data Analyst in Austin"})
    assert res["count"] == 0
    assert "401" in res["error"]


def test_jsearch_malformed_json_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_valid_env(monkeypatch)

    mock_resp = MagicMock(status_code=200)
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json.return_value = {"data": "not-a-list"}

    mock_client = MagicMock()
    mock_client.__enter__.return_value.get.return_value = mock_resp
    monkeypatch.setattr(jobs_api.httpx, "Client", lambda **_: mock_client)

    res = jobs_api.search_jobs_jsearch.invoke({"query": "Data Analyst in Austin"})
    assert res["count"] == 0
    assert "unexpected 'data' format" in res["error"].lower()


def test_adzuna_fallback_and_missing_creds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ADZUNA_APP_ID", "")
    monkeypatch.setenv("ADZUNA_APP_KEY", "")
    no_creds = jobs_api.search_adzuna_jobs.invoke({"what": "Data Analyst", "where": "Bangalore", "country": "in"})
    assert no_creds["count"] == 0
    assert "not configured" in no_creds["error"].lower()

    monkeypatch.setenv("ADZUNA_APP_ID", "adz-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "adz-key")
    mock_resp = MagicMock(status_code=200)
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json.return_value = {
        "results": [
            {
                "id": "99",
                "title": "Data Analyst",
                "company": {"display_name": "Adzuna Corp"},
                "location": {"area": ["India", "Karnataka", "Bangalore"]},
                "salary_min": 800000,
                "salary_max": 1100000,
                "description": "SQL and Python",
                "redirect_url": "https://adzuna.example.com/99",
            }
        ]
    }
    mock_client = MagicMock()
    mock_client.__enter__.return_value.get.return_value = mock_resp
    monkeypatch.setattr(jobs_api.httpx, "Client", lambda **_: mock_client)

    ok = jobs_api.search_adzuna_jobs.invoke({"what": "Data Analyst", "where": "Bangalore", "country": "in"})
    assert ok["error"] is None
    assert ok["count"] == 1
    assert ok["jobs"][0]["job_id"] == "adzuna_99"
    assert ok["jobs"][0]["job_salary_currency"] == "INR"


def test_tavily_and_exa_benchmark_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-key")
    monkeypatch.setenv("EXA_API_KEY", "")

    tv_resp = MagicMock(status_code=200)
    tv_resp.raise_for_status = MagicMock()
    tv_resp.json.return_value = {
        "results": [{"title": "Payscale India", "url": "https://payscale.example/da", "content": "Avg ₹9 LPA"}]
    }
    mock_client = MagicMock()
    mock_client.__enter__.return_value.post.return_value = tv_resp
    monkeypatch.setattr(jobs_api.httpx, "Client", lambda **_: mock_client)

    tv_res = jobs_api.search_market_benchmarks.invoke({"query": "Data Analyst salary Bangalore"})
    assert tv_res["source"] == "tavily"
    assert len(tv_res["results"]) == 1

    # Switch to Exa fallback
    monkeypatch.setenv("TAVILY_API_KEY", "")
    monkeypatch.setenv("EXA_API_KEY", "exa-key")
    exa_resp = MagicMock(status_code=200)
    exa_resp.raise_for_status = MagicMock()
    exa_resp.json.return_value = {
        "results": [{"title": "Levels.fyi", "url": "https://levels.example/swe", "text": "Median $150k"}]
    }
    mock_client.__enter__.return_value.post.return_value = exa_resp

    exa_res = jobs_api.search_market_benchmarks.invoke({"query": "Software Engineer salary Austin"})
    assert exa_res["source"] == "exa"
    assert exa_res["results"][0]["title"] == "Levels.fyi"


def test_adzuna_redacts_credentials_on_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ADZUNA_APP_ID", "secret-app-id-123")
    monkeypatch.setenv("ADZUNA_APP_KEY", "secret-app-key-999")

    req = httpx.Request(
        "GET",
        "https://api.adzuna.com/v1/api/jobs/us/search/1?app_id=secret-app-id-123&app_key=secret-app-key-999&what=Analyst",
    )
    resp = httpx.Response(403, request=req, text="Forbidden")
    mock_client = MagicMock()
    mock_client.__enter__.return_value.get.side_effect = httpx.HTTPStatusError(
        f"Client error '403 Forbidden' for url '{req.url}'",
        request=req,
        response=resp,
    )
    monkeypatch.setattr(jobs_api.httpx, "Client", lambda **_: mock_client)

    res = jobs_api.search_adzuna_jobs.invoke({"what": "Analyst", "where": "Austin", "country": "us"})
    assert res["count"] == 0
    assert "secret-app-id-123" not in res["error"]
    assert "secret-app-key-999" not in res["error"]
