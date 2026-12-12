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
    monkeypatch.setenv("OPENWEBNINJA_API_KEY", "")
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
