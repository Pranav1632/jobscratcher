"""Tests for durable SQLite persistence, API cache, cost meter, ATS connectors, /health/deep, and full_search."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from langgraph.types import Command

from app import api
from app.cache import JobsResponseCache
from app.graph import build_graph
from app.memory import list_run_archive, load_user_preferences
from app.persistence import SqliteCheckpointSaver, SqliteStore, reset_persistence_caches
from app.tools import ats_connectors, jobs_api
from tests.test_graph import FakeLLM, _make_sample_jobs


def test_sqlite_checkpointer_and_store_survive_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = str(tmp_path / "scout_test.db")
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    monkeypatch.setenv("OPENWEBNINJA_API_KEY", "test-ninja-key")
    monkeypatch.setenv("MIN_POSTINGS_THRESHOLD", "5")
    monkeypatch.setenv("ENABLE_EMBEDDINGS", "false")

    sample = _make_sample_jobs(6, with_salary=True, country="US")
    monkeypatch.setattr(
        jobs_api.search_jobs_jsearch,
        "func",
        lambda **kwargs: {"query": kwargs.get("query", ""), "jobs": sample, "count": len(sample), "error": None},
    )

    # Boot 1: start ambiguous run and pause at HITL Stop #1
    saver1 = SqliteCheckpointSaver(db_file)
    store1 = SqliteStore(db_file)
    graph1 = build_graph(llm=FakeLLM(), checkpointer=saver1, store=store1)
    tid = str(uuid.uuid4())
    cfg = {"configurable": {"thread_id": tid, "user_id": "sqlite-recruiter"}}
    paused = graph1.invoke({"raw_request": "Engineer, Texas", "user_id": "sqlite-recruiter"}, config=cfg)
    assert "__interrupt__" in paused
    saver1.close()
    store1.close()

    # Boot 2: simulate server restart by constructing brand-new SQLite instances on same DB file
    saver2 = SqliteCheckpointSaver(db_file)
    store2 = SqliteStore(db_file)
    graph2 = build_graph(llm=FakeLLM(), checkpointer=saver2, store=store2)
    resumed = graph2.invoke(Command(resume="Software Engineer in Austin, TX"), config=cfg)

    assert "__interrupt__" not in resumed
    assert resumed["brief_json"]["role"] == "Software Engineer"
    prefs = load_user_preferences(store2, "sqlite-recruiter")
    assert prefs["preferred_currency"] == "USD"
    archived = list_run_archive(store2, "sqlite-recruiter")
    assert len(archived) == 1
    assert archived[0]["thread_id"] == tid
    saver2.close()
    store2.close()


def test_jobs_response_cache_hits_and_skips_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = str(tmp_path / "cache_test.db")
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    monkeypatch.setenv("OPENWEBNINJA_API_KEY", "test-ninja-key")
    monkeypatch.setenv("SQLITE_DB_PATH", db_file)
    monkeypatch.setenv("JOBS_CACHE_ENABLED", "true")
    monkeypatch.setenv("JOBS_CACHE_TTL_SECONDS", "3600")

    calls = {"count": 0}

    def fake_execute(**kwargs: Any) -> dict[str, Any]:
        calls["count"] += 1
        return {
            "status": "ok",
            "data": [
                {
                    "job_id": "cached_1",
                    "job_title": "Data Analyst",
                    "employer_name": "Acme Corp",
                    "job_city": "Bangalore",
                    "job_country": "IN",
                    "job_description": "SQL and Python",
                }
            ],
        }

    monkeypatch.setattr(jobs_api, "_execute_jsearch_request", fake_execute)

    res1 = jobs_api.search_jobs_jsearch.func(query="Data Analyst in Bangalore", country="in")
    res2 = jobs_api.search_jobs_jsearch.func(query="Data Analyst in Bangalore", country="in")
    assert calls["count"] == 1
    assert res1["count"] == 1
    assert res2["count"] == 1
    assert res2.get("cached") is True

    # Direct unit test on TTL expiration
    cache = JobsResponseCache(db_file)
    assert cache.get("jsearch", {"missing": True}, 60) is None
    cache.set("demo", {"q": "x"}, {"jobs": [1]})
    assert cache.get("demo", {"q": "x"}, 60) == {"jobs": [1]}
    assert cache.get("demo", {"q": "x"}, 0) is None
    cache.close()


def test_ats_connectors_normalize_greenhouse_lever_ashby(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ENABLE_ATS_CONNECTORS", "true")
    monkeypatch.setenv("ATS_GREENHOUSE_BOARDS", "acme-gh")
    monkeypatch.setenv("ATS_LEVER_BOARDS", "acme-lever")
    monkeypatch.setenv("ATS_ASHBY_BOARDS", "acme-ashby")
    monkeypatch.setenv("JOBS_CACHE_ENABLED", "false")

    class FakeResp:
        def __init__(self, payload: Any) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> Any:
            return self._payload

    class FakeClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> "FakeClient":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def get(self, url: str, **kwargs: Any) -> FakeResp:
            if "greenhouse.io" in url:
                return FakeResp(
                    {
                        "jobs": [
                            {
                                "id": 101,
                                "title": "Senior Data Analyst",
                                "location": {"name": "Austin, TX"},
                                "updated_at": "2026-12-10T00:00:00Z",
                                "absolute_url": "https://boards.greenhouse.io/acme-gh/jobs/101",
                                "content": "<p>SQL, Python, dbt</p>",
                            },
                            {
                                "id": 102,
                                "title": "Office Chef",
                                "location": {"name": "Austin, TX"},
                                "absolute_url": "https://boards.greenhouse.io/acme-gh/jobs/102",
                                "content": "Cooking",
                            },
                        ]
                    }
                )
            if "lever.co" in url:
                return FakeResp(
                    [
                        {
                            "id": "lv1",
                            "text": "Data Analyst",
                            "categories": {"location": "Remote - US"},
                            "workplaceType": "remote",
                            "createdAt": 1765324800000,
                            "hostedUrl": "https://jobs.lever.co/acme-lever/lv1",
                            "descriptionPlain": "Looker, SQL, Snowflake",
                            "salaryRange": {"min": 110000, "max": 135000, "currency": "USD", "interval": "per-year-salary"},
                        }
                    ]
                )
            return FakeResp(
                {
                    "jobs": [
                        {
                            "id": "ab1",
                            "title": "Product Data Analyst",
                            "location": "San Francisco, CA",
                            "isRemote": False,
                            "publishedAt": "2026-12-11T00:00:00Z",
                            "jobUrl": "https://jobs.ashbyhq.com/acme-ashby/ab1",
                            "descriptionPlain": "Python and SQL analytics",
                            "compensation": {
                                "summaryComponents": [
                                    {
                                        "compensationType": "Salary",
                                        "minValue": 120000,
                                        "maxValue": 150000,
                                        "currencyCode": "USD",
                                        "interval": "1 Year",
                                    }
                                ]
                            },
                        }
                    ]
                }
            )

    monkeypatch.setattr(ats_connectors.httpx, "Client", FakeClient)

    res = ats_connectors.fetch_native_ats_postings(role="Data Analyst", location="Austin, TX", country="us")
    jobs = res["jobs"]
    assert res["boards_queried"] == 3
    assert len(jobs) == 3
    providers = {j["source_provider"] for j in jobs}
    assert providers == {"greenhouse", "lever", "ashby"}
    # Office Chef was filtered out
    assert all("Chef" not in j["job_title"] for j in jobs)


def test_full_search_skips_pauses_and_records_cost_and_company_directory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    monkeypatch.setenv("OPENWEBNINJA_API_KEY", "test-ninja-key")
    monkeypatch.setenv("MIN_POSTINGS_THRESHOLD", "5")
    monkeypatch.setenv("ENABLE_EMBEDDINGS", "false")

    sample = _make_sample_jobs(8, with_salary=True, country="US")
    monkeypatch.setattr(
        jobs_api.search_jobs_jsearch,
        "func",
        lambda **kwargs: {"query": kwargs.get("query", ""), "jobs": sample, "count": len(sample), "error": None},
    )

    test_graph = build_graph(llm=FakeLLM())
    monkeypatch.setattr(api, "get_graph", lambda: test_graph)
    client = TestClient(api.app)

    # Ambiguous request with full_search=True must NOT pause!
    resp = client.post(
        "/api/runs",
        json={
            "request": "Engineer, Texas",
            "user_id": "full-search-user",
            "strict_clarify": True,
            "require_plan_approval": True,
            "full_search": True,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "completed"
    brief = data["brief_json"]
    assert len(brief["company_directory"]) >= 3
    assert brief["source_breakdown"]["jsearch"] == 8
    assert brief["run_notes"]["cost_metrics"]["llm_calls"] >= 3
    assert brief["run_notes"]["cost_metrics"]["total_tokens"] > 0
    assert "Telemetry & Cost Meter" in data["brief_markdown"]

    # Archived in /api/history
    hist = client.get("/api/history", params={"user_id": "full-search-user"})
    assert hist.status_code == 200
    assert len(hist.json()["runs"]) == 1

    # /api/health/deep reports persistence, cache, and provider state
    deep = client.get("/api/health/deep")
    assert deep.status_code == 200
    deep_data = deep.json()
    assert deep_data["status"] == "ok"
    assert deep_data["providers"]["gemini"]["configured"] is True
    assert deep_data["providers"]["ats_connectors"]["boards"] >= 1


def test_multi_key_fallback_config_redaction_and_failover(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from langchain_core.messages import HumanMessage
    from app import llm as llm_mod
    from app.config import get_settings
    from app.schemas.pipeline import IntakeResult

    monkeypatch.setenv("GOOGLE_API_KEY", "key-primary-0000")
    monkeypatch.setenv("GOOGLE_API_KEY_FALLBACK", "key-fb-1111")
    monkeypatch.setenv("GOOGLE_API_KEYS_FALLBACK", "key-fb-2222, key-fb-3333, key-fb-1111, key-fb-4444")
    monkeypatch.setenv("OPENWEBNINJA_API_KEY", "ninja-test-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite")

    s = get_settings(require_keys=True)
    assert s.google_api_fallback_keys == ("key-fb-1111", "key-fb-2222", "key-fb-3333", "key-fb-4444")

    redacted = jobs_api.redact_secrets("failed with key-fb-3333 and key-fb-4444")
    assert "key-fb-3333" not in redacted
    assert "key-fb-4444" not in redacted

    class DummyChatModel:
        def __init__(self, key: str) -> None:
            self.key = key
            self.model = "gemini-3.5-flash-lite"

        def with_structured_output(self, schema: type, **kwargs: Any) -> Any:
            key = self.key

            class _Runner:
                def invoke(self, messages: Any) -> Any:
                    if key != "key-fb-4444":
                        raise RuntimeError(f"429 quota exceeded for {key}")
                    return IntakeResult(
                        role="Data Analyst",
                        location="Bangalore",
                        country="in",
                        currency="INR",
                        is_clear=True,
                        clarity_reason="Clear.",
                        clarifying_questions=[],
                    )

            return _Runner()

    monkeypatch.setattr(llm_mod, "ChatGoogleGenerativeAI", DummyChatModel)
    monkeypatch.setattr(
        llm_mod,
        "get_chat_model",
        lambda temperature=None, model_name=None, api_key=None: DummyChatModel(api_key or "key-primary-0000"),
    )

    primary = DummyChatModel("key-primary-0000")
    res = llm_mod.invoke_structured_with_retry(
        primary, IntakeResult, [HumanMessage(content="Data Analyst, Bangalore")], node_name="intake_request"
    )
    assert res.role == "Data Analyst"
