"""FastAPI endpoint tests covering clear runs, HITL pause/resume, and error handling."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from app import api
from app.graph import build_graph
from app.tools import jobs_api
from tests.test_graph import FakeLLM, _make_sample_jobs


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    monkeypatch.setenv("OPENWEBNINJA_API_KEY", "test-ninja-key")
    monkeypatch.setenv("MIN_POSTINGS_THRESHOLD", "5")

    sample = _make_sample_jobs(8, with_salary=True, country="IN")
    monkeypatch.setattr(
        jobs_api.search_jobs_jsearch,
        "func",
        lambda **kwargs: {"query": kwargs.get("query", ""), "jobs": sample, "count": len(sample), "error": None},
    )

    test_graph = build_graph(llm=FakeLLM())
    monkeypatch.setattr(api, "get_graph", lambda: test_graph)
    return TestClient(api.app)


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_start_clear_run_completes(client: TestClient) -> None:
    resp = client.post("/api/runs", json={"request": "Data Analyst, Bangalore"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "completed"
    assert data["brief_json"]["role"] == "Data Analyst"
    assert data["brief_json"]["run_notes"]["postings_analysed"] == 8
    assert "# Talent Market Brief" in data["brief_markdown"]


def test_start_ambiguous_run_pauses_then_resumes(client: TestClient) -> None:
    start_resp = client.post("/api/runs", json={"request": "Engineer, Texas"})
    assert start_resp.status_code == 200
    paused = start_resp.json()
    assert paused["status"] == "paused"
    assert len(paused["questions"]) >= 1
    thread_id = paused["thread_id"]

    resume_resp = client.post(
        f"/api/runs/{thread_id}/resume",
        json={"answer": "Software Engineer in Austin, TX"},
    )
    assert resume_resp.status_code == 200
    completed = resume_resp.json()
    assert completed["status"] == "completed"
    assert completed["brief_json"]["role"] == "Software Engineer"
    assert len(completed["brief_json"]["run_notes"]["questions_and_answers"]) == 1


def test_resume_unknown_thread_returns_404(client: TestClient) -> None:
    resp = client.post("/api/runs/nonexistent-thread-id/resume", json={"answer": "Software Engineer"})
    assert resp.status_code == 404


def test_missing_keys_returns_400(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    resp = client.post("/api/runs", json={"request": "Data Analyst, Bangalore"})
    assert resp.status_code == 400
    assert "Missing required API key" in resp.json()["detail"]


def test_empty_request_returns_400(client: TestClient) -> None:
    resp = client.post("/api/runs", json={"request": "   "})
    assert resp.status_code == 400
