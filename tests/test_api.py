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
    monkeypatch.setenv("ENABLE_EMBEDDINGS", "false")
    monkeypatch.setenv("ADZUNA_APP_ID", "")
    monkeypatch.setenv("ADZUNA_APP_KEY", "")
    monkeypatch.setenv("TAVILY_API_KEY", "")
    monkeypatch.setenv("EXA_API_KEY", "")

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
    monkeypatch.setenv("GOOGLE_API_KEY_FALLBACK", "")
    resp = client.post("/api/runs", json={"request": "Data Analyst, Bangalore"})
    assert resp.status_code == 400
    assert "Missing required API key" in resp.json()["detail"]


def test_empty_request_returns_400(client: TestClient) -> None:
    resp = client.post("/api/runs", json={"request": "   "})
    assert resp.status_code == 400


def _parse_sse_events(body_text: str) -> list[tuple[str, dict[str, Any]]]:
    import json

    events: list[tuple[str, dict[str, Any]]] = []
    for raw_frame in body_text.strip().split("\n\n"):
        if not raw_frame.strip():
            continue
        ev_name = "message"
        data_lines: list[str] = []
        for line in raw_frame.splitlines():
            if line.startswith("event:"):
                ev_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if data_lines:
            events.append((ev_name, json.loads("\n".join(data_lines))))
    return events


def test_stream_clear_run_emits_node_updates_and_completed(client: TestClient) -> None:
    resp = client.post("/api/runs/stream", json={"request": "Data Analyst, Bangalore"})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")

    events = _parse_sse_events(resp.text)
    event_names = [e[0] for e in events]
    assert event_names[0] == "started"
    assert event_names[-1] == "completed"
    assert "trace" in event_names

    trace_kinds = {payload["kind"] for ev, payload in events if ev == "trace"}
    assert "step" in trace_kinds
    assert "llm" in trace_kinds

    node_names = [payload["node"] for ev, payload in events if ev == "node"]
    assert "intake_request" in node_names
    assert "fetch_postings" in node_names
    assert "write_brief" in node_names

    completed_payload = events[-1][1]
    assert completed_payload["status"] == "completed"
    assert completed_payload["brief_json"]["role"] == "Data Analyst"


def test_stream_ambiguous_run_pauses_then_resumes_via_stream(client: TestClient) -> None:
    start_resp = client.post("/api/runs/stream", json={"request": "Engineer, Texas"})
    assert start_resp.status_code == 200
    start_events = _parse_sse_events(start_resp.text)
    assert start_events[-1][0] == "paused"
    paused_payload = start_events[-1][1]
    thread_id = paused_payload["thread_id"]
    assert len(paused_payload["questions"]) >= 1

    resume_resp = client.post(
        f"/api/runs/{thread_id}/resume/stream",
        json={"answer": "Software Engineer in Austin, TX"},
    )
    assert resume_resp.status_code == 200
    resume_events = _parse_sse_events(resume_resp.text)
    assert resume_events[-1][0] == "completed"
    resume_nodes = [p["node"] for ev, p in resume_events if ev == "node"]
    assert "clarify_user" in resume_nodes
    assert "write_brief" in resume_nodes
    assert resume_events[-1][1]["brief_json"]["role"] == "Software Engineer"


def test_stream_resume_unknown_thread_returns_404(client: TestClient) -> None:
    resp = client.post(
        "/api/runs/does-not-exist/resume/stream",
        json={"answer": "Software Engineer"},
    )
    assert resp.status_code == 404


def test_stream_plan_approval_stop_and_resume(client: TestClient) -> None:
    start_resp = client.post(
        "/api/runs/stream",
        json={
            "request": "Data Analyst, Bangalore",
            "strict_clarify": False,
            "require_plan_approval": True,
            "include_startups": True,
        },
    )
    assert start_resp.status_code == 200
    events = _parse_sse_events(start_resp.text)
    assert events[-1][0] == "paused"
    paused = events[-1][1]
    assert paused["pause_type"] == "approve_plan"
    assert paused["search_plan"] is not None

    resume_resp = client.post(
        f"/api/runs/{paused['thread_id']}/resume/stream",
        json={"answer": "approve"},
    )
    assert resume_resp.status_code == 200
    resume_events = _parse_sse_events(resume_resp.text)
    assert resume_events[-1][0] == "completed"
    resume_nodes = [p["node"] for ev, p in resume_events if ev == "node"]
    assert "approve_plan" in resume_nodes
    assert "write_brief" in resume_nodes


def test_preferences_get_and_delete_endpoints(client: TestClient) -> None:
    start_resp = client.post(
        "/api/runs",
        json={"request": "Data Analyst, Bangalore", "user_id": "api-recruiter-1"},
    )
    assert start_resp.status_code == 200

    prefs_resp = client.get("/api/preferences", params={"user_id": "api-recruiter-1"})
    assert prefs_resp.status_code == 200
    prefs = prefs_resp.json()["preferences"]
    assert prefs["preferred_currency"] == "INR"
    assert "Data Analyst (Bangalore)" in prefs["recent_roles"]

    del_resp = client.delete("/api/preferences", params={"user_id": "api-recruiter-1"})
    assert del_resp.status_code == 200
    assert del_resp.json()["preferences"] == {}


def test_stream_resume_preserves_user_id_for_preferences(client: TestClient) -> None:
    client.delete("/api/preferences", params={"user_id": "default"})
    client.delete("/api/preferences", params={"user_id": "recruiter-x"})

    start_resp = client.post(
        "/api/runs/stream",
        json={"request": "Engineer, Texas", "user_id": "recruiter-x"},
    )
    assert start_resp.status_code == 200
    thread_id = _parse_sse_events(start_resp.text)[-1][1]["thread_id"]

    resume_resp = client.post(
        f"/api/runs/{thread_id}/resume/stream",
        json={"answer": "Software Engineer in Austin, TX"},
    )
    assert resume_resp.status_code == 200
    assert _parse_sse_events(resume_resp.text)[-1][0] == "completed"

    prefs_x = client.get("/api/preferences", params={"user_id": "recruiter-x"}).json()["preferences"]
    prefs_default = client.get("/api/preferences", params={"user_id": "default"}).json()["preferences"]
    assert "Software Engineer (Austin, TX)" in prefs_x.get("recent_roles", [])
    assert "Software Engineer (Austin, TX)" not in prefs_default.get("recent_roles", [])


def test_api_auth_token_and_run_lifecycle_endpoints(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    start_resp = client.post("/api/runs", json={"request": "Data Analyst, Bangalore"})
    assert start_resp.status_code == 200
    thread_id = start_resp.json()["thread_id"]

    get_resp = client.get(f"/api/runs/{thread_id}")
    assert get_resp.status_code == 200
    assert get_resp.json()["brief_json"]["role"] == "Data Analyst"

    del_resp = client.delete(f"/api/runs/{thread_id}")
    assert del_resp.status_code == 200
    assert client.get(f"/api/runs/{thread_id}").status_code == 404

    monkeypatch.setenv("API_AUTH_TOKEN", "top-secret-token")
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/preferences").status_code == 401
    assert (
        client.get("/api/preferences", headers={"Authorization": "Bearer top-secret-token"}).status_code
        == 200
    )
