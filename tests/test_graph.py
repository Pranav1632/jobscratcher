"""End-to-end LangGraph tests covering clear, ambiguous, retry, >200 batch, and failure scenarios."""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langgraph.types import Command

from app import main as cli_main
from app.graph import build_graph
from app.nodes.clarification import ClarifiedFields
from app.schemas.pipeline import (
    BatchAnalysisResult,
    BriefNarrative,
    IntakeResult,
    PostingSkillExtraction,
    SearchPlan,
)
from app.schemas.report import HiringOutlook, InsightItem, MarketBrief, Recommendations
from app.tools import jobs_api


@pytest.fixture(autouse=True)
def _disable_live_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENABLE_EMBEDDINGS", "false")
    monkeypatch.setenv("ADZUNA_APP_ID", "")
    monkeypatch.setenv("ADZUNA_APP_KEY", "")
    monkeypatch.setenv("TAVILY_API_KEY", "")
    monkeypatch.setenv("EXA_API_KEY", "")


def _make_sample_jobs(count: int, with_salary: bool = True, country: str = "IN") -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    employers = ["Acme Tech", "Beta Analytics", "Gamma Systems", "Delta Corp", "Epsilon Labs"]
    titles = ["Data Analyst", "Business Data Analyst", "Product Data Analyst"]
    for i in range(count):
        # Keep each synthetic posting uniquely fingerprinted while repeating top employer prefixes
        employer = employers[i % len(employers)] if i < 15 else f"{employers[i % len(employers)]} Unit {i}"
        title = titles[i % len(titles)] if i < 15 else f"{titles[i % len(titles)]} ({i})"
        job: dict[str, Any] = {
            "job_id": f"job_{country}_{i}",
            "job_title": title,
            "employer_name": employer,
            "job_city": "Bangalore" if country == "IN" else "Austin",
            "job_state": "KA" if country == "IN" else "TX",
            "job_country": country,
            "job_is_remote": i % 3 == 0,
            "job_posted_at_datetime_utc": "2026-12-10T10:00:00Z",
            "job_apply_link": f"https://jobs.example.com/{country}/{i}",
            "job_description": "Seeking analyst with SQL, Python, Excel, and PowerBI experience.",
            "job_required_skills": ["SQL", "Python"],
        }
        if with_salary:
            base = (700_000 + (i % 5) * 100_000) if country == "IN" else (85_000 + (i % 5) * 10_000)
            job["job_min_salary"] = base
            job["job_max_salary"] = base + (200_000 if country == "IN" else 20_000)
            job["job_salary_currency"] = "INR" if country == "IN" else "USD"
            job["job_salary_period"] = "YEAR"
        jobs.append(job)
    return jobs


class FakeStructuredRunnable:
    """Fake structured-output runnable returning deterministic schema instances."""

    def __init__(self, schema: type, fail_schemas: set[str] | None = None) -> None:
        self.schema = schema
        self.fail_schemas = fail_schemas or set()

    def invoke(self, messages: list[Any]) -> Any:
        name = self.schema.__name__
        if name in self.fail_schemas:
            raise ValueError(f"Simulated malformed output for {name}")

        user_msg = str(getattr(messages[-1], "content", ""))
        if self.schema is IntakeResult:
            low = user_msg.lower()
            if "engineer, texas" in low or "hiring request: engineer" in low:
                return IntakeResult(
                    role="Engineer",
                    location="Texas",
                    country="us",
                    currency="USD",
                    is_clear=False,
                    clarity_reason="Both 'Engineer' and statewide 'Texas' are ambiguous.",
                    clarifying_questions=[
                        "Which engineering discipline (e.g., Software, Civil, Mechanical)?",
                        "Do you want all of Texas or a specific city like Austin/Dallas?",
                    ],
                )
            return IntakeResult(
                role="Data Analyst",
                location="Bangalore",
                country="in",
                currency="INR",
                is_clear=True,
                clarity_reason="Role and city are specific.",
                clarifying_questions=[],
            )

        if self.schema is ClarifiedFields:
            return ClarifiedFields(
                role="Software Engineer",
                location="Austin, TX",
                country="us",
                currency="USD",
            )

        if self.schema is SearchPlan:
            if "Retry attempt: 1" in user_msg:
                return SearchPlan(
                    primary_query="Analyst in India",
                    alternative_queries=["Data jobs in Bangalore"],
                    country="in" if "Bangalore" in user_msg else "us",
                    date_posted="all",
                    target_postings=12,
                    rationale="Broadened retry 1.",
                )
            if "Retry attempt: 2" in user_msg:
                return SearchPlan(
                    primary_query="Analytics jobs in India",
                    alternative_queries=["Reporting Analyst in India"],
                    country="in" if "Bangalore" in user_msg else "us",
                    date_posted="all",
                    target_postings=12,
                    rationale="Broadened retry 2.",
                )
            return SearchPlan(
                primary_query="Data Analyst in Bangalore" if "Bangalore" in user_msg else "Software Engineer in Austin, TX",
                alternative_queries=["Business Data Analyst in Bangalore"],
                country="in" if "Bangalore" in user_msg else "us",
                date_posted="month",
                target_postings=12,
                rationale="Standard query expansion.",
            )

        if self.schema is BatchAnalysisResult:
            # Parse ids from compact prompt lines "- id=<id> | ..."
            postings: list[PostingSkillExtraction] = []
            for line in user_msg.splitlines():
                if line.startswith("- id="):
                    jid = line.split("id=", 1)[1].split(" | ", 1)[0].strip()
                    postings.append(
                        PostingSkillExtraction(
                            job_id=jid,
                            is_relevant=True,
                            skills=["Postgres", "Tableau"],
                        )
                    )
            return BatchAnalysisResult(postings=postings)

        if self.schema is BriefNarrative:
            return BriefNarrative(
                summary="Active hiring demand observed across multiple employers with solid SQL and Python demand.",
                insights=[
                    InsightItem(
                        finding="SQL and Python appear consistently across the analysed postings.",
                        confidence="High",
                        posting_count=12,
                    )
                ],
                recommendations=Recommendations(
                    suggested_title="Data Analyst (SQL & Python)",
                    salary_band="INR 800,000 - 1,100,000 annual",
                    top_skills=["SQL", "Python", "Excel", "Power BI"],
                ),
                hiring_outlook=HiringOutlook(
                    status="Competitive",
                    reason="Multiple employers are recruiting for overlapping analytical skill sets.",
                ),
            )

        raise NotImplementedError(f"Unhandled schema: {name}")


class FakeToolsRunnable:
    """Fake tool-bound runnable emitting a search_jobs_jsearch tool call."""

    def __init__(self, fail_tool_gen: bool = False) -> None:
        self.fail_tool_gen = fail_tool_gen

    def invoke(self, messages: list[Any]) -> AIMessage:
        if self.fail_tool_gen:
            raise RuntimeError("Simulated tool-calling failure")
        text = str(getattr(messages[-1], "content", ""))
        country = "in" if "Country: in" in text else "us"
        # Extract first query from "Queries to run: ['...']"
        query = "Data Analyst in Bangalore" if country == "in" else "Software Engineer in Austin, TX"
        if "['" in text:
            query = text.split("['", 1)[1].split("'", 1)[0]
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "call_1",
                    "name": "search_jobs_jsearch",
                    "args": {
                        "query": query,
                        "country": country,
                        "date_posted": "month",
                        "page": 1,
                        "num_pages": 1,
                        "remote_jobs_only": False,
                    },
                }
            ],
        )


class FakeLLM:
    """Fake chat model supporting `with_structured_output` and `bind_tools`."""

    def __init__(self, fail_schemas: set[str] | None = None, fail_tool_gen: bool = False) -> None:
        self.fail_schemas = fail_schemas or set()
        self.fail_tool_gen = fail_tool_gen

    def with_structured_output(self, schema: type) -> FakeStructuredRunnable:
        return FakeStructuredRunnable(schema, fail_schemas=self.fail_schemas)

    def bind_tools(self, tools: list[Any]) -> FakeToolsRunnable:
        return FakeToolsRunnable(fail_tool_gen=self.fail_tool_gen)


def _mock_jsearch_returning(monkeypatch: pytest.MonkeyPatch, jobs_by_call: list[dict[str, Any]]) -> dict[str, int]:
    calls = {"count": 0}

    def fake_tool_func(**kwargs: Any) -> dict[str, Any]:
        idx = min(calls["count"], len(jobs_by_call) - 1)
        calls["count"] += 1
        return jobs_by_call[idx]

    monkeypatch.setattr(jobs_api.search_jobs_jsearch, "func", fake_tool_func)
    return calls


def test_clear_request_skips_pause_and_outputs_valid_brief(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIN_POSTINGS_THRESHOLD", "10")
    monkeypatch.setenv("ENABLE_EMBEDDINGS", "false")
    sample = _make_sample_jobs(12, with_salary=True, country="IN")
    # Inject 2 duplicates to prove deduplication runs cleanly
    sample_with_dupes = sample + [sample[0], sample[1]]
    _mock_jsearch_returning(monkeypatch, [{"query": "q", "jobs": sample_with_dupes, "count": 14, "error": None}])

    graph = build_graph(llm=FakeLLM())
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    state = graph.invoke({"raw_request": "Data Analyst, Bangalore"}, config=config)

    assert "__interrupt__" not in state
    assert state["retry_count"] == 0
    brief = MarketBrief.model_validate(state["brief_json"])
    assert brief.run_notes.postings_fetched == 14
    assert brief.run_notes.postings_analysed == 12
    assert brief.run_notes.questions_and_answers == []
    assert brief.compensation.disclosed_postings == 12
    assert brief.compensation.median_salary is not None
    assert len(brief.knowledge_graph.get("nodes", [])) > 1
    assert len(brief.title_clusters) >= 1
    assert sum(brief.recency.values()) == 12
    # Postgres from LLM + SQL/Python/Excel/PowerBI from deterministic extractor
    skill_names = {s.name for s in brief.top_skills}
    assert {"SQL", "Python", "PostgreSQL", "Power BI"}.issubset(skill_names)
    assert "# Talent Market Brief: Data Analyst — Bangalore" in state["brief_markdown"]


def test_ambiguous_request_pauses_and_resumes_with_command(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIN_POSTINGS_THRESHOLD", "10")
    sample = _make_sample_jobs(12, with_salary=True, country="US")
    _mock_jsearch_returning(monkeypatch, [{"query": "q", "jobs": sample, "count": 12, "error": None}])

    graph = build_graph(llm=FakeLLM())
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    paused = graph.invoke({"raw_request": "Engineer, Texas"}, config=config)
    assert "__interrupt__" in paused
    assert len(paused["__interrupt__"]) == 1

    resumed = graph.invoke(Command(resume="Software Engineer in Austin, TX"), config=config)
    assert "__interrupt__" not in resumed
    brief = MarketBrief.model_validate(resumed["brief_json"])
    assert brief.role == "Software Engineer"
    assert brief.location == "Austin, TX"
    assert len(brief.run_notes.questions_and_answers) == 1
    assert "Austin" in brief.run_notes.questions_and_answers[0]["answer"]


def test_empty_request_and_vague_answer_handled_gracefully(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIN_POSTINGS_THRESHOLD", "5")
    sample = _make_sample_jobs(6, with_salary=False, country="US")
    _mock_jsearch_returning(monkeypatch, [{"query": "q", "jobs": sample, "count": 6, "error": None}])

    graph = build_graph(llm=FakeLLM())
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    paused = graph.invoke({"raw_request": ""}, config=config)
    assert "__interrupt__" in paused

    resumed = graph.invoke(Command(resume="whatever"), config=config)
    brief = MarketBrief.model_validate(resumed["brief_json"])
    assert brief.role == "Software Engineer"
    assert any("vague clarification" in a.lower() for a in brief.run_notes.assumptions)
    assert brief.compensation.disclosed_postings == 0
    assert brief.compensation.median_salary is None


def test_broaden_retries_capped_at_two(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIN_POSTINGS_THRESHOLD", "10")
    monkeypatch.setenv("MAX_BROADEN_RETRIES", "2")

    # 3 jobs per call -> 3, then 6, then 9 (still < 10 after 2 retries -> stop broadening!)
    batch1 = _make_sample_jobs(3, country="US")
    batch2 = [{**j, "job_id": f"b2_{i}", "job_apply_link": f"https://ex.com/b2/{i}", "job_title": f"Role B2 {i}"} for i, j in enumerate(batch1)]
    batch3 = [{**j, "job_id": f"b3_{i}", "job_apply_link": f"https://ex.com/b3/{i}", "job_title": f"Role B3 {i}"} for i, j in enumerate(batch1)]

    calls = _mock_jsearch_returning(
        monkeypatch,
        [
            {"query": "q1", "jobs": batch1, "count": 3, "error": None},
            {"query": "q2", "jobs": batch2, "count": 3, "error": None},
            {"query": "q3", "jobs": batch3, "count": 3, "error": None},
        ],
    )

    graph = build_graph(llm=FakeLLM())
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    final_state = graph.invoke({"raw_request": "Data Analyst, Bangalore"}, config=config)

    assert calls["count"] == 3  # 1 initial + 2 broadening retries
    brief = MarketBrief.model_validate(final_state["brief_json"])
    assert brief.run_notes.search_retries == 2
    assert brief.run_notes.postings_analysed == 9


def test_large_volume_over_200_postings_uses_parallel_send_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIN_POSTINGS_THRESHOLD", "10")
    monkeypatch.setenv("ANALYSIS_BATCH_SIZE", "25")

    large_jobs = _make_sample_jobs(220, with_salary=True, country="US")
    _mock_jsearch_returning(monkeypatch, [{"query": "q", "jobs": large_jobs, "count": 220, "error": None}])

    graph = build_graph(llm=FakeLLM())
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    final_state = graph.invoke({"raw_request": "Data Analyst, Bangalore"}, config=config)

    assert len(final_state["batch_extractions"]) == 220
    brief = MarketBrief.model_validate(final_state["brief_json"])
    assert brief.run_notes.postings_analysed == 220
    assert brief.top_skills[0].count == 220


def test_zero_postings_and_api_errors_do_not_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIN_POSTINGS_THRESHOLD", "10")
    monkeypatch.setenv("MAX_BROADEN_RETRIES", "2")
    _mock_jsearch_returning(
        monkeypatch,
        [
            {"query": "q1", "jobs": [], "count": 0, "error": "JSearch HTTP 429 rate limit"},
            {"query": "q2", "jobs": [], "count": 0, "error": "JSearch timeout"},
            {"query": "q3", "jobs": [], "count": 0, "error": "JSearch timeout"},
        ],
    )

    graph = build_graph(llm=FakeLLM())
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    final_state = graph.invoke({"raw_request": "Data Analyst, Bangalore"}, config=config)

    brief = MarketBrief.model_validate(final_state["brief_json"])
    assert brief.run_notes.postings_analysed == 0
    assert brief.hiring_outlook.status == "Hard to fill"
    assert len(brief.run_notes.errors_encountered) >= 1


def test_all_llm_nodes_survive_malformed_output_via_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIN_POSTINGS_THRESHOLD", "5")
    sample = _make_sample_jobs(6, with_salary=True, country="IN")
    _mock_jsearch_returning(monkeypatch, [{"query": "q", "jobs": sample, "count": 6, "error": None}])

    failing_llm = FakeLLM(
        fail_schemas={"IntakeResult", "SearchPlan", "BatchAnalysisResult", "BriefNarrative"},
        fail_tool_gen=True,
    )
    graph = build_graph(llm=failing_llm)
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    final_state = graph.invoke({"raw_request": "Data Analyst, Bangalore"}, config=config)

    brief = MarketBrief.model_validate(final_state["brief_json"])
    assert brief.run_notes.postings_analysed == 6
    assert brief.compensation.disclosed_postings == 6
    assert any("fallback" in a.lower() for a in brief.run_notes.assumptions)


def test_heuristic_intake_handles_city_and_role_typos() -> None:
    from app.nodes.intake import _heuristic_intake

    clear_typo = _heuristic_intake("Data Analyst, Banglore")
    assert clear_typo["country"] == "in"
    assert clear_typo["currency"] == "INR"
    assert clear_typo["is_clear"] is True

    ambiguous_typo = _heuristic_intake("Enginer, Texs")
    assert ambiguous_typo["country"] == "us"
    assert ambiguous_typo["currency"] == "USD"
    assert ambiguous_typo["is_clear"] is False
    assert len(ambiguous_typo["clarifying_questions"]) == 2

    # Space-separated without comma or 'in'
    spaced = _heuristic_intake("Engineer Texas")
    assert spaced["role"] == "Engineer"
    assert spaced["location"] == "Texas"
    assert spaced["is_clear"] is False

    # Broad role with seniority modifier still pauses
    senior_broad = _heuristic_intake("Senior Engineer, Bangalore")
    assert senior_broad["is_clear"] is False

    # Missing location pauses
    no_loc = _heuristic_intake("Data Analyst")
    assert no_loc["is_clear"] is False

    # Specific role with broad state/country pauses
    broad_state = _heuristic_intake("Software Engineer, Texas")
    assert broad_state["is_clear"] is False


def test_intake_guard_overrides_lenient_llm_on_vague_role_or_broad_region() -> None:
    from app.nodes.intake import intake_request

    class LenientFakeStructured:
        def invoke(self, _messages: list[Any]) -> IntakeResult:
            # Simulates an overly lenient LLM marking "Senior Engineer in India" as clear
            return IntakeResult(
                role="Senior Engineer",
                location="India",
                country="in",
                currency="INR",
                is_clear=True,
                clarity_reason="Lenient LLM response.",
                clarifying_questions=[],
            )

    class LenientFakeLLM:
        def with_structured_output(self, _schema: type) -> LenientFakeStructured:
            return LenientFakeStructured()

    res = intake_request({"raw_request": "Senior Engineer in India"}, llm=LenientFakeLLM())
    assert res["is_clear"] is False
    assert len(res["clarifying_questions"]) == 2


def test_cli_reports_missing_api_keys_cleanly(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    monkeypatch.setenv("GOOGLE_API_KEY_FALLBACK", "")
    monkeypatch.setenv("OPENWEBNINJA_API_KEY", "")
    monkeypatch.setenv("ADZUNA_APP_ID", "")
    monkeypatch.setenv("ADZUNA_APP_KEY", "")
    exit_code = cli_main.main(["Data Analyst, Bangalore"])
    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Configuration Error" in captured.err


def test_strict_clarify_pauses_when_mode_or_experience_missing() -> None:
    from app.nodes.intake import intake_request

    res = intake_request(
        {"raw_request": "Data Analyst, Bangalore", "strict_clarify": True},
        llm=FakeLLM(),
    )
    assert res["is_clear"] is False
    assert any("work arrangement" in q.lower() for q in res["clarifying_questions"])
    assert any("experience" in q.lower() for q in res["clarifying_questions"])


def test_plan_approval_interrupt_and_custom_query_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIN_POSTINGS_THRESHOLD", "5")
    monkeypatch.setenv("ENABLE_EMBEDDINGS", "false")
    sample = _make_sample_jobs(6, with_salary=True, country="IN")
    seen_queries: list[str] = []

    def fake_tool_func(**kwargs: Any) -> dict[str, Any]:
        seen_queries.append(str(kwargs.get("query") or ""))
        return {"query": kwargs.get("query"), "jobs": sample, "count": len(sample), "error": None}

    monkeypatch.setattr(jobs_api.search_jobs_jsearch, "func", fake_tool_func)

    graph = build_graph(llm=FakeLLM())
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    paused = graph.invoke(
        {"raw_request": "Data Analyst, Bangalore", "require_plan_approval": True},
        config=config,
    )
    assert "__interrupt__" in paused
    first_intr = paused["__interrupt__"][0]
    payload = getattr(first_intr, "value", first_intr)
    assert payload["type"] == "approve_plan"
    assert "search_plan" in payload

    resumed = graph.invoke(
        Command(resume='{"primary_query": "Founding Data Analyst Bangalore", "alternative_queries": []}'),
        config=config,
    )
    assert "__interrupt__" not in resumed
    assert resumed["plan_approved"] is True
    assert "Founding Data Analyst Bangalore" in seen_queries


def test_include_startups_adds_startup_query_and_board_search(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.nodes.fetching import fetch_postings
    from app.nodes.planning import plan_search

    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    monkeypatch.setenv("ENABLE_EMBEDDINGS", "false")

    planned = plan_search(
        {"role": "Data Analyst", "location": "Bangalore", "country": "in", "include_startups": True},
        llm=FakeLLM(),
    )
    alts = planned["search_plan"]["alternative_queries"]
    assert any("startup" in q.lower() for q in alts)

    sample = _make_sample_jobs(6, with_salary=True, country="IN")
    monkeypatch.setattr(
        jobs_api.search_jobs_jsearch,
        "func",
        lambda **kwargs: {"query": kwargs.get("query"), "jobs": sample, "count": len(sample), "error": None},
    )
    bench_calls: list[dict[str, Any]] = []

    def fake_bench(**kwargs: Any) -> dict[str, Any]:
        bench_calls.append(kwargs)
        return {
            "results": [{"title": "YC Startup Hiring", "url": "https://ycombinator.com/jobs", "snippet": "Seed startup", "source": "tavily"}],
            "source": "tavily",
            "error": None,
        }

    monkeypatch.setattr(jobs_api.search_market_benchmarks, "func", fake_bench)

    fetched = fetch_postings(
        {
            "role": "Data Analyst",
            "location": "Bangalore",
            "country": "in",
            "include_startups": True,
            "search_plan": planned["search_plan"],
        },
        llm=FakeLLM(),
    )
    assert len(fetched.get("web_benchmarks") or []) >= 1
    assert any(c.get("include_domains") and "wellfound.com" in c["include_domains"] for c in bench_calls)


def test_long_term_memory_store_persists_preferences_across_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    from langgraph.store.memory import InMemoryStore
    from app.memory import save_user_preferences, load_user_preferences

    monkeypatch.setenv("MIN_POSTINGS_THRESHOLD", "5")
    monkeypatch.setenv("ENABLE_EMBEDDINGS", "false")
    sample = _make_sample_jobs(6, with_salary=True, country="IN")
    _mock_jsearch_returning(monkeypatch, [{"query": "q", "jobs": sample, "count": 6, "error": None}])

    store = InMemoryStore()
    save_user_preferences(
        store,
        "recruiter-alice",
        {
            "preferred_currency": "INR",
            "preferred_work_mode": "remote",
            "preferred_experience": "2-6 years",
            "include_startups": True,
        },
    )
    graph = build_graph(llm=FakeLLM(), store=store)

    # Fresh thread_id with strict_clarify=True skips pause because Store remembers work_mode & experience!
    cfg = {"configurable": {"thread_id": str(uuid.uuid4()), "user_id": "recruiter-alice"}}
    res = graph.invoke(
        {"raw_request": "Data Analyst, Bangalore", "strict_clarify": True},
        config=cfg,
    )
    assert "__interrupt__" not in res
    assert res["work_mode"] == "remote"
    assert res["experience"] == "2-6 years"
    assert any("LangGraph Store" in a for a in res.get("assumptions") or [])

    updated_prefs = load_user_preferences(store, "recruiter-alice")
    assert "Data Analyst (Bangalore)" in updated_prefs.get("recent_roles", [])


def test_location_country_matching_word_boundaries() -> None:
    from app.nodes.intake import _match_location_defaults

    assert _match_location_defaults("Indiana")[:2] == ("us", "USD")
    assert _match_location_defaults("Indianapolis, Indiana")[:2] == ("us", "USD")
    assert _match_location_defaults("Sukkur, Pakistan")[:2] == ("pk", "PKR")
    assert _match_location_defaults("Berlin, Germany")[:2] == ("de", "EUR")
    assert _match_location_defaults("Singapore")[:2] == ("sg", "SGD")
    assert _match_location_defaults("Dublin, Ireland")[:2] == ("ie", "EUR")
    assert _match_location_defaults("Belarus") == ("", "USD", None)


def test_clarification_dedupes_intent_slots_and_heuristic_merge() -> None:
    from app.nodes.clarification import _apply_heuristic_clarification
    from app.nodes.intake import intake_request

    class DupQuestionStructured:
        def invoke(self, _messages: list[Any]) -> IntakeResult:
            return IntakeResult(
                role="Engineer",
                location="Texas",
                country="us",
                currency="USD",
                is_clear=False,
                clarity_reason="Role and location are broad.",
                clarifying_questions=[
                    "What specific type of engineering role are you hiring for?",
                    "Which city or region in Texas should I search?",
                    "Which specific discipline or job title do you mean by Engineer?",
                ],
            )

    class DupQuestionLLM:
        def with_structured_output(self, _schema: type) -> DupQuestionStructured:
            return DupQuestionStructured()

    res = intake_request({"raw_request": "Engineer, Texas"}, llm=DupQuestionLLM())
    assert res["is_clear"] is False
    assert len(res["clarifying_questions"]) == 2

    role, loc, cc, curr, _ = _apply_heuristic_clarification(
        "Engineer", "Texas", "us", "USD", "Software Engineer in Austin, TX"
    )
    assert role == "Software Engineer"
    assert loc == "Austin, TX"
    assert cc == "us"
    assert curr == "USD"


def test_adzuna_supplements_partial_jsearch_and_include_startups_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    from langgraph.store.memory import InMemoryStore
    from app.memory import save_user_preferences
    from app.nodes.fetching import fetch_postings
    from app.nodes.intake import intake_request

    monkeypatch.setenv("ADZUNA_APP_ID", "adz-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "adz-key")
    monkeypatch.setenv("MIN_POSTINGS_THRESHOLD", "10")

    jsearch_partial = _make_sample_jobs(3, with_salary=True, country="US")
    adzuna_extra = _make_sample_jobs(4, with_salary=True, country="US")
    for idx, j in enumerate(adzuna_extra):
        j["job_id"] = f"adzuna_{idx}"
        j["job_apply_link"] = f"https://adzuna.example.com/{idx}"

    monkeypatch.setattr(
        jobs_api.search_jobs_jsearch,
        "func",
        lambda **kwargs: {"query": kwargs.get("query"), "jobs": jsearch_partial, "count": 3, "error": None},
    )
    monkeypatch.setattr(
        jobs_api.search_adzuna_jobs,
        "func",
        lambda **kwargs: {"query": kwargs.get("what"), "jobs": adzuna_extra, "count": 4, "error": None},
    )

    fetched = fetch_postings(
        {
            "role": "Data Analyst",
            "location": "Austin, TX",
            "country": "us",
            "target_postings": 10,
            "search_plan": {"primary_query": "Data Analyst in Austin, TX", "alternative_queries": []},
        },
        llm=FakeLLM(),
    )
    assert len(fetched["raw_jobs"]) == 7
    assert any("Supplemented JSearch" in a for a in fetched.get("assumptions") or [])

    store = InMemoryStore()
    save_user_preferences(store, "startup-recruiter", {"include_startups": True})
    monkeypatch.setattr("app.nodes.intake.load_user_preferences", lambda _s, uid: store.get(("recruiter_prefs", uid), "profile").value)
    intake_out = intake_request({"raw_request": "Data Analyst, Bangalore", "user_id": "startup-recruiter"}, llm=FakeLLM())
    assert intake_out["include_startups"] is True
