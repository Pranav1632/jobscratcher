"""Unit tests for configuration validation, deduplication, salary normalization, and skills."""

from __future__ import annotations

import pytest

from app.config import ConfigurationError, get_settings
from app.utils.deduplication import deduplicate_jobs
from app.utils.salary import normalize_job_salary, normalize_salaries
from app.utils.skills import canonicalize_skill, extract_skills_from_text


def test_config_missing_keys_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    monkeypatch.setenv("GOOGLE_API_KEY_FALLBACK", "")
    monkeypatch.setenv("OPENWEBNINJA_API_KEY", "your_openwebninja_api_key_here")
    monkeypatch.setenv("ADZUNA_APP_ID", "")
    monkeypatch.setenv("ADZUNA_APP_KEY", "")
    with pytest.raises(ConfigurationError, match="Missing required API key"):
        get_settings(require_keys=True)


def test_config_fallback_gemini_key_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    monkeypatch.setenv("GOOGLE_API_KEY_FALLBACK", "fallback-only-key")
    monkeypatch.setenv("OPENWEBNINJA_API_KEY", "test-ninja-key")
    s = get_settings(require_keys=True)
    assert s.google_api_key == "fallback-only-key"
    assert s.google_api_key_fallback == "fallback-only-key"


def test_config_invalid_int_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JSEARCH_NUM_PAGES", "not-an-int")
    with pytest.raises(ConfigurationError, match="must be an integer"):
        get_settings(require_keys=False)


def test_config_minimum_threshold_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIN_POSTINGS_THRESHOLD", "0")
    with pytest.raises(ConfigurationError, match="must be >= 1"):
        get_settings(require_keys=False)


def test_deduplication_ids_urls_and_fingerprints() -> None:
    jobs = [
        {
            "job_id": "1",
            "job_title": "Data Analyst",
            "employer_name": "Acme Corp",
            "job_city": "Austin",
            "job_state": "TX",
            "job_apply_link": "https://jobs.example.com/1?utm_source=a",
        },
        {
            # Duplicate by job_id
            "job_id": "1",
            "job_title": "Data Analyst",
            "employer_name": "Acme Corp",
            "job_city": "Austin",
            "job_state": "TX",
            "job_apply_link": "https://jobs.example.com/1?utm_source=b",
        },
        {
            # Duplicate by canonical URL despite different job_id
            "job_id": "2",
            "job_title": "Data Analyst II",
            "employer_name": "Acme Corp",
            "job_city": "Austin",
            "job_state": "TX",
            "job_apply_link": "https://jobs.example.com/1?utm_medium=cpc",
        },
        {
            # Duplicate by normalized fingerprint
            "job_id": "3",
            "job_title": "Data Analyst!",
            "employer_name": "Acme Corp.",
            "job_city": "Austin",
            "job_state": "TX",
            "job_apply_link": "https://otherboard.example.com/posting/99",
        },
        {
            # Distinct job
            "job_id": "4",
            "job_title": "Business Data Analyst",
            "employer_name": "Beta Tech",
            "job_city": "Dallas",
            "job_state": "TX",
            "job_apply_link": "https://betatech.example.com/jobs/4",
        },
        None,  # Malformed item should be ignored safely
    ]
    unique = deduplicate_jobs(jobs)  # type: ignore[arg-type]
    assert [j["job_id"] for j in unique] == ["1", "4"]


def test_salary_normalization_hourly_monthly_annual_and_missing() -> None:
    hourly = normalize_job_salary(
        {"job_min_salary": 50, "job_max_salary": 60, "job_salary_currency": "USD", "job_salary_period": "HOUR"},
        target_currency="USD",
    )
    assert hourly["has_salary"] is True
    assert hourly["annual_min"] == 50 * 2080
    assert hourly["annual_max"] == 60 * 2080
    assert "2,080" in (hourly["assumed_conversion"] or "")

    monthly_inr = normalize_job_salary(
        {"job_min_salary": 50000, "job_max_salary": 75000, "job_salary_currency": "INR", "job_salary_period": "MONTH"},
        target_currency="INR",
    )
    assert monthly_inr["has_salary"] is True
    assert monthly_inr["annual_min"] == 600000.0
    assert monthly_inr["annual_max"] == 900000.0

    swapped = normalize_job_salary(
        {"job_min_salary": 120000, "job_max_salary": 90000, "job_salary_currency": "USD", "job_salary_period": "YEAR"},
        target_currency="USD",
    )
    assert swapped["annual_min"] == 90000.0
    assert swapped["annual_max"] == 120000.0

    missing = normalize_job_salary({"job_min_salary": None, "job_max_salary": "N/A"})
    assert missing["has_salary"] is False
    assert missing["annual_midpoint"] is None


def test_salary_text_fallback_and_unsupported_currency() -> None:
    lpa_job = {
        "job_title": "Data Analyst",
        "job_description": "Compensation: ₹8 - 12 LPA based on experience.",
    }
    res_lpa = normalize_job_salary(lpa_job, target_currency="INR")
    assert res_lpa["has_salary"] is True
    assert res_lpa["annual_min"] == 800000.0
    assert res_lpa["annual_max"] == 1200000.0

    usd_text_job = {
        "job_title": "Software Engineer",
        "job_description": "Pay range is $110k - $140k a year plus bonus.",
    }
    res_usd = normalize_job_salary(usd_text_job, target_currency="USD")
    assert res_usd["has_salary"] is True
    assert res_usd["annual_min"] == 110000.0
    assert res_usd["annual_max"] == 140000.0

    bad_curr_job = {"job_min_salary": 50000, "job_salary_currency": "XYZ", "job_salary_period": "YEAR"}
    bad_curr = normalize_job_salary(bad_curr_job, target_currency="USD")
    assert bad_curr["has_salary"] is False
    assert "unsupported currency" in (bad_curr["assumed_conversion"] or "").lower()

    # Ensure dollar figures in Indian JDs (e.g. "$250 - $300" or funding) do not convert to fake INR salaries
    indian_jd_with_dollar = {
        "job_title": "Software Engineer",
        "job_country": "IN",
        "job_description": "Join our $200 - $300M revenue global platform team in Bengaluru.",
    }
    res_in = normalize_job_salary(indian_jd_with_dollar, target_currency="INR")
    assert res_in["has_salary"] is False

    records, notes = normalize_salaries([lpa_job, bad_curr_job], target_currency="INR")
    assert len(records) == 2
    assert len(notes) == 1


def test_skills_canonicalization_and_boundaries() -> None:
    assert canonicalize_skill("Postgres") == "PostgreSQL"
    assert canonicalize_skill("ms excel") == "Excel"
    assert canonicalize_skill("PowerBI") == "Power BI"
    assert canonicalize_skill("React.js") == "React"
    assert canonicalize_skill("k8s") == "Kubernetes"

    text = (
        "Senior Engineer needed. Must know Postgres, PostgreSQL, MS Excel, PowerBI, "
        "C++, .NET, and Python. Familiarity with R, SQL, and CI/CD."
    )
    skills = extract_skills_from_text(text, extra_skills=["ReactJS"])
    assert "PostgreSQL" in skills
    assert "Excel" in skills
    assert "Power BI" in skills
    assert "C++" in skills
    assert ".NET" in skills
    assert "Python" in skills
    assert "SQL" in skills
    assert "React" in skills
    assert "CI/CD" in skills
    # Ensure PostgreSQL appears once despite both Postgres and PostgreSQL in text
    assert skills.count("PostgreSQL") == 1

    # Ensure standalone 'R' is not falsely triggered inside 'Senior'
    no_r = extract_skills_from_text("Senior Developer skilled in Python and SQL.")
    assert "R" not in no_r

    # Ensure Data Analytics and Data Analysis merge cleanly
    assert canonicalize_skill("Data Analytics") == "Data Analysis"
    merged_da = extract_skills_from_text("Data Analytics and Data Analysis experience.")
    assert merged_da.count("Data Analysis") == 1


def test_fuzzy_deduplication_handles_suffixes_and_preserves_seniority() -> None:
    jobs = [
        {
            "job_id": "j1",
            "job_title": "Data Analyst",
            "employer_name": "Acme Corp",
            "job_city": "Austin",
            "job_state": "TX",
            "job_apply_link": "https://board1.example.com/1",
        },
        {
            # Fuzzy duplicate: legal suffix + minor employer variation in same city
            "job_id": "j2",
            "job_title": "Data Analyst",
            "employer_name": "Acme Corporation",
            "job_city": "Austin",
            "job_state": "TX",
            "job_apply_link": "https://board2.example.com/2",
        },
        {
            # Different seniority at same company should NOT be merged
            "job_id": "j3",
            "job_title": "Senior Data Analyst",
            "employer_name": "Acme Corp",
            "job_city": "Austin",
            "job_state": "TX",
            "job_apply_link": "https://board2.example.com/3",
        },
        {
            # Different city at same company should NOT be merged
            "job_id": "j4",
            "job_title": "Data Analyst",
            "employer_name": "Acme Corp",
            "job_city": "Dallas",
            "job_state": "TX",
            "job_apply_link": "https://board2.example.com/4",
        },
    ]
    unique = deduplicate_jobs(jobs)
    assert [j["job_id"] for j in unique] == ["j1", "j3", "j4"]


def test_semantic_relevance_and_knowledge_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.utils.embeddings import score_semantic_relevance
    from app.utils.knowledge_graph import build_talent_knowledge_graph

    monkeypatch.setenv("ENABLE_EMBEDDINGS", "false")
    jobs = [
        {
            "job_id": "1",
            "job_title": "Data Analyst",
            "employer_name": "Acme Tech",
            "job_description": "SQL and Python analytics role.",
        },
        {
            "job_id": "2",
            "job_title": "Business Data Analyst",
            "employer_name": "Beta Analytics",
            "job_description": "Power BI and SQL reporting.",
        },
    ]
    sem = score_semantic_relevance("Data Analyst", "Bangalore", jobs, allow_remote_embeddings=False)
    assert sem["method"] == "tfidf-cosine"
    assert set(sem["scores"].keys()) == {"1", "2"}
    assert len(sem["title_clusters"]) == 2

    kg = build_talent_knowledge_graph(
        role="Data Analyst",
        location="Bangalore",
        jobs=jobs,
        skills_by_job={"1": ["SQL", "Python"], "2": ["SQL", "Power BI"]},
        top_skills=[{"name": "SQL", "count": 2}, {"name": "Python", "count": 1}],
        top_employers=[{"name": "Acme Tech", "count": 1}],
        title_clusters=sem["title_clusters"],
    )
    categories = {n["category"] for n in kg["nodes"]}
    assert {"role", "title", "skill", "employer"}.issubset(categories)
    assert any(e["relation"] == "demands_skill" for e in kg["edges"])


def test_noise_cleanup_employers_experience_and_web_snippets() -> None:
    from app.nodes.analysis import _has_extreme_experience_mismatch, _is_valid_employer
    from app.schemas.report import CompensationSummary, HiringOutlook, MarketBrief, Recommendations, RunNotes
    from app.tools.jobs_api import _clean_web_snippet

    assert _is_valid_employer("Dassault Systèmes") is True
    assert _is_valid_employer("Important Company of the Sector") is False
    assert _is_valid_employer("Confidential Company") is False
    assert _is_valid_employer("Unknown") is False

    assert _has_extreme_experience_mismatch("Engineer Principal, Artificial Intelligence 14+ Years", "2-6 years") is True
    assert _has_extreme_experience_mismatch("AI/ML Engineer (3-5 Years)", "2-6 years") is False

    cleaned = _clean_web_snippet("# Heading\n| Col1 | Col2 |\n|---|---|\n skill iconPython Engineer Pune India")
    assert "#" not in cleaned
    assert "---" not in cleaned
    assert "skill icon" not in cleaned.lower()

    brief = MarketBrief(
        role="AI/ML Engineer",
        location="Pune",
        summary="Test summary.",
        compensation=CompensationSummary(currency="INR", disclosed_postings=0, disclosure_rate_pct=0.0),
        web_benchmarks=[
            {"title": "Market Salary Summary", "url": "", "snippet": "INR 18L median.", "source": "tavily-summary"},
            {"title": "Market Salary Summary", "url": "", "snippet": "Duplicate.", "source": "tavily-summary"},
        ],
        recommendations=Recommendations(suggested_title="AI/ML Engineer", salary_band="Undisclosed"),
        hiring_outlook=HiringOutlook(status="Competitive", reason="Moderate demand."),
        run_notes=RunNotes(postings_fetched=5, postings_analysed=5, search_retries=0),
    )
    md = brief.to_markdown()
    assert "**Market Salary Summary**" in md
    assert "[](" not in md
    assert md.count("Market Salary Summary") == 1


def test_salary_asymmetric_k_daily_and_unannotated_ranges() -> None:
    asym = normalize_job_salary(
        {"job_title": "Engineer", "job_description": "Salary range: $50k - 80 per year"},
        target_currency="USD",
    )
    assert asym["has_salary"] is True
    assert asym["annual_min"] == 50_000.0
    assert asym["annual_max"] == 80_000.0

    daily = normalize_job_salary(
        {"job_title": "Contractor", "job_description": "Pay: $300/day"},
        target_currency="USD",
    )
    assert daily["has_salary"] is True
    assert daily["annual_min"] == 300 * 260

    unannotated = normalize_job_salary(
        {"job_title": "Analyst", "job_description": "Includes $200 - $300 home office stipend."},
        target_currency="USD",
    )
    assert unannotated["has_salary"] is False


def test_skills_ignores_rd_and_extracts_ai_ml() -> None:
    skills = extract_skills_from_text("We value R&D and R&R experience alongside ML and AI systems.")
    assert "R" not in skills
    assert "Machine Learning" in skills
    assert "AI" in skills


def test_semantic_title_clustering_and_brief_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.schemas.report import (
        CompensationSummary,
        HiringOutlook,
        InsightItem,
        MarketBrief,
        PostingEvidence,
        Recommendations,
        RunNotes,
    )
    from app.utils.embeddings import score_semantic_relevance

    monkeypatch.setenv("ENABLE_EMBEDDINGS", "false")
    jobs = [
        {"job_id": "1", "job_title": "Senior Data Analyst", "job_description": "SQL and Python"},
        {"job_id": "2", "job_title": "Senior Data Analyst (Remote)", "job_description": "SQL and BI"},
        {"job_id": "3", "job_title": "Business Data Analyst", "job_description": "Excel and Tableau"},
    ]
    sem = score_semantic_relevance("Data Analyst", "Austin", jobs, allow_remote_embeddings=False)
    assert len(sem["title_clusters"]) == 2
    assert sem["title_clusters"][0]["count"] == 2

    brief = MarketBrief(
        role="Data Analyst",
        location="Austin",
        generated_at_utc="2026-12-14T00:00:00Z",
        data_quality_note="Limited sample size.",
        summary="Summary text.",
        insights=[InsightItem(finding="Hallucinated high count", confidence="High", posting_count=99)],
        compensation=CompensationSummary(currency="USD", disclosed_postings=0, disclosure_rate_pct=0.0),
        recency={"last_24h": 1, "last_7d": 2, "last_30d": 0, "older_or_unknown": 0},
        evidence_postings=[
            PostingEvidence(
                job_id="1",
                job_title="Senior Data Analyst",
                employer_name="Acme",
                location="Austin, TX",
                apply_url="https://example.com/1",
            )
        ],
        recommendations=Recommendations(suggested_title="Data Analyst", salary_band="Undisclosed"),
        hiring_outlook=HiringOutlook(status="Hard to fill", reason="Limited volume."),
        run_notes=RunNotes(postings_fetched=3, postings_analysed=3, search_retries=2),
    )
    assert brief.insights[0].posting_count == 3
    assert brief.insights[0].confidence == "Low"
    md = brief.to_markdown()
    assert "## Posting Freshness" in md
    assert "## Sample Source Postings" in md
    assert "Data Quality Notice" in md
