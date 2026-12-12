"""Unit tests for configuration validation, deduplication, salary normalization, and skills."""

from __future__ import annotations

import pytest

from app.config import ConfigurationError, get_settings
from app.utils.deduplication import deduplicate_jobs
from app.utils.salary import normalize_job_salary, normalize_salaries
from app.utils.skills import canonicalize_skill, extract_skills_from_text


def test_config_missing_keys_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    monkeypatch.setenv("OPENWEBNINJA_API_KEY", "your_openwebninja_api_key_here")
    with pytest.raises(ConfigurationError, match="Missing required API key"):
        get_settings(require_keys=True)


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
