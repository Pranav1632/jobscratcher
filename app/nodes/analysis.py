"""Batched LLM extraction (LangGraph Send API) and deterministic Pandas aggregation."""

from __future__ import annotations

import logging
import re
from collections import Counter
from datetime import datetime, timezone
from typing import Any

import pandas as pd
from langchain_core.messages import HumanMessage, SystemMessage

from app.llm import get_chat_model, invoke_structured_with_retry
from app.schemas.pipeline import BatchAnalysisResult
from app.schemas.report import compute_confidence_tag
from app.state import AgentState, BatchAnalysisInput
from app.tracing import emit_trace
from app.utils.embeddings import score_semantic_relevance
from app.utils.knowledge_graph import build_talent_knowledge_graph
from app.utils.skills import canonicalize_skill, extract_skills_from_text

logger = logging.getLogger(__name__)


def _confidence_tag(count: int, total: int) -> str:
    """Assign explicit, reproducible confidence tags based on sample size & coverage."""
    return compute_confidence_tag(count, total)


_PLACEHOLDER_EMPLOYER_EXACT = {
    "",
    "unknown",
    "confidential",
    "confidential company",
    "undisclosed",
    "anonymous",
    "not disclosed",
    "n/a",
    "na",
    "none",
    "important company of the sector",
}

_PLACEHOLDER_EMPLOYER_SUBSTRINGS = (
    "important company of the sector",
    "confidential company",
    "name not disclosed",
    "company undisclosed",
    "hiring for a client",
    "client of ",
)


def _is_valid_employer(name: str) -> bool:
    clean = (name or "").strip().lower()
    if clean in _PLACEHOLDER_EMPLOYER_EXACT:
        return False
    return not any(marker in clean for marker in _PLACEHOLDER_EMPLOYER_SUBSTRINGS)


def _has_extreme_experience_mismatch(title: str, target_experience: str | None) -> bool:
    """Filter clear seniority outliers (e.g., 14+ yrs Principal/Director when hiring 2-6 yrs)."""
    if not target_experience or not title:
        return False
    target_nums = [int(n) for n in re.findall(r"\d+", str(target_experience))]
    if not target_nums:
        return False
    target_max = max(target_nums)

    low_title = title.lower()
    title_years = [int(n) for n in re.findall(r"(\d+)\s*\+?\s*(?:years?|yrs?)\b", low_title)]
    if title_years and max(title_years) > target_max + 4:
        return True

    if target_max <= 6 and any(w in low_title for w in ("principal", "director", "vp ", "vice president", "head of ")):
        return True
    if min(target_nums) >= 4 and any(w in low_title for w in ("intern", "internship", "fresher", "trainee")):
        return True
    return False


def analyze_batch(batch: BatchAnalysisInput, llm: Any | None = None) -> dict[str, Any]:
    """Process one chunk of postings: deterministic skill match + compact LLM extraction."""
    jobs_slice = batch.get("jobs_slice") or []
    role = batch.get("role") or ""
    location = batch.get("location") or ""
    target_experience = batch.get("experience")
    batch_id = batch.get("batch_id", 0)

    deterministic_map: dict[str, list[str]] = {}
    compact_items: list[dict[str, str]] = []

    for idx, job in enumerate(jobs_slice):
        jid = str(job.get("job_id") or f"batch{batch_id}_idx{idx}")
        text = f"{job.get('job_title') or ''}\n{job.get('job_description') or ''}"
        det_skills = extract_skills_from_text(text, extra_skills=job.get("job_required_skills"))
        deterministic_map[jid] = det_skills
        compact_items.append(
            {
                "job_id": jid,
                "title": str(job.get("job_title") or ""),
                # Strictly capped at 400 chars to minimize Phase 1 token usage
                "snippet": str(job.get("job_description") or "")[:400],
            }
        )

    llm_map: dict[str, tuple[bool, list[str]]] = {}
    warnings: list[str] = []
    exp_rule = (
        f"Also set `is_relevant=False` if the posting blatantly mismatches target experience '{target_experience}' "
        "(e.g., 12-15+ yr Principal/Director roles for mid-level, or Intern roles for senior).\n"
        if target_experience
        else ""
    )

    if compact_items:
        try:
            emit_trace(
                "step",
                f"Batch {batch_id + 1}: extracting skills & relevance across {len(compact_items)} posting(s)...",
                node="analyze_batch",
            )
            model = llm or get_chat_model(temperature=0.0)
            lines = "\n".join(
                f"- id={item['job_id']} | title={item['title']} | desc={item['snippet']}"
                for item in compact_items
            )
            res = invoke_structured_with_retry(
                model,
                BatchAnalysisResult,
                [
                    SystemMessage(
                        content=(
                            f"You are extracting structured evidence from job postings for '{role}' in '{location}'. "
                            "For each `job_id`:\n"
                            "1. Set `is_relevant=False` ONLY if the posting is clearly a different profession. "
                            + exp_rule +
                            "2. Extract concise, canonical technical/domain skills explicitly requested "
                            "(e.g., 'SQL', 'Python', 'PostgreSQL', 'Power BI', 'AWS', 'CI/CD', 'Docker', 'Data Analysis'). "
                            "Avoid generic soft words ('Communication', 'Teamwork') or repeating the raw job title as a skill."
                        )
                    ),
                    HumanMessage(content=lines),
                ],
                node_name="analyze_batch",
            )
            for p in res.postings:
                canon = [canonicalize_skill(s) for s in p.skills if canonicalize_skill(s)]
                llm_map[p.job_id] = (p.is_relevant, canon)
        except Exception as exc:
            logger.warning("analyze_batch %s LLM extraction failed, using deterministic skills only: %s", batch_id, exc)
            warnings.append(
                f"Batch {batch_id} fell back to deterministic skill extraction due to LLM error: {exc}"
            )

    merged_records: list[dict[str, Any]] = []
    for idx, job in enumerate(jobs_slice):
        jid = str(job.get("job_id") or f"batch{batch_id}_idx{idx}")
        is_rel, llm_skills = llm_map.get(jid, (True, []))
        if is_rel and _has_extreme_experience_mismatch(str(job.get("job_title") or ""), target_experience):
            is_rel = False
        combined_skills = sorted(set(deterministic_map.get(jid, [])) | set(llm_skills))
        merged_records.append(
            {
                "job_id": jid,
                "is_relevant": is_rel,
                "skills": combined_skills,
            }
        )

    output: dict[str, Any] = {"batch_extractions": merged_records}
    if warnings:
        output["assumptions"] = warnings
    return output


def _compute_recency(jobs: list[dict[str, Any]]) -> dict[str, int]:
    now = datetime.now(timezone.utc)
    buckets = {"last_24h": 0, "last_7d": 0, "last_30d": 0, "older_or_unknown": 0}
    for job in jobs:
        raw_dt = job.get("job_posted_at_datetime_utc")
        if not raw_dt:
            buckets["older_or_unknown"] += 1
            continue
        try:
            dt = datetime.fromisoformat(str(raw_dt).replace("Z", "+00:00"))
            days = (now - dt).total_seconds() / 86400.0
            if days <= 1:
                buckets["last_24h"] += 1
            elif days <= 7:
                buckets["last_7d"] += 1
            elif days <= 30:
                buckets["last_30d"] += 1
            else:
                buckets["older_or_unknown"] += 1
        except Exception:
            buckets["older_or_unknown"] += 1
    return buckets


def aggregate_metrics(state: AgentState) -> dict[str, Any]:
    """Combine batch extractions with Pandas salary and volume statistics."""
    unique_jobs = list(state.get("unique_jobs") or [])
    norm_salaries = list(state.get("normalized_salaries") or [])
    extractions = list(state.get("batch_extractions") or [])
    currency = str(state.get("currency") or "USD").upper()

    extra_assumptions: list[str] = [
        "Confidence thresholds: High (>=35% & >=5 postings, min n=10); Medium (>=15% & >=3 postings, min n=5); Low otherwise."
    ]

    if not unique_jobs:
        return {
            "aggregated_metrics": {
                "total_postings": 0,
                "raw_postings": len(state.get("raw_jobs") or []),
                "recency": {"last_24h": 0, "last_7d": 0, "last_30d": 0, "older_or_unknown": 0},
                "top_employers": [],
                "company_directory": [],
                "source_breakdown": {},
                "compensation": {
                    "currency": currency,
                    "period": "annual",
                    "disclosed_postings": 0,
                    "disclosure_rate_pct": 0.0,
                    "median_salary": None,
                    "q1_salary": None,
                    "q3_salary": None,
                    "min_observed": None,
                    "max_observed": None,
                },
                "top_skills": [],
            },
            "assumptions": extra_assumptions + ["0 unique postings were returned after retries."],
        }

    relevance_by_id = {e.get("job_id"): bool(e.get("is_relevant", True)) for e in extractions if e.get("job_id")}
    skills_by_id = {e.get("job_id"): list(e.get("skills") or []) for e in extractions if e.get("job_id")}

    relevant_indices = [
        i
        for i, job in enumerate(unique_jobs)
        if relevance_by_id.get(str(job.get("job_id") or ""), True)
    ]

    if not relevant_indices:
        relevant_indices = list(range(len(unique_jobs)))
        extra_assumptions.append(
            "Relevance filter matched 0 postings; retained all fetched unique postings as fallback."
        )

    relevant_jobs = [unique_jobs[i] for i in relevant_indices]
    relevant_salaries = [
        norm_salaries[i] if i < len(norm_salaries) else {"has_salary": False}
        for i in relevant_indices
    ]
    total = len(relevant_jobs)

    # 1. Employers, company directory, source mix & recency (exclude placeholder/confidential company labels)
    emp_counts = Counter(
        str(j.get("employer_name") or "").strip()
        for j in relevant_jobs
        if _is_valid_employer(str(j.get("employer_name") or ""))
    )
    top_employers = [{"name": name, "count": cnt} for name, cnt in emp_counts.most_common(10)]
    recency = _compute_recency(relevant_jobs)

    source_counter: Counter[str] = Counter()
    emp_details: dict[str, dict[str, Any]] = {}
    for idx, job in enumerate(relevant_jobs):
        jid = str(job.get("job_id") or "")
        prov = str(job.get("source_provider") or "").strip().lower()
        if not prov:
            if jid.startswith("adzuna_"):
                prov = "adzuna"
            elif jid.startswith("gh_"):
                prov = "greenhouse"
            elif jid.startswith("lever_"):
                prov = "lever"
            elif jid.startswith("ashby_"):
                prov = "ashby"
            else:
                prov = "jsearch"
        source_counter[prov] += 1

        emp_name = str(job.get("employer_name") or "").strip()
        if not _is_valid_employer(emp_name):
            continue
        bucket = emp_details.setdefault(
            emp_name,
            {
                "name": emp_name,
                "count": 0,
                "remote_count": 0,
                "disclosed_salary_count": 0,
                "sample_titles": [],
                "sample_apply_url": "",
                "sources": set(),
            },
        )
        bucket["count"] += 1
        if job.get("job_is_remote"):
            bucket["remote_count"] += 1
        sal = relevant_salaries[idx] if idx < len(relevant_salaries) else {}
        if sal.get("has_salary"):
            bucket["disclosed_salary_count"] += 1
        title = str(job.get("job_title") or "").strip()
        if title and title not in bucket["sample_titles"] and len(bucket["sample_titles"]) < 3:
            bucket["sample_titles"].append(title)
        url = str(job.get("job_apply_link") or "").strip()
        if url and not bucket["sample_apply_url"]:
            bucket["sample_apply_url"] = url
        bucket["sources"].add(prov)

    company_directory = [
        {
            "name": info["name"],
            "count": info["count"],
            "share_pct": round((info["count"] / total) * 100.0, 1) if total > 0 else 0.0,
            "remote_count": info["remote_count"],
            "disclosed_salary_count": info["disclosed_salary_count"],
            "sample_titles": info["sample_titles"],
            "sample_apply_url": info["sample_apply_url"],
            "sources": sorted(info["sources"]),
        }
        for info in sorted(emp_details.values(), key=lambda x: (-x["count"], x["name"]))[:30]
    ]
    source_breakdown = dict(source_counter)

    # 2. Compensation via Pandas
    midpoints = [
        float(s["annual_midpoint"])
        for s in relevant_salaries
        if s.get("has_salary") and s.get("annual_midpoint") is not None
    ]
    mins = [float(s["annual_min"]) for s in relevant_salaries if s.get("has_salary") and s.get("annual_min") is not None]
    maxs = [float(s["annual_max"]) for s in relevant_salaries if s.get("has_salary") and s.get("annual_max") is not None]

    disclosed_count = len(midpoints)
    disclosure_rate = round((disclosed_count / total) * 100.0, 1) if total > 0 else 0.0

    if disclosed_count > 0:
        series = pd.Series(midpoints, dtype="float64")
        median_sal = round(float(series.median()), 2)
        q1_sal = round(float(series.quantile(0.25)), 2)
        q3_sal = round(float(series.quantile(0.75)), 2)
        min_obs = round(min(mins), 2) if mins else None
        max_obs = round(max(maxs), 2) if maxs else None
    else:
        median_sal = q1_sal = q3_sal = min_obs = max_obs = None
        extra_assumptions.append("No postings disclosed salary; pay statistics omitted.")

    # 3. Skills counted once per posting
    skill_counter: Counter[str] = Counter()
    resolved_skills_by_job: dict[str, list[str]] = {}
    for job in relevant_jobs:
        jid = str(job.get("job_id") or "")
        job_skills = skills_by_id.get(jid)
        if job_skills is None:
            text = f"{job.get('job_title') or ''}\n{job.get('job_description') or ''}"
            job_skills = extract_skills_from_text(text, extra_skills=job.get("job_required_skills"))
        unique_per_job = sorted({canonicalize_skill(s) for s in job_skills if canonicalize_skill(s)})
        resolved_skills_by_job[jid] = unique_per_job
        for sk in unique_per_job:
            skill_counter[sk] += 1

    top_skills = [
        {
            "name": name,
            "count": cnt,
            "share_pct": round((cnt / total) * 100.0, 1),
            "confidence": _confidence_tag(cnt, total),
        }
        for name, cnt in skill_counter.most_common(12)
    ]

    # 4. Semantic relevance clustering & Talent Knowledge Graph
    role = str(state.get("role") or "").strip()
    location = str(state.get("location") or "").strip()
    emit_trace(
        "step",
        "Clustering title variants and building Talent Knowledge Graph...",
        node="aggregate_metrics",
    )
    semantic = score_semantic_relevance(
        role=role,
        location=location,
        jobs=relevant_jobs,
        allow_remote_embeddings=total <= 60,
    )
    if semantic.get("fallback_reason"):
        extra_assumptions.append(str(semantic["fallback_reason"]))

    knowledge_graph = build_talent_knowledge_graph(
        role=role,
        location=location,
        jobs=relevant_jobs,
        skills_by_job=resolved_skills_by_job,
        top_skills=top_skills,
        top_employers=top_employers,
        title_clusters=semantic["title_clusters"],
    )

    evidence_postings: list[dict[str, Any]] = []
    for idx, job in enumerate(relevant_jobs[:50]):
        jid = str(job.get("job_id") or f"idx_{idx}")
        sal = relevant_salaries[idx] if idx < len(relevant_salaries) else {}
        loc_parts = [str(job.get(k) or "").strip() for k in ("job_city", "job_state", "job_country")]
        loc_str = ", ".join(p for p in loc_parts if p)
        evidence_postings.append(
            {
                "job_id": jid,
                "job_title": str(job.get("job_title") or "").strip(),
                "employer_name": str(job.get("employer_name") or "Unknown").strip() or "Unknown",
                "location": loc_str,
                "apply_url": str(job.get("job_apply_link") or "").strip(),
                "posted_at": job.get("job_posted_at_datetime_utc"),
                "annual_salary_midpoint": sal.get("annual_midpoint") if sal.get("has_salary") else None,
                "skills": resolved_skills_by_job.get(jid, [])[:8],
            }
        )

    return {
        "aggregated_metrics": {
            "total_postings": total,
            "raw_postings": len(state.get("raw_jobs") or []),
            "recency": recency,
            "top_employers": top_employers,
            "company_directory": company_directory,
            "source_breakdown": source_breakdown,
            "compensation": {
                "currency": currency,
                "period": "annual",
                "disclosed_postings": disclosed_count,
                "disclosure_rate_pct": disclosure_rate,
                "median_salary": median_sal,
                "q1_salary": q1_sal,
                "q3_salary": q3_sal,
                "min_observed": min_obs,
                "max_observed": max_obs,
            },
            "top_skills": top_skills,
            "title_clusters": semantic["title_clusters"],
            "semantic_method": semantic["method"],
            "knowledge_graph": knowledge_graph,
            "evidence_postings": evidence_postings,
        },
        "assumptions": extra_assumptions,
    }
