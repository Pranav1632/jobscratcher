"""Reporting node: produces validated Pydantic MarketBrief (JSON + Markdown)."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from app.config import get_settings
from app.llm import get_chat_model, invoke_structured_with_retry
from app.memory import resolve_user_id, save_run_archive, save_user_preferences
from app.schemas.pipeline import BriefNarrative
from app.schemas.report import (
    CompanyDirectoryItem,
    CompensationSummary,
    HiringOutlook,
    InsightItem,
    MarketBrief,
    PostingEvidence,
    Recommendations,
    RunCostMetrics,
    RunNotes,
    SkillDemandItem,
    compute_confidence_tag,
)
from app.state import AgentState
from app.telemetry import get_run_telemetry
from app.tracing import emit_trace

logger = logging.getLogger(__name__)


def _fallback_narrative(role: str, location: str, metrics: dict[str, Any]) -> BriefNarrative:
    """Deterministic fallback brief narrative if the LLM call fails or returns invalid JSON."""
    total = int(metrics.get("total_postings") or 0)
    comp = metrics.get("compensation") or {}
    skills = metrics.get("top_skills") or []
    employers = metrics.get("top_employers") or []

    top_skill_names = [s["name"] for s in skills[:5]]
    curr = comp.get("currency", "USD")

    if total == 0:
        return BriefNarrative(
            summary=(
                f"No active job postings were retrieved for {role} in {location} during this run. "
                "This reflects API rate limits, network errors, or an overly narrow search rather than verified zero demand."
            ),
            insights=[
                InsightItem(
                    finding=f"0 matching postings retrieved for {role} in {location} after search retries.",
                    confidence="Low",
                    posting_count=0,
                )
            ],
            recommendations=Recommendations(
                suggested_title=role or "Target Role",
                salary_band="Insufficient data — verify local benchmarks before posting.",
                top_skills=[],
            ),
            hiring_outlook=HiringOutlook(
                status="Hard to fill",
                reason="Insufficient data (0 postings retrieved) — reflects retrieval/query coverage rather than verified candidate scarcity.",
            ),
        )

    med = comp.get("median_salary")
    q1 = comp.get("q1_salary")
    q3 = comp.get("q3_salary")
    disclosed = int(comp.get("disclosed_postings") or 0)
    recency = metrics.get("recency") or {}

    salary_band = (
        f"{curr} {q1:,.0f}–{q3:,.0f} annual (median {med:,.0f})"
        if med is not None and q1 is not None and q3 is not None
        else f"Insufficient disclosed salary data ({disclosed}/{total} postings)"
    )

    insights: list[InsightItem] = [
        InsightItem(
            finding=f"Analysed {total} unique postings for {role} in {location} across {len(employers)} identified top employer(s).",
            confidence=compute_confidence_tag(total, total),
            posting_count=total,
        )
    ]
    if skills:
        lead = skills[0]
        insights.append(
            InsightItem(
                finding=f"{lead['name']} is the most requested skill, appearing in {lead['count']} of {total} postings ({lead['share_pct']}%).",
                confidence=compute_confidence_tag(int(lead["count"]), total),
                posting_count=int(lead["count"]),
            )
        )
    if disclosed > 0 and med is not None:
        insights.append(
            InsightItem(
                finding=f"Median annual pay is {curr} {med:,.0f} across {disclosed} salary-disclosing postings.",
                confidence=compute_confidence_tag(disclosed, total),
                posting_count=disclosed,
            )
        )

    if total < 5:
        status = "Hard to fill"
        reason = (
            f"Limited posting volume ({total}) suggests narrow demand "
            "(demand-side proxy; candidate supply not observed)."
        )
    elif len(employers) < 3 and int(recency.get("last_7d") or 0) >= 2:
        status = "Favourable"
        reason = (
            f"Healthy recent volume ({total} postings) concentrated across fewer competing employers ({len(employers)}) "
            "(demand-side proxy; candidate supply not observed)."
        )
    else:
        status = "Competitive"
        reason = (
            f"Multiple employers ({len(employers)}) are actively competing across {total} postings for {role} in {location} "
            "(demand-side proxy; candidate supply not observed)."
        )

    return BriefNarrative(
        summary=(
            f"The {location} market for {role} shows {total} unique active postings. "
            + (
                f"Disclosed annual compensation centres around {curr} {med:,.0f} ({disclosed} postings). "
                if med is not None
                else "Most postings omit explicit compensation figures. "
            )
            + (
                f"Core skills led by {', '.join(top_skill_names[:3])}."
                if top_skill_names
                else ""
            )
        ).strip(),
        insights=insights,
        recommendations=Recommendations(
            suggested_title=f"{role} ({top_skill_names[0]})" if top_skill_names else role,
            salary_band=salary_band,
            top_skills=top_skill_names,
        ),
        hiring_outlook=HiringOutlook(status=status, reason=reason),
    )


def _reconcile_narrative(
    narrative: BriefNarrative,
    metrics: dict[str, Any],
    threshold: int,
    retries: int,
) -> BriefNarrative:
    """Enforce deterministic count/confidence grounding and explicit low-volume / supply caveats."""
    total = max(0, int(metrics.get("total_postings") or 0))
    skills_by_name = {str(s.get("name") or "").lower(): int(s.get("count") or 0) for s in (metrics.get("top_skills") or [])}
    disclosed = int((metrics.get("compensation") or {}).get("disclosed_postings") or 0)

    reconciled_insights: list[InsightItem] = []
    for item in narrative.insights:
        count = min(max(0, int(item.posting_count)), total)
        low_finding = item.finding.lower()
        # Snap count if insight specifically references disclosed compensation
        if ("disclos" in low_finding or "median" in low_finding or "salary" in low_finding) and disclosed >= 0:
            if count > disclosed and disclosed > 0:
                count = disclosed
        # Snap count if insight names a single top skill whose count is smaller than the LLM's claim
        matched_skill_counts = [
            cnt for sk_name, cnt in skills_by_name.items() if sk_name and sk_name in low_finding
        ]
        if len(matched_skill_counts) == 1 and count != matched_skill_counts[0] and count > matched_skill_counts[0]:
            count = matched_skill_counts[0]

        reconciled_insights.append(
            InsightItem(
                finding=item.finding,
                confidence=compute_confidence_tag(count, total),
                posting_count=count,
            )
        )

    summary = narrative.summary.strip()
    if 0 < total < threshold and "sample" not in summary.lower() and "limited" not in summary.lower() and "only " not in summary.lower():
        summary = f"{summary} Note: sample size is limited ({total} unique postings after {retries} broadening retries)."

    reason = narrative.hiring_outlook.reason.strip()
    if total > 0 and "supply" not in reason.lower() and "demand-side" not in reason.lower():
        reason = f"{reason.rstrip('.')} (demand-side proxy; candidate supply not directly observed)."

    return BriefNarrative(
        summary=summary,
        insights=reconciled_insights,
        recommendations=narrative.recommendations,
        hiring_outlook=HiringOutlook(status=narrative.hiring_outlook.status, reason=reason),
    )


def write_brief(state: AgentState, llm: Any | None = None) -> dict[str, Any]:
    """Generate the final Pydantic-validated MarketBrief JSON and Markdown."""
    settings = get_settings(require_keys=False)
    role = str(state.get("role") or "Target Role").strip()
    location = str(state.get("location") or "Target Location").strip()
    metrics = state.get("aggregated_metrics") or {}
    comp_raw = metrics.get("compensation") or {}
    skills_raw = metrics.get("top_skills") or []
    employers_raw = metrics.get("top_employers") or []
    evidence_raw = metrics.get("evidence_postings") or []

    total = int(metrics.get("total_postings") or 0)
    raw_count = int(metrics.get("raw_postings") or len(state.get("raw_jobs") or []))
    retries = int(state.get("retry_count") or 0)
    threshold = int(state.get("target_postings") or settings.min_postings_threshold)

    data_quality_note: str | None = None
    if total == 0:
        data_quality_note = (
            f"0 postings retrieved after {retries} broadening retries — treat outlook and metrics as retrieval failure / niche coverage rather than market supply."
        )
    elif total < threshold:
        data_quality_note = (
            f"Limited sample size: only {total} unique postings analysed (below target {threshold}) after {retries} broadening retries."
        )

    narrative: BriefNarrative
    extra_assumptions: list[str] = []

    if total == 0:
        narrative = _fallback_narrative(role, location, metrics)
    else:
        metrics_for_llm = {k: v for k, v in metrics.items() if k != "evidence_postings"}
        low_vol_rule = (
            f"- IMPORTANT: Sample size ({total}) is below target ({threshold}); explicitly mention the small sample size in `summary`.\n"
            if total < threshold
            else ""
        )
        try:
            emit_trace("step", f"Synthesizing MarketBrief from {total} analysed posting(s)...", node="write_brief")
            model = llm or get_chat_model(temperature=0.0)
            narrative = invoke_structured_with_retry(
                model,
                BriefNarrative,
                [
                    SystemMessage(
                        content=(
                            "You are a senior talent market analyst writing a client-ready brief for a Joveo Customer Success Manager.\n"
                            "Strict grounding rules:\n"
                            "- Use ONLY the exact numbers in the computed metrics JSON. Never invent counts, percentages, or salaries.\n"
                            "- `summary`: 2-3 crisp sentences covering demand volume, recency/employers, compensation disclosure, and top skills.\n"
                            + low_vol_rule +
                            "- `insights`: 3-5 specific findings, each with the exact `posting_count` and matching `confidence` ('High', 'Medium', or 'Low'). "
                            "Never claim historical growth/trends without time-series data; directional claims must be 'Low'.\n"
                            "- `recommendations`: if `disclosed_postings == 0`, set `salary_band` to 'Undisclosed (0 of N postings disclosed pay)' instead of guessing. If `disclosed_postings > 0`, report the observed currency + median/range with sample-size caveat (e.g. 'INR 300,000 annual (low confidence: 1/19 disclosed)'), NEVER label >0 disclosed pay as Undisclosed.\n"
                            "- `hiring_outlook`: choose 'Favourable', 'Competitive', or 'Hard to fill' with a concrete 1-line reason grounded in the observed posting demand data (explicitly noting it is a demand-side proxy)."
                        )
                    ),
                    HumanMessage(
                        content=(
                            f"Role: {role}\nLocation: {location}\n"
                            f"Computed metrics JSON:\n{json.dumps(metrics_for_llm, indent=2)}"
                        )
                    ),
                ],
                node_name="write_brief",
            )
            narrative = _reconcile_narrative(narrative, metrics, threshold, retries)
        except Exception as exc:
            logger.warning("write_brief LLM failed, using deterministic fallback narrative: %s", exc)
            narrative = _fallback_narrative(role, location, metrics)
            extra_assumptions.append(f"Narrative brief used deterministic fallback due to LLM error: {exc}")

    brief = MarketBrief(
        role=role,
        location=location,
        generated_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        data_quality_note=data_quality_note,
        summary=narrative.summary,
        insights=narrative.insights,
        compensation=CompensationSummary(**comp_raw) if comp_raw else CompensationSummary(
            currency=str(state.get("currency") or "USD"),
            disclosed_postings=0,
            disclosure_rate_pct=0.0,
        ),
        top_skills=[SkillDemandItem(**s) for s in skills_raw],
        top_employers=employers_raw,
        company_directory=[CompanyDirectoryItem(**c) for c in (metrics.get("company_directory") or [])],
        source_breakdown=dict(metrics.get("source_breakdown") or {}),
        recency=metrics.get("recency") or {},
        title_clusters=metrics.get("title_clusters") or [],
        semantic_method=str(metrics.get("semantic_method") or "none"),
        knowledge_graph=metrics.get("knowledge_graph") or {},
        web_benchmarks=list(state.get("web_benchmarks") or []),
        evidence_postings=[PostingEvidence(**e) for e in evidence_raw],
        recommendations=narrative.recommendations,
        hiring_outlook=narrative.hiring_outlook,
        run_notes=RunNotes(
            questions_and_answers=list(state.get("qa_history") or []),
            postings_fetched=raw_count,
            postings_analysed=total,
            search_retries=retries,
            assumptions=list(state.get("assumptions") or []) + extra_assumptions,
            errors_encountered=list(state.get("api_errors") or []),
            cost_metrics=RunCostMetrics(**get_run_telemetry()),
        ),
    )

    brief_dump = brief.model_dump()
    brief_md = brief.to_markdown()

    user_id = resolve_user_id(state)
    save_user_preferences(
        None,
        user_id,
        {
            "preferred_currency": str(state.get("currency") or "").upper(),
            "preferred_work_mode": state.get("work_mode"),
            "preferred_experience": state.get("experience"),
            "include_startups": state.get("include_startups"),
            "recent_role": f"{role} ({location})" if role and location else role,
        },
    )

    try:
        from langgraph.config import get_config

        cfg = get_config()
        tid = str((cfg.get("configurable") or {}).get("thread_id") or "") if isinstance(cfg, dict) else ""
    except Exception:
        tid = ""
    if tid:
        save_run_archive(None, user_id, tid, brief_dump, brief_md)

    return {
        "brief_json": brief_dump,
        "brief_markdown": brief_md,
    }
