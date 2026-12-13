"""Reporting node: produces validated Pydantic MarketBrief (JSON + Markdown)."""

from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from app.llm import get_chat_model, invoke_structured_with_retry
from app.memory import resolve_user_id, save_user_preferences
from app.schemas.pipeline import BriefNarrative
from app.schemas.report import (
    CompensationSummary,
    HiringOutlook,
    InsightItem,
    MarketBrief,
    Recommendations,
    RunNotes,
    SkillDemandItem,
)
from app.state import AgentState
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
                "This may reflect API rate limits, network issues, or a highly niche search."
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
                reason="No matching postings returned; market supply/demand could not be verified.",
            ),
        )

    med = comp.get("median_salary")
    q1 = comp.get("q1_salary")
    q3 = comp.get("q3_salary")
    disclosed = int(comp.get("disclosed_postings") or 0)

    salary_band = (
        f"{curr} {q1:,.0f}–{q3:,.0f} annual (median {med:,.0f})"
        if med is not None and q1 is not None and q3 is not None
        else f"Insufficient disclosed salary data ({disclosed}/{total} postings)"
    )

    insights: list[InsightItem] = [
        InsightItem(
            finding=f"Analysed {total} unique postings for {role} in {location} across {len(employers)} top identified employers.",
            confidence="High" if total >= 10 else ("Medium" if total >= 5 else "Low"),
            posting_count=total,
        )
    ]
    if skills:
        lead = skills[0]
        insights.append(
            InsightItem(
                finding=f"{lead['name']} is the most requested skill, appearing in {lead['count']} of {total} postings ({lead['share_pct']}%).",
                confidence=lead["confidence"],
                posting_count=lead["count"],
            )
        )
    if disclosed > 0 and med is not None:
        insights.append(
            InsightItem(
                finding=f"Median annual pay is {curr} {med:,.0f} across {disclosed} salary-disclosing postings.",
                confidence="High" if disclosed >= 10 else ("Medium" if disclosed >= 5 else "Low"),
                posting_count=disclosed,
            )
        )

    status = "Competitive" if len(employers) >= 3 or total >= 10 else "Hard to fill"
    reason = (
        f"Multiple employers ({len(employers)}+) are actively competing for {role} talent in {location}."
        if status == "Competitive"
        else f"Limited posting volume ({total}) suggests a narrower or niche local market."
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


def write_brief(state: AgentState, llm: Any | None = None) -> dict[str, Any]:
    """Generate the final Pydantic-validated MarketBrief JSON and Markdown."""
    role = str(state.get("role") or "Target Role").strip()
    location = str(state.get("location") or "Target Location").strip()
    metrics = state.get("aggregated_metrics") or {}
    comp_raw = metrics.get("compensation") or {}
    skills_raw = metrics.get("top_skills") or []
    employers_raw = metrics.get("top_employers") or []

    total = int(metrics.get("total_postings") or 0)
    raw_count = int(metrics.get("raw_postings") or len(state.get("raw_jobs") or []))

    narrative: BriefNarrative
    extra_assumptions: list[str] = []

    if total == 0:
        narrative = _fallback_narrative(role, location, metrics)
    else:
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
                            "- `insights`: 3-5 specific findings, each with the exact `posting_count` and matching `confidence` ('High', 'Medium', or 'Low'). "
                            "Never claim historical growth/trends without time-series data; directional claims must be 'Low'.\n"
                            "- `recommendations`: if `disclosed_postings == 0`, set `salary_band` to 'Undisclosed (0 of N postings disclosed pay)' instead of guessing. If `disclosed_postings > 0`, report the observed currency + median/range with sample-size caveat (e.g. 'INR 300,000 annual (low confidence: 1/19 disclosed)'), NEVER label >0 disclosed pay as Undisclosed.\n"
                            "- `hiring_outlook`: choose 'Favourable', 'Competitive', or 'Hard to fill' with a concrete 1-line reason grounded in the data."
                        )
                    ),
                    HumanMessage(
                        content=(
                            f"Role: {role}\nLocation: {location}\n"
                            f"Computed metrics JSON:\n{json.dumps(metrics, indent=2)}"
                        )
                    ),
                ],
                node_name="write_brief",
            )
        except Exception as exc:
            logger.warning("write_brief LLM failed, using deterministic fallback narrative: %s", exc)
            narrative = _fallback_narrative(role, location, metrics)
            extra_assumptions.append(f"Narrative brief used deterministic fallback due to LLM error: {exc}")

    brief = MarketBrief(
        role=role,
        location=location,
        summary=narrative.summary,
        insights=narrative.insights,
        compensation=CompensationSummary(**comp_raw) if comp_raw else CompensationSummary(
            currency=str(state.get("currency") or "USD"),
            disclosed_postings=0,
            disclosure_rate_pct=0.0,
        ),
        top_skills=[SkillDemandItem(**s) for s in skills_raw],
        top_employers=employers_raw,
        recency=metrics.get("recency") or {},
        title_clusters=metrics.get("title_clusters") or [],
        semantic_method=str(metrics.get("semantic_method") or "none"),
        knowledge_graph=metrics.get("knowledge_graph") or {},
        web_benchmarks=list(state.get("web_benchmarks") or []),
        recommendations=narrative.recommendations,
        hiring_outlook=narrative.hiring_outlook,
        run_notes=RunNotes(
            questions_and_answers=list(state.get("qa_history") or []),
            postings_fetched=raw_count,
            postings_analysed=total,
            search_retries=int(state.get("retry_count") or 0),
            assumptions=list(state.get("assumptions") or []) + extra_assumptions,
            errors_encountered=list(state.get("api_errors") or []),
        ),
    )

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

    return {
        "brief_json": brief.model_dump(),
        "brief_markdown": brief.to_markdown(),
    }
