"""Pydantic models for the structured Talent Market Brief (JSON + Markdown)."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field, model_validator

ConfidenceLevel = Literal["High", "Medium", "Low"]
OutlookStatus = Literal["Favourable", "Competitive", "Hard to fill"]


def compute_confidence_tag(count: int, total: int) -> ConfidenceLevel:
    """Assign explicit, reproducible confidence tags based on sample size & coverage."""
    if total <= 0 or count <= 0:
        return "Low"
    share = count / total
    if total >= 10 and count >= max(5, int(0.35 * total)) and share >= 0.35:
        return "High"
    if total >= 5 and count >= max(3, int(0.15 * total)):
        return "Medium"
    return "Low"


class CompanyDirectoryItem(BaseModel):
    """Detailed employer entry for the Hiring Companies Directory & visual charts."""

    name: str
    count: int = Field(..., ge=1)
    share_pct: float = Field(..., ge=0.0, le=100.0)
    remote_count: int = Field(default=0, ge=0)
    disclosed_salary_count: int = Field(default=0, ge=0)
    sample_titles: list[str] = Field(default_factory=list)
    sample_apply_url: str = ""
    sources: list[str] = Field(default_factory=list)


class PostingEvidence(BaseModel):
    """Source posting metadata linking brief figures back to retrieved listings."""

    job_id: str
    job_title: str
    employer_name: str
    location: str = ""
    apply_url: str = ""
    posted_at: str | None = None
    annual_salary_midpoint: float | None = None
    skills: list[str] = Field(default_factory=list)


class InsightItem(BaseModel):
    """A single evidence-backed finding with an explicit confidence tag."""

    finding: str = Field(..., description="Specific, data-backed market observation.")
    confidence: ConfidenceLevel = Field(
        ..., description="Confidence level based on supporting posting count and coverage."
    )
    posting_count: int = Field(
        ..., ge=0, description="Number of analysed postings supporting this finding."
    )


class CompensationSummary(BaseModel):
    """Normalized compensation statistics computed deterministically from disclosed pay."""

    currency: str
    period: str = "annual"
    disclosed_postings: int = Field(..., ge=0)
    disclosure_rate_pct: float = Field(..., ge=0.0, le=100.0)
    median_salary: float | None = None
    q1_salary: float | None = None
    q3_salary: float | None = None
    min_observed: float | None = None
    max_observed: float | None = None


class SkillDemandItem(BaseModel):
    """A canonicalized skill and how many unique postings require it."""

    name: str
    count: int = Field(..., ge=0)
    share_pct: float = Field(..., ge=0.0, le=100.0)
    confidence: ConfidenceLevel


class Recommendations(BaseModel):
    """Actionable recruiting guidance for the Customer Success Manager / client."""

    suggested_title: str
    salary_band: str
    top_skills: list[str] = Field(default_factory=list)


class HiringOutlook(BaseModel):
    """Overall market difficulty assessment with a one-line justification."""

    status: OutlookStatus
    reason: str


class RunCostMetrics(BaseModel):
    """Per-run LLM token usage, external API call counts, cache hits, and estimated cost."""

    llm_calls: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    external_api_calls: dict[str, int] = Field(default_factory=dict)
    cache_hits: int = Field(default=0, ge=0)
    token_tracking_mode: str = "none"


class RunNotes(BaseModel):
    """Audit trail of HITL questions, sample sizes, retries, and data assumptions."""

    questions_and_answers: list[dict[str, str]] = Field(default_factory=list)
    postings_fetched: int = Field(..., ge=0)
    postings_analysed: int = Field(..., ge=0)
    search_retries: int = Field(..., ge=0)
    assumptions: list[str] = Field(default_factory=list)
    errors_encountered: list[str] = Field(default_factory=list)
    cost_metrics: RunCostMetrics = Field(default_factory=RunCostMetrics)


class MarketBrief(BaseModel):
    """Complete structured Talent Market Brief required by the Joveo assessment."""

    role: str
    location: str
    generated_at_utc: str = ""
    data_quality_note: str | None = None
    summary: str = Field(..., description="2-3 concise sentences on the market for this role and location.")
    insights: list[InsightItem] = Field(default_factory=list)
    compensation: CompensationSummary
    top_skills: list[SkillDemandItem] = Field(default_factory=list)
    top_employers: list[dict[str, int | str]] = Field(default_factory=list)
    company_directory: list[CompanyDirectoryItem] = Field(default_factory=list)
    source_breakdown: dict[str, int] = Field(default_factory=dict)
    recency: dict[str, int] = Field(default_factory=dict)
    title_clusters: list[dict[str, Any]] = Field(default_factory=list)
    semantic_method: str = "none"
    knowledge_graph: dict[str, Any] = Field(default_factory=dict)
    web_benchmarks: list[dict[str, Any]] = Field(default_factory=list)
    evidence_postings: list[PostingEvidence] = Field(default_factory=list)
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes

    @model_validator(mode="after")
    def _validate_insight_grounding(self) -> "MarketBrief":
        """Clamp LLM-emitted insight counts to analysed sample size and enforce confidence tags."""
        total = max(0, int(self.run_notes.postings_analysed))
        for item in self.insights:
            clamped = min(max(0, int(item.posting_count)), total)
            item.posting_count = clamped
            item.confidence = compute_confidence_tag(clamped, total)
        return self

    def to_markdown(self) -> str:
        """Render the MarketBrief as clean, client-ready Markdown."""
        comp = self.compensation
        if comp.median_salary is not None and comp.q1_salary is not None and comp.q3_salary is not None:
            salary_line = (
                f"- **Median ({comp.period}, {comp.currency})**: {comp.median_salary:,.0f}\n"
                f"- **Middle 50% (Q1–Q3)**: {comp.q1_salary:,.0f} – {comp.q3_salary:,.0f}\n"
                f"- **Disclosed in**: {comp.disclosed_postings} / {self.run_notes.postings_analysed} "
                f"postings ({comp.disclosure_rate_pct:.1f}%)"
            )
        else:
            salary_line = (
                f"- **Salary Data**: Insufficient disclosed pay "
                f"({comp.disclosed_postings} / {self.run_notes.postings_analysed} postings disclosed)."
            )

        insights_md = "\n".join(
            f"- **[{item.confidence} | {item.posting_count} postings]** {item.finding}"
            for item in self.insights
        ) or "- No quantitative insights could be generated from 0 postings."

        skills_md = (
            "| Skill | Postings | Share | Confidence |\n|---|---:|---:|---|\n"
            + "\n".join(
                f"| {s.name} | {s.count} | {s.share_pct:.1f}% | {s.confidence} |"
                for s in self.top_skills
            )
            if self.top_skills
            else "_No recurring skills extracted from the available postings._"
        )

        employers_md = (
            "\n".join(
                f"- {emp['name']}: {emp['count']} posting(s)"
                for emp in self.top_employers
            )
            if self.top_employers
            else "- None identified"
        )

        qa_md = (
            "\n".join(
                f"- **Q:** {qa.get('question', '')} — **A:** {qa.get('answer', '')}"
                for qa in self.run_notes.questions_and_answers
            )
            if self.run_notes.questions_and_answers
            else "- None (request was clear; no pause required)."
        )

        assumptions_md = (
            "\n".join(f"- {a}" for a in self.run_notes.assumptions)
            if self.run_notes.assumptions
            else "- None"
        )

        errors_section = ""
        if self.run_notes.errors_encountered:
            err_lines = "\n".join(f"- {e}" for e in self.run_notes.errors_encountered)
            errors_section = f"\n### Warnings / API Notes\n{err_lines}\n"

        bench_section = ""
        if self.web_benchmarks:
            lines: list[str] = []
            seen_bench: set[tuple[str, str]] = set()
            for b in self.web_benchmarks:
                title = str(b.get("title") or "Benchmark").strip()
                url = str(b.get("url") or "").strip()
                snippet = str(b.get("snippet") or "").strip()
                source = str(b.get("source") or "web").strip()
                key = (title.lower(), url.lower())
                if key in seen_bench:
                    continue
                seen_bench.add(key)
                heading = f"[{title}]({url})" if url.startswith(("http://", "https://")) else f"**{title}**"
                lines.append(f"- [{source}] {heading}: {snippet}")
            bench_lines = "\n".join(lines)
            bench_section = f"\n## External Web Benchmarks (Low Directional Confidence)\n{bench_lines}\n"

        rec_skills = ", ".join(self.recommendations.top_skills) if self.recommendations.top_skills else "N/A"

        recency_md = (
            f"- **Last 24h:** {self.recency.get('last_24h', 0)} · "
            f"**Last 7d:** {self.recency.get('last_7d', 0)} · "
            f"**Last 30d:** {self.recency.get('last_30d', 0)} · "
            f"**Older / Unknown:** {self.recency.get('older_or_unknown', 0)}"
            if self.recency
            else "- Posting timestamp distribution unavailable."
        )

        evidence_section = ""
        if self.evidence_postings:
            ev_lines = [
                "| ID | Title | Employer | Location | Posted | Link |",
                "|---|---|---|---|---|---|",
            ]
            for ev in self.evidence_postings[:10]:
                link_md = f"[Apply]({ev.apply_url})" if ev.apply_url.startswith(("http://", "https://")) else "—"
                posted = str(ev.posted_at or "—")[:10]
                ev_lines.append(
                    f"| `{ev.job_id}` | {ev.job_title} | {ev.employer_name} | {ev.location or '—'} | {posted} | {link_md} |"
                )
            evidence_section = "\n## Sample Source Postings (Evidence Trail)\n" + "\n".join(ev_lines) + "\n"

        quality_banner = f"> **Data Quality Notice:** {self.data_quality_note}\n\n" if self.data_quality_note else ""
        generated_line = f"**Generated (UTC):** {self.generated_at_utc}\n\n" if self.generated_at_utc else ""
        cm = self.run_notes.cost_metrics
        api_calls_str = (
            ", ".join(f"{k}={v}" for k, v in sorted(cm.external_api_calls.items()))
            if cm.external_api_calls
            else "none"
        )
        cost_line = (
            f"- **Telemetry & Cost Meter:** {cm.llm_calls} LLM call(s), "
            f"{cm.total_tokens:,} tokens ({cm.input_tokens:,} in / {cm.output_tokens:,} out, {cm.token_tracking_mode}), "
            f"~${cm.estimated_cost_usd:.6f} USD, API calls: {api_calls_str}, cache hits: {cm.cache_hits}\n"
        )

        return (
            f"# Talent Market Brief: {self.role} — {self.location}\n\n"
            f"{generated_line}"
            f"{quality_banner}"
            f"**Hiring Outlook:** `{self.hiring_outlook.status}` — {self.hiring_outlook.reason}\n\n"
            f"## Summary\n{self.summary}\n\n"
            f"## Key Insights\n{insights_md}\n\n"
            f"## Compensation\n{salary_line}\n\n"
            f"## Posting Freshness\n{recency_md}\n\n"
            f"## Top Requested Skills\n{skills_md}\n\n"
            f"## Top Hiring Employers\n{employers_md}\n\n"
            f"## Recommendations\n"
            f"- **Suggested Job Title:** {self.recommendations.suggested_title}\n"
            f"- **Recommended Salary Band:** {self.recommendations.salary_band}\n"
            f"- **Lead JD Skills:** {rec_skills}\n"
            f"{bench_section}"
            f"{evidence_section}\n"
            f"## Run Notes\n"
            f"- **Raw Postings Fetched:** {self.run_notes.postings_fetched}\n"
            f"- **Unique Postings Analysed:** {self.run_notes.postings_analysed}\n"
            f"- **Search Broadening Retries:** {self.run_notes.search_retries}\n"
            f"{cost_line}\n"
            f"### Clarifying Q&A\n{qa_md}\n\n"
            f"### Assumptions\n{assumptions_md}\n"
            f"{errors_section}"
        )
