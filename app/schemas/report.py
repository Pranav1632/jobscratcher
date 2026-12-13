"""Pydantic models for the structured Talent Market Brief (JSON + Markdown)."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field

ConfidenceLevel = Literal["High", "Medium", "Low"]
OutlookStatus = Literal["Favourable", "Competitive", "Hard to fill"]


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


class RunNotes(BaseModel):
    """Audit trail of HITL questions, sample sizes, retries, and data assumptions."""

    questions_and_answers: list[dict[str, str]] = Field(default_factory=list)
    postings_fetched: int = Field(..., ge=0)
    postings_analysed: int = Field(..., ge=0)
    search_retries: int = Field(..., ge=0)
    assumptions: list[str] = Field(default_factory=list)
    errors_encountered: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    """Complete structured Talent Market Brief required by the Joveo assessment."""

    role: str
    location: str
    summary: str = Field(..., description="2-3 concise sentences on the market for this role and location.")
    insights: list[InsightItem] = Field(default_factory=list)
    compensation: CompensationSummary
    top_skills: list[SkillDemandItem] = Field(default_factory=list)
    top_employers: list[dict[str, int | str]] = Field(default_factory=list)
    recency: dict[str, int] = Field(default_factory=dict)
    title_clusters: list[dict[str, Any]] = Field(default_factory=list)
    semantic_method: str = "none"
    knowledge_graph: dict[str, Any] = Field(default_factory=dict)
    web_benchmarks: list[dict[str, Any]] = Field(default_factory=list)
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes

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

        return (
            f"# Talent Market Brief: {self.role} — {self.location}\n\n"
            f"**Hiring Outlook:** `{self.hiring_outlook.status}` — {self.hiring_outlook.reason}\n\n"
            f"## Summary\n{self.summary}\n\n"
            f"## Key Insights\n{insights_md}\n\n"
            f"## Compensation\n{salary_line}\n\n"
            f"## Top Requested Skills\n{skills_md}\n\n"
            f"## Top Hiring Employers\n{employers_md}\n\n"
            f"## Recommendations\n"
            f"- **Suggested Job Title:** {self.recommendations.suggested_title}\n"
            f"- **Recommended Salary Band:** {self.recommendations.salary_band}\n"
            f"- **Lead JD Skills:** {rec_skills}\n"
            f"{bench_section}\n"
            f"## Run Notes\n"
            f"- **Raw Postings Fetched:** {self.run_notes.postings_fetched}\n"
            f"- **Unique Postings Analysed:** {self.run_notes.postings_analysed}\n"
            f"- **Search Broadening Retries:** {self.run_notes.search_retries}\n\n"
            f"### Clarifying Q&A\n{qa_md}\n\n"
            f"### Assumptions\n{assumptions_md}\n"
            f"{errors_section}"
        )
