"""Internal Pydantic models for structured LLM calls across LangGraph nodes."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field

from app.schemas.report import HiringOutlook, InsightItem, Recommendations


class IntakeResult(BaseModel):
    """Structured extraction and ambiguity assessment from the raw hiring request."""

    role: str = Field(..., description="Target job role extracted from user request.")
    location: str = Field(..., description="Target city, state, or country extracted from user request.")
    country: str = Field(
        default="us",
        description="Lowercase 2-letter country code for JSearch (e.g. 'us', 'ca', 'in', 'gb').",
    )
    experience: str | None = Field(default=None, description="Experience range if specified.")
    work_mode: Literal["remote", "onsite", "hybrid"] | None = Field(
        default=None, description="Work arrangement if specified."
    )
    currency: str = Field(
        default="USD",
        description="Target currency code matching location ('INR' for India, 'USD' for US, 'CAD' for Canada).",
    )
    date_range_days: int = Field(default=30, ge=1, le=365)
    is_clear: bool = Field(
        ...,
        description=(
            "True if role and location are specific enough to search right away "
            "(e.g. 'Data Analyst, Bangalore' is clear even without work_mode). "
            "False if role is overly broad (e.g. 'Engineer', 'Developer', 'Analyst') "
            "or location is missing/too broad (e.g. 'Texas' without city or confirmation)."
        ),
    )
    clarity_reason: str = Field(..., description="Short explanation of why the request is clear or ambiguous.")
    clarifying_questions: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="1 to 3 targeted clarifying questions when is_clear is False; empty list when True.",
    )


class SearchPlan(BaseModel):
    """Structured search strategy produced by the planning node."""

    primary_query: str = Field(..., description="Primary search query string, e.g. 'Data Analyst in Bangalore'.")
    alternative_queries: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="1 to 3 complementary title/location query variants.",
    )
    country: str = Field(default="us", description="Lowercase 2-letter country code.")
    date_posted: Literal["all", "today", "3days", "week", "month"] = Field(default="month")
    remote_jobs_only: bool = Field(default=False)
    target_postings: int = Field(default=20, ge=5, le=250)
    rationale: str = Field(default="", description="Brief justification of search parameters.")


class PostingSkillExtraction(BaseModel):
    """Per-posting skill and relevance extraction inside a batch."""

    job_id: str
    is_relevant: bool = Field(
        default=True,
        description="False only if the job is clearly unrelated to the target role.",
    )
    skills: list[str] = Field(
        default_factory=list,
        description="Short technical/domain skills explicitly requested in this posting.",
    )


class BatchAnalysisResult(BaseModel):
    """Structured LLM extraction across one batch of compact postings."""

    postings: list[PostingSkillExtraction] = Field(default_factory=list)


class BriefNarrative(BaseModel):
    """LLM-synthesized narrative sections grounded in pre-computed metrics."""

    summary: str = Field(..., description="2-3 sentence executive summary grounded in the computed metrics.")
    insights: list[InsightItem] = Field(
        default_factory=list,
        description="3-5 specific insights with confidence tag and exact supporting posting_count.",
    )
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
