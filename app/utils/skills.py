"""Canonical skill normalization and deterministic per-posting extraction."""

from __future__ import annotations

import re
from typing import Iterable

# Map lowercase variants/aliases -> canonical display skill name
SKILL_SYNONYMS: dict[str, str] = {
    "sql": "SQL",
    "t-sql": "SQL",
    "pl/sql": "SQL",
    "mysql": "MySQL",
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "python": "Python",
    "pyspark": "PySpark",
    "pandas": "Pandas",
    "numpy": "NumPy",
    "scikit-learn": "Scikit-learn",
    "sklearn": "Scikit-learn",
    "tensorflow": "TensorFlow",
    "pytorch": "PyTorch",
    "excel": "Excel",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "power bi": "Power BI",
    "powerbi": "Power BI",
    "ms power bi": "Power BI",
    "tableau": "Tableau",
    "looker": "Looker",
    "looker studio": "Looker",
    "google data studio": "Looker",
    "qlik": "Qlik",
    "qlikview": "Qlik",
    "qlik sense": "Qlik",
    "r": "R",
    "r programming": "R",
    "sas": "SAS",
    "spss": "SPSS",
    "statistics": "Statistics",
    "statistical analysis": "Statistics",
    "a/b testing": "A/B Testing",
    "ab testing": "A/B Testing",
    "etl": "ETL",
    "elt": "ELT",
    "dbt": "dbt",
    "airflow": "Apache Airflow",
    "apache airflow": "Apache Airflow",
    "spark": "Apache Spark",
    "apache spark": "Apache Spark",
    "hadoop": "Hadoop",
    "snowflake": "Snowflake",
    "bigquery": "BigQuery",
    "redshift": "Amazon Redshift",
    "databricks": "Databricks",
    "aws": "AWS",
    "amazon web services": "AWS",
    "azure": "Azure",
    "microsoft azure": "Azure",
    "gcp": "GCP",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "docker": "Docker",
    "kubernetes": "Kubernetes",
    "k8s": "Kubernetes",
    "terraform": "Terraform",
    "git": "Git",
    "github": "Git",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "linux": "Linux",
    "java": "Java",
    "javascript": "JavaScript",
    "js": "JavaScript",
    "typescript": "TypeScript",
    "ts": "TypeScript",
    "react": "React",
    "reactjs": "React",
    "react.js": "React",
    "node.js": "Node.js",
    "nodejs": "Node.js",
    "next.js": "Next.js",
    "nextjs": "Next.js",
    "fastapi": "FastAPI",
    "django": "Django",
    "flask": "Flask",
    "spring boot": "Spring Boot",
    "c++": "C++",
    "c#": "C#",
    ".net": ".NET",
    "dotnet": ".NET",
    "go": "Go",
    "golang": "Go",
    "rust": "Rust",
    "scala": "Scala",
    "kafka": "Apache Kafka",
    "apache kafka": "Apache Kafka",
    "redis": "Redis",
    "mongodb": "MongoDB",
    "nosql": "NoSQL",
    "graphql": "GraphQL",
    "rest api": "REST APIs",
    "rest apis": "REST APIs",
    "restful": "REST APIs",
    "microservices": "Microservices",
    "machine learning": "Machine Learning",
    "ml": "Machine Learning",
    "ai": "AI",
    "deep learning": "Deep Learning",
    "nlp": "NLP",
    "natural language processing": "NLP",
    "llm": "LLMs",
    "llms": "LLMs",
    "generative ai": "Generative AI",
    "genai": "Generative AI",
    "langchain": "LangChain",
    "langgraph": "LangGraph",
    "data analysis": "Data Analysis",
    "data analytics": "Data Analysis",
    "data visualization": "Data Visualization",
    "data modeling": "Data Modeling",
    "data warehousing": "Data Warehousing",
    "jira": "Jira",
    "agile": "Agile",
    "scrum": "Scrum",
}

# Precompile safe boundary patterns for deterministic extraction from text
# Short ambiguous single tokens like "r" or "go" require stricter context
_STRICT_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"(?<![A-Za-z0-9_&])R(?:\s+(?:programming|language|studio)|(?=[,\s]*(?:,|/|;|\.|\band\b|\bor\b|$)))(?!\s*&)"
        ),
        "R",
    ),
    (
        re.compile(r"(?<![A-Za-z0-9_])(?:Golang|Go)(?=\s*(?:,|/|programming|language|developer))", re.IGNORECASE),
        "Go",
    ),
    (re.compile(r"(?<![A-Za-z0-9_])C\+\+(?![A-Za-z0-9_])", re.IGNORECASE), "C++"),
    (re.compile(r"(?<![A-Za-z0-9_])C#(?![A-Za-z0-9_])", re.IGNORECASE), "C#"),
    (re.compile(r"(?<![A-Za-z0-9_])\.NET(?![A-Za-z0-9_])", re.IGNORECASE), ".NET"),
    (re.compile(r"(?<![A-Za-z0-9_])CI\s*/?\s*CD(?![A-Za-z0-9_])", re.IGNORECASE), "CI/CD"),
    (re.compile(r"(?<![A-Za-z0-9_])A\s*/?\s*B\s+testing(?![A-Za-z0-9_])", re.IGNORECASE), "A/B Testing"),
    (re.compile(r"(?<![A-Za-z0-9_])ML(?![A-Za-z0-9_])", re.IGNORECASE), "Machine Learning"),
    (re.compile(r"(?<![A-Za-z0-9_])AI(?![A-Za-z0-9_])", re.IGNORECASE), "AI"),
]

_GENERAL_PATTERNS: list[tuple[re.Pattern[str], str]] = []
for _alias, _canon in SKILL_SYNONYMS.items():
    if _alias in {"r", "go", "c++", "c#", ".net", "ci/cd", "cicd", "a/b testing", "ab testing", "ml", "ai", "ts", "js"}:
        continue
    _pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(_alias)}(?![A-Za-z0-9_])", re.IGNORECASE)
    _GENERAL_PATTERNS.append((_pat, _canon))


def canonicalize_skill(skill: str) -> str:
    """Map a raw skill string to its canonical display name."""
    if not skill:
        return ""
    cleaned = re.sub(r"\s+", " ", str(skill).strip())
    low = cleaned.lower()
    if low in SKILL_SYNONYMS:
        return SKILL_SYNONYMS[low]
    return cleaned


def extract_skills_from_text(text: str, extra_skills: Iterable[str] | None = None) -> list[str]:
    """Extract canonicalized, deduplicated skills from a job posting's text & metadata."""
    found: set[str] = set()

    if text:
        for pat, canon in _GENERAL_PATTERNS:
            if pat.search(text):
                found.add(canon)
        for pat, canon in _STRICT_PATTERNS:
            if pat.search(text):
                found.add(canon)

    if extra_skills:
        for item in extra_skills:
            canon = canonicalize_skill(item)
            if canon:
                found.add(canon)

    return sorted(found)
