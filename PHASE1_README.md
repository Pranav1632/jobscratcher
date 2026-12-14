# Talent Market Scout Agent — Phase 1 Implementation Plan (Historical Design Notes)

> **Note:** This document preserves the initial Phase 1 design plan. For the current implemented architecture, model defaults, API endpoints, and setup instructions, see [README.md](README.md) and [ARCHITECTURE.md](ARCHITECTURE.md).

## Goal Description
Build a complete, end-to-end **Talent Market Scout Agent** in `d:/project/joveo` using **LangGraph**, **LangChain**, **Gemini (`gemini-3.5-flash-lite` primary + `gemini-3.8-flash` fallback + `gemini-embedding-001`)**, and the **OpenWebNinja JSearch API** (`https://api.openwebninja.com/jsearch/search`), supplemented by Adzuna and Tavily/Exa web benchmarks.

Phase 1 is engineered for **minimum token usage** and **high output quality** by keeping deterministic math, deduplication, and primary skill matching in Python/Pandas while reserving Gemini calls for intent parsing, `@tool` orchestration, compact batch extraction, and structured brief synthesis.

---

## OpenWebNinja JSearch API — Fit Assessment
- **Allowed by the assessment**: Page 4 of `Joveo_Talent_Agent_Assessment.pdf` states *"the Adzuna API (free key) is recommended; any public jobs API is fine. No scraping sites whose terms forbid it."* OpenWebNinja JSearch is a legitimate public API.
- **Great for North America & Global**: JSearch aggregates Google for Jobs (LinkedIn, Indeed, Glassdoor, ZipRecruiter) across `us`, `ca`, `in`, `gb`, etc., returning rich fields: `job_id`, `job_title`, `employer_name`, `job_city`, `job_state`, `job_country`, `job_description`, `job_min_salary`, `job_max_salary`, `job_salary_currency`, `job_salary_period`, `job_posted_at_datetime_utc`, `job_is_remote`, and `job_apply_link`.
- **Quota awareness**: Since OpenWebNinja's free tier has a limited monthly request quota, Phase 1 defaults to `num_pages=1` (10 postings/call) or `2` (20 postings/call) per title variant, with `MIN_POSTINGS_THRESHOLD=10` so we don't burn API quota unnecessarily during testing.

---

## Token & Quota Minimization Strategy (Phase 1)
1. **Configurable Phase 1 Limits (`.env`)**:
   - `JSEARCH_NUM_PAGES=1` (bumpable to `2`–`5` anytime)
   - `MIN_POSTINGS_THRESHOLD=10` (triggers `broaden_search` if `< 10` unique relevant postings)
   - `ANALYSIS_BATCH_SIZE=25` (splits into parallel `Send` batches; handles `>200` postings cleanly when scaled up)
2. **Compact Payloads to LLM**:
   - Strip bloated JSearch fields (`job_highlights`, long apply options, logos) immediately inside the `@tool`.
   - Truncate `job_description` to **400 characters** when sending batches to Gemini.
3. **Hybrid Skill Extraction (Python-first + LLM-assisted)**:
   - Python runs a curated canonical skill extractor first (`SQL`, `Python`, `PostgreSQL`, `Power BI`, `Excel`, `Tableau`, `AWS`, `Spark`, etc.).
   - Gemini batch analysis receives compact `(id, title, 400-char snippet)` items only to catch additional skills & filter irrelevant postings—saving ~80% of input tokens.
4. **Zero-Waste Structured Calls**:
   - `gemini-2.5-flash` with `temperature=0`, `with_structured_output(...)`, and `tenacity` backoff for `429` rate limits.

---

## Proposed Architecture

```mermaid
flowchart TD
    A["intake_request (Gemini)"] --> B{"request_clear?"}
    B -- "no (ambiguous)" --> C["clarify_user (interrupt)"]
    C -- "Command(resume=...)" --> D["plan_search (Gemini)"]
    B -- "yes (clear)" --> D["plan_search (Gemini)"]
    D --> E["fetch_postings (Gemini + @tool search_jobs_jsearch)"]
    E --> F["clean_and_dedupe (Python)"]
    F --> G{"enough_postings?"}
    G -- "too few & retries < 2" --> H["broaden_search (Gemini)"]
    H --> E
    G -- "enough or retries == 2" --> I["dispatch_batches (LangGraph Send API)"]
    I --> J["analyze_batch (parallel, compact snippets)"]
    J --> K["aggregate_metrics (Python + Pandas)"]
    K --> L["write_brief (Gemini + Pydantic MarketBrief)"]
    L --> M["Market Brief (JSON + Markdown)"]
```

---

## Proposed Changes

### 1. Project Setup & Configuration
#### [NEW] [requirements.txt](file:///d:/project/joveo/requirements.txt)
`langgraph`, `langchain`, `langchain-core`, `langchain-google-genai`, `pydantic>=2.0`, `pandas`, `httpx`, `python-dotenv`, `tenacity`, `pytest`

#### [NEW] [.env.example](file:///d:/project/joveo/.env.example)
```env
GOOGLE_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash
OPENWEBNINJA_API_KEY=your_openwebninja_api_key
JSEARCH_ENDPOINT=https://api.openwebninja.com/jsearch/search
JSEARCH_NUM_PAGES=1
MIN_POSTINGS_THRESHOLD=10
ANALYSIS_BATCH_SIZE=25
```

#### [NEW] [.gitignore](file:///d:/project/joveo/.gitignore)
Ignore `.env`, `.venv/`, `__pycache__/`, `.pytest_cache/`, `*.pdf`.

---

### 2. Core State & Pydantic Schemas
#### [NEW] [app/state.py](file:///d:/project/joveo/app/state.py)
Typed `AgentState(TypedDict)` with `operator.add` reducers for `raw_jobs`, `batch_extractions`, `api_errors`, and `assumptions`.

#### [NEW] [app/schemas/report.py](file:///d:/project/joveo/app/schemas/report.py)
Pydantic v2 `MarketBrief` with:
- `summary` (2–3 sentences)
- `insights` (`list[InsightItem]` with `finding`, `confidence: High|Medium|Low`, `posting_count`)
- `recommendations` (`suggested_title`, `salary_band`, `top_skills`)
- `hiring_outlook` (`status: Favourable|Competitive|Hard to fill`, `reason`)
- `run_notes` (`questions_and_answers`, `postings_fetched`, `postings_analysed`, `search_retries`, `assumptions`)
- `to_markdown()` method to render clean, client-ready Markdown.

---

### 3. Tools & Deterministic Data Layer
#### [NEW] [app/tools/jobs_api.py](file:///d:/project/joveo/app/tools/jobs_api.py)
- `@tool search_jobs_jsearch(query: str, country: str = "us", date_posted: str = "month", page: int = 1, num_pages: int = 1, remote_jobs_only: bool = False) -> dict`
- Calls OpenWebNinja JSearch (`x-api-key` header) using `httpx` + `tenacity` retries for timeouts / `429` / `5xx`; strips bloated fields before returning to the graph.

#### [NEW] [app/utils/deduplication.py](file:///d:/project/joveo/app/utils/deduplication.py)
- Deduplicates by `job_id` / `job_apply_link` and normalized `(job_title, employer_name, job_city, job_state)`.

#### [NEW] [app/utils/salary.py](file:///d:/project/joveo/app/utils/salary.py)
- Uses JSearch's `job_min_salary`, `job_max_salary`, `job_salary_currency`, `job_salary_period` (`YEAR`, `MONTH`, `HOUR`, `WEEK`) to normalize hourly (`* 2080`), weekly (`* 52`), monthly (`* 12`), and annual pay into a single currency/period (`USD/year` for US/CA, `INR LPA` for India), excluding missing salaries from median/Q1–Q3 stats.

#### [NEW] [app/utils/skills.py](file:///d:/project/joveo/app/utils/skills.py)
- Canonical skill synonym mapping (`Postgres`/`PostgreSQL`, `MS Excel`/`Excel`, `PowerBI`/`Power BI`, `ReactJS`/`React`, etc.) + per-posting unique counting.

---

### 4. LangGraph Nodes, Graph & CLI
#### [NEW] [app/nodes/intake.py](file:///d:/project/joveo/app/nodes/intake.py)
Parses user request into typed state and sets `is_clear` (clear for `"Data Analyst, Bangalore"` / `"Senior Backend Engineer, Austin TX"`; ambiguous for `"Engineer, Texas"`).

#### [NEW] [app/nodes/clarification.py](file:///d:/project/joveo/app/nodes/clarification.py)
Uses `interrupt()` to ask 1–3 targeted questions and resumes via `Command(resume=...)`.

#### [NEW] [app/nodes/planning.py](file:///d:/project/joveo/app/nodes/planning.py)
Creates initial search plan (title variants, country code, `date_posted`, `query` strings) and handles `broaden_search` (up to 2 retries).

#### [NEW] [app/nodes/fetching.py](file:///d:/project/joveo/app/nodes/fetching.py)
Binds `search_jobs_jsearch` to Gemini (`llm.bind_tools([search_jobs_jsearch])`) so the model decides tool calls, then executes them cleanly.

#### [NEW] [app/nodes/cleaning.py](file:///d:/project/joveo/app/nodes/cleaning.py)
Runs deduplication and salary normalization.

#### [NEW] [app/nodes/analysis.py](file:///d:/project/joveo/app/nodes/analysis.py)
Uses LangGraph `Send` API to fan out compact posting batches, merges extracted skills/relevance, and computes deterministic Pandas metrics + confidence tags.

#### [NEW] [app/nodes/reporting.py](file:///d:/project/joveo/app/nodes/reporting.py)
Produces validated `MarketBrief` JSON + Markdown via `with_structured_output(MarketBrief)` with retry fallback.

#### [NEW] [app/graph.py](file:///d:/project/joveo/app/graph.py) & [app/main.py](file:///d:/project/joveo/app/main.py)
Compiles `StateGraph` with `MemorySaver` checkpointer and provides an interactive CLI that handles `interrupt()`/`Command(resume=...)` and writes JSON + Markdown to `samples/`.

---

## Verification Plan

### Automated Tests (`pytest tests/ -v`)
- `tests/test_utils.py`: salary normalization (`HOUR`/`MONTH`/`YEAR`/missing), skill canonicalization, deduplication.
- `tests/test_graph.py`: mocked Gemini + mocked JSearch `@tool` verifying:
  - Clear request skips pause.
  - Ambiguous request pauses with `interrupt()` and resumes with `Command(resume=...)`.
  - Broadening retries cap at 2.
  - Multi-batch `Send` fan-out handles >200 postings.

### Manual Verification (Live Gemini + OpenWebNinja JSearch)
1. Run `python -m app.main "Data Analyst, Bangalore"` (clear request -> `samples/clear_request.*`).
2. Run `python -m app.main "Engineer, Texas"` (ambiguous US request -> pauses, resumes on `"Software Engineer, Austin TX"` -> `samples/ambiguous_request.*`).
