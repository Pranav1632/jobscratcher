# Talent Market Scout Agent

An end-to-end, human-in-the-loop (HITL) AI recruiting research agent built with **LangGraph**, **LangChain**, **Google Gemini**, **FastAPI**, **SQLite**, and **Next.js 15**. Given a natural-language hiring request (such as *"Data Analyst, Bangalore"* or an ambiguous *"Engineer, Texas"*), it clarifies intent when needed, plans and executes multi-source job & native ATS searches, cleans and normalizes noisy posting data deterministically, and produces an evidence-backed **Talent Market Brief** in **JSON**, **Markdown**, and **CSV**, complete with interactive charts, a hiring company directory, a side-by-side market comparison view, and a per-run token/cost meter.

> **Additional Documentation:**
> - **Standalone UML Reference:** [ARCHITECTURE.md](ARCHITECTURE.md)
> - **1-Page Architectural Reflection & Failure Modes:** [WRITEUP.md](WRITEUP.md)
> - **Phase 1 Token/Quota Minimization Notes:** [PHASE1_README.md](PHASE1_README.md)

---

## 1. The Problem: What We Are Solving

Every recruiting campaign at a talent platform or staffing firm starts with a client asking their Customer Success Manager (CSM) four foundational questions:
1. **How competitive is this role in this target market?** (Demand volume, posting freshness, and who else is hiring)
2. **What should we pay?** (Median and interquartile salary band in a consistent currency and annual period)
3. **Which skills should the job description lead with?** (Canonicalized technical skills ranked by real posting share)
4. **How hard will the role be to fill, and why?** (Actionable hiring outlook backed by traceable postings)

Today, answering these questions manually creates four recurring operational problems:
- **Hours of manual research per role:** CSMs must search multiple job boards, inspect dozens of listings, normalize hourly/monthly/annual pay across currencies, and reconcile duplicate reposts by hand.
- **Noisy, inconsistent aggregator data:** Job APIs return duplicate postings across boards, tracking-parameter URL variants, anonymized employers (*"Confidential Company"*, *"Important Company of the Sector"*), mixed pay units (`$55/hr`, `₹12 LPA`, `300/day`), and seniority outliers.
- **Unreliable LLM-invented numbers:** Asking an LLM to "summarize the job market" directly from raw text leads to hallucinated salary medians, fabricated skill counts, and miscalculated percentages that cannot be audited back to real postings.
- **Vague inputs & blind API spend:** Broad requests like *"Engineer, Texas"* waste API quota on irrelevant searches unless an agent pauses to clarify—or, conversely, overly chatty agents stall when a recruiter just wants an immediate full scan across all sources.

---

## 2. The Solution: What We Built

The **Talent Market Scout Agent** is an automated, auditable market-intelligence system designed around a **Three-Layer Separation Architecture**:

1. **Agent Intelligence Layer (`LangGraph` + `Google Gemini`):** Orchestrates natural-language intake, ambiguity detection, dual Human-in-the-Loop (`interrupt()` / `Command(resume=...)`) pauses, query expansion, optional broadening retries (capped at 2), parallel batch extraction (`Send`), and grounded narrative synthesis.
2. **Deterministic Data Intelligence Layer (`Python` + `Pandas` + `RapidFuzz` + `scikit-learn`):** Computes every number—multi-stage deduplication, currency/period salary normalization, canonical skill frequency, Pandas Q1/Median/Q3 quantiles, employer concentration, posting recency, semantic title clusters, and Knowledge Graph relationships—in deterministic Python so the LLM never invents statistics.
3. **Presentation, Persistence & Telemetry Layer (`FastAPI` + `SQLite` + `Next.js 15`):** Provides durable SQLite checkpointing & cross-run memory, a 24h TTL SQLite Jobs API response cache, per-run token/API/cost metering, Server-Sent Events (SSE) live tracing with collapsible REQ/RES I/O, graphical analytics, a searchable **Hiring Companies Directory**, **Side-by-Side Role Comparison**, and **JSON / Markdown / CSV** exports.

---

## 3. How We Solve It: End-to-End Methodology

### A. Smart Intake, Word-Boundary Geography & Ambiguity Guardrails
- `intake_request` extracts `role`, `location`, `country`, `currency`, `experience`, `work_mode`, and `date_range_days` using Gemini structured output (`IntakeResult`), backed by a deterministic regex/fuzzy typo fallback.
- **Word-Boundary Country & Currency Resolution:** Prevents substring traps (e.g., `"Indiana"` matching `"india"`, `"Sukkur"` matching `"uk"`, `"Belarus"` matching `"us"`) and supports global hubs (India/INR, US/USD, UK/GBP, Canada/CAD, Germany/EUR, Ireland/EUR, Singapore/SGD, UAE/AED, Australia/AUD).
- **Intent-Slot Deduplicated Clarification:** `_ambiguity_guard_questions` checks role specificity, city vs. whole-state/country breadth, and optional `strict_clarify` mode (`work_mode` / `experience`), deduplicating LLM + guard questions by intent slot (capped at 1–3 questions).

### B. Dual Human-in-the-Loop (HITL) Gates & One-Click Full Auto-Fetch
- **HITL Stop #1 (`clarify_user`):** Pauses via LangGraph `interrupt()` when a request is ambiguous (`"Engineer, Texas"`), preserving exact thread state under `thread_id`. Resumes via `Command(resume=...)`, safely handling both specific answers and vague replies (`"whatever"`, `"skip"`).
- **HITL Stop #2 (`approve_plan`):** Optional review gate before external API calls so recruiters can inspect or customize `primary_query` and `alternative_queries`.
- **One-Click Full Auto-Fetch (`full_search=True`):** A dedicated **Full Auto-Fetch (No Pause)** button in the UI bypasses both HITL pauses, enables startup ATS boards and multi-source fetching, boosts JSearch page depth, and completes an exhaustive market scan without halting.

### C. Multi-Source Job Acquisition, Native ATS Connectors & SQLite Cache
- **Primary (`@tool search_jobs_jsearch`):** OpenWebNinja JSearch bound to Gemini via `bind_tools(...)` (with deterministic fallback if tool binding fails).
- **Co-Primary / Supplementation (`@tool search_adzuna_jobs`):** Automatically supplements JSearch whenever retrieved postings are below target (or when `full_search=True`) and Adzuna credentials are configured.
- **Native Public ATS Connectors (`@tool search_ats_jobs` in `app/tools/ats_connectors.py`):** Queries **Greenhouse**, **Lever**, and **Ashby** public JSON job boards in parallel, filters for role/location relevance, normalizes salary/metadata, and injects structured startup postings directly into `unique_jobs` (not just web snippets).
- **External Enrichment (`@tool search_market_benchmarks`):** Queries **Tavily** (primary) or **Exa** (fallback) for directional salary benchmarks when postings omit compensation, plus startup board snippets (`Low` confidence).
- **SQLite API Response Cache (`app/cache.py`):** Keys JSearch, Adzuna, ATS, and web benchmark responses by SHA-256 of `(provider, params)` with a configurable 24h TTL (`JOBS_CACHE_TTL_SECONDS=86400`). Error responses are never cached.

### D. Deterministic Cleaning, Parallel `Send` Analysis & Grounding
- **4-Stage Deduplication (`app/utils/deduplication.py`):**
  1. Exact `job_id`
  2. Canonicalized apply URL (stripping `utm_*` and tracking parameters)
  3. Normalized `(title, employer, city, state)` fingerprint
  4. RapidFuzz `fuzz.ratio` fuzzy title match (threshold `>= 88`) while preserving seniority distinctions (`Junior` ≠ `Senior`).
- **Compensation Normalization (`app/utils/salary.py`):** Annualizes hourly (`×2080`), daily (`×260`), weekly (`×52`), and monthly (`×12`) pay into the target currency, parses asymmetric ranges (`"$50k - 80k"`), guards against USD figures misinterpreted in Indian JDs, and rejects implausible outliers.
- **Parallel Batch Analysis (`Send` API):** `route_volume_or_dispatch` broadens search up to `MAX_BROADEN_RETRIES=2` if `unique_jobs < target_postings`, or fans out slices (`ANALYSIS_BATCH_SIZE=25`) in parallel to `analyze_batch` workers (tested at 220+ postings). Each worker combines boundary-safe deterministic skill matching (`app/utils/skills.py`—merging aliases like `Postgres` → `PostgreSQL`, `PowerBI` → `Power BI`, and blocking false positives like `R` inside `R&D`/`R&R`) with 400-character Gemini snippet extraction and seniority mismatch filtering.
- **Pandas Aggregation & Strict Grounding (`app/nodes/analysis.py`, `app/nodes/reporting.py`, `app/schemas/report.py`):** Computes median, Q1, Q3, min, max, disclosure rate, recency buckets (`24h`, `7d`, `30d`, `older`), `company_directory` (up to 30 verified employers), `source_breakdown`, semantic title clusters (`gemini-embedding-001` or `scikit-learn` TF-IDF fallback), Knowledge Graph nodes/edges, and up to 50 `evidence_postings`. A Pydantic `@model_validator` clamps every LLM-authored `InsightItem.posting_count` to `postings_analysed` and enforces deterministic confidence tags:
  - **High Confidence:** `total >= 10`, `count >= max(5, 35% of total)`, `share >= 35%`
  - **Medium Confidence:** `total >= 5`, `count >= max(3, 15% of total)`
  - **Low Confidence:** Smaller samples or external web benchmarks

### E. Durable Persistence, Resilience & Cost Telemetry
- **SQLite / Postgres / Memory Persistence (`app/persistence.py`):** `SqliteCheckpointSaver` and `SqliteStore` persist paused HITL threads, cross-run recruiter preferences, and `run_archive` brief history across server restarts (`CHECKPOINT_BACKEND=sqlite`).
- **Multi-Layer Failover (`app/llm.py`):** `tenacity` retries transient HTTP `429`/`500`/`503`/timeout errors and automatically fails over from `GEMINI_MODEL` (`gemini-3.5-flash-lite`) to `GEMINI_FALLBACK_MODEL` (`gemini-3.8-flash`) and `GOOGLE_API_KEY_FALLBACK`, before gracefully degrading to deterministic Python parsers if all LLMs fail.
- **Per-Run Token & Cost Meter (`app/telemetry.py`):** Tracks exact `usage_metadata` tokens (or character estimates for mocked LLMs), external API call counts, SQLite cache hits, and estimated USD cost in `RunNotes.cost_metrics`.

---

## 4. Complete Technology Stack

| Layer | Technologies & Libraries | Role in System |
|---|---|---|
| **Agent Orchestration** | Python 3.13 / 3.12, `langgraph>=1.0.0`, `langchain>=1.0.0`, `langchain-core>=1.0.0` | Explicit `StateGraph`, typed `AgentState`, 3 conditional edges, `interrupt()` / `Command(resume=...)`, `Send` parallel map-reduce |
| **LLMs & Embeddings** | `langchain-google-genai>=2.0.0` (`gemini-3.5-flash-lite`, `gemini-3.8-flash` fallback, `models/gemini-embedding-001`) | Structured Pydantic extraction, `@tool` argument binding, brief narrative synthesis, semantic title embeddings |
| **Persistence & Caching** | Python `sqlite3` (WAL mode), custom `SqliteCheckpointSaver`, `SqliteStore`, `JobsResponseCache`, optional `PostgresSaver` | Durable HITL thread checkpoints, cross-run recruiter preferences, archived brief history, 24h TTL API response cache |
| **Data Science & Cleaning** | `pandas>=2.0.0`, `pydantic>=2.0.0`, `rapidfuzz>=3.9.0`, `scikit-learn>=1.5.0` | IQR/median compensation stats, schema validation & grounding, fuzzy title deduplication, TF-IDF cosine fallback clustering |
| **Resilience & HTTP** | `tenacity>=9.0.0`, `httpx>=0.27.0`, `python-dotenv>=1.0.0` | Exponential backoff retries on `429`/`5xx`, sync HTTP clients for JSearch/Adzuna/ATS/Tavily/Exa, secret redaction |
| **Backend API** | `fastapi>=0.115.0`, `uvicorn>=0.32.0` | REST & Server-Sent Events (SSE) streaming, optional `API_AUTH_TOKEN` bearer auth, `/health/deep`, `/api/history` |
| **External Job & Market APIs** | OpenWebNinja JSearch, Adzuna Jobs API, Greenhouse/Lever/Ashby public JSON APIs, Tavily Search, Exa Search | Global job listings, structured startup ATS postings, and web salary/market benchmarks |
| **Frontend Dashboard** | Next.js 15 (App Router), React 19, TypeScript, Tailwind CSS v4 | Catch-all streaming API proxy, live REQ/RES trace console, SVG charts, Knowledge Graph, Company Directory, Market Comparison, CSV/MD/JSON export |
| **Testing, CI & Deploy** | `pytest>=8.0.0`, `tsc --noEmit`, `pnpm build`, GitHub Actions, Docker, Render, Vercel | 58 mocked unit & integration tests, CI workflow (`.github/workflows/ci.yml`), container & cloud deployment blueprints |

---

## 5. Full UML Architecture & Textual Structure

This section contains both visual **Mermaid UML** diagrams and **full-text UML specifications** so the entire system design is readable in any environment.

### 5.1 Component & Deployment UML Architecture

```mermaid
flowchart TB
    subgraph Client["Client Tier (Browser)"]
        UI["ScoutClient (Next.js Client UI + Full Auto-Fetch)"]
        Charts["AnalyticsCharts (Salary, Recency, Skills, Disclosure Gauge, Company Share, Source Mix)"]
        KG["KnowledgeGraph (Interactive SVG)"]
        BriefView["MarketBriefView (Company Directory + MD/JSON/CSV Export)"]
        Compare["CompareBriefsView (Side-by-Side Benchmark + CSV)"]
    end

    subgraph WebServer["Frontend Proxy Tier (Next.js 15 App Router - :3000)"]
        Proxy["API Catch-All Proxy (/api/[...path]/route.ts — GET/POST/DELETE/PUT/PATCH)"]
    end

    subgraph APIServer["Backend API Tier (FastAPI + Uvicorn - :8000)"]
        FastAPI["REST & SSE Endpoints (/api/runs, /stream, /resume, /history, /preferences, /health/deep)"]
        Tracer["Custom Stream Writer (app/tracing.py)"]
        Meter["Per-Run Token & Cost Meter (app/telemetry.py)"]
    end

    subgraph Orchestrator["Agent Orchestration Tier (LangGraph StateGraph)"]
        Saver["SqliteCheckpointSaver / MemorySaver / PostgresSaver"]
        Store["SqliteStore / InMemoryStore (Prefs + Run Archive)"]
        Graph["Compiled StateGraph (app/graph.py)"]
        LLMLayer["Resilient LLM Router (app/llm.py: Retry + Model/Key Failover)"]
    end

    subgraph DataLayer["Deterministic Data & Cache Tier (Python + Pandas + SQLite)"]
        Cache["JobsResponseCache (SQLite 24h TTL)"]
        Dedupe["deduplication.py (ID/URL/Fingerprint/RapidFuzz)"]
        Salary["salary.py (Multi-Period + FX Normalization)"]
        Skills["skills.py (Boundary-Safe Canonical Mapping)"]
        Embed["embeddings.py (Gemini Embeddings -> TF-IDF Fallback)"]
        KGEngine["knowledge_graph.py (Role-Title-Employer-Skill)"]
    end

    subgraph External["External APIs & Public ATS Boards"]
        Gemini["Google Gemini (3.5-flash-lite / 3.8-flash / embedding-001)"]
        JSearch["OpenWebNinja JSearch API"]
        Adzuna["Adzuna Jobs API (Co-Primary / Fallback)"]
        ATS["Native ATS JSON (Greenhouse, Lever, Ashby)"]
        WebBench["Tavily & Exa Search (Benchmarks + Startup Snippets)"]
    end

    UI -->|POST /api/runs/stream| Proxy
    Proxy -->|HTTP / SSE Passthrough| FastAPI
    FastAPI -->|stream_mode: updates + custom| Graph
    Graph <-->|Persist & Resume Interrupt State| Saver
    Graph <-->|Load/Save Prefs & Archived Briefs| Store
    Tracer -->|Emit Trace & I/O Events| FastAPI
    Meter -->|Track Tokens, API Calls & Cost| Graph
    Graph --> LLMLayer
    LLMLayer -->|Primary + Fallback Keys/Models| Gemini
    Graph -->|@tool search_jobs_jsearch| Cache
    Graph -->|@tool search_adzuna_jobs| Cache
    Graph -->|@tool search_ats_jobs| Cache
    Graph -->|@tool search_market_benchmarks| Cache
    Cache -.->|Cache Miss| JSearch
    Cache -.->|Cache Miss| Adzuna
    Cache -.->|Cache Miss| ATS
    Cache -.->|Cache Miss| WebBench
    Graph --> Dedupe
    Graph --> Salary
    Graph --> Skills
    Graph --> Embed
    Embed -->|Optional Remote Vectors| Gemini
    Graph --> KGEngine
    BriefView --> Charts
    BriefView --> KG
    UI --> Compare
```

#### Full-Text Component & Tier Specification
```text
[1. Client Tier (Browser - React 19 / Next.js 15)]
  ├── ScoutClient.tsx          : Prompt bar, "Run Scout Agent" vs "Full Auto-Fetch (No Pause)",
  │                              HITL Stop #1/#2 cards, collapsible REQ/RES SSE trace console,
  │                              Remembered Preferences bar, Archived Briefs quick-load & Compare toggle.
  ├── MarketBriefView.tsx      : KPI cards, Pay/Skill/Employer/Source charts, Knowledge Graph,
  │                              Searchable Hiring Companies Directory, Expandable Evidence Postings,
  │                              Run Notes + Telemetry/Cost Meter, Copy MD / Download .md .json .csv.
  ├── AnalyticsCharts.tsx      : LangGraphPipeline, SalaryRangeChart, RecencyChart, SkillsBarChart,
  │                              ConfidenceAndDisclosureChart, EmployerShareChart, SourceMixChart, TitleClustersCard.
  ├── KnowledgeGraph.tsx       : Interactive accessible SVG Role–Title–Employer–Skill graph.
  └── CompareBriefsView.tsx    : Side-by-side Brief A vs Brief B KPI table, shared/delta skill bars, CSV export.
         │
         ▼  (HTTP / SSE over /api/*)
[2. Frontend Reverse Proxy Tier (Next.js App Router)]
  └── /api/[...path]/route.ts  : Unbuffered streaming proxy (GET, POST, DELETE, PUT, PATCH)
                                 injecting optional BACKEND_API_TOKEN -> Authorization: Bearer.
         │
         ▼  (HTTP / SSE -> 127.0.0.1:8000 or NEXT_PUBLIC_API_URL)
[3. Backend API & Observability Tier (FastAPI + Uvicorn)]
  ├── app/api.py               : Endpoints (/health, /health/deep, /api/preferences, /api/history,
  │                              /api/runs, /api/runs/stream, /api/runs/{id}, /resume, /resume/stream).
  ├── app/tracing.py           : LangGraph custom stream writer bridge (safe no-op in CLI/tests).
  └── app/telemetry.py         : Thread-safe RunAccumulator keyed by thread_id (tokens, cost, API/cache counts).
         │
         ▼
[4. Agent Orchestration Tier (LangGraph StateGraph)]
  ├── app/graph.py             : Compiled StateGraph with 10 nodes, 3 conditional edges, Send fan-out.
  ├── app/persistence.py       : CHECKPOINT_BACKEND router -> SqliteCheckpointSaver/SqliteStore (.data/scout.db),
  │                              MemorySaver/InMemoryStore, or PostgresSaver/PostgresStore.
  └── app/llm.py               : tenacity retries + GEMINI_FALLBACK_MODEL + GOOGLE_API_KEY_FALLBACK + usage capture.
         │
         ▼
[5. Deterministic Data, Cache & External Tool Tier]
  ├── app/cache.py             : SQLite api_cache (SHA-256 key, 24h TTL, skips errors).
  ├── app/tools/jobs_api.py    : @tool search_jobs_jsearch, search_adzuna_jobs, search_ats_jobs, search_market_benchmarks.
  ├── app/tools/ats_connectors.py : Parallel Greenhouse / Lever / Ashby public JSON connectors.
  └── app/utils/*              : deduplication.py, salary.py, skills.py, embeddings.py, knowledge_graph.py.
```

---

### 5.2 Behavioral State Machine UML (LangGraph Workflow)

```mermaid
stateDiagram-v2
    [*] --> intake_request: Submit HiringRequest

    state "route_clarity (Gate 1)" as RouteClarity <<choice>>
    intake_request --> RouteClarity

    RouteClarity --> clarify_user: "is_clear == False AND full_search == False"
    RouteClarity --> plan_search: "is_clear == True OR full_search == True"

    clarify_user --> clarify_user: "interrupt() pauses thread; waits for Command(resume=...)"
    clarify_user --> plan_search: "Merge answers + re-validate -> clear"

    state "route_after_plan (Gate 2)" as RoutePlan <<choice>>
    plan_search --> RoutePlan

    RoutePlan --> approve_plan: "require_plan_approval == True AND full_search == False"
    RoutePlan --> fetch_postings: "Else proceed directly"

    approve_plan --> approve_plan: "interrupt() shows SearchPlan; waits for approve/edit"
    approve_plan --> fetch_postings: "Apply approved or edited queries"

    fetch_postings --> clean_and_dedupe: "JSearch + Adzuna + ATS + Web Benchmarks"

    state "route_volume_or_dispatch (Gate 3)" as RouteVol <<choice>>
    clean_and_dedupe --> RouteVol

    RouteVol --> broaden_search: "len(unique_jobs) < target_postings AND retry_count < 2"
    broaden_search --> fetch_postings: "Untried broader queries + date_posted='all'"

    RouteVol --> analyze_batch: "Enough jobs OR retry_count >= 2 (Send batch_size=25)"
    RouteVol --> aggregate_metrics: "len(unique_jobs) == 0 (Zero-posting graceful path)"

    analyze_batch --> aggregate_metrics: "Reduce parallel BatchAnalysisResult slices"
    aggregate_metrics --> write_brief: "Pandas stats + Company Directory + Skills + Embeddings + KG"
    write_brief --> [*]: "Persist RunArchive + Return MarketBrief (JSON + MD)"
```

#### Full-Text State Machine Transitions & Guard Rules
```text
START ──► [Node: intake_request]
  │         Parses raw_request via Gemini (or heuristic fallback). Loads Store prefs for user_id.
  │         Applies word-boundary country/currency lookup + ambiguity guardrails.
  │         If full_search=True: defaults broad terms, sets include_startups=True, forces is_clear=True.
  ▼
[Conditional Edge 1: route_clarity(state)]
  ├── IF state["is_clear"] == False ──► [Node: clarify_user]
  │                                       Calls interrupt({"type": "clarify", "questions": [...]})
  │                                       Resumes via Command(resume=answer), merges fields, logs Q&A.
  │                                       ──► [Node: plan_search]
  └── IF state["is_clear"] == True  ──► [Node: plan_search]

[Node: plan_search]
  │         Generates SearchPlan (1 primary + up to 2 alternative queries, startup variant if enabled).
  │         Sets target_postings (>=20 when full_search=True, else >=MIN_POSTINGS_THRESHOLD).
  ▼
[Conditional Edge 2: route_after_plan(state)]
  ├── IF state["full_search"] == True                         ──► [Node: fetch_postings]
  ├── IF require_plan_approval == True AND not plan_approved  ──► [Node: approve_plan]
  │                                                                 Calls interrupt({"type": "approve_plan", ...})
  │                                                                 Resumes with approved/edited queries ──► [Node: fetch_postings]
  └── ELSE                                                    ──► [Node: fetch_postings]

[Node: fetch_postings] ──► [Node: clean_and_dedupe]
  │         fetch_postings: binds search_jobs_jsearch to Gemini; checks SQLite cache;
  │           supplements with Adzuna if below target (or full_search);
  │           queries Greenhouse/Lever/Ashby ATS boards when include_startups/full_search;
  │           queries Tavily/Exa benchmarks if salary missing or startup enrichment requested.
  │         clean_and_dedupe: 4-stage dedupe + annualized salary normalization.
  ▼
[Conditional Edge 3: route_volume_or_dispatch(state)]
  ├── IF len(unique_jobs) < target_postings AND retry_count < MAX_BROADEN_RETRIES (2):
  │       ──► [Node: broaden_search] (increments retry_count, forces date_posted='all') ──► [Node: fetch_postings]
  ├── ELSE IF len(unique_jobs) == 0:
  │       ──► [Node: aggregate_metrics] (produces safe zero-posting brief + data_quality_note)
  └── ELSE:
          ──► Parallel Send("analyze_batch", slice_0..slice_k) [ANALYSIS_BATCH_SIZE=25]
                ──► [Node: aggregate_metrics] ──► [Node: write_brief] ──► END
```

---

### 5.3 End-to-End Sequence UML

```mermaid
sequenceDiagram
    actor User as Recruiter (Browser)
    participant UI as ScoutClient (Next.js)
    participant Proxy as Next.js /api Proxy
    participant API as FastAPI SSE Server
    participant LG as LangGraph + SQLiteSaver/Store
    participant LLM as Gemini Router (3.5 / 3.8)
    participant Cache as SQLite Jobs Cache
    participant Tools as JSearch / Adzuna / ATS / Web

    User->>UI: Click "Run Scout Agent" or "Full Auto-Fetch (No Pause)"
    UI->>Proxy: POST /api/runs/stream
    Proxy->>API: Stream request (no-store)
    API->>API: reset_run_telemetry(thread_id)
    API->>LG: graph.stream(initial_state, thread_id, user_id)

    LG->>LLM: intake_request -> IntakeResult (+ usage_metadata)
    alt Primary LLM returns 429/503
        LLM-->>LLM: tenacity backoff -> fallback model / key
    end
    LG-->>API: SSE trace (REQ/RES) + node update

    opt HITL Stop #1 (when is_clear == False and full_search == False)
        LG-->>API: SSE paused (pause_type="clarify", questions)
        API-->>UI: Render Clarification card
        User->>UI: Submit answer
        UI->>API: POST /api/runs/{thread_id}/resume/stream
        API->>LG: Command(resume=answer, user_id=saved_uid)
    end

    LG->>LLM: plan_search -> SearchPlan
    opt HITL Stop #2 (require_plan_approval == True and full_search == False)
        LG-->>API: SSE paused (pause_type="approve_plan", search_plan)
        API-->>UI: Render Editable Query Plan card
        User->>UI: Approve or edit queries
        UI->>API: POST /api/runs/{thread_id}/resume/stream
        API->>LG: Command(resume=plan_override, user_id=saved_uid)
    end

    LG->>LLM: fetch_postings -> bind_tools([search_jobs_jsearch])
    LG->>Cache: Check JSearch / Adzuna / ATS / Benchmark cache
    alt Cache Miss
        Cache->>Tools: Execute HTTP requests (JSearch, Adzuna, Greenhouse/Lever/Ashby, Tavily/Exa)
        Tools-->>Cache: Normalized job payloads (cached 24h TTL)
    end
    Cache-->>LG: Structured jobs + cache/API telemetry

    LG->>LG: clean_and_dedupe (4-stage dedupe + FX/period salary normalization)
    par LangGraph Send API Batches
        LG->>LLM: analyze_batch (400-char snippets + experience guard)
    end
    LG->>LG: aggregate_metrics (Pandas stats, Company Directory, Source Mix, Embeddings, KG)
    LG->>LLM: write_brief -> BriefNarrative + @model_validator grounding
    LG->>LG: Save preferences & run_archive to Store
    LG-->>API: SSE completed (brief_json + brief_markdown)
    API-->>UI: Render Brief, Charts, Company Directory, KG & Cost Meter
```

#### Full-Text Sequence Trace
```text
1. Client Action: Recruiter submits prompt via "Run Scout Agent" (respects HITL flags) OR "Full Auto-Fetch (No Pause)" (full_search=True).
2. Proxy -> API: Next.js /api/[...path] streams POST /api/runs/stream to FastAPI; FastAPI allocates thread_id, resets RunTelemetry, invokes graph.stream(..., stream_mode=["updates", "custom"]).
3. Intake & HITL #1: intake_request loads Store preferences, calls Gemini (with failover + token metering), runs ambiguity guards. If paused, SSE emits event="paused"; client resumes via POST /api/runs/{thread_id}/resume/stream keeping saved user_id.
4. Planning & HITL #2: plan_search creates query variants (plus startup query). If require_plan_approval=True (and not full_search), emits approve_plan pause; client submits edited/approved queries.
5. Multi-Source Fetch & Cache: fetch_postings binds search_jobs_jsearch, checks SQLite cache (24h TTL), calls JSearch (2 pages if full_search), supplements with Adzuna if needed, queries Greenhouse/Lever/Ashby boards (if startups/full_search), and fetches Tavily/Exa benchmarks if pay is undisclosed.
6. Clean & Dedupe: Removes duplicates by ID, URL, exact fingerprint, and RapidFuzz; normalizes all salaries to annual target currency.
7. Broaden or Send Fan-Out: If below target_postings and retries < 2, loops through broaden_search; otherwise dispatches parallel analyze_batch tasks via Send.
8. Aggregate & Synthesize: Pandas computes median/Q1/Q3/min/max, skill counts/shares, company_directory (up to 30 companies), source_breakdown, embeddings/TF-IDF title clusters, Knowledge Graph, and up to 50 evidence postings. write_brief synthesizes narrative, runs Pydantic count/confidence validator, attaches RunCostMetrics, persists preferences + run_archive, and streams event="completed".
```

---

### 5.4 Data Model & Schema UML (`AgentState` + Pydantic Brief)

```mermaid
classDiagram
    class AgentState {
        +str raw_request
        +str user_id
        +str role
        +str location
        +str country
        +str? experience
        +str? work_mode
        +str currency
        +int date_range_days
        +dict remembered_preferences
        +bool is_clear
        +str clarity_reason
        +list~str~ clarifying_questions
        +list~dict~ qa_history
        +bool strict_clarify
        +bool require_plan_approval
        +bool include_startups
        +bool full_search
        +bool plan_approved
        +dict search_plan
        +list~str~ tried_queries
        +int retry_count
        +int target_postings
        +list~dict~ raw_jobs
        +list~dict~ unique_jobs
        +list~dict~ normalized_salaries
        +list~dict~ web_benchmarks
        +list~str~ api_errors
        +list~dict~ batch_extractions
        +dict aggregated_metrics
        +list~str~ assumptions
        +dict brief_json
        +str brief_markdown
    }

    class MarketBrief {
        +str role
        +str location
        +str generated_at_utc
        +str? data_quality_note
        +str summary
        +list~InsightItem~ insights
        +CompensationSummary compensation
        +list~SkillDemandItem~ top_skills
        +list~dict~ top_employers
        +list~CompanyDirectoryItem~ company_directory
        +dict~str,int~ source_breakdown
        +dict~str,int~ recency
        +list~dict~ title_clusters
        +str semantic_method
        +dict knowledge_graph
        +list~dict~ web_benchmarks
        +list~PostingEvidence~ evidence_postings
        +Recommendations recommendations
        +HiringOutlook hiring_outlook
        +RunNotes run_notes
        +to_markdown() str
    }

    class CompanyDirectoryItem {
        +str name
        +int count
        +float share_pct
        +int remote_count
        +int disclosed_salary_count
        +list~str~ sample_titles
        +str sample_apply_url
        +list~str~ sources
    }

    class PostingEvidence {
        +str job_id
        +str job_title
        +str employer_name
        +str location
        +str apply_url
        +str? posted_at
        +float? annual_salary_midpoint
        +list~str~ skills
    }

    class RunNotes {
        +list~dict~ questions_and_answers
        +int postings_fetched
        +int postings_analysed
        +int search_retries
        +list~str~ assumptions
        +list~str~ errors_encountered
        +RunCostMetrics cost_metrics
    }

    class RunCostMetrics {
        +int llm_calls
        +int input_tokens
        +int output_tokens
        +int total_tokens
        +float estimated_cost_usd
        +dict~str,int~ external_api_calls
        +int cache_hits
        +str token_tracking_mode
    }

    AgentState ..> MarketBrief : produces
    MarketBrief *-- CompanyDirectoryItem
    MarketBrief *-- PostingEvidence
    MarketBrief *-- RunNotes
    RunNotes *-- RunCostMetrics
```

#### Full-Text State & Schema Reference
- **`AgentState` (`app/state.py`):**
  - *Inputs & Preferences:* `raw_request`, `user_id`, `role`, `location`, `country` (ISO alpha-2), `experience`, `work_mode` (`remote`/`onsite`/`hybrid`), `currency`, `date_range_days`, `remembered_preferences`.
  - *HITL & Mode Controls:* `is_clear`, `clarity_reason`, `clarifying_questions`, `qa_history`, `strict_clarify`, `require_plan_approval`, `include_startups`, `full_search`, `plan_approved`.
  - *Search & Retries:* `search_plan`, `tried_queries` (`_merge_unique_strs` reducer), `retry_count`, `target_postings`.
  - *Fetching & Cleaning:* `raw_jobs` (`operator.add`), `unique_jobs`, `normalized_salaries`, `web_benchmarks` (`operator.add`), `api_errors` (`_merge_unique_strs`).
  - *Analysis & Output:* `batch_extractions` (`operator.add`), `aggregated_metrics`, `assumptions` (`_merge_unique_strs`), `brief_json`, `brief_markdown`.
- **Internal LLM Schemas (`app/schemas/pipeline.py`):** `IntakeResult`, `SearchPlan`, `PostingSkillExtraction`, `BatchAnalysisResult`, `BriefNarrative`.
- **Public Output Schema (`app/schemas/report.py`):** `MarketBrief` containing `InsightItem`, `CompensationSummary`, `SkillDemandItem`, `CompanyDirectoryItem`, `PostingEvidence`, `Recommendations`, `HiringOutlook`, `RunNotes`, `RunCostMetrics`, plus `@model_validator` count/confidence grounding and `.to_markdown()`.

---

## 6. Project Structure

```text
d:\project\joveo
├── .github/
│   └── workflows/
│       └── ci.yml                   # GitHub Actions CI (pytest + tsc --noEmit + pnpm build)
├── app/
│   ├── api.py                       # FastAPI REST & SSE streaming, /health/deep, /api/history, /api/preferences
│   ├── cache.py                     # SQLite TTL response cache for JSearch, Adzuna, ATS, and web benchmarks
│   ├── config.py                    # Typed Settings dataclass & .env validation
│   ├── graph.py                     # LangGraph StateGraph, conditional edges, Send fan-out & persistence wiring
│   ├── llm.py                       # Gemini chat factory, tenacity retries, model/key failover & token capture
│   ├── main.py                      # Interactive CLI runner (--strict-clarify, --review-plan, --include-startups, --user-id)
│   ├── memory.py                    # LangGraph Store helpers (recruiter preferences + run_archive history)
│   ├── persistence.py               # SqliteCheckpointSaver, SqliteStore, and memory/sqlite/postgres factories
│   ├── state.py                     # AgentState & BatchAnalysisInput TypedDicts
│   ├── telemetry.py                 # Thread-safe per-run LLM token, API call, cache hit, and USD cost meter
│   ├── tracing.py                   # Custom LangGraph stream writer telemetry bridge
│   ├── nodes/
│   │   ├── intake.py                # Request parsing, word-boundary country lookup, full_search & ambiguity guards
│   │   ├── clarification.py         # HITL Stop #1 (interrupt / Command(resume=...))
│   │   ├── planning.py              # SearchPlan, startup query expansion, HITL Stop #2 & broaden_search
│   │   ├── fetching.py              # Gemini tool binding, Adzuna supplementation, ATS & Tavily/Exa enrichment
│   │   ├── cleaning.py              # Deduplication + salary normalization node
│   │   ├── analysis.py              # Parallel Send skill extraction, company_directory, source_breakdown & Pandas metrics
│   │   └── reporting.py             # Pydantic MarketBrief synthesis, RunCostMetrics, RunArchive & Markdown export
│   ├── schemas/
│   │   ├── pipeline.py              # Internal structured LLM schemas (IntakeResult, SearchPlan, etc.)
│   │   └── report.py                # Public MarketBrief Pydantic model & to_markdown()
│   ├── tools/
│   │   ├── ats_connectors.py        # Native public JSON connectors for Greenhouse, Lever, and Ashby boards
│   │   └── jobs_api.py              # @tool search_jobs_jsearch, search_adzuna_jobs, search_ats_jobs, search_market_benchmarks
│   └── utils/
│       ├── deduplication.py         # 4-stage exact + RapidFuzz fuzzy deduplication
│       ├── embeddings.py            # Gemini Embeddings + TF-IDF semantic title clustering
│       ├── knowledge_graph.py       # Role–Title–Employer–Skill graph builder
│       ├── salary.py                # Multi-period & FX salary normalizer
│       └── skills.py                # Boundary-safe canonical skill extractor
├── frontend/
│   ├── vercel.json                  # Vercel Next.js deployment config
│   └── src/
│       ├── app/
│       │   ├── api/[...path]/route.ts  # Streaming Next.js -> FastAPI reverse proxy (GET/POST/DELETE/PUT/PATCH)
│       │   ├── globals.css
│       │   ├── layout.tsx
│       │   └── page.tsx
│       ├── components/
│       │   ├── AnalyticsCharts.tsx     # Pipeline bar, salary/recency/skills, disclosure gauge, company share, source mix
│       │   ├── CompareBriefsView.tsx   # Side-by-side Role/Market Comparison view + CSV export
│       │   ├── KnowledgeGraph.tsx      # Interactive SVG Talent Knowledge Graph
│       │   ├── MarketBriefView.tsx     # Report layout, Hiring Companies Directory, evidence trail, MD/JSON/CSV downloads
│       │   └── ScoutClient.tsx         # Prompt bar, Run Scout vs Full Auto-Fetch, HITL #1/#2 cards, collapsible trace I/O
│       ├── types/
│       │   └── brief.ts                # Shared TypeScript interfaces mirroring FastAPI models
│       └── utils/
│           └── csv.ts                  # RFC-4180 CSV builders for single brief & comparison export
├── samples/                         # Generated sample JSON & Markdown briefs
├── tests/                           # 58 pytest unit & integration tests (conftest, addons, api, graph, tools, utils)
├── ARCHITECTURE.md                  # Standalone UML diagrams & module spec
├── WRITEUP.md                       # 1-page architectural reflection & failure-mode analysis
├── PHASE1_README.md                 # Phase 1 design & token minimization plan
├── Dockerfile                       # FastAPI container build for Render / Fly / Cloud Run
├── render.yaml                      # Render Web Service Blueprint
├── .env.example                     # Environment variable template
└── requirements.txt                 # Python dependencies
```

---

## 7. Setup, Configuration & How to Run

### 7.1 Backend Environment (Python 3.11+)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
Copy-Item .env.example .env
```

*(On macOS/Linux: `source .venv/bin/activate` and `cp .env.example .env`.)*

### 7.2 Environment Variables (`.env`)

| Variable | Required | Default | Purpose |
|---|---:|---|---|
| `GOOGLE_API_KEY` | Yes | — | Primary Google AI Studio Gemini API key |
| `OPENWEBNINJA_API_KEY` | Yes* | — | OpenWebNinja JSearch API key (*unless using Adzuna credentials instead) |
| `GOOGLE_API_KEY_FALLBACK` | No | `""` | Secondary Gemini API key for automatic quota/error failover |
| `GEMINI_MODEL` | No | `gemini-3.5-flash-lite` | Primary Gemini structured-output model |
| `GEMINI_FALLBACK_MODEL` | No | `gemini-3.8-flash` | Backup Gemini model for `503` / overload failover |
| `GEMINI_EMBEDDING_MODEL` | No | `models/gemini-embedding-001` | Embedding model used for title clustering |
| `ENABLE_EMBEDDINGS` | No | `true` | Enables Gemini embeddings (falls back to TF-IDF when `false` or unreachable) |
| `ADZUNA_APP_ID` / `ADZUNA_APP_KEY` | No | `""` | Secondary jobs API (supplements JSearch when below threshold or `full_search`) |
| `TAVILY_API_KEY` / `EXA_API_KEY` | No | `""` | External web salary benchmarks & startup job-board snippet enrichment |
| `CHECKPOINT_BACKEND` | No | `sqlite` | Persistence backend: `sqlite`, `memory`, or `postgres` |
| `SQLITE_DB_PATH` | No | `.data/scout.db` | SQLite database path for checkpoints, Store preferences/history, and API cache |
| `POSTGRES_URI` | No | `""` | PostgreSQL connection URI when `CHECKPOINT_BACKEND=postgres` |
| `JOBS_CACHE_ENABLED` | No | `true` | Enable SQLite caching for JSearch, Adzuna, ATS, and web benchmarks |
| `JOBS_CACHE_TTL_SECONDS` | No | `86400` | Cache entry time-to-live in seconds (24h default) |
| `ENABLE_ATS_CONNECTORS` | No | `true` | Enable direct public JSON connectors for Greenhouse, Lever, and Ashby |
| `ATS_GREENHOUSE_BOARDS` | No | `figma,anthropic,vercel,razorpay,scaleai` | Comma-separated Greenhouse board slugs |
| `ATS_LEVER_BOARDS` | No | `postman,plaid` | Comma-separated Lever board slugs |
| `ATS_ASHBY_BOARDS` | No | `openai,linear,ramp,replit` | Comma-separated Ashby board slugs |
| `API_AUTH_TOKEN` | No | `""` | Optional Bearer/API-key token protecting `/api/*` endpoints |
| `JSEARCH_NUM_PAGES` | No | `1` | Pages per JSearch query (`1` = ~10 results; `Full Auto-Fetch` uses `2`) |
| `MIN_POSTINGS_THRESHOLD` | No | `10` | Minimum unique postings before triggering `broaden_search` |
| `ANALYSIS_BATCH_SIZE` | No | `25` | Chunk size dispatched to parallel `analyze_batch` workers via `Send` |
| `MAX_BROADEN_RETRIES` | No | `2` | Maximum query broadening retries |
| `REQUEST_TIMEOUT_SECONDS` | No | `20` | HTTP and LLM request timeout in seconds |

### 7.3 Frontend Environment (Node 20+ & pnpm)

```powershell
cd frontend
pnpm install
```

Next.js proxies `/api/*` requests to `http://127.0.0.1:8000` by default (override via `NEXT_PUBLIC_API_URL` and optional `BACKEND_API_TOKEN` in `frontend/.env.local`).

### 7.4 Running the Application

#### Option 1: Full Web UI (FastAPI + Next.js)

Start the FastAPI backend (Terminal 1):
```powershell
uvicorn app.api:app --reload --port 8000
```

Start the Next.js frontend (Terminal 2):
```powershell
cd frontend
pnpm dev
```

Open **`http://localhost:3000`**:
- Click **Run Scout Agent** to run with your chosen HITL checkboxes (`HITL Stop #1`, `HITL Stop #2`, `Include startup boards`).
- Click **Full Auto-Fetch (No Pause)** to immediately run a zero-pause, multi-source search across JSearch (2 pages), Adzuna, Greenhouse/Lever/Ashby ATS boards, and Tavily/Exa benchmarks.
- Use **Archived Briefs** + **Compare Markets** to benchmark two roles/locations side by side and export **Markdown (`.md`)**, **JSON (`.json`)**, or **CSV (`.csv`)**.

> **Important:** Avoid running `pnpm build` while `pnpm dev` is running in the same directory—`next build` overwrites `.next/` chunks used by the live dev server.

#### Option 2: Interactive CLI Runner

```powershell
# Sample 1 — Clear request (goes straight through)
python -m app.main "Data Analyst, Bangalore" --name clear_request

# Sample 2 — Ambiguous request (pauses via interrupt() for clarification)
python -m app.main "Engineer, Texas" --name ambiguous_request

# Full interactive mode with HITL Stop #1, HITL Stop #2 plan editor, and startup boards
python -m app.main "AI/ML Engineer, Pune" --strict-clarify --review-plan --include-startups
```

Reports save as `<name>.json` and `<name>.md` under `samples/`.

---

## 8. API Endpoints (`app/api.py`)

| Method | Path | Description |
|---|---|---|
| `GET` | `/health`, `/api/health` | Liveness check (`{"status": "ok"}`) |
| `GET` | `/health/deep`, `/api/health/deep` | Persistence, SQLite cache, and provider readiness (`?probe=true` runs a live 1-token Gemini check) |
| `GET` / `DELETE` | `/api/preferences` | Read or reset LangGraph `Store` long-term user preferences (`?user_id=...`) |
| `GET` | `/api/history` | List archived completed briefs for recall & side-by-side comparison (`?user_id=...`) |
| `POST` | `/api/runs` | Synchronous run (`full_search`, `strict_clarify`, `require_plan_approval`, `include_startups`) returning `paused` or `completed` |
| `POST` | `/api/runs/stream` | SSE stream emitting `started`, `trace`, `node`, `paused`, `completed`, or `error` events |
| `GET` / `DELETE` | `/api/runs/{thread_id}` | Inspect run state or release a thread checkpoint |
| `POST` | `/api/runs/{thread_id}/resume` | Synchronous `Command(resume=...)` continuation |
| `POST` | `/api/runs/{thread_id}/resume/stream` | Streaming `Command(resume=...)` continuation via SSE |

---

## 9. Testing, CI & Deployment

### Verification Commands

```powershell
# Run all 58 backend unit & integration tests (mocked LLM & external HTTP tools)
python -m pytest tests/ -v

# Type-check and build the Next.js frontend (run when `pnpm dev` is stopped)
cd frontend
pnpm typecheck
pnpm build
```

GitHub Actions (`.github/workflows/ci.yml`) runs `pytest tests/ -v`, `pnpm typecheck`, and `pnpm build` automatically on pushes and pull requests.

### Deployment (Vercel + Render / Cloud Run)
- **Backend (Render / Docker):** Deploy using [`Dockerfile`](Dockerfile) and [`render.yaml`](render.yaml) (configured for `CHECKPOINT_BACKEND=sqlite`, `JOBS_CACHE_ENABLED=true`, `ENABLE_ATS_CONNECTORS=true`). Set `GOOGLE_API_KEY`, `OPENWEBNINJA_API_KEY`, `FRONTEND_ORIGIN`, and `API_AUTH_TOKEN` in Render secrets.
- **Frontend (Vercel):** Deploy `frontend/` using [`frontend/vercel.json`](frontend/vercel.json) with `NEXT_PUBLIC_API_URL` pointing to your deployed FastAPI URL and `BACKEND_API_TOKEN` matching `API_AUTH_TOKEN`.

---

## 10. Known Limitations & Trade-Offs

- **Demand-Side Hiring Outlook Heuristic:** `hiring_outlook` (`Favourable`, `Competitive`, `Hard to fill`) is inferred from posting volume, recency, and employer concentration rather than direct candidate-supply telemetry; zero-posting runs emit `Hard to fill` alongside an explicit `data_quality_note` warning.
- **Single-Node SQLite Persistence:** Default `CHECKPOINT_BACKEND=sqlite` provides durable local/single-container persistence in `.data/scout.db`; use `CHECKPOINT_BACKEND=postgres` with `POSTGRES_URI` and `langgraph-checkpoint-postgres` for multi-replica horizontal scaling.
- **Static FX & Work-Hour Assumptions:** Hourly pay assumes `2,080` hours/year, and cross-currency conversions use static approximate exchange rates documented in `RunNotes.assumptions`.
- **Curated Public ATS Board List:** Greenhouse, Lever, and Ashby connectors query configured company slugs (`ATS_*_BOARDS`) rather than scraping restricted job boards; additional companies can be appended via environment variables without code changes.
