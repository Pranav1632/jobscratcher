# Architecture & UML Specification — Talent Market Scout Agent

This document provides the complete system, behavioral, runtime, and data-model UML diagrams for the **Talent Market Scout Agent**, plus module-by-module design details.

> See [README.md](README.md) for setup, configuration, and run commands.

---

## 1. Architectural Philosophy (Three-Layer Separation)

The application separates responsibilities cleanly across three distinct layers so deterministic statistics never rely on LLM guesswork:

1. **Agent Intelligence Layer (`app/graph.py`, `app/nodes/*`, `app/llm.py`)**  
   Manages natural-language intake, ambiguity classification, Human-in-the-Loop (`interrupt()` / `Command(resume=...)`) checkpoints, search query expansion, broadening retries, and narrative synthesis.
2. **Data Intelligence Layer (`app/utils/*`, `app/nodes/cleaning.py`, `app/nodes/analysis.py`)**  
   Performs deterministic multi-stage deduplication (`job_id`, URL, fuzzy title + normalized company), multi-period/multi-currency salary normalization, canonical skill matching, Pandas median/Q1–Q3 statistics, confidence tagging, `gemini-embedding-001` / TF-IDF semantic title clustering, and Knowledge Graph construction.
3. **Presentation & Control Layer (`app/api.py`, `app/tracing.py`, `frontend/`)**  
   Streams live LangGraph node updates and sanitized tool/LLM Request-Response payloads over Server-Sent Events (SSE) into a Vercel-inspired Next.js 15 App Router dashboard with interactive HITL resume controls, charts, and SVG Knowledge Graph isolation.

---

## 2. UML Component & Deployment Architecture

```mermaid
flowchart TB
    subgraph Client["Client Tier (Browser)"]
        UI["ScoutClient (Next.js Client UI)"]
        Charts["AnalyticsCharts & Salary/Recency Plots"]
        KG["KnowledgeGraph (Interactive SVG)"]
        BriefView["MarketBriefView (JSON / Markdown Export)"]
    end

    subgraph WebServer["Frontend Proxy Tier (Next.js 15 App Router - :3000)"]
        Proxy["API Catch-All Proxy (/api/[...path]/route.ts)"]
    end

    subgraph APIServer["Backend API Tier (FastAPI + Uvicorn - :8000)"]
        FastAPI["REST & SSE Endpoints (/api/runs, /api/runs/stream, /resume)"]
        Tracer["LangGraph Custom Stream Writer (app/tracing.py)"]
    end

    subgraph Orchestrator["Agent Orchestration Tier (LangGraph StateGraph)"]
        Saver["MemorySaver Checkpointer (thread_id state)"]
        Store["InMemoryStore (Cross-Run User Preferences)"]
        Graph["Compiled StateGraph (app/graph.py)"]
        LLMLayer["Resilient LLM Router (app/llm.py: Retry + Model/Key Failover)"]
    end

    subgraph DataLayer["Deterministic Data & Graph Tier (Python + Pandas)"]
        Dedupe["deduplication.py (Exact + RapidFuzz Fuzzy)"]
        Salary["salary.py (Hourly/Monthly/Annual + FX)"]
        Skills["skills.py (Canonical Regex Mapping)"]
        Embed["embeddings.py (Gemini Embeddings -> TF-IDF Fallback)"]
        KGEngine["knowledge_graph.py (Entity-Relation Builder)"]
    end

    subgraph External["External APIs & Providers"]
        Gemini["Google Gemini (3.5-flash-lite / 3.8-flash / embedding-001)"]
        JSearch["OpenWebNinja JSearch API"]
        Adzuna["Adzuna Jobs API (Secondary Fallback)"]
        WebBench["Tavily & Exa Search (Benchmarks + Startup Boards)"]
    end

    UI -->|POST /api/runs/stream| Proxy
    Proxy -->|HTTP / SSE Passthrough| FastAPI
    FastAPI -->|stream_mode: updates + custom| Graph
    Graph <-->|Persist & Resume Interrupt State| Saver
    Graph <-->|Load & Save Preferences| Store
    Tracer -->|Emit Trace & I/O Events| FastAPI
    Graph --> LLMLayer
    LLMLayer -->|Primary + Fallback Keys/Models| Gemini
    Graph -->|@tool search_jobs_jsearch| JSearch
    Graph -->|@tool search_adzuna_jobs| Adzuna
    Graph -->|@tool search_market_benchmarks| WebBench
    Graph --> Dedupe
    Graph --> Salary
    Graph --> Skills
    Graph --> Embed
    Embed -->|Optional Remote Vectors| Gemini
    Graph --> KGEngine
    BriefView --> Charts
    BriefView --> KG
```

---

## 3. UML State Machine / LangGraph Workflow Diagram

This `stateDiagram-v2` maps the exact nodes, conditional edges, two Human-in-the-Loop `interrupt()` gates, broadening retry loop (`max = 2`), and parallel `Send` map-reduce fan-out implemented in `app/graph.py`.

```mermaid
stateDiagram-v2
    [*] --> intake_request: Submit HiringRequest

    state "route_clarity (Conditional Edge 1)" as RouteClarity <<choice>>
    intake_request --> RouteClarity

    RouteClarity --> clarify_user: "is_clear == False (Ambiguous or strict_clarify)"
    RouteClarity --> plan_search: "is_clear == True"

    clarify_user --> clarify_user: "interrupt() pauses thread; waits for Command(resume=...)"
    clarify_user --> plan_search: "Merge user answers into state"

    state "route_after_plan (Conditional Edge 2)" as RoutePlan <<choice>>
    plan_search --> RoutePlan

    RoutePlan --> approve_plan: "require_plan_approval == True"
    RoutePlan --> fetch_postings: "require_plan_approval == False"

    approve_plan --> approve_plan: "interrupt() shows queries; waits for approve/edit"
    approve_plan --> fetch_postings: "Apply approved or customized queries"

    fetch_postings --> clean_and_dedupe: "Compact postings + startup/web benchmarks"

    state "route_volume_or_dispatch (Conditional Edge 3)" as RouteVol <<choice>>
    clean_and_dedupe --> RouteVol

    RouteVol --> broaden_search: "unique_jobs < threshold AND retry_count < 2"
    broaden_search --> fetch_postings: "Untried broader queries + date_posted='all'"

    RouteVol --> analyze_batch: "Enough jobs OR retries == 2 (LangGraph Send fan-out)"
    RouteVol --> aggregate_metrics: "unique_jobs == 0 (Zero-posting graceful path)"

    analyze_batch --> aggregate_metrics: "Join parallel BatchAnalysisResult slices"
    aggregate_metrics --> write_brief: "Pandas stats + Skills + Clustering + KG"
    write_brief --> [*]: "Return Pydantic MarketBrief (JSON + Markdown)"
```

---

## 4. UML Sequence Diagram (End-to-End Streaming + Dual HITL + Failover)

```mermaid
sequenceDiagram
    actor User as Recruiter (Browser)
    participant UI as ScoutClient (Next.js)
    participant Proxy as Next.js /api Proxy
    participant API as FastAPI SSE Server
    participant LG as LangGraph + MemorySaver
    participant LLM as Gemini Router (3.5 / 3.8 Flash)
    participant Tools as Job & Web Tools

    User->>UI: Enter request + flags (strict_clarify, require_plan_approval, include_startups)
    UI->>Proxy: POST /api/runs/stream
    Proxy->>API: Stream request (cache: no-store)
    API->>LG: graph.stream(initial_state, thread_id)

    LG->>LLM: intake_request -> IntakeResult
    alt Primary LLM returns 429/503
        LLM-->>LLM: tenacity backoff -> failover to fallback model / key
    end
    LLM-->>LG: Parsed role, location, country, currency, is_clear
    LG-->>API: SSE trace (REQ/RES) + node update

    opt HITL Stop #1 Triggered (is_clear == False)
        LG-->>API: SSE event: paused (pause_type="clarify", questions)
        API-->>UI: Render Clarification Q&A card
        User->>UI: Submit clarification answer
        UI->>API: POST /api/runs/{thread_id}/resume/stream
        API->>LG: Command(resume=answer) -> clarify_user -> plan_search
    end

    LG->>LLM: plan_search -> SearchPlan (+ startup query if enabled)

    opt HITL Stop #2 Triggered (require_plan_approval == True)
        LG-->>API: SSE event: paused (pause_type="approve_plan", search_plan)
        API-->>UI: Render Editable Search Plan card
        User->>UI: Approve or customize queries
        UI->>API: POST /api/runs/{thread_id}/resume/stream
        API->>LG: Command(resume=plan_override) -> approve_plan
    end

    LG->>LLM: fetch_postings -> bind_tools([search_jobs_jsearch])
    LG->>Tools: GET JSearch API (x-api-key)
    Tools-->>LG: Compact job records + sanitized REQ/RES traces

    opt JSearch returns 0 jobs & Adzuna configured
        LG->>Tools: Fallback GET Adzuna API
    end

    opt Missing salaries or include_startups == True
        LG->>Tools: POST Tavily / Exa (benchmarks + startup boards)
        Tools-->>LG: Sanitized web_benchmarks
    end

    LG->>LG: clean_and_dedupe (ID/URL/Fuzzy title + Annual Salary Normalization)
    par LangGraph Send API Batches
        LG->>LLM: analyze_batch (400-char snippets + experience guard)
    end
    LG->>LG: aggregate_metrics (Pandas Median/Q1-Q3, Skill Counts, Embeddings, KG)
    LG->>LLM: write_brief -> MarketBrief
    LG-->>API: SSE event: completed (brief_json + brief_markdown)
    API-->>UI: Render Executive Brief, Charts & Knowledge Graph
```

---

## 5. UML Class & Schema Diagram

```mermaid
classDiagram
    class AgentState {
        +str raw_request
        +str role
        +str location
        +str country
        +str? experience
        +str? work_mode
        +str currency
        +int date_range_days
        +bool is_clear
        +bool strict_clarify
        +bool require_plan_approval
        +bool include_startups
        +bool plan_approved
        +list~str~ clarifying_questions
        +list~dict~ qa_history
        +dict search_plan
        +list~str~ tried_queries
        +int retry_count
        +list~dict~ raw_jobs
        +list~dict~ unique_jobs
        +list~dict~ normalized_salaries
        +list~dict~ web_benchmarks
        +list~dict~ batch_extractions
        +dict aggregated_metrics
        +dict brief_json
        +str brief_markdown
    }

    class IntakeResult {
        +str role
        +str location
        +str country
        +str? experience
        +Literal work_mode
        +str currency
        +int date_range_days
        +bool is_clear
        +str clarity_reason
        +list~str~ clarifying_questions
    }

    class SearchPlan {
        +str primary_query
        +list~str~ alternative_queries
        +str country
        +Literal date_posted
        +bool remote_jobs_only
        +int target_postings
        +str rationale
    }

    class BatchAnalysisResult {
        +list~PostingSkillExtraction~ postings
    }

    class PostingSkillExtraction {
        +str job_id
        +bool is_relevant
        +list~str~ skills
    }

    class MarketBrief {
        +str role
        +str location
        +str summary
        +list~InsightItem~ insights
        +CompensationSummary compensation
        +list~SkillDemandItem~ top_skills
        +list~dict~ top_employers
        +dict recency
        +list~dict~ title_clusters
        +str semantic_method
        +dict knowledge_graph
        +list~dict~ web_benchmarks
        +Recommendations recommendations
        +HiringOutlook hiring_outlook
        +RunNotes run_notes
        +to_markdown() str
    }

    class CompensationSummary {
        +str currency
        +str period
        +int disclosed_postings
        +float disclosure_rate_pct
        +float? median_salary
        +float? q1_salary
        +float? q3_salary
        +float? min_observed
        +float? max_observed
    }

    class SkillDemandItem {
        +str name
        +int count
        +float share_pct
        +Literal confidence
    }

    class InsightItem {
        +str finding
        +Literal confidence
        +int posting_count
    }

    class Recommendations {
        +str suggested_title
        +str salary_band
        +list~str~ top_skills
    }

    class HiringOutlook {
        +Literal status
        +str reason
    }

    class RunNotes {
        +list~dict~ questions_and_answers
        +int postings_fetched
        +int postings_analysed
        +int search_retries
        +list~str~ assumptions
        +list~str~ errors_encountered
    }

    AgentState ..> MarketBrief : synthesizes
    AgentState ..> IntakeResult : intake_request
    AgentState ..> SearchPlan : plan_search
    BatchAnalysisResult *-- PostingSkillExtraction
    MarketBrief *-- InsightItem
    MarketBrief *-- CompensationSummary
    MarketBrief *-- SkillDemandItem
    MarketBrief *-- Recommendations
    MarketBrief *-- HiringOutlook
    MarketBrief *-- RunNotes
```

---

## 6. Module-by-Module Design Reference

| Module | Responsibility | Key Resilience / Design Detail |
|---|---|---|
| [`app/config.py`](app/config.py) | Typed settings & `.env` validation | Validates integer/float thresholds, accepts primary or fallback Gemini keys, distinguishes JSearch vs. Adzuna/Tavily/Exa availability. |
| [`app/state.py`](app/state.py) | LangGraph shared `TypedDict` state | Custom `_merge_unique_strs` reducer avoids duplicate error/query/assumption logs across parallel `Send` branches. |
| [`app/memory.py`](app/memory.py) | LangGraph `InMemoryStore` helpers | Reads & saves cross-thread preferences (`preferred_currency`, `preferred_work_mode`, `preferred_experience`, `include_startups`, `recent_roles`) keyed by `user_id`. |
| [`app/llm.py`](app/llm.py) | Gemini model factory & retry wrapper | `tenacity` exponential backoff (`ValidationError` + `429`/`503`/network errors), automatic model failover + secondary API key failover, sanitized `REQ`/`RES` trace events. |
| [`app/tracing.py`](app/tracing.py) | Live telemetry bridge | Uses `langgraph.config.get_stream_writer()`; degrades to a safe no-op during non-streaming CLI runs or unit tests. |
| [`app/graph.py`](app/graph.py) | LangGraph `StateGraph` compiler | Wires 9 graph nodes, 3 conditional routers, `MemorySaver` checkpointer, and `Send` parallel batch execution. |
| [`app/nodes/intake.py`](app/nodes/intake.py) | Request extraction & ambiguity check | Handles spelling/typo tolerance, deterministic role/country guardrails (`_ambiguity_guard_questions`), optional `strict_clarify`, and regex heuristic fallback. |
| [`app/nodes/clarification.py`](app/nodes/clarification.py) | HITL Stop #1 (`interrupt()`) | Pauses safely outside `try/except`, merges natural-language or vague answers (`"whatever"`, `"skip"`) into clarified role/location/work mode/experience. |
| [`app/nodes/planning.py`](app/nodes/planning.py) | Search planning, HITL Stop #2 & broadening | Generates query variants + optional startup query, hosts `approve_plan` interactive query override, and guarantees untried queries on `broaden_search` retries. |
| [`app/nodes/fetching.py`](app/nodes/fetching.py) | Tool-bound retrieval & fallbacks | Binds `@tool search_jobs_jsearch` to Gemini, falls back deterministically if tool binding fails, falls back to Adzuna on 0 jobs, and runs Tavily/Exa for benchmarks & startup boards. |
| [`app/tools/jobs_api.py`](app/tools/jobs_api.py) | External API `@tool` implementations | Enforces timeouts & HTTP `429`/`5xx` retries, strips bloated JSearch fields, sanitizes scraped web snippets (`_clean_web_snippet`), redacts API keys & Adzuna query credentials from logs/errors, never exposes secrets in traces. |
| [`app/utils/deduplication.py`](app/utils/deduplication.py) | Multi-stage job deduplication | Dedupes by `job_id`, canonicalized URL (stripping tracking query params), exact normalized fingerprint, and RapidFuzz `fuzz.ratio` fuzzy title match preserving seniority (`Junior` ≠ `Senior`). |
| [`app/utils/salary.py`](app/utils/salary.py) | Compensation normalization | Converts hourly (`×2080`), daily (`×260`), weekly (`×52`), and monthly (`×12`) pay, converts USD/EUR/GBP/CAD/AUD/SGD/AED/PKR/INR with transparent FX assumptions, requires period/`k`/salary-context evidence, rejects implausible outliers, and skips unannotated USD anomalies inside Indian JDs. |
| [`app/utils/skills.py`](app/utils/skills.py) | Canonical skill extraction | Boundary-aware matching (`C++`, `.NET`, `R` without `R&D`/`R&R`, `CI/CD`, `ML`, `AI`) and alias merging (`Postgres` -> `PostgreSQL`, `PowerBI` -> `Power BI`, `Data Analytics` -> `Data Analysis`) counted once per posting. |
| [`app/utils/embeddings.py`](app/utils/embeddings.py) | Semantic relevance & clustering | Uses `gemini-embedding-001` cosine similarity for `<= 60` postings with non-blocking timeout (`shutdown(wait=False)`), falling back transparently to `scikit-learn` TF-IDF cosine similarity and clustering similar title variants (`>= 0.82` cosine). |
| [`app/utils/knowledge_graph.py`](app/utils/knowledge_graph.py) | Graph data synthesis | Generates typed nodes (`role`, `title`, `employer`, `skill`) and weighted relationships (`title_variant`, `requires_skill`, `hired_by`, `demands_skill`) derived strictly from the retrieved posting sample (excluding placeholder company names). |
| [`app/nodes/analysis.py`](app/nodes/analysis.py) | Batch extraction & Pandas aggregation | Filters extreme seniority outliers vs. clarified `experience`, filters placeholder employers, computes Pandas median/Q1–Q3/min/max, recency buckets, and `evidence_postings` audit trail, assigns `High`/`Medium`/`Low` confidence tags. |
| [`app/nodes/reporting.py`](app/nodes/reporting.py) | Brief generation | Grounds Gemini `BriefNarrative` strictly in computed metrics with deterministic insight count/confidence reconciliation, demand-side outlook caveats, and exports Pydantic `MarketBrief` JSON + Markdown. |
| [`app/api.py`](app/api.py) | FastAPI REST + SSE server | Exposes `/health`, `/api/health`, `/api/preferences` (`GET`/`DELETE`), `/api/runs`, `/api/runs/stream`, `/api/runs/{thread_id}` (`GET`/`DELETE`), `/api/runs/{thread_id}/resume`, `/api/runs/{thread_id}/resume/stream`, with optional `API_AUTH_TOKEN` enforcement. |
| [`frontend/src/`](frontend/src) | Next.js 15 App Router UI | Includes SSE proxy (`route.ts`), `ScoutClient` (toggles, collapsible I/O terminal, HITL #1/#2 cards), `MarketBriefView`, `AnalyticsCharts`, and staggered non-overlapping `KnowledgeGraph`. |
