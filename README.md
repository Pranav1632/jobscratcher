# Talent Market Scout Agent

An end-to-end, human-in-the-loop (HITL) AI recruiting research agent built with **LangGraph**, **LangChain**, **Google Gemini**, **FastAPI**, and **Next.js 15**. Given a natural-language hiring request (such as *"Data Analyst, Bangalore"* or an ambiguous *"Engineer, Texas"*), it clarifies intent when needed, plans and executes multi-source job searches, cleans and normalizes noisy posting data deterministically, and produces an evidence-backed **Talent Market Brief** in both structured **JSON** and **Markdown**.

> **Deep-Dive UML Diagrams & Module Spec:** See [ARCHITECTURE.md](ARCHITECTURE.md) for the System Component Diagram, LangGraph State Machine (`stateDiagram-v2`), End-to-End Sequence Diagram, and Pydantic Class Diagram.  
> **Phase 1 Plan:** See [PHASE1_README.md](PHASE1_README.md) for the original token/quota minimization design notes.

---

## Key Features & Capabilities

### 1. Explicit LangGraph StateGraph & Long-Term Memory
- **Three Conditional Decision Gates (`app/graph.py`):**
  1. **Clarity Gate (`route_clarity`):** Checks whether the role and location are specific enough (`clarify_user` vs. `plan_search`). Clear requests proceed automatically; broad or incomplete inputs pause cleanly via `interrupt()` and resume via `Command(resume=...)` on the same `thread_id`.
  2. **Plan Approval Gate (`route_after_plan`):** Optional **HITL Stop #2** (`approve_plan`) pauses after query planning so recruiters can approve or customize search queries before calling external job APIs.
  3. **Volume & Retry Gate (`route_volume_or_dispatch`):** Broadens search queries (`broaden_search`, capped at `MAX_BROADEN_RETRIES=2`) if unique postings fall below `MIN_POSTINGS_THRESHOLD`; otherwise fans out postings in parallel batches via LangGraph's `Send` API (`analyze_batch`) to handle 200+ postings cleanly within context limits.
- **Cross-Run Long-Term Memory (`app/memory.py`):** Uses LangGraph `InMemoryStore` (`store`) keyed by `user_id` to remember preferred currency, work arrangement, target experience range, startup preference, and recent roles across separate `thread_id` runs (`GET/DELETE /api/preferences`, `--user-id`).

### 2. Multi-Layer Resilience & Automatic Failover
- **LLM Failover Chain (`app/llm.py`):** `tenacity` retries transient errors (`429`, `503`, timeouts, DNS/SSL blips) and automatically switches to `GEMINI_FALLBACK_MODEL` (`gemini-3.8-flash`) and `GOOGLE_API_KEY_FALLBACK` if the primary Gemini model/key is overloaded or throttled—falling back cleanly to deterministic parsers if all remote LLMs are unreachable.
- **Job & Market Data Chain (`app/tools/jobs_api.py`):**
  - **Primary:** OpenWebNinja **JSearch** (`@tool search_jobs_jsearch`) aggregating global Google for Jobs listings.
  - **Secondary Fallback:** **Adzuna Jobs API** (`@tool search_adzuna_jobs`) triggered automatically when configured and JSearch returns zero postings.
  - **Enrichment & Startup Coverage:** **Tavily** primary / **Exa** fallback (`@tool search_market_benchmarks`) collects market salary benchmarks when postings omit compensation, and—when **Include startup boards** is enabled—queries startup platforms (`wellfound.com`, `ycombinator.com`, `cutshort.io`, `instahyre.com`, `boards.greenhouse.io`, `jobs.lever.co`, `jobs.ashbyhq.com`).

### 3. Deterministic Data Science & Anti-Noise Cleaning
- **Multi-Stage Deduplication (`app/utils/deduplication.py`):** Dedupes by `job_id`, canonicalized apply URL (removing tracking parameters), exact normalized `(title, employer, city, state)` fingerprint, and RapidFuzz fuzzy title matching while preserving seniority (`Junior` ≠ `Senior`).
- **Compensation Normalization (`app/utils/salary.py`):** Normalizes hourly (`×2080`), daily (`×260`), weekly (`×52`), and monthly (`×12`) figures into annualized target currency (`INR`, `USD`, `CAD`, `GBP`, etc.), skips undisclosed salaries rather than coercing to zero, and guards against USD figures misinterpreted inside Indian job descriptions.
- **Placeholder & Seniority Outlier Filtering (`app/nodes/analysis.py`):** Excludes anonymized aggregator labels (`"Important Company of the Sector"`, `"Confidential Company"`, `"Undisclosed"`) from employer rankings/Knowledge Graph, and filters blatant seniority mismatches against clarified experience requirements.
- **Strict Grounding & Confidence Thresholds (`app/nodes/analysis.py`, `app/nodes/reporting.py`):**
  - Skill counts are calculated deterministically once per unique posting (never guessed by the LLM) with canonical synonym mapping (`Postgres` → `PostgreSQL`, `PowerBI` → `Power BI`, `Data Analytics` → `Data Analysis`).
  - **High Confidence:** `total >= 10`, `count >= max(5, 35% of total)`, and `share >= 35%`
  - **Medium Confidence:** `total >= 5` and `count >= max(3, 15% of total)`
  - **Low Confidence:** Smaller samples or directional external web benchmarks

### 4. Interactive Next.js 15 Dashboard & Live Trace Console
- **Live Streaming Monitor (`ScoutClient.tsx`):** Streams LangGraph node progress and custom telemetry over SSE with a collapsible **Request / Response I/O** inspector (`Show I/O` / `Hide I/O`, `Expand all I/O` / `Collapse all I/O`) while stripping secret API keys.
- **Interactive Analytics (`AnalyticsCharts.tsx`, `KnowledgeGraph.tsx`, `MarketBriefView.tsx`):**
  - **Executed LangGraph Path** showing exact nodes traversed
  - **Compensation Q1–Q3 Box/Range Plot**, **Posting Recency Breakdown**, and **Skill Demand Share Chart**
  - **Semantic Title Clusters** (`gemini-embedding-001` cosine similarity with automatic `scikit-learn` TF-IDF fallback)
  - **Clickable Talent Knowledge Graph** connecting Target Role, Title Variants, Employers, and Skills with node isolation
  - One-click **Copy Markdown**, **Download `.md`**, and **Download `.json`**

---

## Technology Stack

| Layer | Technologies |
|---|---|
| **Orchestration** | Python 3.13, LangGraph (`StateGraph`, `MemorySaver`, `interrupt`, `Command`, `Send`), LangChain Core |
| **LLMs & Embeddings** | `langchain-google-genai` (`gemini-3.5-flash-lite`, `gemini-3.8-flash` fallback, `models/gemini-embedding-001`) |
| **Data Processing** | `pandas`, `pydantic>=2.0`, `rapidfuzz`, `scikit-learn` (TF-IDF fallback), `tenacity`, `httpx` |
| **Backend API** | FastAPI, Uvicorn (REST + Server-Sent Events) |
| **Frontend UI** | Next.js 15 (App Router), React 19, TypeScript, Tailwind CSS v4 |
| **External Data** | OpenWebNinja JSearch API, Adzuna API, Tavily Search API, Exa Search API |
| **Testing** | `pytest` (43 unit & integration tests with mocked LLM/API boundaries), `tsc --noEmit` |

---

## Project Structure

```text
d:\project\joveo
├── app/
│   ├── api.py                   # FastAPI REST & SSE streaming endpoints + /health
│   ├── config.py                # Typed Settings dataclass & .env validation
│   ├── graph.py                 # LangGraph StateGraph, MemorySaver, conditional edges & Send
│   ├── llm.py                   # Gemini chat factory, tenacity retries, model/key failover
│   ├── main.py                  # Interactive CLI runner (--strict-clarify, --review-plan, --include-startups, --user-id)
│   ├── memory.py                # LangGraph InMemoryStore cross-run user preference persistence
│   ├── state.py                 # AgentState & BatchAnalysisInput TypedDicts
│   ├── tracing.py               # Custom LangGraph stream writer telemetry bridge
│   ├── nodes/
│   │   ├── intake.py            # Natural-language parsing, typo & ambiguity guards
│   │   ├── clarification.py     # HITL Stop #1 (interrupt / Command(resume=...))
│   │   ├── planning.py          # SearchPlan, startup query expansion, HITL Stop #2 & broaden_search
│   │   ├── fetching.py          # Gemini tool binding, Adzuna & Tavily/Exa fallbacks
│   │   ├── cleaning.py          # Deduplication + salary normalization node
│   │   ├── analysis.py          # Parallel Send skill extraction, employer/exp filters, Pandas metrics
│   │   └── reporting.py         # Pydantic MarketBrief synthesis + Markdown export
│   ├── schemas/
│   │   ├── pipeline.py          # Internal structured LLM schemas (IntakeResult, SearchPlan, etc.)
│   │   └── report.py            # Public MarketBrief Pydantic model & to_markdown()
│   ├── tools/
│   │   └── jobs_api.py          # @tool search_jobs_jsearch, search_adzuna_jobs, search_market_benchmarks
│   └── utils/
│       ├── deduplication.py     # Exact + RapidFuzz fuzzy deduplication
│       ├── embeddings.py        # Gemini Embeddings + TF-IDF semantic title clustering
│       ├── knowledge_graph.py   # Role–Title–Employer–Skill graph builder
│       ├── salary.py            # Multi-period & FX salary normalizer
│       └── skills.py            # Boundary-safe canonical skill extractor
├── frontend/
│   └── src/
│       ├── app/
│       │   ├── api/[...path]/route.ts  # Streaming Next.js -> FastAPI reverse proxy
│       │   ├── globals.css
│       │   ├── layout.tsx
│       │   └── page.tsx
│       ├── components/
│       │   ├── AnalyticsCharts.tsx     # Pipeline status bar, salary/recency/skill charts, clusters
│       │   ├── KnowledgeGraph.tsx      # Interactive SVG Talent Knowledge Graph
│       │   ├── MarketBriefView.tsx     # Report layout, benchmark cards, audit trail, downloads
│       │   └── ScoutClient.tsx         # Main UI form, HITL Stop #1/#2 cards, collapsible trace I/O
│       └── types/
│           └── brief.ts                # Shared TypeScript interfaces mirroring FastAPI models
├── samples/                     # Generated sample JSON & Markdown briefs
├── tests/                       # 43 pytest unit & integration tests (api, graph, tools, utils)
├── ARCHITECTURE.md              # Detailed UML diagrams & component reference
├── PHASE1_README.md             # Phase 1 design & token minimization plan
├── .env.example                 # Environment variable template
└── requirements.txt             # Python dependencies
```

---

## Setup & Installation

### 1. Backend Environment (Python 3.11+)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
Copy-Item .env.example .env
```

*(On macOS/Linux, activate via `source .venv/bin/activate` and copy with `cp .env.example .env`.)*

### 2. Configure `.env`

| Variable | Required | Default | Purpose |
|---|---:|---|---|
| `GOOGLE_API_KEY` | Yes | — | Primary Google AI Studio Gemini API key |
| `OPENWEBNINJA_API_KEY` | Yes* | — | OpenWebNinja JSearch API key (*unless using Adzuna credentials instead) |
| `GOOGLE_API_KEY_FALLBACK` | No | `""` | Secondary Gemini API key used automatically if primary hits quota/errors |
| `GEMINI_MODEL` | No | `gemini-3.5-flash-lite` | Primary Gemini structured-output model |
| `GEMINI_FALLBACK_MODEL` | No | `gemini-3.8-flash` | Backup Gemini model for `503` / overload failover |
| `GEMINI_EMBEDDING_MODEL` | No | `models/gemini-embedding-001` | Embedding model used for title clustering |
| `ENABLE_EMBEDDINGS` | No | `true` | Enables Gemini embeddings (falls back to TF-IDF when `false` or unreachable) |
| `ADZUNA_APP_ID` / `ADZUNA_APP_KEY` | No | `""` | Secondary public jobs API fallback if JSearch returns 0 postings |
| `TAVILY_API_KEY` / `EXA_API_KEY` | No | `""` | External web salary benchmarks and startup job-board enrichment |
| `JSEARCH_NUM_PAGES` | No | `1` | Pages requested per query (`1` = ~10 results to conserve quota) |
| `MIN_POSTINGS_THRESHOLD` | No | `10` | Minimum unique postings before triggering `broaden_search` |
| `ANALYSIS_BATCH_SIZE` | No | `25` | Chunk size dispatched to parallel `analyze_batch` workers via `Send` |
| `MAX_BROADEN_RETRIES` | No | `2` | Maximum query broadening retries |
| `REQUEST_TIMEOUT_SECONDS` | No | `20` | HTTP and LLM request timeout in seconds |

### 3. Frontend Environment (Node 20+ & pnpm)

```powershell
cd frontend
pnpm install
```

Next.js proxies `/api/*` requests to `http://127.0.0.1:8000` by default (override via `NEXT_PUBLIC_API_URL` in `frontend/.env.local`).

---

## How to Run

### Option 1: Full Web UI (FastAPI + Next.js)

Start the FastAPI backend in Terminal 1 (from `d:\project\joveo`):
```powershell
uvicorn app.api:app --reload --port 8000
```

Start the Next.js frontend in Terminal 2:
```powershell
cd frontend
pnpm dev
```

Open **`http://localhost:3000`** in your browser. Use the three checkboxes below the prompt bar to control:
- **HITL Stop #1 (`strict_clarify`):** Pause to confirm missing work mode or experience even on clear role + city prompts.
- **HITL Stop #2 (`require_plan_approval`):** Pause before fetching to inspect or edit generated search queries.
- **Include startup boards (`include_startups`):** Add startup-focused queries and scan Wellfound, Y Combinator, Cutshort, Instahyre, Greenhouse, Lever, and Ashby via Tavily/Exa.

> **Important:** Avoid running `pnpm build` while `pnpm dev` is running in the same directory—`next build` overwrites `.next/` chunks used by the live dev server. If you need to restart after building, clear `frontend\.next` first.

### Option 2: Interactive CLI Runner

```powershell
# Default PDF Sample 1 — Clear request (goes straight through)
python -m app.main "Data Analyst, Bangalore" --name clear_request

# Default PDF Sample 2 — Ambiguous request (pauses via interrupt() for clarification)
python -m app.main "Engineer, Texas" --name ambiguous_request

# Full interactive mode with HITL Stop #1, HITL Stop #2 plan editor, and startup boards
python -m app.main "AI/ML Engineer, Pune" --strict-clarify --review-plan --include-startups
```

Reports save as `<name>.json` and `<name>.md` under `samples/`.

---

## API Endpoints (`app/api.py`)

| Method | Path | Description |
|---|---|---|
| `GET` | `/health`, `/api/health` | Liveness check (`{"status": "ok"}`) |
| `GET` / `DELETE` | `/api/preferences` | Read or reset LangGraph `Store` long-term user preferences (`?user_id=...`) |
| `POST` | `/api/runs` | Synchronous run returning `paused` (`pause_type`, `questions`, `search_plan`) or `completed` (`brief_json`, `brief_markdown`) |
| `POST` | `/api/runs/stream` | SSE stream emitting `started`, `trace`, `node`, `paused`, `completed`, or `error` events |
| `POST` | `/api/runs/{thread_id}/resume` | Synchronous `Command(resume=...)` continuation |
| `POST` | `/api/runs/{thread_id}/resume/stream` | Streaming `Command(resume=...)` continuation via SSE |

---

## Testing & Verification

```powershell
# Run all 43 backend unit & integration tests (mocked LLM & external HTTP tools)
python -m pytest tests/ -v

# Type-check the Next.js frontend
cd frontend
pnpm typecheck

# Production Next.js build (run when `pnpm dev` is stopped)
pnpm build
```

See also [WRITEUP.md](WRITEUP.md) for the 1-page architectural reflection and failure-mode analysis.

---

## Known Limitations
- **In-Memory Checkpointing:** Uses LangGraph `MemorySaver`; active paused `thread_id` sessions reset when Uvicorn restarts (swap for `SqliteSaver` or `PostgresSaver` for durable multi-instance persistence).
- **Static FX & Work-Hour Assumptions:** Hourly pay assumes `2,080` hours/year, and cross-currency conversions use static approximate exchange rates documented in `RunNotes.assumptions`.
- **Aggregator Platform Skew:** JSearch (`num_pages=1`) reflects Google for Jobs ranking, which favors LinkedIn and enterprise career sites over startups unless **Include startup boards** is enabled (where Tavily/Exa findings appear under *External Web Benchmarks* with `Low` directional confidence rather than inflating core structured counts).
