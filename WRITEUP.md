# Technical Write-Up — Talent Market Scout Agent

> **Assessment:** Joveo AI Enablement Intern Assessment  
> **Repository:** Talent Market Scout Agent (`LangGraph` + `LangChain` + `Gemini` + `FastAPI` + `Next.js`)

---

## 1. Architecture — Graph & State Design

The agent separates **Agent Intelligence** (LangGraph + Gemini), **Data Intelligence** (deterministic Python + Pandas + RapidFuzz + scikit-learn), and **Presentation** (FastAPI SSE + Next.js) so quantitative metrics are computed in code rather than hallucinated by an LLM.

The core `StateGraph` (`app/graph.py`) maintains a typed `AgentState` (`app/state.py`) with reducer annotations (`operator.add` for raw postings and parallel batch extractions, and deduplicating set-merge reducers for queries, assumptions, and API warnings):

1. **`intake_request`** extracts structured role, location, country, currency, work mode, and experience, backed by deterministic ambiguity guards and fuzzy typo fallback.
2. **`route_clarity` (Conditional Edge #1)** branches to **`clarify_user`** when the request is broad or missing required parameters, or directly to **`plan_search`** when clear (e.g., `"Data Analyst, Bangalore"`).
3. **`plan_search` → `route_after_plan` (Conditional Edge #2)** optionally pauses at **`approve_plan`** so recruiters can edit search queries before spending external API calls.
4. **`fetch_postings`** binds `@tool search_jobs_jsearch` to Gemini to generate structured tool-call arguments (falling back deterministically if tool binding fails, with manual Python execution), supplements partial or zero-result JSearch calls with Adzuna when configured, and enriches missing salary/startup context via Tavily/Exa (`search_market_benchmarks`) as Low-confidence web snippets.
5. **`clean_and_dedupe`** removes duplicates across `job_id`, canonicalized apply URLs, normalized fingerprints, and RapidFuzz `fuzz.ratio` title matches, while normalizing hourly/daily/monthly/annual pay into annualized local currency.
6. **`route_volume_or_dispatch` (Conditional Edge #3)** triggers **`broaden_search`** (up to 2 retries on untried broader queries) when unique postings fall below `target_postings`; otherwise fans out slices via LangGraph's **`Send` API** to parallel **`analyze_batch`** workers.
7. **`aggregate_metrics` → `write_brief`** computes Pandas median/Q1–Q3 salary stats, canonical skill shares with explicit confidence thresholds (`High` / `Medium` / `Low`), `gemini-embedding-001` / TF-IDF semantic title clusters, a sample-derived Knowledge Graph, posting-level `evidence_postings` audit links, and a Pydantic `MarketBrief` (JSON + Markdown) with deterministic insight count/confidence validation.

Cross-run user preferences (currency, work mode, experience, recent roles) persist across separate threads via **LangGraph `InMemoryStore`** (`app/memory.py`).

---

## 2. Human-in-the-Loop — Pause & Resume Mechanics

The graph implements **two interruptible checkpoints** backed by LangGraph's `MemorySaver` checkpointer:

- **Stop #1 (`clarify_user`):** Invokes `interrupt({"type": "clarify", "questions": ..., "reason": ...})` outside any broad `try/except` block so LangGraph persists the exact node state under `thread_id`. Ambiguous prompts (e.g., `"Engineer, Texas"`) pause cleanly with 1–3 targeted questions; optional `strict_clarify` mode also asks for missing work mode/experience. Resuming sends `Command(resume=user_answer)` on the same `thread_id`, merges natural-language or vague answers safely, and continues into `plan_search`.
- **Stop #2 (`approve_plan`):** When enabled (`--review-plan` or UI toggle), pauses after search planning with the proposed `SearchPlan`, allowing recruiters to approve or rewrite `primary_query` and `alternative_queries` inline before external job tools execute.

---

## 3. Failure Modes — Honest Assessment

- **Demand-Only Hiring Outlook Heuristic:** `hiring_outlook` (`Favourable`, `Competitive`, `Hard to fill`) is inferred from observed posting volume, recent activity, and employer count — it is a demand-side proxy, not direct candidate-supply telemetry. Zero-posting runs emit `Hard to fill` alongside an explicit `data_quality_note` explaining that 0 results reflect retrieval/query coverage rather than verified scarcity.
- **Aggregator Skew Toward Large Employers:** OpenWebNinja JSearch pulls from Google for Jobs (`num_pages=1`), whose top rankings favor LinkedIn and enterprise ATS portals (e.g., MNCs) over early-stage startups. Enabling startup board search supplements this via Tavily/Exa (`Cutshort`, `Wellfound`, `YC`), though web snippets sit in `web_benchmarks` (`Low` directional confidence) rather than inflating structured job counts.
- **Low Employer Salary Disclosure:** In Indian and remote listings, compensation disclosure often ranges from 0–15%. When `disclosed_postings` is 0 or 1, statistical quantiles carry high variance; the brief surfaces sample size explicitly and falls back to external web salary benchmarks tagged `Low` confidence.
- **Strict API Filtering Shrinks Volume:** Passing `remote_jobs_only=true` misses hybrid/remote roles whose employers omit the structured flag in Google for Jobs, occasionally triggering broadening retries.
- **Ephemeral In-Memory Persistence & FX Assumptions:** Default `MemorySaver` and `InMemoryStore` live in process RAM (resetting on server restart), and cross-currency conversions rely on static approximate FX rates alongside a `2,080` hours/year full-time assumption.

---

## 4. What's Next

1. **Durable Database Checkpointing & Store:** Replace `MemorySaver` / `InMemoryStore` with `PostgresSaver` and `PostgresStore` for multi-worker persistence across restarts and deployments.
2. **Direct Structured ATS Connectors:** Add native public JSON connectors for Greenhouse, Lever, and Ashby boards so startup postings contribute normalized salaries and skills directly into `unique_jobs`.
3. **Time-Series Market Memory & Cloud Deployment:** Store historical snapshots of skill share and median pay per metro to quantify genuine month-over-month hiring trends, and deploy Next.js on Vercel paired with FastAPI on Cloud Run / Render.
