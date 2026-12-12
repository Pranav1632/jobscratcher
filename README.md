# Talent Market Scout Agent

A human-in-the-loop AI agent built with **LangGraph**, **LangChain**, **Google Gemini (`gemini-2.5-flash`)**, and the **OpenWebNinja JSearch API** that turns a hiring request into an evidence-backed **Talent Market Brief** (JSON + Markdown).

---

## Architecture Overview

The agent is implemented as an explicit LangGraph `StateGraph` (`app/graph.py`) backed by `MemorySaver`:

1. **`intake_request`**: Parses the raw hiring request into a typed `AgentState` (`role`, `location`, `country`, `currency`, `experience`, `work_mode`, `date_range_days`) and decides if clarification is needed.
2. **`clarify_user` (HITL Pause)**: When a request is ambiguous (e.g., `"Engineer, Texas"`), pauses using LangGraph `interrupt()`, presents 1–3 targeted questions, and resumes on the same `thread_id` via `Command(resume=...)`. Clear requests (e.g., `"Data Analyst, Bangalore"`) skip this pause.
3. **`plan_search` & `broaden_search`**: Generates a search plan (primary + alternative queries, country code, recency filter). If fewer unique relevant postings than `MIN_POSTINGS_THRESHOLD` are retrieved, broadens queries up to `MAX_BROADEN_RETRIES=2` times without repeating previously tried queries.
4. **`fetch_postings`**: Binds `@tool search_jobs_jsearch` to the Gemini model so the model emits tool calls, executes them with `tenacity` retries/timeout handling, and captures any non-fatal API errors.
5. **`clean_and_dedupe`**: Deduplicates postings by `job_id`, canonicalized apply URL, and normalized `(title, employer, city, state)` fingerprint; normalizes hourly, weekly, monthly, and annual salaries into a single annual currency.
6. **`analyze_batch` (LangGraph `Send` API)**: Fans out postings in chunks of `ANALYSIS_BATCH_SIZE` (supporting >200 postings within context limits), running deterministic canonical skill matching plus compact 400-char snippet LLM extraction.
7. **`aggregate_metrics`**: Computes posting volume, recency, top employers, Pandas salary stats (median, Q1–Q3, disclosure rate), and per-posting skill counts with explicit confidence tags.
8. **`write_brief`**: Uses Pydantic (`MarketBrief`) structured output grounded strictly in computed metrics and renders both JSON and Markdown.

### Confidence Tag Thresholds
- **`High`**: `total >= 10`, `count >= max(5, 35% of total)`, and `share >= 35%`
- **`Medium`**: `total >= 5` and `count >= max(3, 15% of total)`
- **`Low`**: All other findings (thin sample or directional only)

---

## Setup & Installation

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and add your keys:
- `GOOGLE_API_KEY` (Gemini API key from Google AI Studio)
- `OPENWEBNINJA_API_KEY` (API key from https://app.openwebninja.com/)

---

## How to Run

### Option 1: Next.js Web UI + FastAPI Backend (Recommended)

Start the FastAPI backend (Terminal 1):
```bash
uvicorn app.api:app --reload --port 8000
```

Start the Next.js frontend (Terminal 2):
```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:3000` in your browser. Next.js automatically proxies `/api/*` requests to `http://127.0.0.1:8000` (configurable via `NEXT_PUBLIC_API_URL` in `frontend/.env.local`).

### Option 2: CLI Runner

```bash
# Clear request (skips pause)
python -m app.main "Data Analyst, Bangalore" --name clear_request

# Ambiguous request (triggers HITL interrupt & resume)
python -m app.main "Engineer, Texas" --name ambiguous_request
```

Outputs are written as both `<name>.json` and `<name>.md` under `samples/`.

---

## Running Tests

```bash
python -m pytest tests/ -v
```

---

## Known Limitations (Phase 1)
- Phase 1 defaults (`JSEARCH_NUM_PAGES=1`, `MIN_POSTINGS_THRESHOLD=10`) prioritize low token & OpenWebNinja quota usage; increase these in `.env` for deeper market sampling.
- Cross-currency salary conversions use static approximate FX rates documented in `RunNotes.assumptions`.
- Hourly-to-annual normalization assumes 2,080 working hours per year.
- Uses `MemorySaver` in-memory checkpointing; state does not persist across separate OS process restarts unless swapped for `SqliteSaver`.
