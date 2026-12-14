"use client";

import { useEffect, useId, useRef, useState } from "react";
import { LangGraphPipeline } from "@/components/AnalyticsCharts";
import { CompareBriefsView } from "@/components/CompareBriefsView";
import { MarketBriefView } from "@/components/MarketBriefView";
import type {
  AgentTraceEvent,
  ArchivedRun,
  NodeProgressEvent,
  RunResponse,
  UserPreferences,
} from "@/types/brief";

const PRESETS = [
  { label: "Data Analyst, Bangalore", value: "Data Analyst, Bangalore" },
  { label: "Engineer, Texas (HITL)", value: "Engineer, Texas" },
  { label: "Backend Engineer, Austin TX", value: "Senior Backend Engineer in Austin, TX" },
];

const KIND_BADGE: Record<AgentTraceEvent["kind"], { label: string; cls: string }> = {
  step: { label: "STEP", cls: "bg-sky-500/20 text-sky-300 border border-sky-500/30" },
  llm: { label: "LLM", cls: "bg-neutral-800 text-neutral-100 border border-neutral-700" },
  tool: { label: "TOOL", cls: "bg-cyan-500/20 text-cyan-300 border border-cyan-500/30" },
  retry: { label: "RETRY", cls: "bg-amber-500/20 text-amber-300 border border-amber-500/30" },
  warn: { label: "WARN", cls: "bg-rose-500/20 text-rose-300 border border-rose-500/30" },
  info: { label: "INFO", cls: "bg-neutral-800 text-neutral-300 border border-neutral-700" },
  done: { label: "DONE", cls: "bg-emerald-500/20 text-emerald-300 border border-emerald-500/30" },
};

async function consumeSseStream(
  response: Response,
  handlers: {
    onTrace: (ev: AgentTraceEvent) => void;
    onNode: (ev: NodeProgressEvent) => void;
    onPaused: (data: RunResponse) => void;
    onCompleted: (data: RunResponse) => void;
    onError: (detail: string) => void;
  }
): Promise<void> {
  if (!response.body) {
    throw new Error("Streaming response body is unavailable.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let boundary = buffer.indexOf("\n\n");
    while (boundary !== -1) {
      const rawFrame = buffer.slice(0, boundary).trim();
      buffer = buffer.slice(boundary + 2);
      if (rawFrame) {
        let eventName = "message";
        const dataLines: string[] = [];
        for (const line of rawFrame.split(/\r?\n/)) {
          if (line.startsWith("event:")) {
            eventName = line.slice(6).trim();
          } else if (line.startsWith("data:")) {
            dataLines.push(line.slice(5).trim());
          }
        }
        if (dataLines.length > 0) {
          let parsed: Record<string, unknown> | null = null;
          try {
            parsed = JSON.parse(dataLines.join("\n")) as Record<string, unknown>;
          } catch {
            parsed = null;
          }
          if (!parsed) {
            boundary = buffer.indexOf("\n\n");
            continue;
          }
          if (eventName === "trace") {
            handlers.onTrace(parsed as unknown as AgentTraceEvent);
          } else if (eventName === "node") {
            handlers.onNode(parsed as unknown as NodeProgressEvent);
          } else if (eventName === "paused") {
            handlers.onPaused(parsed as unknown as RunResponse);
          } else if (eventName === "completed") {
            handlers.onCompleted(parsed as unknown as RunResponse);
          } else if (eventName === "error") {
            handlers.onError(String(parsed?.detail || "Streaming error occurred."));
          }
        }
      }
      boundary = buffer.indexOf("\n\n");
    }
  }
}

export function ScoutClient() {
  const [requestText, setRequestText] = useState("");
  const [answerText, setAnswerText] = useState("");
  const [strictClarify, setStrictClarify] = useState(false);
  const [requirePlanApproval, setRequirePlanApproval] = useState(false);
  const [includeStartups, setIncludeStartups] = useState(false);
  const [userId] = useState("recruiter-default");
  const [savedPrefs, setSavedPrefs] = useState<UserPreferences | null>(null);
  const [editedPrimaryQuery, setEditedPrimaryQuery] = useState("");
  const [editedAltQueries, setEditedAltQueries] = useState("");
  const [phase, setPhase] = useState<"idle" | "loading" | "paused" | "completed">("idle");
  const [runData, setRunData] = useState<RunResponse | null>(null);
  const [traceLog, setTraceLog] = useState<AgentTraceEvent[]>([]);
  const [expandedTraceRows, setExpandedTraceRows] = useState<Record<number, boolean>>({});
  const [traceTerminalOpen, setTraceTerminalOpen] = useState(true);
  const [executedNodes, setExecutedNodes] = useState<string[]>([]);
  const [elapsedMs, setElapsedMs] = useState(0);
  const [liveStatus, setLiveStatus] = useState("");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [fieldError, setFieldError] = useState<string | null>(null);
  const [archivedRuns, setArchivedRuns] = useState<ArchivedRun[]>([]);
  const [compareOpen, setCompareOpen] = useState(false);
  const [systemSummary, setSystemSummary] = useState<{ backend?: string; cache?: boolean } | null>(null);

  const requestInputId = useId();
  const requestHelpId = useId();
  const requestErrId = useId();
  const clarifyHeadingId = useId();
  const clarifyInputId = useId();

  const requestInputRef = useRef<HTMLInputElement>(null);
  const clarifyHeadingRef = useRef<HTMLHeadingElement>(null);
  const traceBottomRef = useRef<HTMLDivElement>(null);

  async function refreshPreferences() {
    try {
      const resp = await fetch(`/api/preferences?user_id=${encodeURIComponent(userId)}`, {
        cache: "no-store",
      });
      if (resp.ok) {
        const data = await resp.json();
        setSavedPrefs(data?.preferences || {});
      }
    } catch {
      // Optional telemetry/memory bar; fail quietly if backend not booted yet
    }
  }

  async function handleClearMemory() {
    try {
      const resp = await fetch(`/api/preferences?user_id=${encodeURIComponent(userId)}`, {
        method: "DELETE",
      });
      if (resp.ok) {
        setSavedPrefs({});
      }
    } catch {
      // Ignore network errors
    }
  }

  async function refreshHistory() {
    try {
      const resp = await fetch(`/api/history?user_id=${encodeURIComponent(userId)}`, {
        cache: "no-store",
      });
      if (resp.ok) {
        const data = await resp.json();
        if (Array.isArray(data?.runs)) {
          setArchivedRuns(data.runs);
        }
      }
    } catch {
      // Optional archive bar; fail quietly if backend is offline
    }
  }

  async function refreshDeepHealth() {
    try {
      const resp = await fetch("/api/health/deep", { cache: "no-store" });
      if (resp.ok) {
        const data = await resp.json();
        setSystemSummary({
          backend: data?.persistence?.backend,
          cache: Boolean(data?.cache?.enabled),
        });
      }
    } catch {
      // Ignore health poll errors
    }
  }

  useEffect(() => {
    refreshPreferences();
    refreshHistory();
    refreshDeepHealth();
  }, [userId]);

  useEffect(() => {
    if (phase === "paused") {
      clarifyHeadingRef.current?.focus();
    }
  }, [phase]);

  useEffect(() => {
    if (phase !== "loading") return;
    const started = Date.now();
    setElapsedMs(0);
    const timer = setInterval(() => {
      setElapsedMs(Date.now() - started);
    }, 100);
    return () => clearInterval(timer);
  }, [phase]);

  useEffect(() => {
    traceBottomRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, [traceLog.length]);

  function pushTrace(ev: AgentTraceEvent) {
    setTraceLog((prev) => [...prev, ev]);
  }

  async function executeStartRun(fullSearch: boolean) {
    const trimmed = requestText.trim();
    if (!trimmed) {
      setFieldError("Please enter a job role and location (e.g. 'Data Analyst, Bangalore').");
      requestInputRef.current?.focus();
      return;
    }

    setCompareOpen(false);
    setFieldError(null);
    setErrorMsg(null);
    setExecutedNodes([]);
    setExpandedTraceRows({});
    setTraceTerminalOpen(true);
    setTraceLog([
      {
        kind: "step",
        node: "intake_request",
        message: fullSearch
          ? `Dispatching Full Auto-Fetch (no HITL pauses): "${trimmed}"`
          : `Dispatching request to LangGraph: "${trimmed}"`,
        elapsed_ms: 0,
      },
    ]);
    setLiveStatus(
      fullSearch ? "Starting full multi-source search without pauses." : "Starting LangGraph workflow."
    );
    setPhase("loading");

    try {
      const resp = await fetch("/api/runs/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          request: trimmed,
          user_id: userId,
          strict_clarify: fullSearch ? false : strictClarify,
          require_plan_approval: fullSearch ? false : requirePlanApproval,
          include_startups: fullSearch ? true : includeStartups,
          full_search: fullSearch,
        }),
      });
      if (!resp.ok) {
        const payload = await resp.json().catch(() => ({}));
        throw new Error(payload?.detail || `Request failed with HTTP ${resp.status}`);
      }

      let streamFailed = false;
      await consumeSseStream(resp, {
        onTrace: (ev) => {
          pushTrace(ev);
        },
        onNode: (ev) => {
          setExecutedNodes((prev) => (prev.includes(ev.node) ? prev : [...prev, ev.node]));
          pushTrace({
            kind: "done",
            node: ev.node,
            message: `${ev.label} — ${ev.detail}`,
            elapsed_ms: ev.elapsed_ms,
          });
        },
        onPaused: (data) => {
          setRunData(data);
          setPhase("paused");
          setAnswerText("");
          if (data.pause_type === "approve_plan" && data.search_plan) {
            setEditedPrimaryQuery(data.search_plan.primary_query || "");
            setEditedAltQueries((data.search_plan.alternative_queries || []).join(", "));
            setLiveStatus("Workflow paused at Stop #2: review and approve search plan.");
          } else {
            setLiveStatus("Workflow paused for human clarification.");
          }
        },
        onCompleted: (data) => {
          setRunData(data);
          setPhase("completed");
          setLiveStatus("Talent market brief generated.");
          refreshPreferences();
          refreshHistory();
        },
        onError: (detail) => {
          streamFailed = true;
          setErrorMsg(detail);
          setPhase("idle");
        },
      });
      if (streamFailed) return;
    } catch (err) {
      setErrorMsg(
        err instanceof Error
          ? err.message
          : "Unable to reach the FastAPI backend. Ensure uvicorn is running on port 8000."
      );
      setPhase("idle");
    }
  }

  async function handleStartRun(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    await executeStartRun(false);
  }

  async function handleResumeRun(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (!runData?.thread_id) return;

    const isPlanPause = runData.pause_type === "approve_plan";
    const resumePayload = isPlanPause
      ? {
          primary_query: editedPrimaryQuery.trim() || runData.search_plan?.primary_query || "",
          alternative_queries: editedAltQueries
            .split(",")
            .map((q) => q.trim())
            .filter(Boolean),
        }
      : answerText.trim();

    setErrorMsg(null);
    pushTrace({
      kind: "step",
      node: isPlanPause ? "approve_plan" : "clarify_user",
      message: isPlanPause
        ? `Resuming thread ${runData.thread_id.slice(0, 8)} with approved search plan`
        : `Resuming thread ${runData.thread_id.slice(0, 8)} with clarification`,
      detail: `RESUMED WITH: ${
        typeof resumePayload === "string" ? resumePayload || "(default)" : JSON.stringify(resumePayload)
      }`,
      elapsed_ms: 0,
    });
    setLiveStatus("Resuming paused workflow.");
    setPhase("loading");

    try {
      const resp = await fetch(
        `/api/runs/${encodeURIComponent(runData.thread_id)}/resume/stream`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ answer: resumePayload }),
        }
      );
      if (!resp.ok) {
        const payload = await resp.json().catch(() => ({}));
        throw new Error(payload?.detail || `Resume failed with HTTP ${resp.status}`);
      }

      await consumeSseStream(resp, {
        onTrace: (ev) => {
          pushTrace(ev);
        },
        onNode: (ev) => {
          setExecutedNodes((prev) => (prev.includes(ev.node) ? prev : [...prev, ev.node]));
          pushTrace({
            kind: "done",
            node: ev.node,
            message: `${ev.label} — ${ev.detail}`,
            elapsed_ms: ev.elapsed_ms,
          });
        },
        onPaused: (data) => {
          setRunData(data);
          setPhase("paused");
          if (data.pause_type === "approve_plan" && data.search_plan) {
            setEditedPrimaryQuery(data.search_plan.primary_query || "");
            setEditedAltQueries((data.search_plan.alternative_queries || []).join(", "));
            setLiveStatus("Workflow paused at Stop #2: review and approve search plan.");
          } else {
            setLiveStatus("Workflow paused for additional clarification.");
          }
        },
        onCompleted: (data) => {
          setRunData(data);
          setPhase("completed");
          setLiveStatus("Talent market brief generated.");
          refreshPreferences();
          refreshHistory();
        },
        onError: (detail) => {
          setErrorMsg(detail);
          setPhase("paused");
        },
      });
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to resume paused workflow.");
      setPhase("paused");
    }
  }

  function handleReset() {
    setPhase("idle");
    setRunData(null);
    setTraceLog([]);
    setExecutedNodes([]);
    setElapsedMs(0);
    setLiveStatus("");
    setErrorMsg(null);
    setFieldError(null);
    setAnswerText("");
    requestInputRef.current?.focus();
  }

  const activeTrace = traceLog.length > 0 ? traceLog[traceLog.length - 1] : null;

  return (
    <div className="space-y-6">
      <div className="visually-hidden" aria-live="polite" aria-atomic="true">
        {liveStatus}
      </div>

      {/* Centralized Error Alert */}
      {errorMsg && (
        <div
          role="alert"
          className="rounded-lg border border-rose-200 bg-rose-50 p-4 text-sm text-rose-900"
        >
          <p className="font-semibold">Execution Error</p>
          <p className="mt-1">{errorMsg}</p>
        </div>
      )}

      {/* Vercel-Style Command Input Surface */}
      <div className="rounded-lg border border-[#eaeaea] bg-white p-6 vercel-grid-bg">
        <div className="rounded-lg border border-[#eaeaea] bg-white p-5">
          <search>
            <form onSubmit={handleStartRun} noValidate className="space-y-4">
              <div className="flex flex-col gap-1.5">
                <div className="flex flex-wrap items-baseline justify-between gap-2">
                  <label htmlFor={requestInputId} className="text-sm font-semibold text-neutral-950">
                    Hiring Request <span aria-hidden="true" className="text-rose-600">*</span>
                  </label>
                  <span className="font-mono text-[11px] text-neutral-500">
                    JSearch · Adzuna · Greenhouse/Lever/Ashby · Tavily/Exa
                    {systemSummary?.backend ? ` · ${systemSummary.backend}` : ""}
                  </span>
                </div>
                <p id={requestHelpId} className="text-xs text-neutral-500">
                  Enter a role and city (goes straight through) or an ambiguous request like
                  &ldquo;Engineer, Texas&rdquo; to trigger the LangGraph human-in-the-loop pause.
                </p>

                <div className="mt-1.5 flex flex-col gap-2.5 sm:flex-row">
                  <input
                    ref={requestInputRef}
                    id={requestInputId}
                    name="request"
                    type="search"
                    required
                    maxLength={400}
                    value={requestText}
                    onChange={(e) => {
                      setRequestText(e.target.value);
                      if (fieldError) setFieldError(null);
                    }}
                    aria-invalid={fieldError ? "true" : undefined}
                    aria-describedby={fieldError ? `${requestHelpId} ${requestErrId}` : requestHelpId}
                    placeholder="e.g., Data Analyst, Bangalore or Engineer, Texas"
                    className="min-h-11 flex-1 rounded-md border border-[#d4d4d8] bg-white px-3.5 py-2 text-base text-neutral-950 placeholder:text-neutral-400"
                  />
                  <button
                    type="submit"
                    disabled={phase === "loading"}
                    className="vercel-btn min-h-11 shrink-0 rounded-md bg-neutral-950 px-4 py-2 text-sm font-medium text-white hover:bg-neutral-800 disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    {phase === "loading" ? "Scouting..." : "Run Scout Agent"}
                  </button>
                  <button
                    type="button"
                    disabled={phase === "loading"}
                    onClick={() => executeStartRun(true)}
                    title="Execute a complete multi-source search & fetch (JSearch 2 pages + Adzuna + Greenhouse/Lever/Ashby ATS + Benchmarks) immediately without pausing"
                    className="vercel-btn min-h-11 shrink-0 rounded-md border border-[#0070f3] bg-[#0070f3] px-4 py-2 text-sm font-medium text-white hover:bg-[#0060df] disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    {phase === "loading" ? "Fetching..." : "Full Auto-Fetch (No Pause)"}
                  </button>
                </div>

                {fieldError && (
                  <p id={requestErrId} role="alert" className="text-xs font-medium text-rose-600">
                    {fieldError}
                  </p>
                )}
              </div>
            </form>
          </search>

          <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-[#eaeaea] pt-3.5">
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-mono text-[11px] text-neutral-500">SAMPLES:</span>
              {PRESETS.map((preset) => (
                <button
                  key={preset.value}
                  type="button"
                  onClick={() => {
                    setRequestText(preset.value);
                    setFieldError(null);
                  }}
                  className="vercel-btn min-h-8 rounded-md border border-[#eaeaea] bg-neutral-50 px-2.5 py-1 text-xs font-medium text-neutral-700 hover:border-neutral-400 hover:bg-white"
                >
                  {preset.label}
                </button>
              ))}
            </div>

            <div className="flex flex-wrap items-center gap-3 text-xs text-neutral-700">
              <label className="inline-flex cursor-pointer items-center gap-1.5">
                <input
                  type="checkbox"
                  checked={strictClarify}
                  onChange={(e) => setStrictClarify(e.target.checked)}
                  className="h-3.5 w-3.5 rounded border-neutral-300 accent-neutral-950"
                />
                <span>HITL Stop #1 (Clarify missing mode/exp)</span>
              </label>
              <label className="inline-flex cursor-pointer items-center gap-1.5">
                <input
                  type="checkbox"
                  checked={requirePlanApproval}
                  onChange={(e) => setRequirePlanApproval(e.target.checked)}
                  className="h-3.5 w-3.5 rounded border-neutral-300 accent-neutral-950"
                />
                <span>HITL Stop #2 (Approve search plan)</span>
              </label>
              <label className="inline-flex cursor-pointer items-center gap-1.5">
                <input
                  type="checkbox"
                  checked={includeStartups}
                  onChange={(e) => setIncludeStartups(e.target.checked)}
                  className="h-3.5 w-3.5 rounded border-neutral-300 accent-neutral-950"
                />
                <span>Include startup boards</span>
              </label>
            </div>
          </div>

          {savedPrefs &&
            (savedPrefs.preferred_currency ||
              savedPrefs.preferred_work_mode ||
              savedPrefs.preferred_experience) && (
              <div className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-md border border-[#eaeaea] bg-neutral-50 px-3 py-2 text-xs text-neutral-700">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-mono text-[10px] font-semibold tracking-wider text-neutral-500 uppercase">
                    LangGraph Store Memory
                  </span>
                  {savedPrefs.preferred_work_mode && (
                    <span className="rounded border border-[#eaeaea] bg-white px-2 py-0.5 font-mono text-[11px]">
                      mode={savedPrefs.preferred_work_mode}
                    </span>
                  )}
                  {savedPrefs.preferred_experience && (
                    <span className="rounded border border-[#eaeaea] bg-white px-2 py-0.5 font-mono text-[11px]">
                      exp={savedPrefs.preferred_experience}
                    </span>
                  )}
                  {savedPrefs.preferred_currency && (
                    <span className="rounded border border-[#eaeaea] bg-white px-2 py-0.5 font-mono text-[11px]">
                      currency={savedPrefs.preferred_currency}
                    </span>
                  )}
                  {savedPrefs.include_startups && (
                    <span className="rounded border border-[#eaeaea] bg-white px-2 py-0.5 font-mono text-[11px]">
                      startups=on
                    </span>
                  )}
                </div>
                <button
                  type="button"
                  onClick={handleClearMemory}
                  className="vercel-btn rounded border border-[#eaeaea] bg-white px-2 py-0.5 text-[11px] font-medium text-neutral-600 hover:border-neutral-400 hover:text-neutral-950"
                >
                  Reset memory
                </button>
              </div>
            )}

          {archivedRuns.length > 0 && (
            <div className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-md border border-[#eaeaea] bg-white px-3 py-2 text-xs">
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="font-mono text-[10px] font-semibold tracking-wider text-neutral-500 uppercase">
                  Archived Briefs ({archivedRuns.length}):
                </span>
                {archivedRuns.slice(0, 4).map((item) => (
                  <button
                    key={item.thread_id}
                    type="button"
                    onClick={() => {
                      setCompareOpen(false);
                      setRunData({
                        status: "completed",
                        thread_id: item.thread_id,
                        questions: [],
                        brief_json: item.brief_json,
                        brief_markdown: item.brief_markdown,
                      });
                      setPhase("completed");
                    }}
                    className="vercel-btn rounded border border-[#eaeaea] bg-neutral-50 px-2 py-0.5 text-[11px] font-medium text-neutral-800 hover:border-neutral-400"
                  >
                    {item.role} · {item.location}
                  </button>
                ))}
              </div>
              {archivedRuns.length >= 2 && (
                <button
                  type="button"
                  onClick={() => setCompareOpen((prev) => !prev)}
                  className="vercel-btn rounded border border-[#0070f3]/30 bg-sky-50 px-2.5 py-0.5 text-[11px] font-semibold text-[#0070f3] hover:bg-sky-100"
                >
                  {compareOpen ? "Close Compare" : "Compare Markets"}
                </button>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Live LangGraph Execution Monitor */}
      {(phase === "loading" || traceLog.length > 0) && (
        <section
          aria-label="Live agent activity trace"
          className="rounded-lg border border-[#eaeaea] bg-white p-5"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              {phase === "loading" && (
                <span
                  aria-hidden="true"
                  className="inline-block h-2 w-2 animate-pulse rounded-full bg-[#0070f3]"
                />
              )}
              <h2 className="text-sm font-semibold text-neutral-950">
                Agent Execution Monitor
              </h2>
            </div>

            <div className="flex items-center gap-2.5 font-mono text-xs tabular-nums text-neutral-600">
              {phase === "loading" && (
                <span className="rounded border border-sky-200 bg-sky-50 px-2 py-0.5 font-medium text-sky-800">
                  Running · {(elapsedMs / 1000).toFixed(1)}s
                </span>
              )}
              <span>{traceLog.length} event(s)</span>
              {traceLog.some((ev) => Boolean(ev.detail)) && (
                <button
                  type="button"
                  onClick={() => {
                    const anyClosed = traceLog.some((ev, i) => ev.detail && !expandedTraceRows[i]);
                    const next: Record<number, boolean> = {};
                    traceLog.forEach((ev, i) => {
                      if (ev.detail) next[i] = anyClosed;
                    });
                    setExpandedTraceRows(next);
                  }}
                  className="vercel-btn rounded border border-[#eaeaea] bg-neutral-50 px-2 py-0.5 text-[11px] font-medium text-neutral-700 hover:border-neutral-400"
                >
                  {traceLog.some((ev, i) => ev.detail && !expandedTraceRows[i])
                    ? "Expand all I/O"
                    : "Collapse all I/O"}
                </button>
              )}
              <button
                type="button"
                onClick={() => setTraceTerminalOpen((prev) => !prev)}
                className="vercel-btn rounded border border-[#eaeaea] bg-neutral-50 px-2 py-0.5 text-[11px] font-medium text-neutral-700 hover:border-neutral-400"
              >
                {traceTerminalOpen ? "Hide trace" : "Show trace"}
              </button>
            </div>
          </div>

          <div className="mt-3">
            <LangGraphPipeline
              executedNodes={executedNodes}
              activeNode={phase === "loading" ? activeTrace?.node : null}
              isPaused={phase === "paused"}
              pauseType={runData?.pause_type}
            />
          </div>

          {phase === "loading" && activeTrace && (
            <div className="mt-3 rounded-md border border-[#eaeaea] bg-neutral-50 px-3.5 py-2.5 text-xs text-neutral-900">
              <span className="font-semibold">Active: </span>
              <span>{activeTrace.message}</span>
              {activeTrace.detail && (
                <span className="ml-1 text-neutral-500">({activeTrace.detail})</span>
              )}
              <progress className="mt-2 h-1 w-full accent-neutral-950" aria-label="Agent progress" />
            </div>
          )}

          {traceTerminalOpen && traceLog.length > 0 && (
            <div className="mt-3 max-h-80 overflow-y-auto rounded-md border border-neutral-800 bg-[#0a0a0a] p-3 text-xs text-neutral-100">
              <ol className="space-y-1 font-mono">
                {traceLog.map((ev, idx) => {
                  const badge = KIND_BADGE[ev.kind] || KIND_BADGE.info;
                  const hasDetail = Boolean(ev.detail && ev.detail.trim().length > 0);
                  const isExpanded = Boolean(expandedTraceRows[idx]);
                  return (
                    <li
                      key={`${ev.node}-${ev.kind}-${idx}`}
                      className="rounded px-2 py-1 hover:bg-neutral-900"
                    >
                      <div className="flex flex-wrap items-start justify-between gap-2">
                        <div className="flex min-w-0 flex-1 items-start gap-2">
                          <span
                            className={`mt-0.5 shrink-0 rounded px-1.5 py-0.5 text-[10px] font-semibold ${badge.cls}`}
                          >
                            {badge.label}
                          </span>
                          <div className="min-w-0 flex-1 break-words">
                            {hasDetail ? (
                              <button
                                type="button"
                                aria-expanded={isExpanded}
                                onClick={() =>
                                  setExpandedTraceRows((prev) => ({
                                    ...prev,
                                    [idx]: !prev[idx],
                                  }))
                                }
                                className="flex w-full items-start gap-1.5 text-left text-neutral-100 hover:text-white"
                              >
                                <span className="mt-0.5 shrink-0 text-[10px] text-neutral-400">
                                  {isExpanded ? "▾" : "▸"}
                                </span>
                                <span className="flex-1">{ev.message}</span>
                                <span className="shrink-0 rounded border border-neutral-700 bg-neutral-900 px-1.5 py-0.2 text-[10px] text-neutral-400">
                                  {isExpanded ? "Hide I/O" : "Show I/O"}
                                </span>
                              </button>
                            ) : (
                              <span className="text-neutral-100">{ev.message}</span>
                            )}
                            {hasDetail && isExpanded && (
                              <pre className="mt-1.5 whitespace-pre-wrap break-all rounded border border-neutral-800 bg-neutral-950 px-2.5 py-1.5 font-mono text-[11px] text-neutral-300">
                                {ev.detail}
                              </pre>
                            )}
                          </div>
                        </div>
                        <span className="shrink-0 tabular-nums text-neutral-500">
                          +{(ev.elapsed_ms / 1000).toFixed(2)}s
                        </span>
                      </div>
                    </li>
                  );
                })}
              </ol>
              <div ref={traceBottomRef} />
            </div>
          )}
        </section>
      )}

      {/* Human-in-the-Loop Pause Card (Clarification OR Search Plan Approval) */}
      {phase === "paused" && runData && (
        <section
          aria-labelledby={clarifyHeadingId}
          className="rounded-lg border border-amber-300 bg-amber-50/70 p-6"
        >
          <p className="font-mono text-[11px] font-semibold tracking-wider text-amber-800 uppercase">
            {runData.pause_type === "approve_plan"
              ? `HITL Stop #2 (Plan Approval) · Thread ${runData.thread_id.slice(0, 8)}`
              : `HITL Stop #1 (Clarification) · Thread ${runData.thread_id.slice(0, 8)}`}
          </p>
          <h2
            id={clarifyHeadingId}
            ref={clarifyHeadingRef}
            tabIndex={-1}
            className="mt-1 text-xl font-semibold tracking-tight text-neutral-950"
          >
            {runData.pause_type === "approve_plan"
              ? "Review & Approve Search Plan"
              : "Clarification Needed Before Searching"}
          </h2>
          {runData.reason && <p className="mt-1 text-sm text-neutral-700">{runData.reason}</p>}

          {runData.pause_type === "approve_plan" && runData.search_plan ? (
            <form onSubmit={handleResumeRun} className="mt-4 space-y-3">
              <div className="grid gap-3 sm:grid-cols-2">
                <div>
                  <label className="block text-xs font-semibold text-neutral-900">
                    Primary Search Query
                  </label>
                  <input
                    type="text"
                    value={editedPrimaryQuery}
                    onChange={(e) => setEditedPrimaryQuery(e.target.value)}
                    className="mt-1 w-full rounded-md border border-[#d4d4d8] bg-white px-3 py-2 text-sm text-neutral-950"
                  />
                </div>
                <div>
                  <label className="block text-xs font-semibold text-neutral-900">
                    Alternative / Startup Queries (comma-separated)
                  </label>
                  <input
                    type="text"
                    value={editedAltQueries}
                    onChange={(e) => setEditedAltQueries(e.target.value)}
                    className="mt-1 w-full rounded-md border border-[#d4d4d8] bg-white px-3 py-2 text-sm text-neutral-950"
                  />
                </div>
              </div>
              <p className="font-mono text-xs text-neutral-600">
                country={runData.search_plan.country} · date_posted={runData.search_plan.date_posted} ·
                remote_only={String(runData.search_plan.remote_jobs_only)}
              </p>
              <div className="flex flex-wrap gap-2.5 pt-1">
                <button
                  type="submit"
                  className="vercel-btn min-h-10 rounded-md bg-neutral-950 px-4 py-2 text-sm font-medium text-white hover:bg-neutral-800"
                >
                  Approve &amp; Fetch Postings
                </button>
                <button
                  type="button"
                  onClick={handleReset}
                  className="vercel-btn min-h-10 rounded-md border border-[#eaeaea] bg-white px-4 py-2 text-sm font-medium text-neutral-700 hover:border-neutral-400"
                >
                  Cancel
                </button>
              </div>
            </form>
          ) : (
            <>
              <ol className="mt-4 list-decimal space-y-2 pl-5 text-sm font-medium text-neutral-900">
                {runData.questions.map((q, idx) => (
                  <li key={idx}>{q}</li>
                ))}
              </ol>

              <form onSubmit={handleResumeRun} className="mt-5 space-y-3">
                <label htmlFor={clarifyInputId} className="block text-sm font-semibold text-neutral-950">
                  Your clarification
                </label>
                <textarea
                  id={clarifyInputId}
                  name="answer"
                  rows={2}
                  maxLength={1000}
                  value={answerText}
                  onChange={(e) => setAnswerText(e.target.value)}
                  placeholder="e.g., Remote or Hybrid, 2-4 years experience (leave blank for default)"
                  className="w-full rounded-md border border-[#d4d4d8] bg-white px-3.5 py-2 text-base text-neutral-950 placeholder:text-neutral-400"
                />
                <div className="flex flex-wrap gap-2.5">
                  <button
                    type="submit"
                    className="vercel-btn min-h-10 rounded-md bg-neutral-950 px-4 py-2 text-sm font-medium text-white hover:bg-neutral-800"
                  >
                    Resume Agent
                  </button>
                  <button
                    type="button"
                    onClick={handleReset}
                    className="vercel-btn min-h-10 rounded-md border border-[#eaeaea] bg-white px-4 py-2 text-sm font-medium text-neutral-700 hover:border-neutral-400"
                  >
                    Cancel
                  </button>
                </div>
              </form>
            </>
          )}
        </section>
      )}

      {/* Side-by-Side Comparison View */}
      {compareOpen && archivedRuns.length >= 2 && (
        <CompareBriefsView runs={archivedRuns} onClose={() => setCompareOpen(false)} />
      )}

      {/* Final Structured Market Brief */}
      {!compareOpen && phase === "completed" && runData?.brief_json && (
        <MarketBriefView
          brief={runData.brief_json}
          markdown={runData.brief_markdown || ""}
          executedNodes={executedNodes}
          canCompare={archivedRuns.length >= 2}
          onOpenCompare={() => setCompareOpen(true)}
          onReset={handleReset}
        />
      )}
    </div>
  );
}
