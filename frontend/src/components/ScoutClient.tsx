"use client";

import { useEffect, useId, useRef, useState } from "react";
import { MarketBriefView } from "@/components/MarketBriefView";
import type { AgentTraceEvent, NodeProgressEvent, RunResponse } from "@/types/brief";

const PRESETS = [
  { label: "Clear: Data Analyst, Bangalore", value: "Data Analyst, Bangalore" },
  { label: "Ambiguous (HITL): Engineer, Texas", value: "Engineer, Texas" },
  { label: "North America: Backend Engineer, Austin TX", value: "Senior Backend Engineer in Austin, TX" },
];

const KIND_BADGE: Record<AgentTraceEvent["kind"], { label: string; cls: string }> = {
  step: { label: "STEP", cls: "bg-indigo-100 text-indigo-800" },
  llm: { label: "GEMINI", cls: "bg-violet-100 text-violet-800" },
  tool: { label: "JSEARCH", cls: "bg-sky-100 text-sky-800" },
  retry: { label: "RETRY", cls: "bg-amber-100 text-amber-800" },
  warn: { label: "WARN", cls: "bg-rose-100 text-rose-800" },
  info: { label: "INFO", cls: "bg-slate-200 text-slate-700" },
  done: { label: "DONE", cls: "bg-emerald-100 text-emerald-800" },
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
          const parsed = JSON.parse(dataLines.join("\n"));
          if (eventName === "trace") {
            handlers.onTrace(parsed as AgentTraceEvent);
          } else if (eventName === "node") {
            handlers.onNode(parsed as NodeProgressEvent);
          } else if (eventName === "paused") {
            handlers.onPaused(parsed as RunResponse);
          } else if (eventName === "completed") {
            handlers.onCompleted(parsed as RunResponse);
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
  const [phase, setPhase] = useState<"idle" | "loading" | "paused" | "completed">("idle");
  const [runData, setRunData] = useState<RunResponse | null>(null);
  const [traceLog, setTraceLog] = useState<AgentTraceEvent[]>([]);
  const [elapsedMs, setElapsedMs] = useState(0);
  const [liveStatus, setLiveStatus] = useState("");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [fieldError, setFieldError] = useState<string | null>(null);

  const requestInputId = useId();
  const requestHelpId = useId();
  const requestErrId = useId();
  const clarifyHeadingId = useId();
  const clarifyInputId = useId();

  const requestInputRef = useRef<HTMLInputElement>(null);
  const clarifyHeadingRef = useRef<HTMLHeadingElement>(null);
  const traceBottomRef = useRef<HTMLDivElement>(null);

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

  async function handleStartRun(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const trimmed = requestText.trim();
    if (!trimmed) {
      setFieldError("Please enter a job role and location (e.g. 'Data Analyst, Bangalore').");
      requestInputRef.current?.focus();
      return;
    }

    setFieldError(null);
    setErrorMsg(null);
    setTraceLog([
      {
        kind: "step",
        node: "client",
        message: `Dispatching request to LangGraph: "${trimmed}"`,
        elapsed_ms: 0,
      },
    ]);
    setLiveStatus("Starting LangGraph workflow.");
    setPhase("loading");

    try {
      const resp = await fetch("/api/runs/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ request: trimmed }),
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
          setLiveStatus("Workflow paused for human clarification.");
        },
        onCompleted: (data) => {
          setRunData(data);
          setPhase("completed");
          setLiveStatus("Talent market brief generated.");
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

  async function handleResumeRun(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (!runData?.thread_id) return;

    setErrorMsg(null);
    pushTrace({
      kind: "step",
      node: "clarify_user",
      message: `Resuming thread ${runData.thread_id.slice(0, 8)} with answer: "${answerText.trim() || "(default)"}"`,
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
          body: JSON.stringify({ answer: answerText.trim() }),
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
          setLiveStatus("Workflow paused for additional clarification.");
        },
        onCompleted: (data) => {
          setRunData(data);
          setPhase("completed");
          setLiveStatus("Talent market brief generated.");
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
          className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-900"
        >
          <p className="font-semibold">Run Error</p>
          <p className="mt-1">{errorMsg}</p>
        </div>
      )}

      {/* Search Request Card */}
      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <search>
          <form onSubmit={handleStartRun} noValidate className="space-y-4">
            <div className="flex flex-col gap-1.5">
              <label htmlFor={requestInputId} className="text-sm font-semibold text-slate-900">
                Hiring Request <span aria-hidden="true" className="text-rose-600">*</span>
              </label>
              <p id={requestHelpId} className="text-xs text-slate-500">
                Include a target role and location. Ambiguous inputs like &ldquo;Engineer, Texas&rdquo; will
                pause for human clarification.
              </p>
              <div className="mt-1 flex flex-col gap-3 sm:flex-row">
                <input
                  ref={requestInputRef}
                  id={requestInputId}
                  name="request"
                  type="search"
                  required
                  value={requestText}
                  onChange={(e) => {
                    setRequestText(e.target.value);
                    if (fieldError) setFieldError(null);
                  }}
                  aria-invalid={fieldError ? "true" : undefined}
                  aria-describedby={fieldError ? `${requestHelpId} ${requestErrId}` : requestHelpId}
                  placeholder="e.g., Data Analyst, Bangalore or Engineer, Texas"
                  className="min-h-12 flex-1 rounded-xl border border-slate-300 bg-white px-4 py-2.5 text-base text-slate-900 placeholder:text-slate-400"
                />
                <button
                  type="submit"
                  disabled={phase === "loading"}
                  className="min-h-12 shrink-0 rounded-xl bg-indigo-600 px-6 py-2.5 text-sm font-semibold text-white hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-60"
                >
                  {phase === "loading" ? "Scouting Market..." : "Run Scout Agent"}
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

        <div className="mt-4 flex flex-wrap items-center gap-2">
          <span className="text-xs font-medium text-slate-500">Try sample:</span>
          {PRESETS.map((preset) => (
            <button
              key={preset.value}
              type="button"
              onClick={() => {
                setRequestText(preset.value);
                setFieldError(null);
              }}
              className="min-h-9 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100"
            >
              {preset.label}
            </button>
          ))}
        </div>
      </div>

      {/* Live Antigravity-Style Agent Activity Monitor */}
      {(phase === "loading" || traceLog.length > 0) && (
        <section
          aria-label="Live agent activity trace"
          className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2.5">
              {phase === "loading" && (
                <span
                  aria-hidden="true"
                  className="inline-block h-2.5 w-2.5 animate-pulse rounded-full bg-indigo-600"
                />
              )}
              <h2 className="text-sm font-semibold text-slate-900">
                Live Agent Execution Monitor
              </h2>
            </div>

            <div className="flex items-center gap-3 text-xs font-mono tabular-nums text-slate-600">
              {phase === "loading" && (
                <span className="rounded-md bg-indigo-50 px-2 py-0.5 font-semibold text-indigo-700">
                  Running · {(elapsedMs / 1000).toFixed(1)}s
                </span>
              )}
              <span>{traceLog.length} event(s)</span>
            </div>
          </div>

          {phase === "loading" && activeTrace && (
            <div className="mt-3 rounded-xl border border-indigo-100 bg-indigo-50/70 px-3.5 py-2.5 text-xs text-indigo-950">
              <span className="font-semibold">Current activity: </span>
              <span>{activeTrace.message}</span>
              {activeTrace.detail && (
                <span className="ml-1 text-indigo-700">({activeTrace.detail})</span>
              )}
              <progress className="mt-2 h-1.5 w-full accent-indigo-600" aria-label="Agent progress" />
            </div>
          )}

          {traceLog.length > 0 && (
            <div className="mt-3 max-h-72 overflow-y-auto rounded-xl border border-slate-100 bg-slate-950 p-3 text-xs text-slate-100">
              <ol className="space-y-1.5 font-mono">
                {traceLog.map((ev, idx) => {
                  const badge = KIND_BADGE[ev.kind] || KIND_BADGE.info;
                  return (
                    <li
                      key={`${ev.node}-${ev.kind}-${idx}`}
                      className="flex flex-wrap items-start justify-between gap-2 rounded-md px-2 py-1 hover:bg-slate-900/70"
                    >
                      <div className="flex min-w-0 flex-1 items-start gap-2">
                        <span
                          className={`mt-0.5 shrink-0 rounded px-1.5 py-0.5 text-[10px] font-bold tracking-wide ${badge.cls}`}
                        >
                          {badge.label}
                        </span>
                        <div className="min-w-0 break-words">
                          <span className="text-slate-100">{ev.message}</span>
                          {ev.detail && (
                            <span className="block text-[11px] text-slate-400">{ev.detail}</span>
                          )}
                        </div>
                      </div>
                      <span className="shrink-0 tabular-nums text-slate-400">
                        +{(ev.elapsed_ms / 1000).toFixed(2)}s
                      </span>
                    </li>
                  );
                })}
              </ol>
              <div ref={traceBottomRef} />
            </div>
          )}
        </section>
      )}

      {/* Human-in-the-Loop Clarify Pause Card */}
      {phase === "paused" && runData && (
        <section
          aria-labelledby={clarifyHeadingId}
          className="rounded-2xl border-2 border-amber-300 bg-amber-50/60 p-6 shadow-sm"
        >
          <p className="text-xs font-semibold tracking-wider text-amber-800 uppercase">
            Human-in-the-Loop Pause · Thread {runData.thread_id.slice(0, 8)}
          </p>
          <h2
            id={clarifyHeadingId}
            ref={clarifyHeadingRef}
            tabIndex={-1}
            className="mt-1 text-xl font-bold text-slate-900"
          >
            Clarification Needed Before Searching
          </h2>
          {runData.reason && <p className="mt-1 text-sm text-slate-700">{runData.reason}</p>}

          <ol className="mt-4 list-decimal space-y-2 pl-5 text-sm font-medium text-slate-900">
            {runData.questions.map((q, idx) => (
              <li key={idx}>{q}</li>
            ))}
          </ol>

          <form onSubmit={handleResumeRun} className="mt-5 space-y-3">
            <label htmlFor={clarifyInputId} className="block text-sm font-semibold text-slate-900">
              Your clarification
            </label>
            <textarea
              id={clarifyInputId}
              name="answer"
              rows={2}
              value={answerText}
              onChange={(e) => setAnswerText(e.target.value)}
              placeholder="e.g., Software Engineer in Austin, TX (leave blank to let agent pick a sensible default)"
              className="w-full rounded-xl border border-slate-300 bg-white px-4 py-2.5 text-base text-slate-900 placeholder:text-slate-400"
            />
            <div className="flex flex-wrap gap-3">
              <button
                type="submit"
                className="min-h-11 rounded-xl bg-amber-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-amber-700"
              >
                Resume Agent
              </button>
              <button
                type="button"
                onClick={handleReset}
                className="min-h-11 rounded-xl border border-slate-300 bg-white px-4 py-2.5 text-sm font-medium text-slate-700 hover:bg-slate-50"
              >
                Cancel
              </button>
            </div>
          </form>
        </section>
      )}

      {/* Final Structured Market Brief */}
      {phase === "completed" && runData?.brief_json && (
        <MarketBriefView
          brief={runData.brief_json}
          markdown={runData.brief_markdown || ""}
          onReset={handleReset}
        />
      )}
    </div>
  );
}
