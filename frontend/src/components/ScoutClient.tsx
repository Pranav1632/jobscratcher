"use client";

import { useEffect, useId, useRef, useState } from "react";
import { MarketBriefView } from "@/components/MarketBriefView";
import type { RunResponse } from "@/types/brief";

const PRESETS = [
  { label: "Clear: Data Analyst, Bangalore", value: "Data Analyst, Bangalore" },
  { label: "Ambiguous (HITL): Engineer, Texas", value: "Engineer, Texas" },
  { label: "North America: Backend Engineer, Austin TX", value: "Senior Backend Engineer in Austin, TX" },
];

export function ScoutClient() {
  const [requestText, setRequestText] = useState("");
  const [answerText, setAnswerText] = useState("");
  const [phase, setPhase] = useState<"idle" | "loading" | "paused" | "completed">("idle");
  const [runData, setRunData] = useState<RunResponse | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [fieldError, setFieldError] = useState<string | null>(null);

  const requestInputId = useId();
  const requestHelpId = useId();
  const requestErrId = useId();
  const clarifyHeadingId = useId();
  const clarifyInputId = useId();

  const requestInputRef = useRef<HTMLInputElement>(null);
  const clarifyHeadingRef = useRef<HTMLHeadingElement>(null);

  useEffect(() => {
    if (phase === "paused") {
      clarifyHeadingRef.current?.focus();
    }
  }, [phase]);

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
    setPhase("loading");

    try {
      const resp = await fetch("/api/runs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ request: trimmed }),
      });
      const payload = await resp.json();
      if (!resp.ok) {
        throw new Error(payload?.detail || `Request failed with HTTP ${resp.status}`);
      }
      const data = payload as RunResponse;
      setRunData(data);
      setPhase(data.status === "paused" ? "paused" : "completed");
      setAnswerText("");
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
    setPhase("loading");

    try {
      const resp = await fetch(`/api/runs/${encodeURIComponent(runData.thread_id)}/resume`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ answer: answerText.trim() }),
      });
      const payload = await resp.json();
      if (!resp.ok) {
        throw new Error(payload?.detail || `Resume failed with HTTP ${resp.status}`);
      }
      const data = payload as RunResponse;
      setRunData(data);
      setPhase(data.status === "paused" ? "paused" : "completed");
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to resume paused workflow.");
      setPhase("paused");
    }
  }

  function handleReset() {
    setPhase("idle");
    setRunData(null);
    setErrorMsg(null);
    setFieldError(null);
    setAnswerText("");
    requestInputRef.current?.focus();
  }

  return (
    <div className="space-y-6">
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

      {/* Loading Indicator */}
      {phase === "loading" && (
        <div className="rounded-2xl border border-indigo-100 bg-indigo-50/70 p-6 text-sm text-indigo-950">
          <p className="font-semibold">Running LangGraph workflow...</p>
          <p className="mt-1 text-xs text-indigo-800">
            Parsing request, calling JSearch API, deduplicating postings, and computing market brief.
          </p>
          <progress className="mt-3 h-2 w-full accent-indigo-600" aria-label="Agent progress" />
        </div>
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
