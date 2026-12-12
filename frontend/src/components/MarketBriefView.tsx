"use client";

import { useId, useState } from "react";
import type { ConfidenceLevel, MarketBrief, OutlookStatus } from "@/types/brief";

interface MarketBriefViewProps {
  brief: MarketBrief;
  markdown: string;
  onReset: () => void;
}

const OUTLOOK_STYLES: Record<OutlookStatus, string> = {
  Favourable: "bg-emerald-50 text-emerald-800 border-emerald-200",
  Competitive: "bg-amber-50 text-amber-800 border-amber-200",
  "Hard to fill": "bg-rose-50 text-rose-800 border-rose-200",
};

const CONFIDENCE_STYLES: Record<ConfidenceLevel, string> = {
  High: "bg-emerald-100 text-emerald-800",
  Medium: "bg-amber-100 text-amber-800",
  Low: "bg-slate-200 text-slate-700",
};

function formatCurrency(val: number | null, currency: string): string {
  if (val === null || val === undefined) return "N/A";
  return `${currency} ${Math.round(val).toLocaleString("en-US")}`;
}

function downloadTextFile(filename: string, content: string, mimeType: string): void {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  URL.revokeObjectURL(url);
}

export function MarketBriefView({ brief, markdown, onReset }: MarketBriefViewProps) {
  const [copied, setCopied] = useState(false);
  const skillsCaptionId = useId();
  const { compensation: comp, hiring_outlook: outlook, recommendations: rec, run_notes: notes } = brief;

  const slug = `${brief.role}_${brief.location}`
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/^_|_$/g, "");

  async function handleCopyMarkdown() {
    try {
      await navigator.clipboard.writeText(markdown);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      // Clipboard API may be blocked on non-HTTPS origins; fallback to download
      downloadTextFile(`${slug || "market_brief"}.md`, markdown, "text/markdown");
    }
  }

  return (
    <section aria-label="Talent Market Brief" className="space-y-6">
      {/* Header Banner */}
      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <p className="text-xs font-semibold tracking-wider text-indigo-600 uppercase">
              Talent Market Brief
            </p>
            <h2 className="mt-1 text-2xl font-bold text-slate-900">
              {brief.role} — {brief.location}
            </h2>
          </div>

          <div
            className={`inline-flex items-center gap-2 rounded-full border px-3.5 py-1.5 text-sm font-semibold ${OUTLOOK_STYLES[outlook.status]}`}
          >
            <span>Outlook: {outlook.status}</span>
          </div>
        </div>

        <p className="mt-2 text-sm text-slate-600">{outlook.reason}</p>

        <div className="mt-5 flex flex-wrap gap-2.5">
          <button
            type="button"
            onClick={handleCopyMarkdown}
            className="min-h-11 rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50"
          >
            {copied ? "Copied Markdown" : "Copy Markdown"}
          </button>
          <button
            type="button"
            onClick={() => downloadTextFile(`${slug || "brief"}.md`, markdown, "text/markdown")}
            className="min-h-11 rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50"
          >
            Download .md
          </button>
          <button
            type="button"
            onClick={() =>
              downloadTextFile(`${slug || "brief"}.json`, JSON.stringify(brief, null, 2), "application/json")
            }
            className="min-h-11 rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50"
          >
            Download .json
          </button>
          <button
            type="button"
            onClick={onReset}
            className="min-h-11 rounded-lg bg-slate-900 px-4 py-2 text-sm font-medium text-white hover:bg-slate-800"
          >
            New Search
          </button>
        </div>
      </div>

      {/* KPI Strip */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <p className="text-xs font-medium text-slate-500 uppercase">Unique Postings</p>
          <p className="mt-1 text-2xl font-bold tabular-nums text-slate-900">
            {notes.postings_analysed}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            from {notes.postings_fetched} raw fetched
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <p className="text-xs font-medium text-slate-500 uppercase">Median Annual Pay</p>
          <p className="mt-1 text-2xl font-bold tabular-nums text-slate-900">
            {formatCurrency(comp.median_salary, comp.currency)}
          </p>
          <p className="mt-1 text-xs text-slate-500">{comp.period} normalized</p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <p className="text-xs font-medium text-slate-500 uppercase">Middle 50% (Q1–Q3)</p>
          <p className="mt-1 text-lg font-bold tabular-nums text-slate-900">
            {comp.q1_salary !== null && comp.q3_salary !== null
              ? `${formatCurrency(comp.q1_salary, comp.currency)} – ${Math.round(comp.q3_salary).toLocaleString("en-US")}`
              : "Insufficient data"}
          </p>
          <p className="mt-1 text-xs text-slate-500">Interquartile pay band</p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <p className="text-xs font-medium text-slate-500 uppercase">Pay Disclosure Rate</p>
          <p className="mt-1 text-2xl font-bold tabular-nums text-slate-900">
            {comp.disclosure_rate_pct.toFixed(1)}%
          </p>
          <p className="mt-1 text-xs text-slate-500">
            {comp.disclosed_postings} / {notes.postings_analysed} postings
          </p>
        </div>
      </div>

      {/* Summary & Recommendations */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm lg:col-span-2">
          <h3 className="text-base font-semibold text-slate-900">Executive Summary</h3>
          <p className="mt-2 leading-relaxed text-slate-700">{brief.summary}</p>

          <h3 className="mt-6 text-base font-semibold text-slate-900">Evidence-Backed Insights</h3>
          <ul className="mt-3 space-y-3">
            {brief.insights.map((item, i) => (
              <li
                key={i}
                className="flex flex-col gap-1.5 rounded-xl border border-slate-100 bg-slate-50 p-3.5 sm:flex-row sm:items-start sm:justify-between"
              >
                <span className="text-sm text-slate-800">{item.finding}</span>
                <span
                  className={`inline-flex shrink-0 items-center rounded-full px-2.5 py-0.5 text-xs font-semibold ${CONFIDENCE_STYLES[item.confidence]}`}
                >
                  {item.confidence} · {item.posting_count} postings
                </span>
              </li>
            ))}
          </ul>
        </div>

        <div className="space-y-6">
          <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
            <h3 className="text-base font-semibold text-slate-900">CSM Recommendations</h3>
            <dl className="mt-3 space-y-3 text-sm">
              <div>
                <dt className="font-medium text-slate-500">Suggested Job Title</dt>
                <dd className="mt-0.5 font-semibold text-slate-900">{rec.suggested_title}</dd>
              </div>
              <div>
                <dt className="font-medium text-slate-500">Recommended Salary Band</dt>
                <dd className="mt-0.5 font-semibold text-slate-900">{rec.salary_band}</dd>
              </div>
              <div>
                <dt className="font-medium text-slate-500">Lead JD Skills</dt>
                <dd className="mt-1.5 flex flex-wrap gap-1.5">
                  {rec.top_skills.length > 0 ? (
                    rec.top_skills.map((skill) => (
                      <span
                        key={skill}
                        className="rounded-md bg-indigo-50 px-2.5 py-1 text-xs font-medium text-indigo-700"
                      >
                        {skill}
                      </span>
                    ))
                  ) : (
                    <span className="text-slate-500">N/A</span>
                  )}
                </dd>
              </div>
            </dl>
          </div>

          <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
            <h3 className="text-base font-semibold text-slate-900">Top Hiring Employers</h3>
            {brief.top_employers.length > 0 ? (
              <ul className="mt-3 space-y-2 text-sm">
                {brief.top_employers.map((emp) => (
                  <li key={emp.name} className="flex items-center justify-between text-slate-700">
                    <span className="truncate pr-2 font-medium">{emp.name}</span>
                    <span className="tabular-nums text-slate-500">{emp.count}</span>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="mt-2 text-sm text-slate-500">No employer names disclosed.</p>
            )}
          </div>
        </div>
      </div>

      {/* Top Requested Skills Responsive Table */}
      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <h3 className="text-base font-semibold text-slate-900">Top Requested Skills</h3>
        {brief.top_skills.length > 0 ? (
          <div
            tabIndex={0}
            role="region"
            aria-labelledby={skillsCaptionId}
            className="table-wrapper mt-3 rounded-xl border border-slate-200"
          >
            <table className="skills-table text-left text-sm">
              <caption id={skillsCaptionId} className="visually-hidden">
                Top requested skills counted once per unique job posting
              </caption>
              <thead className="border-b border-slate-200 text-xs font-semibold tracking-wide text-slate-600 uppercase">
                <tr>
                  <th scope="col" className="px-4 py-3">
                    Skill
                  </th>
                  <th scope="col" className="px-4 py-3 text-right">
                    Postings
                  </th>
                  <th scope="col" className="px-4 py-3 text-right">
                    Share
                  </th>
                  <th scope="col" className="px-4 py-3 text-right">
                    Confidence
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {brief.top_skills.map((sk) => (
                  <tr key={sk.name}>
                    <th scope="row" className="px-4 py-3 font-medium text-slate-900">
                      {sk.name}
                    </th>
                    <td className="px-4 py-3 text-right tabular-nums text-slate-700">
                      {sk.count}
                    </td>
                    <td className="px-4 py-3 text-right tabular-nums text-slate-700">
                      {sk.share_pct.toFixed(1)}%
                    </td>
                    <td className="px-4 py-3 text-right">
                      <span
                        className={`inline-flex rounded-full px-2.5 py-0.5 text-xs font-semibold ${CONFIDENCE_STYLES[sk.confidence]}`}
                      >
                        {sk.confidence}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="mt-2 text-sm text-slate-500">
            No recurring skills extracted from the available postings.
          </p>
        )}
      </div>

      {/* Run Notes & Audit Trail */}
      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <h3 className="text-base font-semibold text-slate-900">Run Notes & Audit Trail</h3>
        <div className="mt-4 grid grid-cols-1 gap-6 md:grid-cols-2">
          <div>
            <h4 className="text-xs font-semibold tracking-wide text-slate-500 uppercase">
              Clarifying Q&A (HITL)
            </h4>
            {notes.questions_and_answers.length > 0 ? (
              <ul className="mt-2 space-y-2 text-sm text-slate-700">
                {notes.questions_and_answers.map((qa, idx) => (
                  <li key={idx} className="rounded-lg bg-slate-50 p-3">
                    <p className="font-medium text-slate-900">Q: {qa.question}</p>
                    <p className="mt-1 text-slate-700">A: {qa.answer}</p>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="mt-2 text-sm text-slate-500">
                None — request was clear, so the clarifying pause was skipped.
              </p>
            )}
          </div>

          <div>
            <h4 className="text-xs font-semibold tracking-wide text-slate-500 uppercase">
              Search Stats & Assumptions
            </h4>
            <p className="mt-2 text-sm text-slate-700">
              Fetched <strong>{notes.postings_fetched}</strong> raw postings, analysed{" "}
              <strong>{notes.postings_analysed}</strong> unique postings, with{" "}
              <strong>{notes.search_retries}</strong> broadening retry(s).
            </p>
            {notes.assumptions.length > 0 && (
              <ul className="mt-2 list-disc space-y-1 pl-5 text-xs text-slate-600">
                {notes.assumptions.map((a, idx) => (
                  <li key={idx}>{a}</li>
                ))}
              </ul>
            )}
            {notes.errors_encountered.length > 0 && (
              <div className="mt-3 rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900">
                <p className="font-semibold">API Warnings</p>
                <ul className="mt-1 list-disc space-y-1 pl-4">
                  {notes.errors_encountered.map((err, idx) => (
                    <li key={idx}>{err}</li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
