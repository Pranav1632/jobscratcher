"use client";

import { useId, useState } from "react";
import {
  LangGraphPipeline,
  RecencyChart,
  SalaryRangeChart,
  SkillsBarChart,
  TitleClustersCard,
} from "@/components/AnalyticsCharts";
import { KnowledgeGraph } from "@/components/KnowledgeGraph";
import type { ConfidenceLevel, MarketBrief, OutlookStatus } from "@/types/brief";

interface MarketBriefViewProps {
  brief: MarketBrief;
  markdown: string;
  executedNodes?: string[];
  onReset: () => void;
}

const OUTLOOK_STYLES: Record<OutlookStatus, string> = {
  Favourable: "border-emerald-200 bg-emerald-50 text-emerald-900",
  Competitive: "border-amber-200 bg-amber-50 text-amber-900",
  "Hard to fill": "border-rose-200 bg-rose-50 text-rose-900",
};

const CONFIDENCE_STYLES: Record<ConfidenceLevel, string> = {
  High: "bg-emerald-50 text-emerald-800 border border-emerald-200",
  Medium: "bg-amber-50 text-amber-800 border border-amber-200",
  Low: "bg-neutral-100 text-neutral-700 border border-neutral-200",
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

export function MarketBriefView({
  brief,
  markdown,
  executedNodes = [],
  onReset,
}: MarketBriefViewProps) {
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
      downloadTextFile(`${slug || "market_brief"}.md`, markdown, "text/markdown");
    }
  }

  return (
    <section aria-label="Talent Market Brief" className="space-y-6">
      {/* Brief Header */}
      <div className="rounded-lg border border-[#eaeaea] bg-white p-6">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <p className="font-mono text-[11px] font-semibold tracking-wider text-neutral-500 uppercase">
              Talent Market Brief
            </p>
            <h2 className="mt-1 text-2xl font-semibold tracking-tight text-neutral-950">
              {brief.role} — {brief.location}
            </h2>
          </div>

          <div
            className={`inline-flex items-center gap-2 rounded-full border px-3 py-1 text-xs font-semibold ${OUTLOOK_STYLES[outlook.status]}`}
          >
            <span>Outlook: {outlook.status}</span>
          </div>
        </div>

        <p className="mt-2 text-sm text-neutral-600">{outlook.reason}</p>

        {executedNodes.length > 0 && (
          <div className="mt-4 border-t border-[#eaeaea] pt-4">
            <p className="mb-2 font-mono text-[11px] font-medium text-neutral-500 uppercase">
              Executed LangGraph Path
            </p>
            <LangGraphPipeline executedNodes={executedNodes} onlyExecuted />
          </div>
        )}

        <div className="mt-5 flex flex-wrap gap-2">
          <button
            type="button"
            onClick={handleCopyMarkdown}
            className="vercel-btn min-h-10 rounded-md border border-[#eaeaea] bg-white px-3.5 py-2 text-xs font-medium text-neutral-800 hover:border-neutral-400"
          >
            {copied ? "Copied Markdown" : "Copy Markdown"}
          </button>
          <button
            type="button"
            onClick={() => downloadTextFile(`${slug || "brief"}.md`, markdown, "text/markdown")}
            className="vercel-btn min-h-10 rounded-md border border-[#eaeaea] bg-white px-3.5 py-2 text-xs font-medium text-neutral-800 hover:border-neutral-400"
          >
            Download .md
          </button>
          <button
            type="button"
            onClick={() =>
              downloadTextFile(`${slug || "brief"}.json`, JSON.stringify(brief, null, 2), "application/json")
            }
            className="vercel-btn min-h-10 rounded-md border border-[#eaeaea] bg-white px-3.5 py-2 text-xs font-medium text-neutral-800 hover:border-neutral-400"
          >
            Download .json
          </button>
          <button
            type="button"
            onClick={onReset}
            className="vercel-btn min-h-10 rounded-md bg-neutral-950 px-4 py-2 text-xs font-medium text-white hover:bg-neutral-800"
          >
            New Search
          </button>
        </div>
      </div>

      {/* KPI Strip */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-lg border border-[#eaeaea] bg-white p-4">
          <p className="font-mono text-[11px] font-medium text-neutral-500 uppercase">
            Unique Postings
          </p>
          <p className="mt-1.5 text-2xl font-semibold tracking-tight tabular-nums text-neutral-950">
            {notes.postings_analysed}
          </p>
          <p className="mt-1 text-xs text-neutral-500">
            from {notes.postings_fetched} raw fetched
          </p>
        </div>

        <div className="rounded-lg border border-[#eaeaea] bg-white p-4">
          <p className="font-mono text-[11px] font-medium text-neutral-500 uppercase">
            Median Annual Pay
          </p>
          <p className="mt-1.5 text-2xl font-semibold tracking-tight tabular-nums text-neutral-950">
            {formatCurrency(comp.median_salary, comp.currency)}
          </p>
          <p className="mt-1 text-xs text-neutral-500">{comp.period} normalized</p>
        </div>

        <div className="rounded-lg border border-[#eaeaea] bg-white p-4">
          <p className="font-mono text-[11px] font-medium text-neutral-500 uppercase">
            Middle 50% (Q1–Q3)
          </p>
          <p className="mt-1.5 text-lg font-semibold tracking-tight tabular-nums text-neutral-950">
            {comp.q1_salary !== null && comp.q3_salary !== null
              ? `${formatCurrency(comp.q1_salary, comp.currency)} – ${Math.round(comp.q3_salary).toLocaleString("en-US")}`
              : "Insufficient data"}
          </p>
          <p className="mt-1 text-xs text-neutral-500">Interquartile pay band</p>
        </div>

        <div className="rounded-lg border border-[#eaeaea] bg-white p-4">
          <p className="font-mono text-[11px] font-medium text-neutral-500 uppercase">
            Pay Disclosure Rate
          </p>
          <p className="mt-1.5 text-2xl font-semibold tracking-tight tabular-nums text-neutral-950">
            {comp.disclosure_rate_pct.toFixed(1)}%
          </p>
          <p className="mt-1 text-xs text-neutral-500">
            {comp.disclosed_postings} / {notes.postings_analysed} postings
          </p>
        </div>
      </div>

      {/* Visual Analytics Row: Salary Plot + Posting Recency + Skills Bar */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <div className="rounded-lg border border-[#eaeaea] bg-white p-5">
          <h3 className="text-sm font-semibold text-neutral-950">Salary Distribution</h3>
          <p className="mb-3 text-xs text-neutral-500">Min, Q1–Q3 band & median</p>
          <SalaryRangeChart comp={comp} />
        </div>

        <div className="rounded-lg border border-[#eaeaea] bg-white p-5">
          <h3 className="text-sm font-semibold text-neutral-950">Posting Recency</h3>
          <p className="mb-3 text-xs text-neutral-500">Freshness across analysed jobs</p>
          <RecencyChart recency={brief.recency} />
        </div>

        <div className="rounded-lg border border-[#eaeaea] bg-white p-5">
          <h3 className="text-sm font-semibold text-neutral-950">Skill Demand Share</h3>
          <p className="mb-3 text-xs text-neutral-500">Share of unique postings</p>
          <SkillsBarChart skills={brief.top_skills} />
        </div>
      </div>

      {/* Interactive Knowledge Graph */}
      <KnowledgeGraph graph={brief.knowledge_graph} />

      {/* Summary, Insights, Recommendations, Employers & Semantic Clusters */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <div className="rounded-lg border border-[#eaeaea] bg-white p-6 lg:col-span-2">
          <h3 className="text-sm font-semibold text-neutral-950">Executive Summary</h3>
          <p className="mt-2 text-sm leading-relaxed text-neutral-700">{brief.summary}</p>

          <h3 className="mt-6 text-sm font-semibold text-neutral-950">
            Evidence-Backed Insights
          </h3>
          <ul className="mt-3 space-y-2.5">
            {brief.insights.map((item, i) => (
              <li
                key={i}
                className="flex flex-col gap-2 rounded-md border border-[#eaeaea] bg-neutral-50/60 p-3.5 sm:flex-row sm:items-start sm:justify-between"
              >
                <span className="text-sm text-neutral-800">{item.finding}</span>
                <span
                  className={`inline-flex shrink-0 items-center rounded px-2 py-0.5 font-mono text-[11px] font-medium ${CONFIDENCE_STYLES[item.confidence]}`}
                >
                  {item.confidence} · {item.posting_count}
                </span>
              </li>
            ))}
          </ul>
        </div>

        <div className="space-y-4">
          <div className="rounded-lg border border-[#eaeaea] bg-white p-5">
            <h3 className="text-sm font-semibold text-neutral-950">CSM Recommendations</h3>
            <dl className="mt-3 space-y-3 text-sm">
              <div>
                <dt className="text-xs font-medium text-neutral-500">Suggested Job Title</dt>
                <dd className="mt-0.5 font-semibold text-neutral-950">{rec.suggested_title}</dd>
              </div>
              <div>
                <dt className="text-xs font-medium text-neutral-500">Recommended Salary Band</dt>
                <dd className="mt-0.5 font-semibold text-neutral-950">{rec.salary_band}</dd>
              </div>
              <div>
                <dt className="text-xs font-medium text-neutral-500">Lead JD Skills</dt>
                <dd className="mt-1.5 flex flex-wrap gap-1.5">
                  {rec.top_skills.length > 0 ? (
                    rec.top_skills.map((skill) => (
                      <span
                        key={skill}
                        className="rounded border border-[#eaeaea] bg-neutral-50 px-2 py-0.5 text-xs font-medium text-neutral-800"
                      >
                        {skill}
                      </span>
                    ))
                  ) : (
                    <span className="text-neutral-500">N/A</span>
                  )}
                </dd>
              </div>
            </dl>
          </div>

          <div className="rounded-lg border border-[#eaeaea] bg-white p-5">
            <h3 className="text-sm font-semibold text-neutral-950">Top Hiring Employers</h3>
            {brief.top_employers.length > 0 ? (
              <ul className="mt-3 space-y-2 text-xs">
                {brief.top_employers.map((emp) => (
                  <li key={emp.name} className="flex items-center justify-between text-neutral-700">
                    <span className="truncate pr-2 font-medium text-neutral-900">{emp.name}</span>
                    <span className="font-mono tabular-nums text-neutral-500">{emp.count}</span>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="mt-2 text-xs text-neutral-500">No employer names disclosed.</p>
            )}
          </div>

          <TitleClustersCard
            clusters={brief.title_clusters}
            semanticMethod={brief.semantic_method}
          />
        </div>
      </div>

      {/* Top Requested Skills Responsive Table */}
      <div className="rounded-lg border border-[#eaeaea] bg-white p-6">
        <h3 className="text-sm font-semibold text-neutral-950">Top Requested Skills</h3>
        {brief.top_skills.length > 0 ? (
          <div
            tabIndex={0}
            role="region"
            aria-labelledby={skillsCaptionId}
            className="table-wrapper mt-3 rounded-md border border-[#eaeaea]"
          >
            <table className="skills-table text-left text-sm">
              <caption id={skillsCaptionId} className="visually-hidden">
                Top requested skills counted once per unique job posting
              </caption>
              <thead className="border-b border-[#eaeaea] font-mono text-[11px] font-semibold tracking-wide text-neutral-600 uppercase">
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
              <tbody className="divide-y divide-neutral-100">
                {brief.top_skills.map((sk) => (
                  <tr key={sk.name}>
                    <th scope="row" className="px-4 py-2.5 font-medium text-neutral-950">
                      {sk.name}
                    </th>
                    <td className="px-4 py-2.5 text-right font-mono tabular-nums text-neutral-700">
                      {sk.count}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono tabular-nums text-neutral-700">
                      {sk.share_pct.toFixed(1)}%
                    </td>
                    <td className="px-4 py-2.5 text-right">
                      <span
                        className={`inline-flex rounded px-2 py-0.5 font-mono text-[11px] font-medium ${CONFIDENCE_STYLES[sk.confidence]}`}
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
          <p className="mt-2 text-sm text-neutral-500">
            No recurring skills extracted from the available postings.
          </p>
        )}
      </div>

      {/* External Web Benchmark Fallback Results (when Tavily/Exa triggered) */}
      {brief.web_benchmarks && brief.web_benchmarks.length > 0 && (
        <div className="rounded-lg border border-[#eaeaea] bg-white p-6">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-neutral-950">
              External Web Salary Benchmarks (Fallback)
            </h3>
            <span className="rounded border border-neutral-200 bg-neutral-100 px-2 py-0.5 font-mono text-[11px] text-neutral-700">
              Low Directional Confidence
            </span>
          </div>
          <ul className="mt-3 space-y-2.5 text-xs">
            {brief.web_benchmarks.map((b, idx) => (
              <li key={idx} className="rounded-md border border-[#eaeaea] bg-neutral-50 p-3">
                <div className="flex items-center justify-between gap-2">
                  {b.url && b.url.startsWith("http") ? (
                    <a
                      href={b.url}
                      target="_blank"
                      rel="noreferrer"
                      className="font-semibold text-[#0070f3] hover:underline"
                    >
                      {b.title || b.url}
                    </a>
                  ) : (
                    <span className="font-semibold text-neutral-900">
                      {b.title || "Market Benchmark Summary"}
                    </span>
                  )}
                  <span className="font-mono text-[10px] text-neutral-500 uppercase">{b.source}</span>
                </div>
                <p className="mt-1 text-neutral-700">{b.snippet}</p>
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* Run Notes & Audit Trail */}
      <div className="rounded-lg border border-[#eaeaea] bg-white p-6">
        <h3 className="text-sm font-semibold text-neutral-950">Run Notes & Audit Trail</h3>
        <div className="mt-4 grid grid-cols-1 gap-6 md:grid-cols-2">
          <div>
            <h4 className="font-mono text-[11px] font-semibold tracking-wide text-neutral-500 uppercase">
              Clarifying Q&A (HITL)
            </h4>
            {notes.questions_and_answers.length > 0 ? (
              <ul className="mt-2 space-y-2 text-sm text-neutral-700">
                {notes.questions_and_answers.map((qa, idx) => (
                  <li key={idx} className="rounded-md border border-[#eaeaea] bg-neutral-50 p-3">
                    <p className="font-medium text-neutral-950">Q: {qa.question}</p>
                    <p className="mt-1 text-neutral-700">A: {qa.answer}</p>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="mt-2 text-sm text-neutral-500">
                None — request was clear, so the clarifying pause was skipped.
              </p>
            )}
          </div>

          <div>
            <h4 className="font-mono text-[11px] font-semibold tracking-wide text-neutral-500 uppercase">
              Search Stats & Assumptions
            </h4>
            <p className="mt-2 text-sm text-neutral-700">
              Fetched <strong>{notes.postings_fetched}</strong> raw postings, analysed{" "}
              <strong>{notes.postings_analysed}</strong> unique postings, with{" "}
              <strong>{notes.search_retries}</strong> broadening retry(s).
            </p>
            {notes.assumptions.length > 0 && (
              <ul className="mt-2 list-disc space-y-1 pl-5 text-xs text-neutral-600">
                {notes.assumptions.map((a, idx) => (
                  <li key={idx}>{a}</li>
                ))}
              </ul>
            )}
            {notes.errors_encountered.length > 0 && (
              <div className="mt-3 rounded-md border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900">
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
