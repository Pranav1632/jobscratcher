"use client";

import { useId, useMemo, useState } from "react";
import {
  ConfidenceAndDisclosureChart,
  EmployerShareChart,
  LangGraphPipeline,
  RecencyChart,
  SalaryRangeChart,
  SkillsBarChart,
  SourceMixChart,
  TitleClustersCard,
} from "@/components/AnalyticsCharts";
import { KnowledgeGraph } from "@/components/KnowledgeGraph";
import type { ConfidenceLevel, MarketBrief, OutlookStatus } from "@/types/brief";
import { briefToCsv, downloadTextFile } from "@/utils/csv";

interface MarketBriefViewProps {
  brief: MarketBrief;
  markdown: string;
  executedNodes?: string[];
  canCompare?: boolean;
  onOpenCompare?: () => void;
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

export function MarketBriefView({
  brief,
  markdown,
  executedNodes = [],
  canCompare = false,
  onOpenCompare,
  onReset,
}: MarketBriefViewProps) {
  const [copied, setCopied] = useState(false);
  const [companyFilter, setCompanyFilter] = useState("");
  const [showAllPostings, setShowAllPostings] = useState(false);
  const skillsCaptionId = useId();
  const { compensation: comp, hiring_outlook: outlook, recommendations: rec, run_notes: notes } = brief;

  const companyRows = useMemo(() => {
    const base =
      brief.company_directory && brief.company_directory.length > 0
        ? brief.company_directory
        : brief.top_employers.map((e) => ({
            name: e.name,
            count: e.count,
            share_pct:
              notes.postings_analysed > 0
                ? Number(((e.count / notes.postings_analysed) * 100).toFixed(1))
                : 0,
            remote_count: 0,
            disclosed_salary_count: 0,
            sample_titles: [] as string[],
            sample_apply_url: "",
            sources: [] as string[],
          }));
    const q = companyFilter.trim().toLowerCase();
    if (!q) return base;
    return base.filter(
      (c) =>
        c.name.toLowerCase().includes(q) ||
        c.sample_titles.some((t) => t.toLowerCase().includes(q))
    );
  }, [brief.company_directory, brief.top_employers, companyFilter, notes.postings_analysed]);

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

        {brief.data_quality_note && (
          <div className="mt-3 rounded-md border border-amber-200 bg-amber-50 px-3.5 py-2 text-xs text-amber-900">
            <strong>Data Quality Notice:</strong> {brief.data_quality_note}
          </div>
        )}

        {brief.generated_at_utc && (
          <p className="mt-2 font-mono text-[11px] text-neutral-400">
            Generated {brief.generated_at_utc}
          </p>
        )}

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
            onClick={() =>
              downloadTextFile(`${slug || "brief"}.csv`, briefToCsv(brief), "text/csv;charset=utf-8")
            }
            className="vercel-btn min-h-10 rounded-md border border-[#eaeaea] bg-white px-3.5 py-2 text-xs font-medium text-neutral-800 hover:border-neutral-400"
          >
            Download .csv
          </button>
          {canCompare && onOpenCompare && (
            <button
              type="button"
              onClick={onOpenCompare}
              className="vercel-btn min-h-10 rounded-md border border-[#0070f3]/30 bg-sky-50 px-3.5 py-2 text-xs font-medium text-[#0070f3] hover:bg-sky-100"
            >
              Compare Briefs
            </button>
          )}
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

      {/* Extended Statistical & Graphical Breakdown */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <div className="rounded-lg border border-[#eaeaea] bg-white p-5">
          <h3 className="text-sm font-semibold text-neutral-950">Pay Disclosure &amp; Evidence Mix</h3>
          <p className="mb-3 text-xs text-neutral-500">Transparency gauge &amp; confidence tiers</p>
          <ConfidenceAndDisclosureChart
            skills={brief.top_skills}
            comp={comp}
            totalPostings={notes.postings_analysed}
          />
        </div>

        <div className="rounded-lg border border-[#eaeaea] bg-white p-5">
          <h3 className="text-sm font-semibold text-neutral-950">Company Hiring Share</h3>
          <p className="mb-3 text-xs text-neutral-500">Top employers by posting share</p>
          <EmployerShareChart
            companies={brief.company_directory}
            fallbackEmployers={brief.top_employers}
            totalPostings={notes.postings_analysed}
          />
        </div>

        <div className="rounded-lg border border-[#eaeaea] bg-white p-5">
          <h3 className="text-sm font-semibold text-neutral-950">Provider &amp; Telemetry Mix</h3>
          <p className="mb-3 text-xs text-neutral-500">Data sources, tokens &amp; cache efficiency</p>
          <div className="space-y-4">
            <SourceMixChart sourceBreakdown={brief.source_breakdown} />
            {notes.cost_metrics && (
              <div className="grid grid-cols-2 gap-2 rounded-md border border-[#eaeaea] bg-neutral-50 p-3 font-mono text-[11px]">
                <div>
                  <span className="text-neutral-500">LLM Tokens</span>
                  <p className="font-semibold text-neutral-950">
                    {notes.cost_metrics.total_tokens.toLocaleString("en-US")}
                  </p>
                </div>
                <div>
                  <span className="text-neutral-500">Est. Cost</span>
                  <p className="font-semibold text-neutral-950">
                    ${notes.cost_metrics.estimated_cost_usd.toFixed(5)}
                  </p>
                </div>
                <div>
                  <span className="text-neutral-500">LLM Calls</span>
                  <p className="font-semibold text-neutral-950">
                    {notes.cost_metrics.llm_calls} ({notes.cost_metrics.token_tracking_mode})
                  </p>
                </div>
                <div>
                  <span className="text-neutral-500">Cache Hits</span>
                  <p className="font-semibold text-emerald-700">
                    {notes.cost_metrics.cache_hits} saved
                  </p>
                </div>
              </div>
            )}
          </div>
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

      {/* Hiring Companies Directory */}
      <div className="rounded-lg border border-[#eaeaea] bg-white p-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-sm font-semibold text-neutral-950">
              Hiring Companies Directory ({companyRows.length})
            </h3>
            <p className="text-xs text-neutral-500">
              Verified active employers found in this market scan (excluding undisclosed/confidential aggregators)
            </p>
          </div>
          <input
            type="search"
            value={companyFilter}
            onChange={(e) => setCompanyFilter(e.target.value)}
            placeholder="Filter company or role title..."
            aria-label="Filter hiring companies"
            className="min-h-9 w-full rounded-md border border-[#d4d4d8] bg-white px-3 py-1.5 text-xs text-neutral-900 sm:w-64"
          />
        </div>

        {companyRows.length > 0 ? (
          <div className="table-wrapper mt-4 rounded-md border border-[#eaeaea]">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-[#eaeaea] bg-neutral-50 font-mono text-[10px] font-semibold tracking-wide text-neutral-600 uppercase">
                <tr>
                  <th scope="col" className="px-3.5 py-2.5">Company</th>
                  <th scope="col" className="px-3.5 py-2.5 text-right">Postings</th>
                  <th scope="col" className="px-3.5 py-2.5 text-right">Share</th>
                  <th scope="col" className="px-3.5 py-2.5">Open Titles</th>
                  <th scope="col" className="px-3.5 py-2.5">Tags &amp; Sources</th>
                  <th scope="col" className="px-3.5 py-2.5 text-right">Link</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-neutral-100">
                {companyRows.map((c) => (
                  <tr key={c.name} className="hover:bg-neutral-50/70">
                    <td className="px-3.5 py-2.5 font-semibold text-neutral-950">{c.name}</td>
                    <td className="px-3.5 py-2.5 text-right font-mono tabular-nums text-neutral-800">
                      {c.count}
                    </td>
                    <td className="px-3.5 py-2.5 text-right font-mono tabular-nums text-neutral-600">
                      {c.share_pct.toFixed(1)}%
                    </td>
                    <td className="px-3.5 py-2.5 text-neutral-700">
                      {c.sample_titles.length > 0 ? c.sample_titles.join(" · ") : "—"}
                    </td>
                    <td className="px-3.5 py-2.5">
                      <div className="flex flex-wrap gap-1">
                        {c.remote_count > 0 && (
                          <span className="rounded border border-sky-200 bg-sky-50 px-1.5 py-0.5 font-mono text-[10px] text-sky-800">
                            {c.remote_count} remote
                          </span>
                        )}
                        {c.disclosed_salary_count > 0 && (
                          <span className="rounded border border-emerald-200 bg-emerald-50 px-1.5 py-0.5 font-mono text-[10px] text-emerald-800">
                            {c.disclosed_salary_count} pay
                          </span>
                        )}
                        {c.sources.map((src) => (
                          <span
                            key={src}
                            className="rounded border border-[#eaeaea] bg-neutral-100 px-1.5 py-0.5 font-mono text-[10px] uppercase text-neutral-700"
                          >
                            {src}
                          </span>
                        ))}
                      </div>
                    </td>
                    <td className="px-3.5 py-2.5 text-right">
                      {c.sample_apply_url && c.sample_apply_url.startsWith("http") ? (
                        <a
                          href={c.sample_apply_url}
                          target="_blank"
                          rel="noreferrer"
                          className="font-medium text-[#0070f3] hover:underline"
                        >
                          Jobs
                        </a>
                      ) : (
                        <span className="text-neutral-400">—</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="mt-3 text-xs text-neutral-500">
            No matching companies for the current filter.
          </p>
        )}
      </div>

      {/* Source Postings Evidence Trail */}
      {brief.evidence_postings && brief.evidence_postings.length > 0 && (
        <div className="rounded-lg border border-[#eaeaea] bg-white p-6">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-neutral-950">
              Sample Source Postings (Evidence Trail)
            </h3>
            <div className="flex items-center gap-2.5">
              <span className="font-mono text-[11px] text-neutral-500">
                Showing {showAllPostings ? brief.evidence_postings.length : Math.min(10, brief.evidence_postings.length)} of {notes.postings_analysed} analysed
              </span>
              {brief.evidence_postings.length > 10 && (
                <button
                  type="button"
                  onClick={() => setShowAllPostings((prev) => !prev)}
                  className="vercel-btn rounded border border-[#eaeaea] bg-neutral-50 px-2.5 py-1 text-[11px] font-medium text-neutral-700 hover:border-neutral-400"
                >
                  {showAllPostings ? "Show Top 10" : `Show All (${brief.evidence_postings.length})`}
                </button>
              )}
            </div>
          </div>
          <div className="table-wrapper mt-3 rounded-md border border-[#eaeaea]">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-[#eaeaea] font-mono text-[10px] font-semibold tracking-wide text-neutral-600 uppercase">
                <tr>
                  <th scope="col" className="px-3 py-2.5">Title</th>
                  <th scope="col" className="px-3 py-2.5">Employer</th>
                  <th scope="col" className="px-3 py-2.5">Location</th>
                  <th scope="col" className="px-3 py-2.5">Posted</th>
                  <th scope="col" className="px-3 py-2.5 text-right">Source</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-neutral-100">
                {(showAllPostings ? brief.evidence_postings : brief.evidence_postings.slice(0, 10)).map((ev) => (
                  <tr key={ev.job_id}>
                    <td className="px-3 py-2 font-medium text-neutral-900">{ev.job_title}</td>
                    <td className="px-3 py-2 text-neutral-700">{ev.employer_name}</td>
                    <td className="px-3 py-2 text-neutral-600">{ev.location || "—"}</td>
                    <td className="px-3 py-2 font-mono text-neutral-500">
                      {ev.posted_at ? String(ev.posted_at).slice(0, 10) : "—"}
                    </td>
                    <td className="px-3 py-2 text-right">
                      {ev.apply_url && ev.apply_url.startsWith("http") ? (
                        <a
                          href={ev.apply_url}
                          target="_blank"
                          rel="noreferrer"
                          className="font-medium text-[#0070f3] hover:underline"
                        >
                          Listing
                        </a>
                      ) : (
                        <span className="font-mono text-neutral-400">{ev.job_id}</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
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
