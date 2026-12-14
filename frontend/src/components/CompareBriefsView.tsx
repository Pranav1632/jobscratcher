"use client";

import { useMemo, useState } from "react";
import type { ArchivedRun, MarketBrief } from "@/types/brief";
import { comparisonToCsv, downloadTextFile } from "@/utils/csv";

interface CompareBriefsViewProps {
  runs: ArchivedRun[];
  onClose: () => void;
}

function fmtPay(brief: MarketBrief): string {
  const c = brief.compensation;
  if (c.median_salary === null || c.median_salary === undefined) return "Undisclosed";
  return `${c.currency} ${Math.round(c.median_salary).toLocaleString("en-US")}`;
}

export function CompareBriefsView({ runs, onClose }: CompareBriefsViewProps) {
  const [idxA, setIdxA] = useState(0);
  const [idxB, setIdxB] = useState(runs.length > 1 ? 1 : 0);

  const runA = runs[idxA] ?? runs[0];
  const runB = runs[idxB] ?? runs[0];

  const skillComparison = useMemo(() => {
    if (!runA || !runB) return [];
    const mapA = new Map(runA.brief_json.top_skills.map((s) => [s.name, s]));
    const mapB = new Map(runB.brief_json.top_skills.map((s) => [s.name, s]));
    const names = Array.from(new Set([...mapA.keys(), ...mapB.keys()]));
    return names
      .map((name) => ({
        name,
        shareA: mapA.get(name)?.share_pct ?? 0,
        shareB: mapB.get(name)?.share_pct ?? 0,
        shared: mapA.has(name) && mapB.has(name),
      }))
      .sort((x, y) => Math.max(y.shareA, y.shareB) - Math.max(x.shareA, x.shareB))
      .slice(0, 12);
  }, [runA, runB]);

  if (!runA || !runB) {
    return (
      <section className="rounded-lg border border-[#eaeaea] bg-white p-6">
        <p className="text-sm text-neutral-600">
          Run at least two searches to compare roles or markets side by side.
        </p>
      </section>
    );
  }

  const a = runA.brief_json;
  const b = runB.brief_json;
  const recent7A = (a.recency?.last_24h ?? 0) + (a.recency?.last_7d ?? 0);
  const recent7B = (b.recency?.last_24h ?? 0) + (b.recency?.last_7d ?? 0);

  return (
    <section aria-label="Side-by-Side Market Comparison" className="space-y-6">
      <div className="rounded-lg border border-[#eaeaea] bg-white p-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <p className="font-mono text-[11px] font-semibold tracking-wider text-neutral-500 uppercase">
              Role &amp; Market Benchmark Comparison
            </p>
            <h2 className="mt-1 text-xl font-semibold text-neutral-950">
              {a.role} ({a.location}) vs. {b.role} ({b.location})
            </h2>
          </div>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() =>
                downloadTextFile("market_comparison.csv", comparisonToCsv(a, b), "text/csv;charset=utf-8")
              }
              className="vercel-btn min-h-9 rounded-md border border-[#eaeaea] bg-white px-3 py-1.5 text-xs font-medium text-neutral-800 hover:border-neutral-400"
            >
              Export Comparison .csv
            </button>
            <button
              type="button"
              onClick={onClose}
              className="vercel-btn min-h-9 rounded-md bg-neutral-950 px-3.5 py-1.5 text-xs font-medium text-white hover:bg-neutral-800"
            >
              Back to Brief
            </button>
          </div>
        </div>

        {/* Selectors */}
        <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
          <div className="rounded-md border border-[#eaeaea] bg-neutral-50 p-3">
            <label className="block font-mono text-[10px] font-semibold text-neutral-500 uppercase">
              Market A
            </label>
            <select
              value={idxA}
              onChange={(e) => setIdxA(Number(e.target.value))}
              className="mt-1 w-full rounded border border-[#d4d4d8] bg-white px-2.5 py-1.5 text-xs font-medium text-neutral-900"
            >
              {runs.map((r, i) => (
                <option key={r.thread_id + "_a_" + i} value={i}>
                  {r.role} — {r.location} ({r.brief_json.run_notes.postings_analysed} jobs)
                </option>
              ))}
            </select>
          </div>
          <div className="rounded-md border border-[#eaeaea] bg-neutral-50 p-3">
            <label className="block font-mono text-[10px] font-semibold text-neutral-500 uppercase">
              Market B
            </label>
            <select
              value={idxB}
              onChange={(e) => setIdxB(Number(e.target.value))}
              className="mt-1 w-full rounded border border-[#d4d4d8] bg-white px-2.5 py-1.5 text-xs font-medium text-neutral-900"
            >
              {runs.map((r, i) => (
                <option key={r.thread_id + "_b_" + i} value={i}>
                  {r.role} — {r.location} ({r.brief_json.run_notes.postings_analysed} jobs)
                </option>
              ))}
            </select>
          </div>
        </div>

        {/* KPI Comparison Table */}
        <div className="table-wrapper mt-5 rounded-md border border-[#eaeaea]">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-[#eaeaea] bg-neutral-50 font-mono text-[11px] text-neutral-600 uppercase">
              <tr>
                <th className="px-4 py-2.5">Metric</th>
                <th className="px-4 py-2.5">{a.role} ({a.location})</th>
                <th className="px-4 py-2.5">{b.role} ({b.location})</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-neutral-100">
              <tr>
                <td className="px-4 py-2.5 font-medium text-neutral-700">Hiring Outlook</td>
                <td className="px-4 py-2.5 font-semibold text-neutral-950">{a.hiring_outlook.status}</td>
                <td className="px-4 py-2.5 font-semibold text-neutral-950">{b.hiring_outlook.status}</td>
              </tr>
              <tr>
                <td className="px-4 py-2.5 font-medium text-neutral-700">Unique Postings</td>
                <td className="px-4 py-2.5 font-mono">{a.run_notes.postings_analysed} (from {a.run_notes.postings_fetched})</td>
                <td className="px-4 py-2.5 font-mono">{b.run_notes.postings_analysed} (from {b.run_notes.postings_fetched})</td>
              </tr>
              <tr>
                <td className="px-4 py-2.5 font-medium text-neutral-700">Median Annual Salary</td>
                <td className="px-4 py-2.5 font-mono font-semibold text-neutral-950">{fmtPay(a)}</td>
                <td className="px-4 py-2.5 font-mono font-semibold text-neutral-950">{fmtPay(b)}</td>
              </tr>
              <tr>
                <td className="px-4 py-2.5 font-medium text-neutral-700">Pay Disclosure Rate</td>
                <td className="px-4 py-2.5 font-mono">{a.compensation.disclosure_rate_pct.toFixed(1)}%</td>
                <td className="px-4 py-2.5 font-mono">{b.compensation.disclosure_rate_pct.toFixed(1)}%</td>
              </tr>
              <tr>
                <td className="px-4 py-2.5 font-medium text-neutral-700">Fresh Postings (&le;7d)</td>
                <td className="px-4 py-2.5 font-mono">{recent7A}</td>
                <td className="px-4 py-2.5 font-mono">{recent7B}</td>
              </tr>
              <tr>
                <td className="px-4 py-2.5 font-medium text-neutral-700">Top Employers</td>
                <td className="px-4 py-2.5 text-neutral-700">
                  {a.top_employers.slice(0, 4).map((e) => `${e.name} (${e.count})`).join(", ") || "N/A"}
                </td>
                <td className="px-4 py-2.5 text-neutral-700">
                  {b.top_employers.slice(0, 4).map((e) => `${e.name} (${e.count})`).join(", ") || "N/A"}
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      {/* Dual-Bar Skill Demand Comparison */}
      <div className="rounded-lg border border-[#eaeaea] bg-white p-6">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold text-neutral-950">Skill Demand Overlap &amp; Delta</h3>
            <p className="text-xs text-neutral-500">Share of unique postings requiring each skill across both markets</p>
          </div>
          <div className="flex items-center gap-3 font-mono text-[11px]">
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-sm bg-neutral-950" />
              {a.location}
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-sm bg-[#0070f3]" />
              {b.location}
            </span>
          </div>
        </div>

        <div className="mt-4 space-y-3">
          {skillComparison.map((row) => (
            <div key={row.name} className="space-y-1 text-xs">
              <div className="flex items-center justify-between">
                <span className="font-medium text-neutral-900">
                  {row.name}{" "}
                  {row.shared && (
                    <span className="ml-1 rounded border border-emerald-200 bg-emerald-50 px-1.5 py-0.2 font-mono text-[10px] text-emerald-800">
                      shared
                    </span>
                  )}
                </span>
                <span className="font-mono tabular-nums text-neutral-600">
                  {row.shareA.toFixed(0)}% vs {row.shareB.toFixed(0)}%
                </span>
              </div>
              <div className="grid grid-cols-2 gap-2">
                <div className="h-2 overflow-hidden rounded-sm bg-neutral-100">
                  <div
                    className="h-full rounded-sm bg-neutral-950"
                    style={{ width: `${Math.min(100, row.shareA)}%` }}
                  />
                </div>
                <div className="h-2 overflow-hidden rounded-sm bg-neutral-100">
                  <div
                    className="h-full rounded-sm bg-[#0070f3]"
                    style={{ width: `${Math.min(100, row.shareB)}%` }}
                  />
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
