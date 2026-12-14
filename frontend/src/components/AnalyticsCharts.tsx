"use client";

import type {
  CompanyDirectoryItem,
  CompensationSummary,
  SkillDemandItem,
  TitleCluster,
} from "@/types/brief";

interface LangGraphPipelineProps {
  executedNodes: string[];
  activeNode?: string | null;
  isPaused?: boolean;
  pauseType?: "clarify" | "approve_plan" | null;
  onlyExecuted?: boolean;
}

const PIPELINE_STEPS: Array<{ id: string; label: string }> = [
  { id: "intake_request", label: "Intake" },
  { id: "clarify_user", label: "Clarify (HITL 1)" },
  { id: "plan_search", label: "Plan" },
  { id: "approve_plan", label: "Approve (HITL 2)" },
  { id: "fetch_postings", label: "Fetch (@tool)" },
  { id: "clean_and_dedupe", label: "Clean & Dedupe" },
  { id: "broaden_search", label: "Broaden" },
  { id: "analyze_batch", label: "Send Batches" },
  { id: "aggregate_metrics", label: "Aggregate" },
  { id: "write_brief", label: "Market Brief" },
];

export function LangGraphPipeline({
  executedNodes,
  activeNode,
  isPaused,
  pauseType,
  onlyExecuted = false,
}: LangGraphPipelineProps) {
  const executedSet = new Set(executedNodes);
  const targetPauseId = pauseType === "approve_plan" ? "approve_plan" : "clarify_user";
  const visibleSteps = onlyExecuted
    ? PIPELINE_STEPS.filter((step) => executedSet.has(step.id))
    : PIPELINE_STEPS;

  return (
    <div className="overflow-x-auto pb-1">
      <ol className="flex min-w-max items-center gap-1.5 text-xs">
        {visibleSteps.map((step, idx) => {
          const isDone = executedSet.has(step.id);
          const isActive = activeNode === step.id;
          const isPauseNode = Boolean(isPaused && step.id === targetPauseId);

          let pillCls = "border-[#eaeaea] bg-neutral-50 text-neutral-500";
          let dotCls = "bg-neutral-300";

          if (isPauseNode) {
            pillCls = "border-amber-300 bg-amber-50 text-amber-900 font-semibold";
            dotCls = "bg-amber-500 animate-pulse";
          } else if (isActive) {
            pillCls = "border-sky-300 bg-sky-50 text-sky-900 font-semibold";
            dotCls = "bg-[#0070f3] animate-pulse";
          } else if (isDone) {
            pillCls = "border-neutral-900 bg-neutral-950 text-white font-medium";
            dotCls = "bg-emerald-400";
          }

          return (
            <li key={step.id} className="flex items-center gap-1.5">
              <span
                className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 transition-colors ${pillCls}`}
              >
                <span className={`h-1.5 w-1.5 rounded-full ${dotCls}`} aria-hidden="true" />
                {step.label}
              </span>
              {idx < visibleSteps.length - 1 && (
                <span className="text-neutral-300" aria-hidden="true">
                  →
                </span>
              )}
            </li>
          );
        })}
      </ol>
    </div>
  );
}

export function SalaryRangeChart({ comp }: { comp: CompensationSummary }) {
  const { min_observed, q1_salary, median_salary, q3_salary, max_observed, currency } = comp;

  if (
    median_salary === null ||
    q1_salary === null ||
    q3_salary === null ||
    min_observed === null ||
    max_observed === null
  ) {
    return (
      <div className="flex h-40 items-center justify-center rounded-lg border border-dashed border-[#eaeaea] bg-neutral-50 px-4 text-center text-xs text-neutral-500">
        Insufficient disclosed salary data to render distribution plot.
      </div>
    );
  }

  const lo = Math.min(min_observed, q1_salary);
  const hi = Math.max(max_observed, q3_salary);
  const span = Math.max(1, hi - lo);
  const toX = (val: number) => 24 + ((val - lo) / span) * 352;

  const xMin = toX(min_observed);
  const xQ1 = toX(q1_salary);
  const xMed = toX(median_salary);
  const xQ3 = toX(q3_salary);
  const xMax = toX(max_observed);

  const fmt = (v: number) => `${currency} ${Math.round(v).toLocaleString("en-US")}`;

  return (
    <figure className="space-y-2">
      <svg
        viewBox="0 0 400 124"
        className="w-full overflow-visible"
        role="img"
        aria-label={`Salary distribution: Min ${fmt(min_observed)}, Q1 ${fmt(q1_salary)}, Median ${fmt(median_salary)}, Q3 ${fmt(q3_salary)}, Max ${fmt(max_observed)}`}
      >
        {/* Baseline track */}
        <line x1={24} y1={56} x2={376} y2={56} stroke="#e5e5e5" strokeWidth={2} />
        {/* Whisker line Min -> Max */}
        <line x1={xMin} y1={56} x2={xMax} y2={56} stroke="#0a0a0a" strokeWidth={2} />
        <line x1={xMin} y1={46} x2={xMin} y2={66} stroke="#0a0a0a" strokeWidth={2} />
        <line x1={xMax} y1={46} x2={xMax} y2={66} stroke="#0a0a0a" strokeWidth={2} />

        {/* IQR Box Q1 -> Q3 */}
        <rect
          x={xQ1}
          y={40}
          width={Math.max(6, xQ3 - xQ1)}
          height={32}
          rx={4}
          fill="#eff6ff"
          stroke="#0070f3"
          strokeWidth={2}
        />

        {/* Median vertical marker */}
        <line x1={xMed} y1={34} x2={xMed} y2={78} stroke="#0a0a0a" strokeWidth={3} />
        <circle cx={xMed} cy={34} r={3.5} fill="#0a0a0a" />

        {/* Labels */}
        <text x={xMed} y={20} textAnchor="middle" className="fill-neutral-950 text-[10px] font-semibold">
          Median: {fmt(median_salary)}
        </text>
        <text x={24} y={102} textAnchor="start" className="fill-neutral-500 text-[9px] font-mono">
          Min {fmt(min_observed)}
        </text>
        <text x={200} y={102} textAnchor="middle" className="fill-[#0070f3] text-[9px] font-mono font-semibold">
          Q1–Q3: {Math.round(q1_salary).toLocaleString("en-US")} – {Math.round(q3_salary).toLocaleString("en-US")}
        </text>
        <text x={376} y={102} textAnchor="end" className="fill-neutral-500 text-[9px] font-mono">
          Max {fmt(max_observed)}
        </text>
      </svg>
      <figcaption className="visually-hidden">
        Annualized salary interquartile plot from {fmt(min_observed)} to {fmt(max_observed)} with median {fmt(median_salary)}.
      </figcaption>
    </figure>
  );
}

export function RecencyChart({
  recency,
}: {
  recency?: {
    last_24h?: number;
    last_7d?: number;
    last_30d?: number;
    older_or_unknown?: number;
  };
}) {
  const buckets = [
    { label: "Last 24h", value: recency?.last_24h ?? 0, color: "#10b981" },
    { label: "Last 7 days", value: recency?.last_7d ?? 0, color: "#0070f3" },
    { label: "Last 30 days", value: recency?.last_30d ?? 0, color: "#52525b" },
    { label: "Older / Unknown", value: recency?.older_or_unknown ?? 0, color: "#d4d4d8" },
  ];
  const maxVal = Math.max(1, ...buckets.map((b) => b.value));
  const total = buckets.reduce((acc, b) => acc + b.value, 0);

  return (
    <figure className="space-y-3">
      <div className="space-y-2.5">
        {buckets.map((b) => {
          const pct = Math.round((b.value / maxVal) * 100);
          return (
            <div key={b.label} className="space-y-1">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium text-neutral-700">{b.label}</span>
                <span className="font-mono tabular-nums text-neutral-900">
                  {b.value}{" "}
                  <span className="text-neutral-400">
                    ({total > 0 ? ((b.value / total) * 100).toFixed(0) : 0}%)
                  </span>
                </span>
              </div>
              <div className="h-2 w-full overflow-hidden rounded-full bg-neutral-100">
                <div
                  className="h-full rounded-full transition-all duration-300"
                  style={{ width: `${pct}%`, backgroundColor: b.color }}
                />
              </div>
            </div>
          );
        })}
      </div>
      <figcaption className="visually-hidden">
        Distribution of {total} analysed postings by posting age.
      </figcaption>
    </figure>
  );
}

export function SkillsBarChart({ skills }: { skills: SkillDemandItem[] }) {
  const top = skills.slice(0, 8);
  if (top.length === 0) {
    return (
      <p className="text-xs text-neutral-500">
        No skill bars to chart for this run.
      </p>
    );
  }

  const maxShare = Math.max(1, ...top.map((s) => s.share_pct));

  return (
    <figure className="space-y-2.5">
      <div className="space-y-2">
        {top.map((sk) => {
          const barW = Math.max(4, Math.round((sk.share_pct / maxShare) * 100));
          return (
            <div key={sk.name} className="grid grid-cols-12 items-center gap-2 text-xs">
              <span className="col-span-4 truncate font-medium text-neutral-800">{sk.name}</span>
              <div className="col-span-6 h-2.5 overflow-hidden rounded-sm bg-neutral-100">
                <div
                  className="h-full rounded-sm bg-neutral-950"
                  style={{ width: `${barW}%` }}
                />
              </div>
              <span className="col-span-2 text-right font-mono tabular-nums text-neutral-600">
                {sk.share_pct.toFixed(0)}%
              </span>
            </div>
          );
        })}
      </div>
      <figcaption className="visually-hidden">
        Horizontal bar chart of top requested skills by percentage of unique postings.
      </figcaption>
    </figure>
  );
}

export function TitleClustersCard({
  clusters,
  semanticMethod,
}: {
  clusters?: TitleCluster[];
  semanticMethod?: string;
}) {
  if (!clusters || clusters.length === 0) return null;

  return (
    <div className="rounded-lg border border-[#eaeaea] bg-white p-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-sm font-semibold text-neutral-950">
          Title Clusters &amp; Similarity
        </h3>
        <span className="rounded-md border border-[#eaeaea] bg-neutral-50 px-2 py-0.5 font-mono text-[11px] text-neutral-600">
          {semanticMethod || "tfidf-cosine"}
        </span>
      </div>
      <ul className="mt-3 space-y-2 text-xs">
        {clusters.map((c) => (
          <li
            key={c.title}
            className="flex items-center justify-between gap-2 rounded-md border border-neutral-100 bg-neutral-50/70 px-3 py-2"
          >
            <span className="truncate font-medium text-neutral-900">
              {c.title}
              {c.variants && c.variants.length > 1 && (
                <span className="ml-1.5 font-mono text-[10px] text-neutral-500">
                  (+{c.variants.length - 1} var)
                </span>
              )}
            </span>
            <span className="shrink-0 font-mono tabular-nums text-neutral-600">
              {c.count} post · {(c.avg_similarity * 100).toFixed(0)}% sim
            </span>
          </li>
        ))}
      </ul>
    </div>
  );
}

export function ConfidenceAndDisclosureChart({
  skills,
  comp,
  totalPostings,
}: {
  skills: SkillDemandItem[];
  comp: CompensationSummary;
  totalPostings: number;
}) {
  const highCount = skills.filter((s) => s.confidence === "High").length;
  const medCount = skills.filter((s) => s.confidence === "Medium").length;
  const lowCount = skills.filter((s) => s.confidence === "Low").length;
  const totalSkills = Math.max(1, highCount + medCount + lowCount);

  const radius = 32;
  const circumference = 2 * Math.PI * radius;
  const disclosureRatio = Math.max(0, Math.min(1, comp.disclosure_rate_pct / 100));
  const disclosureDash = disclosureRatio * circumference;

  const segments = [
    { label: "High", count: highCount, color: "#10b981" },
    { label: "Medium", count: medCount, color: "#f59e0b" },
    { label: "Low", count: lowCount, color: "#a1a1aa" },
  ];

  return (
    <div className="space-y-4">
      <div className="flex items-center gap-4">
        <svg viewBox="0 0 88 88" className="h-20 w-20 shrink-0" role="img" aria-label={`Salary disclosure rate ${comp.disclosure_rate_pct.toFixed(1)}%`}>
          <circle
            cx={44}
            cy={44}
            r={radius}
            fill="none"
            stroke="#f4f4f5"
            strokeWidth={8}
          />
          <circle
            cx={44}
            cy={44}
            r={radius}
            fill="none"
            stroke="#0070f3"
            strokeWidth={8}
            strokeLinecap="round"
            strokeDasharray={`${disclosureDash} ${circumference}`}
            transform="rotate(-90 44 44)"
          />
          <text
            x={44}
            y={42}
            textAnchor="middle"
            className="fill-neutral-950 text-[13px] font-semibold"
          >
            {comp.disclosure_rate_pct.toFixed(0)}%
          </text>
          <text
            x={44}
            y={54}
            textAnchor="middle"
            className="fill-neutral-500 text-[8px] font-mono"
          >
            PAY RATE
          </text>
        </svg>

        <div className="min-w-0 flex-1 space-y-1 text-xs">
          <p className="font-medium text-neutral-900">
            {comp.disclosed_postings} / {totalPostings} postings disclose pay
          </p>
          <p className="text-neutral-500">
            IQR spread:{" "}
            {comp.q1_salary !== null && comp.q3_salary !== null
              ? `${comp.currency} ${Math.round(comp.q3_salary - comp.q1_salary).toLocaleString("en-US")}`
              : "N/A"}
          </p>
          <p className="text-neutral-500">
            Confidence mix across {skills.length} tracked skill(s):
          </p>
        </div>
      </div>

      {/* Stacked Skill Confidence Bar */}
      <div className="space-y-2">
        <div className="flex h-2.5 w-full overflow-hidden rounded-full bg-neutral-100">
          {segments.map((seg) =>
            seg.count > 0 ? (
              <div
                key={seg.label}
                style={{
                  width: `${(seg.count / totalSkills) * 100}%`,
                  backgroundColor: seg.color,
                }}
                title={`${seg.label}: ${seg.count}`}
              />
            ) : null
          )}
        </div>
        <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11px] text-neutral-600">
          {segments.map((seg) => (
            <span key={seg.label} className="inline-flex items-center gap-1.5">
              <span
                className="inline-block h-2 w-2 rounded-full"
                style={{ backgroundColor: seg.color }}
              />
              {seg.label}: {seg.count}
            </span>
          ))}
        </div>
      </div>
    </div>
  );
}

export function EmployerShareChart({
  companies,
  fallbackEmployers,
  totalPostings,
}: {
  companies?: CompanyDirectoryItem[];
  fallbackEmployers: Array<{ name: string; count: number }>;
  totalPostings: number;
}) {
  const rows =
    companies && companies.length > 0
      ? companies.slice(0, 7).map((c) => ({
          name: c.name,
          count: c.count,
          share: c.share_pct,
          remote: c.remote_count,
        }))
      : fallbackEmployers.slice(0, 7).map((e) => ({
          name: e.name,
          count: e.count,
          share: totalPostings > 0 ? Number(((e.count / totalPostings) * 100).toFixed(1)) : 0,
          remote: 0,
        }));

  if (rows.length === 0) {
    return (
      <p className="text-xs text-neutral-500">
        No disclosed employers available to chart.
      </p>
    );
  }

  const maxCount = Math.max(1, ...rows.map((r) => r.count));
  const top3Sum = rows.slice(0, 3).reduce((acc, r) => acc + r.count, 0);
  const top3Conc = totalPostings > 0 ? ((top3Sum / totalPostings) * 100).toFixed(0) : "0";

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between text-xs text-neutral-500">
        <span>Top 3 employer concentration</span>
        <span className="rounded border border-[#eaeaea] bg-neutral-50 px-2 py-0.5 font-mono text-[11px] font-medium text-neutral-900">
          {top3Conc}% of sample
        </span>
      </div>
      <div className="space-y-2">
        {rows.map((row) => {
          const widthPct = Math.max(6, Math.round((row.count / maxCount) * 100));
          return (
            <div key={row.name} className="grid grid-cols-12 items-center gap-2 text-xs">
              <span className="col-span-5 truncate font-medium text-neutral-800" title={row.name}>
                {row.name}
              </span>
              <div className="col-span-5 h-2.5 overflow-hidden rounded-sm bg-neutral-100">
                <div
                  className="h-full rounded-sm bg-[#0070f3]"
                  style={{ width: `${widthPct}%` }}
                />
              </div>
              <span className="col-span-2 text-right font-mono tabular-nums text-neutral-700">
                {row.count} <span className="text-neutral-400">({row.share.toFixed(0)}%)</span>
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

const SOURCE_COLORS: Record<string, string> = {
  jsearch: "#0a0a0a",
  adzuna: "#0070f3",
  greenhouse: "#10b981",
  lever: "#8b5cf6",
  ashby: "#f59e0b",
};

export function SourceMixChart({
  sourceBreakdown,
}: {
  sourceBreakdown?: Record<string, number>;
}) {
  const entries = Object.entries(sourceBreakdown || {}).filter(([, count]) => count > 0);
  if (entries.length === 0) return null;

  const total = entries.reduce((acc, [, c]) => acc + c, 0);
  entries.sort((a, b) => b[1] - a[1]);

  return (
    <div className="space-y-2.5">
      <div className="flex h-3 w-full overflow-hidden rounded-full bg-neutral-100">
        {entries.map(([src, cnt]) => (
          <div
            key={src}
            style={{
              width: `${(cnt / Math.max(1, total)) * 100}%`,
              backgroundColor: SOURCE_COLORS[src] || "#52525b",
            }}
            title={`${src}: ${cnt}`}
          />
        ))}
      </div>
      <div className="flex flex-wrap gap-3 text-xs">
        {entries.map(([src, cnt]) => (
          <span key={src} className="inline-flex items-center gap-1.5 font-mono text-[11px] text-neutral-700">
            <span
              className="inline-block h-2.5 w-2.5 rounded-sm"
              style={{ backgroundColor: SOURCE_COLORS[src] || "#52525b" }}
            />
            <span className="uppercase">{src}</span>
            <span className="text-neutral-500">
              {cnt} ({((cnt / Math.max(1, total)) * 100).toFixed(0)}%)
            </span>
          </span>
        ))}
      </div>
    </div>
  );
}
