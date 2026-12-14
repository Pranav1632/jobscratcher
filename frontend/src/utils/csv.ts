import type { MarketBrief } from "@/types/brief";

export function csvCell(value: unknown): string {
  const raw = value === null || value === undefined ? "" : String(value);
  if (/[",\r\n]/.test(raw)) {
    return `"${raw.replace(/"/g, '""')}"`;
  }
  return raw;
}

export function csvRow(cells: unknown[]): string {
  return cells.map(csvCell).join(",");
}

export function downloadTextFile(filename: string, content: string, mimeType: string): void {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function briefToCsv(brief: MarketBrief): string {
  const lines: string[] = [];
  const { compensation: comp, run_notes: notes, hiring_outlook: outlook } = brief;

  lines.push(csvRow(["SECTION", "METRIC", "VALUE", "DETAILS", "CONFIDENCE"]));
  lines.push(csvRow(["Overview", "Role", brief.role, brief.location, ""]));
  lines.push(csvRow(["Overview", "Hiring Outlook", outlook.status, outlook.reason, ""]));
  lines.push(csvRow(["Overview", "Postings Analysed", notes.postings_analysed, `from ${notes.postings_fetched} raw fetched`, ""]));
  lines.push(csvRow(["Compensation", "Currency / Period", `${comp.currency} (${comp.period})`, `Disclosure: ${comp.disclosure_rate_pct}% (${comp.disclosed_postings}/${notes.postings_analysed})`, ""]));
  lines.push(csvRow(["Compensation", "Median Salary", comp.median_salary ?? "N/A", `Min=${comp.min_observed ?? "N/A"} | Max=${comp.max_observed ?? "N/A"}`, ""]));
  lines.push(csvRow(["Compensation", "Q1-Q3 Interquartile", comp.q1_salary !== null && comp.q3_salary !== null ? `${comp.q1_salary} - ${comp.q3_salary}` : "N/A", "", ""]));

  if (notes.cost_metrics) {
    const cm = notes.cost_metrics;
    lines.push(
      csvRow([
        "Telemetry",
        "Tokens & Estimated Cost",
        `${cm.total_tokens} tokens ($${cm.estimated_cost_usd.toFixed(6)})`,
        `LLM calls=${cm.llm_calls}, Cache hits=${cm.cache_hits}, Mode=${cm.token_tracking_mode}`,
        "",
      ])
    );
  }

  lines.push("");
  lines.push(csvRow(["SKILLS", "SKILL_NAME", "POSTINGS", "SHARE_PCT", "CONFIDENCE"]));
  for (const sk of brief.top_skills) {
    lines.push(csvRow(["Skill", sk.name, sk.count, `${sk.share_pct.toFixed(1)}%`, sk.confidence]));
  }

  lines.push("");
  lines.push(csvRow(["COMPANIES", "COMPANY_NAME", "POSTINGS", "SHARE_PCT", "REMOTE_COUNT", "DISCLOSED_PAY", "SOURCES", "SAMPLE_TITLES", "APPLY_URL"]));
  const companies =
    brief.company_directory && brief.company_directory.length > 0
      ? brief.company_directory
      : brief.top_employers.map((e) => ({
          name: e.name,
          count: e.count,
          share_pct: notes.postings_analysed > 0 ? Number(((e.count / notes.postings_analysed) * 100).toFixed(1)) : 0,
          remote_count: 0,
          disclosed_salary_count: 0,
          sources: [] as string[],
          sample_titles: [] as string[],
          sample_apply_url: "",
        }));
  for (const c of companies) {
    lines.push(
      csvRow([
        "Company",
        c.name,
        c.count,
        `${c.share_pct.toFixed(1)}%`,
        c.remote_count,
        c.disclosed_salary_count,
        c.sources.join("; "),
        c.sample_titles.join("; "),
        c.sample_apply_url,
      ])
    );
  }

  if (brief.evidence_postings && brief.evidence_postings.length > 0) {
    lines.push("");
    lines.push(csvRow(["POSTINGS", "JOB_ID", "TITLE", "EMPLOYER", "LOCATION", "POSTED_AT", "ANNUAL_MIDPOINT", "SKILLS", "APPLY_URL"]));
    for (const ev of brief.evidence_postings) {
      lines.push(
        csvRow([
          "Posting",
          ev.job_id,
          ev.job_title,
          ev.employer_name,
          ev.location,
          ev.posted_at ?? "",
          ev.annual_salary_midpoint ?? "",
          ev.skills.join("; "),
          ev.apply_url,
        ])
      );
    }
  }

  return lines.join("\r\n");
}

export function comparisonToCsv(briefA: MarketBrief, briefB: MarketBrief): string {
  const lines: string[] = [];
  const labelA = `${briefA.role} (${briefA.location})`;
  const labelB = `${briefB.role} (${briefB.location})`;

  lines.push(csvRow(["Dimension", labelA, labelB]));
  lines.push(csvRow(["Hiring Outlook", briefA.hiring_outlook.status, briefB.hiring_outlook.status]));
  lines.push(csvRow(["Unique Postings Analysed", briefA.run_notes.postings_analysed, briefB.run_notes.postings_analysed]));
  lines.push(csvRow(["Raw Postings Fetched", briefA.run_notes.postings_fetched, briefB.run_notes.postings_fetched]));
  lines.push(
    csvRow([
      "Median Annual Salary",
      briefA.compensation.median_salary !== null
        ? `${briefA.compensation.currency} ${briefA.compensation.median_salary}`
        : "N/A",
      briefB.compensation.median_salary !== null
        ? `${briefB.compensation.currency} ${briefB.compensation.median_salary}`
        : "N/A",
    ])
  );
  lines.push(csvRow(["Pay Disclosure Rate (%)", `${briefA.compensation.disclosure_rate_pct}%`, `${briefB.compensation.disclosure_rate_pct}%`]));
  lines.push(csvRow(["Top Employers", briefA.top_employers.slice(0, 5).map((e) => `${e.name} (${e.count})`).join("; "), briefB.top_employers.slice(0, 5).map((e) => `${e.name} (${e.count})`).join("; ")]));

  const mapA = new Map(briefA.top_skills.map((s) => [s.name, s.share_pct]));
  const mapB = new Map(briefB.top_skills.map((s) => [s.name, s.share_pct]));
  const allSkills = Array.from(new Set([...mapA.keys(), ...mapB.keys()]));

  lines.push("");
  lines.push(csvRow(["Skill", `${labelA} Share %`, `${labelB} Share %`, "Delta (pp)"]));
  for (const sk of allSkills) {
    const a = mapA.get(sk) ?? 0;
    const b = mapB.get(sk) ?? 0;
    lines.push(csvRow([sk, `${a.toFixed(1)}%`, `${b.toFixed(1)}%`, `${(a - b).toFixed(1)}`]));
  }
  return lines.join("\r\n");
}
