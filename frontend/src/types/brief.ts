export type ConfidenceLevel = "High" | "Medium" | "Low";
export type OutlookStatus = "Favourable" | "Competitive" | "Hard to fill";

export interface InsightItem {
  finding: string;
  confidence: ConfidenceLevel;
  posting_count: number;
}

export interface CompensationSummary {
  currency: string;
  period: string;
  disclosed_postings: number;
  disclosure_rate_pct: number;
  median_salary: number | null;
  q1_salary: number | null;
  q3_salary: number | null;
  min_observed: number | null;
  max_observed: number | null;
}

export interface SkillDemandItem {
  name: string;
  count: number;
  share_pct: number;
  confidence: ConfidenceLevel;
}

export interface Recommendations {
  suggested_title: string;
  salary_band: string;
  top_skills: string[];
}

export interface HiringOutlook {
  status: OutlookStatus;
  reason: string;
}

export interface RunNotes {
  questions_and_answers: Array<{ question?: string; answer?: string }>;
  postings_fetched: number;
  postings_analysed: number;
  search_retries: number;
  assumptions: string[];
  errors_encountered: string[];
}

export interface MarketBrief {
  role: string;
  location: string;
  summary: string;
  insights: InsightItem[];
  compensation: CompensationSummary;
  top_skills: SkillDemandItem[];
  top_employers: Array<{ name: string; count: number }>;
  recommendations: Recommendations;
  hiring_outlook: HiringOutlook;
  run_notes: RunNotes;
}

export interface RunResponse {
  status: "paused" | "completed";
  thread_id: string;
  questions: string[];
  reason?: string | null;
  brief_json?: MarketBrief | null;
  brief_markdown?: string | null;
}

export interface NodeProgressEvent {
  node: string;
  label: string;
  detail: string;
  elapsed_ms: number;
}

export interface AgentTraceEvent {
  kind: "step" | "llm" | "tool" | "retry" | "warn" | "info" | "done";
  node: string;
  message: string;
  detail?: string;
  elapsed_ms: number;
}
