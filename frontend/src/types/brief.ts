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

export interface RunCostMetrics {
  llm_calls: number;
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  estimated_cost_usd: number;
  external_api_calls: Record<string, number>;
  cache_hits: number;
  token_tracking_mode: string;
}

export interface RunNotes {
  questions_and_answers: Array<{ question?: string; answer?: string }>;
  postings_fetched: number;
  postings_analysed: number;
  search_retries: number;
  assumptions: string[];
  errors_encountered: string[];
  cost_metrics?: RunCostMetrics;
}

export interface CompanyDirectoryItem {
  name: string;
  count: number;
  share_pct: number;
  remote_count: number;
  disclosed_salary_count: number;
  sample_titles: string[];
  sample_apply_url: string;
  sources: string[];
}

export interface TitleCluster {
  title: string;
  count: number;
  avg_similarity: number;
  variants?: string[];
}

export interface PostingEvidence {
  job_id: string;
  job_title: string;
  employer_name: string;
  location: string;
  apply_url: string;
  posted_at?: string | null;
  annual_salary_midpoint?: number | null;
  skills: string[];
}

export interface KnowledgeGraphNode {
  id: string;
  label: string;
  category: "role" | "title" | "skill" | "employer";
  weight: number;
}

export interface KnowledgeGraphEdge {
  source: string;
  target: string;
  relation: "title_variant" | "requires_skill" | "hired_by" | "demands_skill";
  weight: number;
}

export interface TalentKnowledgeGraph {
  nodes: KnowledgeGraphNode[];
  edges: KnowledgeGraphEdge[];
}

export interface WebBenchmark {
  title: string;
  url: string;
  snippet: string;
  source: string;
}

export interface MarketBrief {
  role: string;
  location: string;
  generated_at_utc?: string;
  data_quality_note?: string | null;
  summary: string;
  insights: InsightItem[];
  compensation: CompensationSummary;
  top_skills: SkillDemandItem[];
  top_employers: Array<{ name: string; count: number }>;
  company_directory?: CompanyDirectoryItem[];
  source_breakdown?: Record<string, number>;
  recency?: {
    last_24h?: number;
    last_7d?: number;
    last_30d?: number;
    older_or_unknown?: number;
  };
  title_clusters?: TitleCluster[];
  semantic_method?: string;
  knowledge_graph?: TalentKnowledgeGraph;
  web_benchmarks?: WebBenchmark[];
  evidence_postings?: PostingEvidence[];
  recommendations: Recommendations;
  hiring_outlook: HiringOutlook;
  run_notes: RunNotes;
}

export interface SearchPlan {
  primary_query: string;
  alternative_queries: string[];
  country: string;
  date_posted: string;
  remote_jobs_only: boolean;
  target_postings: number;
  rationale?: string;
}

export interface RunResponse {
  status: "paused" | "completed";
  thread_id: string;
  pause_type?: "clarify" | "approve_plan" | null;
  search_plan?: SearchPlan | null;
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

export interface UserPreferences {
  preferred_currency?: string;
  preferred_work_mode?: string;
  preferred_experience?: string;
  include_startups?: boolean;
  recent_roles?: string[];
}

export interface AgentTraceEvent {
  kind: "step" | "llm" | "tool" | "retry" | "warn" | "info" | "done";
  node: string;
  message: string;
  detail?: string;
  elapsed_ms: number;
}

export interface ArchivedRun {
  thread_id: string;
  role: string;
  location: string;
  generated_at_utc: string;
  brief_json: MarketBrief;
  brief_markdown: string;
}
