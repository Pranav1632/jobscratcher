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

export interface TitleCluster {
  title: string;
  count: number;
  avg_similarity: number;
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
  summary: string;
  insights: InsightItem[];
  compensation: CompensationSummary;
  top_skills: SkillDemandItem[];
  top_employers: Array<{ name: string; count: number }>;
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
