export const API_BASE =
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export interface MonitoringSummary {
  total_requests: number;
  error_count: number;
  error_rate: number;
  avg_total_latency_ms: number;
  p95_total_latency_ms: number;
  avg_retrieval_latency_ms: number;
  avg_llm_latency_ms: number;
  total_input_tokens: number;
  total_output_tokens: number;
  avg_retrieval_score: number;
  prometheus_healthy: boolean;
}

export interface TimeseriesPoint {
  request_id: string;
  timestamp: string | null;
  status: string;
  total_latency_ms: number;
  retrieval_latency_ms: number;
  llm_latency_ms: number;
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  avg_retrieval_score: number;
}

export interface ReliabilityData {
  score: number;
  error_rate: number;
  avg_latency_ms: number;
  avg_retrieval_score: number;
  faithfulness: number;
  window_size: number;
  formula: string;
  limitations: string[];
  components: Record<string, number>;
}

export interface AnomalyRecordItem {
  id: number;
  request_id: string;
  detector: string;
  is_anomaly: boolean;
  anomaly_score: number;
  severity: string;
  reasons: string[];
  created_at: string | null;
}

export interface DetectorComparison {
  total_samples: number;
  isolation_forest_anomalies: number;
  baseline_anomalies: number;
  both_flagged: number;
  agreement_rate: number;
}

export interface EvaluationHistoryItem {
  run_id: string;
  dataset_name: string;
  sample_count: number;
  faithfulness: number;
  answer_relevancy: number;
  context_precision: number;
  context_recall: number;
  evaluator_mode: string;
  created_at: string | null;
}

export interface HypothesisItem {
  id?: string;
  hypothesis_id?: string;
  title: string;
  category: string;
  status: "supported" | "unsupported" | "inconclusive";
  evidence_summary: string;
  reasoning: string;
}

export interface RootCauseReport {
  incident_id: string;
  thread_id: string;
  primary_cause: string;
  confidence: string;
  supported_hypotheses: HypothesisItem[];
  unsupported_hypotheses: HypothesisItem[];
  inconclusive_hypotheses: HypothesisItem[];
  correlation_vs_causation_note: string;
}

export interface IncidentItem {
  incident_id: string;
  thread_id: string;
  trigger_request_id: string | null;
  title: string;
  severity: string;
  status: string;
  anomaly_summary: string;
  root_cause_report: RootCauseReport;
  created_at: string | null;
}

export interface RegressionSummary {
  run_id: string;
  baseline_metrics: Record<string, number>;
  proposed_fix_metrics: Record<string, number>;
  comparison: Record<string, string | number>;
  passed: boolean;
}

export interface RemediationItem {
  remediation_id: string;
  incident_id: string;
  title: string;
  rationale: string;
  affected_components: string[];
  suggested_config_changes: Record<string, unknown>;
  verification_status: string;
  approval_status: string;
  approved_by: string | null;
  approval_note: string | null;
  latest_regression?: RegressionSummary | null;
  created_at: string | null;
}

async function fetchJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    cache: "no-store",
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers || {}),
    },
  });
  if (!res.ok) {
    throw new Error(`API ${path} failed (${res.status})`);
  }
  return res.json();
}

export interface WorkerStatus {
  enabled: boolean;
  interval_seconds: number;
  runs_completed: number;
  alerts_triggered: number;
  last_run_at: string | null;
}

export interface RagQueryResult {
  request_id: string;
  trace_id: string | null;
  answer: string;
  retrieved_docs: { doc_id: string; score: number; content: string }[];
  metrics: {
    total_latency_ms: number;
    retrieval_latency_ms: number;
    llm_latency_ms: number;
    input_tokens: number;
    output_tokens: number;
    avg_retrieval_score: number;
  };
}

export const api = {
  getSummary: () => fetchJson<MonitoringSummary>("/api/v1/monitoring/summary"),
  getTimeseries: () => fetchJson<TimeseriesPoint[]>("/api/v1/monitoring/timeseries?limit=40"),
  getReliability: () => fetchJson<ReliabilityData>("/api/v1/monitoring/reliability"),
  getRecentAnomalies: () => fetchJson<AnomalyRecordItem[]>("/api/v1/anomalies/recent?limit=20"),
  compareAnomalies: () => fetchJson<DetectorComparison>("/api/v1/anomalies/compare"),
  runAnomalyDetection: () => fetchJson<DetectorComparison>("/api/v1/anomalies/detect", { method: "POST" }),
  trainBaseline: () =>
    fetchJson<{ model_path: string; sample_count: number; training_source: string }>(
      "/api/v1/anomalies/train",
      { method: "POST" }
    ),
  getEvaluationHistory: () => fetchJson<EvaluationHistoryItem[]>("/api/v1/evaluations/history?limit=10"),
  runEvaluation: () =>
    fetchJson<EvaluationHistoryItem>("/api/v1/evaluations/run", {
      method: "POST",
      body: JSON.stringify({ dataset_name: "baseline", use_ragas: true }),
    }),
  getInvestigations: () => fetchJson<IncidentItem[]>("/api/v1/investigations?limit=15"),
  triggerInvestigation: () =>
    fetchJson<IncidentItem>("/api/v1/investigations/trigger", {
      method: "POST",
      body: JSON.stringify({ force: false, use_llm: true }),
    }),
  getRemediations: () => fetchJson<RemediationItem[]>("/api/v1/remediations?limit=15"),
  proposeRemediation: (incidentId: string) =>
    fetchJson<RemediationItem>("/api/v1/remediations/propose", {
      method: "POST",
      body: JSON.stringify({ incident_id: incidentId, use_llm: true }),
    }),
  verifyRemediation: (remediationId: string) =>
    fetchJson<RegressionSummary>(`/api/v1/remediations/${remediationId}/verify`, {
      method: "POST",
    }),
  approveRemediation: (remediationId: string, approvedBy = "reliability-engineer") =>
    fetchJson<{ approval_status: string }>(`/api/v1/remediations/${remediationId}/approve`, {
      method: "POST",
      body: JSON.stringify({ approved_by: approvedBy, approval_note: "Verified via regression suite" }),
    }),
  rejectRemediation: (remediationId: string, approvedBy = "reliability-engineer") =>
    fetchJson<{ approval_status: string }>(`/api/v1/remediations/${remediationId}/reject`, {
      method: "POST",
      body: JSON.stringify({ approved_by: approvedBy, approval_note: "Rejected in dashboard" }),
    }),
  runSimulation: (scenario: string) =>
    fetchJson<{ scenario: string; anomaly_detected: boolean }>(`/api/v1/simulations/${scenario}`, {
      method: "POST",
    }),
  syncLangSmith: (projectName: string, apiKey?: string) =>
    fetchJson<{ project_name: string; fetched: number; ingested: number; skipped_duplicates: number }>(
      "/api/v1/telemetry/sync-langsmith",
      {
        method: "POST",
        body: JSON.stringify({
          project_name: projectName,
          api_key: apiKey || null,
          limit: 25,
        }),
      }
    ),
  getWorkerStatus: () => fetchJson<WorkerStatus>("/api/v1/monitoring/worker-status"),
  toggleWorker: (enabled: boolean) =>
    fetchJson<WorkerStatus>(`/api/v1/monitoring/worker/toggle?enabled=${enabled}`, {
      method: "POST",
    }),
  ingestDocument: (sourceName: string, content: string) =>
    fetchJson<{ source_name: string; chunk_count: number }>("/api/v1/ingest", {
      method: "POST",
      body: JSON.stringify({ source_name: sourceName, content }),
    }),
  queryRag: (query: string, topK = 4) =>
    fetchJson<RagQueryResult>("/api/v1/query", {
      method: "POST",
      body: JSON.stringify({ query, top_k: topK }),
    }),
};
