"use client";

import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Gauge,
  RefreshCw,
  SearchCode,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Wrench,
} from "lucide-react";
import {
  AnomalyRecordItem,
  DetectorComparison,
  EvaluationHistoryItem,
  HypothesisItem,
  IncidentItem,
  MonitoringSummary,
  RagQueryResult,
  ReliabilityData,
  RemediationItem,
  TimeseriesPoint,
  WorkerStatus,
  api,
} from "@/lib/api";

function SparkBars({
  values,
  colorClass,
  unit = "",
}: {
  values: number[];
  colorClass: string;
  unit?: string;
}) {
  if (!values.length) {
    return (
      <div className="h-24 flex items-center justify-center text-xs text-slate-500">
        No telemetry samples yet
      </div>
    );
  }
  const max = Math.max(...values, 1);
  return (
    <div className="h-24 flex items-end gap-1 pt-2">
      {values.map((v, i) => {
        const pct = Math.max(6, Math.round((v / max) * 100));
        return (
          <div
            key={i}
            title={`${v}${unit}`}
            className={`flex-1 rounded-t ${colorClass} opacity-85 hover:opacity-100 transition-opacity`}
            style={{ height: `${pct}%` }}
          />
        );
      })}
    </div>
  );
}

export default function DashboardPage() {
  const [summary, setSummary] = useState<MonitoringSummary | null>(null);
  const [series, setSeries] = useState<TimeseriesPoint[]>([]);
  const [reliability, setReliability] = useState<ReliabilityData | null>(null);
  const [anomalies, setAnomalies] = useState<AnomalyRecordItem[]>([]);
  const [comparison, setComparison] = useState<DetectorComparison | null>(null);
  const [evals, setEvals] = useState<EvaluationHistoryItem[]>([]);
  const [incidents, setIncidents] = useState<IncidentItem[]>([]);
  const [selectedIncident, setSelectedIncident] = useState<IncidentItem | null>(null);
  const [remediations, setRemediations] = useState<RemediationItem[]>([]);
  const [lsProject, setLsProject] = useState("SentinelAI");
  const [lsKey, setLsKey] = useState("");
  const [lsStatus, setLsStatus] = useState<string | null>(null);
  const [worker, setWorker] = useState<WorkerStatus | null>(null);
  const [docName, setDocName] = useState("custom_doc.txt");
  const [docContent, setDocContent] = useState("");
  const [ingestMsg, setIngestMsg] = useState<string | null>(null);
  const [ragQuery, setRagQuery] = useState("");
  const [ragResult, setRagResult] = useState<RagQueryResult | null>(null);
  const [loading, setLoading] = useState(true);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadAll = useCallback(async () => {
    setError(null);
    try {
      const [s, ts, rel, anom, cmp, ev, inc, rems, wk] = await Promise.all([
        api.getSummary(),
        api.getTimeseries(),
        api.getReliability(),
        api.getRecentAnomalies(),
        api.compareAnomalies(),
        api.getEvaluationHistory(),
        api.getInvestigations(),
        api.getRemediations(),
        api.getWorkerStatus(),
      ]);
      setSummary(s);
      setSeries(ts);
      setReliability(rel);
      setAnomalies(anom);
      setComparison(cmp);
      setEvals(ev);
      setIncidents(inc);
      setRemediations(rems);
      setWorker(wk);
      if (inc.length > 0) {
        setSelectedIncident((prev) => prev || inc[0]);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load SentinelAI telemetry");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  const handleDetectAnomalies = async () => {
    setBusyAction("detect");
    try {
      await api.runAnomalyDetection();
      await loadAll();
    } finally {
      setBusyAction(null);
    }
  };


  const handleTrainBaseline = async () => {
    setBusyAction("train");
    try {
      await api.trainBaseline();
      await loadAll();
    } finally {
      setBusyAction(null);
    }
  };


  const handleRunEval = async () => {
    setBusyAction("eval");
    try {
      await api.runEvaluation();
      await loadAll();
    } finally {
      setBusyAction(null);
    }
  };


  const handleInvestigate = async () => {
    setBusyAction("investigate");
    try {
      const inc = await api.triggerInvestigation();
      setSelectedIncident(inc);
      await loadAll();
    } finally {
      setBusyAction(null);
    }
  };


  const handleProposeRemediation = async (incidentId: string) => {
    setBusyAction(`propose-${incidentId}`);
    try {
      await api.proposeRemediation(incidentId);
      await loadAll();
    } finally {
      setBusyAction(null);
    }
  };


  const handleVerifyRemediation = async (remediationId: string) => {
    setBusyAction(`verify-${remediationId}`);
    try {
      await api.verifyRemediation(remediationId);
      await loadAll();
    } finally {
      setBusyAction(null);
    }
  };


  const handleApproveRemediation = async (remediationId: string) => {
    setBusyAction(`approve-${remediationId}`);
    try {
      await api.approveRemediation(remediationId);
      await loadAll();
    } finally {
      setBusyAction(null);
    }
  };


  const handleRejectRemediation = async (remediationId: string) => {
    setBusyAction(`reject-${remediationId}`);
    try {
      await api.rejectRemediation(remediationId);
      await loadAll();
    } finally {
      setBusyAction(null);
    }
  };


  const handleRunSimulation = async (scenario: string) => {
    setBusyAction(`sim-${scenario}`);
    try {
      await api.runSimulation(scenario);
      await loadAll();
    } finally {
      setBusyAction(null);
    }
  };


  const handleSyncLangSmith = async () => {
    if (!lsProject.trim()) return;
    setBusyAction("sync-ls");
    setLsStatus(null);
    setError(null);
    try {
      const res = await api.syncLangSmith(lsProject.trim(), lsKey.trim() || undefined);
      setLsStatus(
        `Synced ${res.ingested} new runs from "${res.project_name}" (${res.skipped_duplicates} duplicates skipped).`
      );
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "LangSmith sync failed");
    } finally {
      setBusyAction(null);
    }
  };

  const handleToggleWorker = async () => {
    if (!worker) return;
    setBusyAction("toggle-worker");
    try {
      const updated = await api.toggleWorker(!worker.enabled);
      setWorker(updated);
    } finally {
      setBusyAction(null);
    }
  };

  const handleIngestDoc = async () => {
    if (!docName.trim() || !docContent.trim()) return;
    setBusyAction("ingest");
    setIngestMsg(null);
    setError(null);
    try {
      const res = await api.ingestDocument(docName.trim(), docContent.trim());
      setIngestMsg(`Indexed "${res.source_name}" (${res.chunk_count} chunks).`);
      setDocContent("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Ingest failed");
    } finally {
      setBusyAction(null);
    }
  };

  const handleQueryRag = async () => {
    if (!ragQuery.trim()) return;
    setBusyAction("query");
    setError(null);
    try {
      const res = await api.queryRag(ragQuery.trim(), 4);
      setRagResult(res);
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Query failed");
    } finally {
      setBusyAction(null);
    }
  };


  const latestEval = evals[0];

  return (
    <main className="max-w-7xl mx-auto px-6 py-8 space-y-6">
      {/* Header */}
      <header className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 border-b border-slate-800 pb-5">
        <div>
          <div className="flex items-center gap-2.5">
            <ShieldCheck className="w-7 h-7 text-emerald-400" />
            <h1 className="text-2xl font-bold tracking-tight text-white">SentinelAI</h1>
            <span className="text-xs px-2 py-0.5 rounded-full bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
              Monitoring · Anomaly Detection · RAGAS
            </span>
            {worker && (
              <button
                onClick={handleToggleWorker}
                disabled={busyAction !== null}
                className={`text-xs px-2.5 py-0.5 rounded-full border ${
                  worker.enabled
                    ? "bg-sky-500/15 text-sky-300 border-sky-500/30"
                    : "bg-slate-800 text-slate-400 border-slate-700"
                }`}
                title="Toggle continuous background anomaly monitoring"
              >
                Auto-Monitor: {worker.enabled ? "ON" : "OFF"} ({worker.alerts_triggered} alerts)
              </button>
            )}
          </div>
          <p className="text-sm text-slate-400 mt-1">
            Prometheus-backed telemetry, Scikit-learn Isolation Forest, and RAGAS quality evaluation.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            onClick={handleTrainBaseline}
            disabled={busyAction !== null}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-medium bg-sky-500/15 text-sky-300 border border-sky-500/30 hover:bg-sky-500/25 disabled:opacity-50"
          >
            <Cpu className="w-3.5 h-3.5" />
            {busyAction === "train" ? "Training..." : "Train Baseline"}
          </button>
          <button
            onClick={handleDetectAnomalies}
            disabled={busyAction !== null}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-medium bg-amber-500/15 text-amber-300 border border-amber-500/30 hover:bg-amber-500/25 disabled:opacity-50"
          >
            <AlertTriangle className="w-3.5 h-3.5" />
            {busyAction === "detect" ? "Detecting..." : "Run Anomaly Detection"}
          </button>
          <button
            onClick={handleRunEval}
            disabled={busyAction !== null}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-medium bg-indigo-500/15 text-indigo-300 border border-indigo-500/30 hover:bg-indigo-500/25 disabled:opacity-50"
          >
            <Sparkles className="w-3.5 h-3.5" />
            {busyAction === "eval" ? "Evaluating..." : "Run RAGAS Eval"}
          </button>
          <button
            onClick={handleInvestigate}
            disabled={busyAction !== null}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-medium bg-emerald-500/15 text-emerald-300 border border-emerald-500/30 hover:bg-emerald-500/25 disabled:opacity-50"
          >
            <SearchCode className="w-3.5 h-3.5" />
            {busyAction === "investigate" ? "Investigating..." : "Investigate Anomaly"}
          </button>
          <button
            onClick={loadAll}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg text-xs font-medium bg-slate-800 text-slate-200 border border-slate-700 hover:bg-slate-700"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
            Refresh
          </button>
        </div>
      </header>

      {error && (
        <div className="p-3 rounded-lg bg-rose-500/10 border border-rose-500/30 text-rose-300 text-sm">
          {error}
        </div>
      )}

      {/* Top KPI Cards */}
      <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
        <div className="rounded-xl bg-slate-900/80 border border-slate-800 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Reliability Score</span>
            <Gauge className="w-4 h-4 text-emerald-400" />
          </div>
          <div className="text-2xl font-bold text-white mt-2">
            {reliability ? `${reliability.score}/100` : "—"}
          </div>
          <div className="text-xs text-slate-500 mt-1">
            Window: {reliability?.window_size ?? 0} requests
          </div>
        </div>

        <div className="rounded-xl bg-slate-900/80 border border-slate-800 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Avg / P95 Latency</span>
            <Activity className="w-4 h-4 text-sky-400" />
          </div>
          <div className="text-2xl font-bold text-white mt-2">
            {summary ? `${summary.avg_total_latency_ms} ms` : "—"}
          </div>
          <div className="text-xs text-slate-500 mt-1">
            P95: {summary ? `${summary.p95_total_latency_ms} ms` : "—"}
          </div>
        </div>

        <div className="rounded-xl bg-slate-900/80 border border-slate-800 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Requests & Error Rate</span>
            <CheckCircle2 className="w-4 h-4 text-violet-400" />
          </div>
          <div className="text-2xl font-bold text-white mt-2">
            {summary ? summary.total_requests : "—"}
          </div>
          <div className="text-xs text-slate-500 mt-1">
            Error rate: {summary ? `${(summary.error_rate * 100).toFixed(1)}%` : "—"}
          </div>
        </div>

        <div className="rounded-xl bg-slate-900/80 border border-slate-800 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Token Usage</span>
            <Cpu className="w-4 h-4 text-amber-400" />
          </div>
          <div className="text-2xl font-bold text-white mt-2">
            {summary ? (summary.total_input_tokens + summary.total_output_tokens).toLocaleString() : "—"}
          </div>
          <div className="text-xs text-slate-500 mt-1">
            In: {summary?.total_input_tokens ?? 0} · Out: {summary?.total_output_tokens ?? 0}
          </div>
        </div>

        <div className="rounded-xl bg-slate-900/80 border border-slate-800 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Avg Retrieval Score</span>
            <Sparkles className="w-4 h-4 text-teal-400" />
          </div>
          <div className="text-2xl font-bold text-white mt-2">
            {summary ? summary.avg_retrieval_score.toFixed(3) : "—"}
          </div>
          <div className="text-xs text-slate-500 mt-1">
            Prometheus: {summary?.prometheus_healthy ? "Healthy" : "Offline"}
          </div>
        </div>
      </section>

      {/* Time-Series Charts */}
      <section className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <div className="rounded-xl bg-slate-900/80 border border-slate-800 p-4">
          <h2 className="text-sm font-semibold text-slate-200">Total API Latency (ms)</h2>
          <SparkBars values={series.map((s) => s.total_latency_ms)} colorClass="bg-sky-500" unit="ms" />
        </div>
        <div className="rounded-xl bg-slate-900/80 border border-slate-800 p-4">
          <h2 className="text-sm font-semibold text-slate-200">Tokens per Request</h2>
          <SparkBars values={series.map((s) => s.total_tokens)} colorClass="bg-amber-500" unit=" tok" />
        </div>
        <div className="rounded-xl bg-slate-900/80 border border-slate-800 p-4">
          <h2 className="text-sm font-semibold text-slate-200">Retrieval Similarity Score</h2>
          <SparkBars values={series.map((s) => s.avg_retrieval_score)} colorClass="bg-emerald-500" />
        </div>
      </section>

      {/* Anomaly Detection + RAGAS Evaluation */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* Anomaly Detection Panel */}
        <div className="rounded-xl bg-slate-900/80 border border-slate-800 p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-base font-semibold text-white">
              Anomaly Detection (Isolation Forest vs Baseline)
            </h2>
            {comparison && (
              <span className="text-xs text-slate-400">
                Agreement: {(comparison.agreement_rate * 100).toFixed(0)}%
              </span>
            )}
          </div>

          {comparison && (
            <div className="grid grid-cols-3 gap-3 text-center">
              <div className="rounded-lg bg-slate-950/70 border border-slate-800 p-2.5">
                <div className="text-xs text-slate-400">Isolation Forest</div>
                <div className="text-lg font-bold text-amber-300">
                  {comparison.isolation_forest_anomalies}
                </div>
              </div>
              <div className="rounded-lg bg-slate-950/70 border border-slate-800 p-2.5">
                <div className="text-xs text-slate-400">Stat Baseline</div>
                <div className="text-lg font-bold text-sky-300">
                  {comparison.baseline_anomalies}
                </div>
              </div>
              <div className="rounded-lg bg-slate-950/70 border border-slate-800 p-2.5">
                <div className="text-xs text-slate-400">Both Flagged</div>
                <div className="text-lg font-bold text-rose-300">{comparison.both_flagged}</div>
              </div>
            </div>
          )}

          <div className="space-y-2 max-h-56 overflow-y-auto">
            {anomalies.length === 0 ? (
              <p className="text-xs text-slate-500">No anomalies persisted yet.</p>
            ) : (
              anomalies.slice(0, 8).map((a) => (
                <div
                  key={a.id}
                  className="flex items-start justify-between gap-3 rounded-lg bg-slate-950/60 border border-slate-800/80 p-2.5 text-xs"
                >
                  <div>
                    <div className="font-mono text-slate-200">
                      {a.request_id.slice(0, 14)}… ·{" "}
                      <span className="text-slate-400">{a.detector}</span>
                    </div>
                    <div className="text-slate-400 mt-0.5">
                      {a.reasons.join("; ") || "Outlier detected"}
                    </div>
                  </div>
                  <span
                    className={`px-2 py-0.5 rounded uppercase font-semibold ${
                      a.severity === "critical"
                        ? "bg-rose-500/20 text-rose-300"
                        : a.severity === "high"
                        ? "bg-amber-500/20 text-amber-300"
                        : "bg-slate-700 text-slate-300"
                    }`}
                  >
                    {a.severity} ({a.anomaly_score})
                  </span>
                </div>
              ))
            )}
          </div>
        </div>

        {/* RAGAS + Reliability Panel */}
        <div className="rounded-xl bg-slate-900/80 border border-slate-800 p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-base font-semibold text-white">RAGAS Evaluation & Reliability</h2>
            {latestEval && (
              <span className="text-xs px-2 py-0.5 rounded bg-indigo-500/15 text-indigo-300">
                {latestEval.evaluator_mode}
              </span>
            )}
          </div>

          {latestEval ? (
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
              {[
                ["Faithfulness", latestEval.faithfulness],
                ["Relevancy", latestEval.answer_relevancy],
                ["Precision", latestEval.context_precision],
                ["Recall", latestEval.context_recall],
              ].map(([label, val]) => (
                <div key={String(label)} className="rounded-lg bg-slate-950/70 border border-slate-800 p-3">
                  <div className="text-xs text-slate-400">{label}</div>
                  <div className="text-lg font-bold text-indigo-300 mt-1">
                    {Number(val).toFixed(3)}
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <p className="text-xs text-slate-500">Click &quot;Run RAGAS Eval&quot; to evaluate the baseline dataset.</p>
          )}

          {reliability && (
            <div className="rounded-lg bg-slate-950/60 border border-slate-800 p-3 text-xs space-y-1.5">
              <div className="font-semibold text-slate-300">Reliability Formula & Limitations</div>
              <div className="font-mono text-slate-400 break-all">{reliability.formula}</div>
              <ul className="list-disc list-inside text-slate-500 space-y-0.5 pt-1">
                {reliability.limitations.map((lim, i) => (
                  <li key={i}>{lim}</li>
                ))}
              </ul>
            </div>
          )}
        </div>
      </section>

      {/* LangGraph Autonomous Investigation Panel */}
      <section className="rounded-xl bg-slate-900/80 border border-slate-800 p-5 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-white">
              LangGraph Investigation Agent & Root-Cause Reports
            </h2>
            <p className="text-xs text-slate-400">
              Queries real logs, OTel spans, latency deltas, retrieval scores, deployments, and RAGAS to test competing hypotheses.
            </p>
          </div>
          <span className="text-xs text-slate-400">
            Stored Incidents: <strong className="text-slate-200">{incidents.length}</strong>
          </span>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          {/* Incident List */}
          <div className="space-y-2 max-h-80 overflow-y-auto">
            {incidents.length === 0 ? (
              <p className="text-xs text-slate-500">
                No investigations yet. Click &quot;Investigate Anomaly&quot; to run LangGraph RCA.
              </p>
            ) : (
              incidents.map((inc) => {
                const active = selectedIncident?.incident_id === inc.incident_id;
                return (
                  <button
                    key={inc.incident_id}
                    onClick={() => setSelectedIncident(inc)}
                    className={`w-full text-left rounded-lg border p-3 text-xs transition-colors ${
                      active
                        ? "bg-emerald-500/10 border-emerald-500/40"
                        : "bg-slate-950/60 border-slate-800 hover:border-slate-700"
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-mono text-slate-300">{inc.incident_id}</span>
                      <span className="uppercase text-[10px] px-1.5 py-0.5 rounded bg-slate-800 text-amber-300">
                        {inc.severity}
                      </span>
                    </div>
                    <div className="font-medium text-white mt-1 line-clamp-2">{inc.title}</div>
                    <div className="text-[11px] text-slate-500 mt-1">
                      Thread: {inc.thread_id}
                    </div>
                  </button>
                );
              })
            )}
          </div>

          {/* Selected Root-Cause Report */}
          <div className="lg:col-span-2 rounded-lg bg-slate-950/60 border border-slate-800 p-4 space-y-3">
            {selectedIncident?.root_cause_report ? (
              <>
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-2.5">
                  <div>
                    <div className="text-xs text-slate-400">Primary Root Cause</div>
                    <div className="text-sm font-semibold text-white">
                      {selectedIncident.root_cause_report.primary_cause}
                    </div>
                  </div>
                  <span className="text-xs px-2 py-0.5 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
                    Confidence: {selectedIncident.root_cause_report.confidence}
                  </span>
                </div>

                <div className="space-y-2">
                  {[
                    ...(selectedIncident.root_cause_report.supported_hypotheses || []),
                    ...(selectedIncident.root_cause_report.inconclusive_hypotheses || []),
                    ...(selectedIncident.root_cause_report.unsupported_hypotheses || []),
                  ].map((h: HypothesisItem, idx: number) => (
                    <div
                      key={h.id || h.hypothesis_id || idx}
                      className="rounded border border-slate-800/80 bg-slate-900/60 p-2.5 text-xs space-y-1"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-medium text-slate-200">{h.title}</span>
                        <span
                          className={`uppercase text-[10px] px-2 py-0.5 rounded font-semibold ${
                            h.status === "supported"
                              ? "bg-emerald-500/20 text-emerald-300"
                              : h.status === "inconclusive"
                              ? "bg-amber-500/20 text-amber-300"
                              : "bg-slate-700 text-slate-300"
                          }`}
                        >
                          {h.status}
                        </span>
                      </div>
                      <div className="text-slate-400">{h.evidence_summary}</div>
                    </div>
                  ))}
                </div>

                <p className="text-[11px] text-slate-500 pt-1">
                  {selectedIncident.root_cause_report.correlation_vs_causation_note}
                </p>

                <div className="pt-2">
                  <button
                    onClick={() => handleProposeRemediation(selectedIncident.incident_id)}
                    disabled={busyAction !== null}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-amber-500/15 text-amber-300 border border-amber-500/30 hover:bg-amber-500/25 disabled:opacity-50"
                  >
                    <Wrench className="w-3.5 h-3.5" />
                    {busyAction === `propose-${selectedIncident.incident_id}`
                      ? "Proposing..."
                      : "Propose Remediation"}
                  </button>
                </div>
              </>
            ) : (
              <div className="text-xs text-slate-500">
                Select an incident or trigger a new investigation to view its hypothesis analysis.
              </div>
            )}
          </div>
        </div>
      </section>

      {/* Remediation & Regression Verification Panel */}
      <section className="rounded-xl bg-slate-900/80 border border-slate-800 p-5 space-y-4">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-base font-semibold text-white">
              Remediation Recommendations & Regression Verification
            </h2>
            <p className="text-xs text-slate-400">
              Baseline → Proposed Fix → Test Execution → Evaluation → Comparison (Human approval required before production).
            </p>
          </div>
          <span className="text-xs text-slate-400">
            Plans: <strong className="text-slate-200">{remediations.length}</strong>
          </span>
        </div>

        {remediations.length === 0 ? (
          <p className="text-xs text-slate-500">
            No remediation plans yet. Select an incident above and click &quot;Propose Remediation&quot;.
          </p>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            {remediations.slice(0, 6).map((rem) => (
              <div
                key={rem.remediation_id}
                className="rounded-lg bg-slate-950/60 border border-slate-800 p-4 space-y-3 text-xs"
              >
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <div className="font-mono text-slate-400">
                      {rem.remediation_id} · {rem.incident_id}
                    </div>
                    <div className="text-sm font-semibold text-white mt-0.5">{rem.title}</div>
                  </div>
                  <div className="flex flex-col items-end gap-1">
                    <span
                      className={`uppercase text-[10px] px-2 py-0.5 rounded font-semibold ${
                        rem.verification_status === "verified"
                          ? "bg-emerald-500/20 text-emerald-300"
                          : rem.verification_status === "failed"
                          ? "bg-rose-500/20 text-rose-300"
                          : "bg-slate-700 text-slate-300"
                      }`}
                    >
                      {rem.verification_status}
                    </span>
                    <span
                      className={`uppercase text-[10px] px-2 py-0.5 rounded font-semibold ${
                        rem.approval_status === "approved"
                          ? "bg-sky-500/20 text-sky-300"
                          : rem.approval_status === "rejected"
                          ? "bg-rose-500/20 text-rose-300"
                          : "bg-amber-500/20 text-amber-300"
                      }`}
                    >
                      {rem.approval_status}
                    </span>
                  </div>
                </div>

                <p className="text-slate-400">{rem.rationale}</p>

                <div className="flex flex-wrap gap-1.5">
                  {rem.affected_components.map((comp) => (
                    <span
                      key={comp}
                      className="px-2 py-0.5 rounded bg-slate-800 text-slate-300 text-[11px]"
                    >
                      {comp}
                    </span>
                  ))}
                </div>

                <pre className="rounded bg-slate-900 border border-slate-800 p-2 text-[11px] text-slate-300 overflow-x-auto">
                  {JSON.stringify(rem.suggested_config_changes, null, 2)}
                </pre>

                {rem.latest_regression && (
                  <div className="rounded bg-slate-900/80 border border-slate-800 p-2.5 space-y-1">
                    <div className="flex items-center justify-between font-semibold">
                      <span className="text-slate-300">Regression Comparison</span>
                      <span
                        className={
                          rem.latest_regression.passed ? "text-emerald-400" : "text-rose-400"
                        }
                      >
                        {String(rem.latest_regression.comparison.verdict || "")}
                      </span>
                    </div>
                    <div className="grid grid-cols-3 gap-2 text-[11px] text-slate-400 pt-1">
                      <div>
                        Faithfulness Δ:{" "}
                        <span className="text-slate-200">
                          {rem.latest_regression.comparison.faithfulness_delta}
                        </span>
                      </div>
                      <div>
                        Latency Δ:{" "}
                        <span className="text-slate-200">
                          {rem.latest_regression.comparison.latency_delta_ms} ms
                        </span>
                      </div>
                      <div>
                        Working Pass:{" "}
                        <span className="text-slate-200">
                          {Number(rem.latest_regression.comparison.working_queries_pass_rate) * 100}%
                        </span>
                      </div>
                    </div>
                  </div>
                )}

                <div className="flex flex-wrap items-center gap-2 pt-1">
                  <button
                    onClick={() => handleVerifyRemediation(rem.remediation_id)}
                    disabled={busyAction !== null}
                    className="px-3 py-1.5 rounded bg-indigo-500/15 text-indigo-300 border border-indigo-500/30 hover:bg-indigo-500/25 disabled:opacity-50"
                  >
                    {busyAction === `verify-${rem.remediation_id}`
                      ? "Verifying..."
                      : "Run Regression Verification"}
                  </button>
                  {rem.approval_status === "pending_approval" && (
                    <>
                      <button
                        onClick={() => handleApproveRemediation(rem.remediation_id)}
                        disabled={busyAction !== null || rem.verification_status !== "verified"}
                        title="Requires passed regression verification"
                        className="inline-flex items-center gap-1 px-3 py-1.5 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/30 hover:bg-emerald-500/25 disabled:opacity-40"
                      >
                        <ShieldAlert className="w-3 h-3" />
                        Approve Fix
                      </button>
                      <button
                        onClick={() => handleRejectRemediation(rem.remediation_id)}
                        disabled={busyAction !== null}
                        className="px-3 py-1.5 rounded bg-rose-500/15 text-rose-300 border border-rose-500/30 hover:bg-rose-500/25 disabled:opacity-50"
                      >
                        Reject
                      </button>
                    </>
                  )}
                </div>
              </div>
            ))}
          </div>
        )}
      </section>

      {/* Failure Simulation Controls */}
      <section className="rounded-xl bg-slate-900/80 border border-slate-800 p-5 space-y-3">
        <div>
          <h2 className="text-base font-semibold text-white">
            Reproducible Incident Simulations
          </h2>
          <p className="text-xs text-slate-400">
            Inject a failure, capture telemetry, detect with Isolation Forest, investigate with LangGraph, propose remediation, and run regression verification.
          </p>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
          {[
            ["retrieval_degradation", "Retrieval Quality Drop"],
            ["api_latency_spike", "API Latency Spike"],
            ["token_consumption_spike", "Token Usage Spike"],
            ["tool_execution_failure", "Tool Execution Failure"],
          ].map(([key, label]) => (
            <button
              key={key}
              onClick={() => handleRunSimulation(key)}
              disabled={busyAction !== null}
              className="rounded-lg border border-rose-500/30 bg-rose-500/10 px-3.5 py-2.5 text-left text-xs hover:bg-rose-500/20 disabled:opacity-50 transition-colors"
            >
              <div className="font-semibold text-rose-200">{label}</div>
              <div className="font-mono text-[11px] text-rose-300/70 mt-0.5">
                {busyAction === `sim-${key}` ? "Running simulation..." : key}
              </div>
            </button>
          ))}
        </div>
      </section>

      {/* External LangSmith Import */}
      <section className="rounded-xl bg-slate-900/80 border border-slate-800 p-5 space-y-3">
        <div>
          <h2 className="text-base font-semibold text-white">Sync Traces from LangSmith</h2>
          <p className="text-xs text-slate-400">
            Pull existing root RAG runs from any LangSmith project into SentinelAI (uses backend LANGCHAIN_API_KEY if key field is left blank).
          </p>
        </div>
        <div className="flex flex-col sm:flex-row gap-2.5">
          <input
            type="text"
            value={lsProject}
            onChange={(e) => setLsProject(e.target.value)}
            placeholder="LangSmith Project Name"
            className="flex-1 rounded-lg bg-slate-950 border border-slate-800 px-3 py-2 text-xs text-slate-200 placeholder:text-slate-500"
          />
          <input
            type="password"
            value={lsKey}
            onChange={(e) => setLsKey(e.target.value)}
            placeholder="Optional LangSmith API Key (lsv2_...)"
            className="flex-1 rounded-lg bg-slate-950 border border-slate-800 px-3 py-2 text-xs text-slate-200 placeholder:text-slate-500"
          />
          <button
            onClick={handleSyncLangSmith}
            disabled={busyAction !== null}
            className="px-4 py-2 rounded-lg text-xs font-medium bg-indigo-500/20 text-indigo-300 border border-indigo-500/30 hover:bg-indigo-500/30 disabled:opacity-50"
          >
            {busyAction === "sync-ls" ? "Syncing..." : "Sync LangSmith"}
          </button>
        </div>
        {lsStatus && <p className="text-xs text-emerald-400">{lsStatus}</p>}
      </section>

      {/* RAG Playground: Ingest & Query */}
      <section className="rounded-xl bg-slate-900/80 border border-slate-800 p-5 space-y-4">
        <div>
          <h2 className="text-base font-semibold text-white">RAG Playground (Ingest &amp; Query)</h2>
          <p className="text-xs text-slate-400">
            Upload your own documents into Chroma and test live RAG queries directly from the dashboard.
          </p>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <div className="rounded-lg bg-slate-950/60 border border-slate-800 p-4 space-y-2.5">
            <div className="text-xs font-semibold text-slate-300">1. Ingest Document</div>
            <input
              type="text"
              value={docName}
              onChange={(e) => setDocName(e.target.value)}
              placeholder="Document name (e.g. policy.txt)"
              className="w-full rounded-lg bg-slate-900 border border-slate-800 px-3 py-2 text-xs text-slate-200"
            />
            <textarea
              value={docContent}
              onChange={(e) => setDocContent(e.target.value)}
              rows={4}
              placeholder="Paste document text here..."
              className="w-full rounded-lg bg-slate-900 border border-slate-800 px-3 py-2 text-xs text-slate-200"
            />
            <button
              onClick={handleIngestDoc}
              disabled={busyAction !== null}
              className="px-3.5 py-2 rounded-lg text-xs font-medium bg-emerald-500/20 text-emerald-300 border border-emerald-500/30 hover:bg-emerald-500/30 disabled:opacity-50"
            >
              {busyAction === "ingest" ? "Ingesting..." : "Ingest Document"}
            </button>
            {ingestMsg && <p className="text-xs text-emerald-400">{ingestMsg}</p>}
          </div>

          <div className="rounded-lg bg-slate-950/60 border border-slate-800 p-4 space-y-2.5">
            <div className="text-xs font-semibold text-slate-300">2. Ask SentinelAI RAG</div>
            <div className="flex gap-2">
              <input
                type="text"
                value={ragQuery}
                onChange={(e) => setRagQuery(e.target.value)}
                placeholder="Ask a question about your ingested documents..."
                className="flex-1 rounded-lg bg-slate-900 border border-slate-800 px-3 py-2 text-xs text-slate-200"
              />
              <button
                onClick={handleQueryRag}
                disabled={busyAction !== null}
                className="px-3.5 py-2 rounded-lg text-xs font-medium bg-sky-500/20 text-sky-300 border border-sky-500/30 hover:bg-sky-500/30 disabled:opacity-50"
              >
                {busyAction === "query" ? "Querying..." : "Ask RAG"}
              </button>
            </div>
            {ragResult && (
              <div className="rounded bg-slate-900 border border-slate-800 p-3 text-xs space-y-2">
                <div className="text-slate-200 whitespace-pre-wrap">{ragResult.answer}</div>
                <div className="text-[11px] text-slate-400">
                  Latency: {ragResult.metrics.total_latency_ms}ms · Tokens:{" "}
                  {ragResult.metrics.input_tokens + ragResult.metrics.output_tokens} · Avg Score:{" "}
                  {ragResult.metrics.avg_retrieval_score}
                </div>
              </div>
            )}
          </div>
        </div>
      </section>
    </main>
  );
}
