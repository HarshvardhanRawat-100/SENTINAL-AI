# SentinelAI — End-to-End Application Flow

This document traces how **SentinelAI** executes from startup through every major workflow, showing the exact files, classes, and functions involved.

---

## 1. Application Startup
1. `backend/app/main.py` → `lifespan(app)` runs on FastAPI boot:
   - `init_tracing()` (`app/observability/tracing.py`) initializes the OpenTelemetry `TracerProvider`, attaches `RingBufferSpanExporter` (in-memory span buffer) and, when `LANGCHAIN_API_KEY` + `OTEL_EXPORT_TO_LANGSMITH=true` are set, attaches `OTLPSpanExporter` pointing to `<LANGCHAIN_ENDPOINT>/otel/v1/traces`.
   - `configure_langsmith()` (`app/observability/langsmith_client.py`) configures LangSmith mode (keeping `LANGCHAIN_TRACING_V2=false` when unified OTel OTLP export is active to prevent duplicate traces).
   - `init_db()` (`app/db/session.py`) creates all 10 PostgreSQL tables defined in `app/db/models.py`.
2. `FastAPIInstrumentor.instrument_app(app)` instruments all HTTP routes automatically.
3. `request_id_middleware` attaches a unique `X-Request-ID` to `request_id_ctx` (`app/core/logging.py`) and HTTP response headers for log/trace correlation.

---

## 2. Document Ingestion Flow (`POST /api/v1/ingest`)
1. `ingest_endpoint()` (`app/api/routes_rag.py`) receives `{source_name, content, chunk_size, chunk_overlap}`.
2. `ingest_document()` (`app/rag/ingestion.py`):
   - Splits text via `RecursiveCharacterTextSplitter`.
   - Embeds chunks via `get_embedding_provider()` (`GeminiEmbeddingProvider` using `GEMINI_EMBEDDING_API_KEY` or `GEMINI_API_KEY`).
   - Upserts vectors & metadata into Chroma via `ChromaVectorStore.upsert_chunks()` (`app/rag/vectorstore.py`).
   - Persists an `IngestionRecord` row to PostgreSQL.

---

## 3. Observable RAG Query Flow (`POST /api/v1/query`)
1. `query_endpoint()` (`app/api/routes_rag.py`) calls `RAGPipeline.run()` (`app/rag/pipeline.py`).
2. `RAGPipeline.run()` opens the root OpenTelemetry span `rag.query` and executes:
   - `_retrieve(query, top_k)`:
     - Opens child span `rag.retrieve` and grandchild span `rag.embed`.
     - Embeds the query via `self.embedding_provider.embed_query(query)`.
     - Queries Chroma via `self.vectorstore.query()` (cosine similarity `1.0 - distance`).
     - Records Prometheus metrics `RETRIEVAL_LATENCY_SECONDS`, `RETRIEVAL_SCORE`, `LATEST_AVG_RETRIEVAL_SCORE`.
   - `_generate(query, chunks)`:
     - Opens child span `rag.generate`.
     - Calls `GeminiLLMProvider.generate()` (using `GEMINI_LLM_API_KEY` or `GEMINI_API_KEY`).
     - Records `LLM_LATENCY_SECONDS` and `TOKENS_TOTAL` (input & output).
3. In the `finally` block:
   - Records `REQUEST_LATENCY_SECONDS`, `REQUESTS_TOTAL`, and (on error) `ERRORS_TOTAL`.
   - Persists a `RequestTelemetry` row to PostgreSQL (`request_id`, `trace_id`, latencies, tokens, `retrieved_doc_ids`, `avg_retrieval_score`, errors).
   - Emits a structured JSON log line with `request_id` and `trace_id`.

---

## 4. Monitoring, Anomaly Detection & Evaluation Flow
1. **Monitoring APIs (`app/api/routes_monitoring.py`):**
   - `monitoring_summary()` and `monitoring_timeseries()` aggregate `RequestTelemetry` from PostgreSQL and check Prometheus via `get_prometheus_health()` (`app/observability/prometheus_client.py`).
   - `reliability_score()` calls `compute_reliability_score()` (`app/evaluation/reliability.py`) combining error rate, latency, retrieval score, and latest RAGAS faithfulness into a `0–100` score.
2. **Anomaly Detection (`app/api/routes_anomalies.py` → `app/anomaly/detector.py`):**
   - `train_and_save_isolation_forest()` fits `StandardScaler` + `IsolationForest` on healthy telemetry (or synthetic healthy baseline if `<10` healthy rows) and saves `backend/models/isolation_forest.joblib`.
   - `compare_detectors()` runs both `IsolationForestDetector.detect()` (scoring against the saved `.joblib` baseline) and `StatisticalBaselineDetector.detect()` (Z-score + thresholds), persisting flagged `AnomalyRecord` rows.
3. **RAGAS Evaluation (`app/api/routes_evaluations.py` → `app/evaluation/ragas_eval.py`):**
   - `run_rag_evaluation()` loads `backend/data/eval_baseline.json` (or custom samples), runs `ragas.evaluate()` with Gemini LLM/Embeddings (or offline heuristic fallback), and persists `EvaluationResult` to PostgreSQL.

---

## 5. LangGraph Investigation Flow (`POST /api/v1/investigations/trigger`)
1. `trigger_investigation()` (`app/api/routes_investigations.py`) calls `investigate_incident()` (`app/investigation/agent.py`).
2. Checks `Incident` table for an existing investigation on the same `trigger_request_id` (deduplication).
3. Compiles and invokes `StateGraph(InvestigationState)` with `MemorySaver` (`thread_id`):
   - `incident_detection` → `investigation_planning` → `log_trace_analysis`
   - `log_trace_analysis` executes 6 real-data tools (`app/investigation/tools.py`): `fetch_recent_logs()`, `get_trace_details()`, `get_latency_metrics()`, `get_retrieval_scores()`, `get_recent_deployments()`, `run_rag_evaluation_tool()`.
   - Conditional edge `should_retry_evidence` retries if no evidence was found (up to `max_iterations`).
   - `hypothesis_generation` creates 4 competing hypotheses (`embedding_model`, `retrieval_config`, `corrupted_chunks`, `generation_model`).
   - `hypothesis_testing` evaluates each against observed evidence and classifies as `supported`, `unsupported`, or `inconclusive`.
   - `root_cause_analysis` synthesizes the final `root_cause_report` and persists `Incident` + `InvestigationHypothesis` rows.

---

## 6. Remediation, Regression Verification & Approval Flow
1. `propose_remediation()` (`app/remediation/agent.py`) reads the incident's supported hypothesis and creates a `RemediationPlan` (`approval_status="pending_approval"`, `verification_status="unverified"`).
2. `verify_remediation()` (`app/remediation/regression.py`) executes:
   - **Baseline** metrics capture → **Generate** incident + working baseline test cases → **Execute** evaluation under proposed fix → **Compare** `faithfulness_delta`, `latency_delta_ms`, `working_queries_pass_rate` → persist `RegressionRun` and update `verification_status` (`verified` | `failed`).
3. `approve_remediation_endpoint()` (`app/api/routes_remediations.py`) enforces the **Human Approval Gate** (rejects with `400` if `verification_status != "verified"`).
4. `run_end_to_end_incident_workflow()` (`POST /api/v1/pipeline/incident-workflow`) chains Detect → Investigate → Remediate → Verify in one call.

---

## 7. Failure Simulations & Next.js Dashboard
- `run_simulation()` (`app/simulation/scenarios.py`) executes the 4 reproducible scenarios (`retrieval_degradation`, `api_latency_spike`, `token_consumption_spike`, `tool_execution_failure`).
- `frontend/src/app/page.tsx` fetches all telemetry, anomaly, evaluation, investigation, remediation, and simulation endpoints via `frontend/src/lib/api.ts` and renders the unified SentinelAI dashboard.
