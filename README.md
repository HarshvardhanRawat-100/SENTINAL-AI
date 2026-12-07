# SentinelAI — Autonomous AI Reliability & Investigation Platform

**SentinelAI** is an autonomous reliability engineering platform for production Retrieval-Augmented Generation (RAG) systems.

### What Problem Does SentinelAI Solve?
In traditional software, if an API returns `200 OK`, monitoring says everything is healthy. In **AI / RAG applications**, an API can return `200 OK` while silently:
- Pulling irrelevant documents from the vector database (retrieval collapse)
- Hallucinating ungrounded answers
- Burning 10× more tokens than normal
- Slowing down due to upstream LLM provider latency

**SentinelAI** closes the full reliability loop: it **observes** every request, **detects** silent anomalies with ML, **investigates** *why* the failure happened using a LangGraph agent over real telemetry, and **verifies** proposed fixes with regression tests before a human approves them for production.

---

## What SentinelAI Gives You

- **Production RAG Pipeline & Built-in Playground:** FastAPI + ChromaDB + Gemini LLM & Embeddings (with independent API key support for embeddings vs. LLM calls) and an interactive **RAG Playground** in the Next.js UI.
- **Universal Connection Options:** Connect any external RAG app via a 10-line HTTP push (`POST /api/v1/telemetry/ingest`), pull existing traces from **LangSmith** (`POST /api/v1/telemetry/sync-langsmith` with child retriever/LLM span parsing), or route queries through SentinelAI directly.
- **Full Observability:** Prometheus `/metrics`, OpenTelemetry spans (`rag.query` → `rag.retrieve` → `rag.embed` → `rag.generate`) exported via OTLP to LangSmith, structured JSON logs with `X-Request-ID`, and PostgreSQL persistence across 10 tables.
- **ML + Statistical Anomaly Detection:** Pre-trained, persistent **Scikit-learn `IsolationForest`** (`backend/models/isolation_forest.joblib`) compared side-by-side against **Z-score Statistical Baselines**, with 1-click retraining (**Train Baseline**) on your healthy traffic.
- **RAGAS Quality & Reliability Scoring:** Evaluates `faithfulness`, `answer_relevancy`, `context_precision`, and `context_recall` via **RAGAS**, plus a composite `0–100` **Reliability Score**.
- **Continuous Background Monitoring:** Built-in `MonitoringWorker` periodically scans new telemetry, flags anomalies, and auto-triggers LangGraph investigations.
- **LangGraph Root-Cause Investigation:** 6-node `StateGraph` agent querying 6 real-data tools (`fetch_recent_logs`, `get_trace_details`, `get_latency_metrics`, `get_retrieval_scores`, `get_recent_deployments`, `run_rag_evaluation`) to test competing hypotheses (`supported`, `unsupported`, or `inconclusive`).
- **Remediation, Regression Verification & Human Approval Gate:** Generates config/model fixes, runs **`Baseline → Proposed Fix → Test Execution → Evaluation → Comparison`**, and blocks approval until regression tests pass.
- **4 Reproducible Failure Simulations:** One-click scenarios (`retrieval_degradation`, `api_latency_spike`, `token_consumption_spike`, `tool_execution_failure`) to test the entire platform end-to-end.
- **Unified Next.js Dashboard:** Single React + Next.js UI (`http://localhost:3000`) replacing both Grafana and Streamlit.

---

## Architecture

```mermaid
flowchart LR
    Client["User / External RAG App"] --> NextJS["Next.js Dashboard (:3000)"]
    Client --> FastAPI["FastAPI Backend (:8000)"]
    FastAPI --> RAG["RAG Pipeline (Gemini + Chroma)"]
    FastAPI --> PG[("PostgreSQL (:5433)")]
    FastAPI --> Prom["Prometheus (:9090)"]
    FastAPI --> OTel["OpenTelemetry <-> LangSmith"]
    FastAPI --> Anomaly["Isolation Forest + Statistical Baselines"]
    FastAPI --> Eval["RAGAS + Reliability Score"]
    FastAPI --> Worker["Background MonitoringWorker"]
    Worker --> LG["LangGraph Investigation Agent"]
    FastAPI --> LG
    LG --> Rem["Remediation + Regression Verifier"]
    Rem -->|"Human Approval Gate"| NextJS
```

---

## How to Connect Your Own Application (3 Ways)

### Option 1: Zero Code Changes — Sync from LangSmith
If your RAG app already logs traces to **LangSmith**, you don't need to modify your app at all:
1. Open **http://localhost:3000** and scroll to **Sync Traces from LangSmith**.
2. Enter your LangSmith **Project Name** and **API Key** (`lsv2_...`, or leave blank to use backend `.env`).
3. Click **Sync LangSmith** (calls `POST /api/v1/telemetry/sync-langsmith`).
4. SentinelAI pulls root runs **and child `retriever` / `llm` spans** (at \$0 LLM cost) into PostgreSQL and Prometheus, immediately enabling Isolation Forest, LangGraph RCA, and dashboard charts.

### Option 2: Any External RAG App (No OTel or Prometheus Needed) — 10-Line HTTP Push
If your app only has basic logging (Python, Node.js, Go, etc.), send one `POST` request at the end of your RAG function:

```python
import time, requests

t0 = time.perf_counter()
# ... run your retrieval (retrieval_ms) and LLM (llm_ms) ...
total_ms = (time.perf_counter() - t0) * 1000

try:
    requests.post("http://localhost:8000/api/v1/telemetry/ingest", json={
        "query_text": query,
        "response_text": answer,
        "status": "success",  # or "error" with error_type & error_message
        "total_latency_ms": round(total_ms, 2),
        "retrieval_latency_ms": round(retrieval_ms, 2),
        "llm_latency_ms": round(llm_ms, 2),
        "input_tokens": in_tokens,
        "output_tokens": out_tokens,
        "retrieved_doc_ids": doc_ids,
        "retrieval_scores": scores,
        "llm_model": "gemini-2.5-flash",
        "embedding_model": "models/text-embedding-004",
    }, timeout=1.0)
except Exception:
    pass
```

Whenever you change your embedding model, `chunk_size`, `top_k`, or LLM, log the change so LangGraph can correlate failures with deployments:
```python
requests.post("http://localhost:8000/api/v1/deployments", json={
    "component": "retrieval",  # "embedding" | "retrieval" | "llm" | "index"
    "change_summary": "Changed top_k from 4 to 12",
    "config_before": {"top_k": 4},
    "config_after": {"top_k": 12},
})
```

### Option 3: Use SentinelAI's Built-in RAG & Playground
If you don't have a RAG pipeline yet, open **http://localhost:3000** → **RAG Playground (Ingest & Query)** to paste documents and run queries directly (or use `POST /api/v1/ingest` and `POST /api/v1/query`).

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Backend & RAG** | Python 3.13, FastAPI, LangChain, ChromaDB, Gemini API (`gemini-2.5-flash` / `models/text-embedding-004`) |
| **Database** | PostgreSQL 16 (Dockerized, SQLAlchemy + `psycopg`) |
| **Metrics** | Prometheus (`prom/prometheus:v2.55.1`) |
| **Tracing & Logs** | OpenTelemetry (OTLP HTTP → LangSmith), LangSmith SDK, Structured JSON Logs |
| **Anomaly Detection** | Scikit-learn `IsolationForest` + `StandardScaler` + Statistical Z-Score Baselines |
| **Evaluation** | RAGAS (`faithfulness`, `answer_relevancy`, `context_precision`, `context_recall`) + Custom Reliability Score |
| **Investigation & Remediation** | LangGraph (`StateGraph` + `MemorySaver` checkpointer) |
| **Dashboard** | React + Next.js 15 + Tailwind CSS |
| **Deployment** | Docker + Docker Compose |

---

## Quick Start (Docker Compose)

1. **Configure Environment**
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and set your keys:
   - `GEMINI_API_KEY` (or separate `GEMINI_EMBEDDING_API_KEY` and `GEMINI_LLM_API_KEY`)
   - `LANGCHAIN_API_KEY` (optional, for LangSmith OTLP trace export & sync)

2. **Start All Services**
   ```bash
   docker-compose up -d --build
   ```
   - **Next.js Dashboard:** http://localhost:3000
   - **FastAPI Swagger Docs:** http://localhost:8000/docs
   - **Prometheus UI:** http://localhost:9090
   - **PostgreSQL:** `localhost:5433` (`db: sentinel_ai`, `user: sentinel`, `pass: sentinel_pass`)

3. **Stop / Restart**
   ```bash
   docker-compose down          # Stop containers (keeps Postgres & Chroma volumes)
   docker-compose up -d         # Start again without rebuilding
   ```

---

## Local Development

Start PostgreSQL & Prometheus in Docker:
```bash
docker-compose up -d postgres prometheus
```

Run FastAPI backend:
```bash
cd backend
./.venv/bin/uvicorn app.main:app --reload --port 8000
```

Run Next.js frontend:
```bash
cd frontend
npm run dev
```

Run Backend Test Suite:
```bash
cd backend
OTEL_EXPORT_TO_LANGSMITH=false LANGCHAIN_TRACING_V2=false DATABASE_URL=sqlite:////tmp/sentinel_test.db ./.venv/bin/pytest -v
```

---

## Core API Endpoints

- **RAG & Telemetry:** `POST /api/v1/ingest`, `POST /api/v1/query`, `POST /api/v1/telemetry/ingest`, `POST /api/v1/telemetry/sync-langsmith`, `GET /api/v1/telemetry/recent`, `GET /api/v1/traces/recent`, `GET /metrics`, `GET /health`
- **Monitoring & Worker:** `GET /api/v1/monitoring/summary`, `GET /api/v1/monitoring/timeseries`, `GET /api/v1/monitoring/reliability`, `GET /api/v1/monitoring/worker-status`, `POST /api/v1/monitoring/worker/toggle`, `POST /api/v1/monitoring/worker/run-now`
- **Anomaly Detection:** `POST /api/v1/anomalies/train`, `POST /api/v1/anomalies/detect`, `GET /api/v1/anomalies/compare`, `GET /api/v1/anomalies/recent`, `GET /api/v1/anomalies/model-status`
- **RAGAS Evaluation:** `POST /api/v1/evaluations/run`, `GET /api/v1/evaluations/history`
- **Investigation & Remediation:** `POST /api/v1/investigations/trigger`, `GET /api/v1/investigations`, `POST /api/v1/deployments`, `POST /api/v1/remediations/propose`, `POST /api/v1/remediations/{id}/verify`, `POST /api/v1/remediations/{id}/approve`, `POST /api/v1/pipeline/incident-workflow`
- **Failure Simulations:** `POST /api/v1/simulations/{scenario}`, `POST /api/v1/simulations/run-all`

---

## Four Reproducible Failure Simulations

Trigger any scenario from **http://localhost:3000** or `POST /api/v1/simulations/{scenario}`:
1. `retrieval_degradation` — Embedding model switch causing cosine similarity collapse
2. `api_latency_spike` — Upstream LLM latency spike (`>5000ms`)
3. `token_consumption_spike` — `top_k` / `chunk_size` inflation causing token surges
4. `tool_execution_failure` — Vector store retrieval failure / corrupted index

---

## Limitations & Engineering Notes

- **Custom Reliability Score** (`0–100`) is a project-defined composite indicator (`error_rate`, `latency`, `retrieval_score`, `faithfulness`), not a universal SLA metric.
- **Human Approval Gate:** Production configuration changes are never applied automatically; `POST /api/v1/remediations/{id}/approve` requires passing regression verification first and records human sign-off.
- **Offline Fallbacks:** Deterministic hash embeddings, local fallback LLM, and offline heuristic evaluation are provided for air-gapped CI/tests; live Gemini + RAGAS require valid API keys in `.env`.
