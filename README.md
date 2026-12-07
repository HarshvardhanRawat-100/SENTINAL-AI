# SentinelAI — Autonomous AI Reliability & Investigation Platform

SentinelAI is an end-to-end reliability engineering platform for production Retrieval-Augmented Generation (RAG) systems. It observes every RAG request, detects abnormal behavior using Scikit-learn Isolation Forest and statistical baselines, evaluates RAG quality with RAGAS, investigates root causes with a LangGraph agent over real telemetry, recommends fixes behind a human-approval gate, and verifies proposed fixes via regression evaluations.

---

## Architecture

```mermaid
flowchart LR
    Client["User / Test Client"] --> NextJS["Next.js Dashboard (:3000)"]
    Client --> FastAPI["FastAPI Backend (:8000)"]
    FastAPI --> RAG["RAG Pipeline (Gemini + Chroma)"]
    FastAPI --> PG[("PostgreSQL (:5433)")]
    FastAPI --> Prom["Prometheus (:9090)"]
    FastAPI --> OTel["OpenTelemetry -> LangSmith OTLP"]
    FastAPI --> Anomaly["Isolation Forest + Statistical Baselines"]
    FastAPI --> Eval["RAGAS + Reliability Score"]
    FastAPI --> LG["LangGraph Investigation Agent"]
    LG --> Rem["Remediation + Regression Verifier"]
    Rem -->|"Human Approval Gate"| NextJS
```

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Backend & RAG** | Python 3.13, FastAPI, LangChain, ChromaDB, Gemini API (`gemini-2.5-flash` / `models/text-embedding-004`) |
| **Database** | PostgreSQL 16 (Dockerized, SQLAlchemy + `psycopg`) |
| **Metrics** | Prometheus (`prom/prometheus:v2.55.1`) |
| **Tracing & Logs** | OpenTelemetry (OTLP HTTP → LangSmith), LangSmith, Structured JSON Logs |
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
   - `LANGCHAIN_API_KEY` (optional, for LangSmith OTLP trace export)

2. **Start All Services**
   ```bash
   docker-compose up -d --build
   ```
   - **Next.js Dashboard:** http://localhost:3000
   - **FastAPI Docs (Swagger):** http://localhost:8000/docs
   - **Prometheus UI:** http://localhost:9090
   - **PostgreSQL:** `localhost:5433`

---

## Local Development (Without Full Container Rebuild)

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
OTEL_EXPORT_TO_LANGSMITH=false DATABASE_URL=sqlite:////tmp/sentinel_test.db ./.venv/bin/pytest -v
```

---

## Core API Endpoints

- **RAG & Telemetry:** `POST /api/v1/ingest`, `POST /api/v1/query`, `POST /api/v1/telemetry/ingest` (for external RAG apps), `POST /api/v1/telemetry/sync-langsmith` (pull existing LangSmith runs), `GET /api/v1/telemetry/recent`, `GET /api/v1/traces/recent`, `GET /metrics`, `GET /health`
- **Monitoring & Evaluation:** `GET /api/v1/monitoring/summary`, `GET /api/v1/monitoring/timeseries`, `GET /api/v1/monitoring/reliability`, `POST /api/v1/evaluations/run`, `GET /api/v1/evaluations/history`
- **Anomaly Detection:** `POST /api/v1/anomalies/train`, `POST /api/v1/anomalies/detect`, `GET /api/v1/anomalies/compare`, `GET /api/v1/anomalies/recent`, `GET /api/v1/anomalies/model-status`
- **Investigation & Remediation:** `POST /api/v1/investigations/trigger`, `GET /api/v1/investigations`, `POST /api/v1/deployments`, `POST /api/v1/remediations/propose`, `POST /api/v1/remediations/{id}/verify`, `POST /api/v1/remediations/{id}/approve`, `POST /api/v1/pipeline/incident-workflow`
- **Failure Simulations:** `POST /api/v1/simulations/{scenario}`, `POST /api/v1/simulations/run-all`

---

## Four Reproducible Failure Simulations

Trigger any scenario from the Next.js dashboard or via `POST /api/v1/simulations/{scenario}`:
1. `retrieval_degradation` — Embedding model switch causing cosine similarity collapse
2. `api_latency_spike` — Upstream LLM latency spike (`>5000ms`)
3. `token_consumption_spike` — `top_k` / `chunk_size` inflation causing token spikes
4. `tool_execution_failure` — Vector store retrieval failure / corrupted index

Each simulation injects telemetry + deployment events, detects the anomaly with Isolation Forest, investigates via LangGraph, proposes remediation, and runs regression verification.

---

## Limitations & Engineering Notes

- **Custom Reliability Score** (`0–100`) is a project-defined composite indicator (`error_rate`, `latency`, `retrieval_score`, `faithfulness`), not a universal SLA metric.
- **Human Approval Gate:** Production configuration changes are never applied automatically; `POST /api/v1/remediations/{id}/approve` requires passing regression verification first.
- **Offline Fallbacks:** Deterministic hash embeddings, local fallback LLM, and offline heuristic evaluation are provided for air-gapped CI/tests; live Gemini + RAGAS require valid API keys in `.env`.
