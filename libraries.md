# SentinelAI — Libraries & Tools Reference

A complete inventory of all libraries, frameworks, and infrastructure tools used in **SentinelAI**, grouped by layer.

---

## 1. Backend Web & Core Runtime (Python 3.13)
| Library / Tool | Purpose in SentinelAI |
| :--- | :--- |
| **FastAPI** (`fastapi`) | REST API framework, dependency injection, middleware (`X-Request-ID`), OpenAPI docs |
| **Uvicorn** (`uvicorn[standard]`) | ASGI server serving the FastAPI application |
| **Pydantic & Pydantic Settings** (`pydantic`, `pydantic-settings`) | Request/response schema validation and `.env` configuration management |
| **python-dotenv** (`python-dotenv`) | `.env` file loading |
| **HTTPX** (`httpx`) | HTTP client for Prometheus API queries and FastAPI `TestClient` |

---

## 2. Database & Vector Storage
| Library / Tool | Purpose in SentinelAI |
| :--- | :--- |
| **PostgreSQL 16** (`postgres:16-alpine` Docker) | Primary relational store for telemetry, anomalies, evaluations, incidents, hypotheses, deployments, remediations, and regression runs |
| **SQLAlchemy** (`sqlalchemy`) | ORM models and database session management |
| **Psycopg 3** (`psycopg[binary]`) | PostgreSQL driver for Python 3.13 |
| **ChromaDB** (`chromadb`) | Persistent local vector database storing document chunk embeddings with cosine similarity |

---

## 3. RAG, LLM, Embeddings & Agent Orchestration
| Library / Tool | Purpose in SentinelAI |
| :--- | :--- |
| **LangChain & LangChain Core** (`langchain`, `langchain-core`) | LLM/embedding abstractions and RAG orchestration primitives |
| **LangChain Google GenAI** (`langchain-google-genai`) | Gemini LLM (`ChatGoogleGenerativeAI`) and Gemini Embeddings (`GoogleGenerativeAIEmbeddings`) with independent API key support |
| **LangChain Text Splitters** (`langchain-text-splitters`) | `RecursiveCharacterTextSplitter` for document chunking |
| **LangGraph** (`langgraph`) | Stateful multi-node investigation workflow (`StateGraph`, conditional edges, `MemorySaver` checkpointer with `thread_id`) |

---

## 4. Observability, Tracing & Metrics
| Library / Tool | Purpose in SentinelAI |
| :--- | :--- |
| **Prometheus** (`prom/prometheus:v2.55.1` Docker) | Time-series metrics scraper and storage (`/metrics`) |
| **Prometheus Client** (`prometheus-client`) | Exposes histograms, counters, and gauges (`sentinel_request_latency_seconds`, `sentinel_tokens_total`, `sentinel_retrieval_score`, etc.) |
| **OpenTelemetry API & SDK** (`opentelemetry-api`, `opentelemetry-sdk`) | Distributed tracing (`rag.query`, `rag.retrieve`, `rag.embed`, `rag.generate`) and in-memory `RingBufferSpanExporter` |
| **OpenTelemetry FastAPI Instrumentation** (`opentelemetry-instrumentation-fastapi`) | Automatic HTTP span instrumentation for FastAPI routes |
| **OpenTelemetry OTLP HTTP Exporter** (`opentelemetry-exporter-otlp-proto-http`) | Exports unified OpenTelemetry spans directly to LangSmith's OTLP endpoint (`/otel/v1/traces`) |
| **LangSmith** (`langsmith`) | Remote trace visualization, token/latency debugging, and optional `@traceable` chain instrumentation |

---

## 5. Machine Learning & RAG Evaluation
| Library / Tool | Purpose in SentinelAI |
| :--- | :--- |
| **Scikit-learn** (`scikit-learn`) | Unsupervised `IsolationForest` anomaly detection and `StandardScaler` feature normalization |
| **Joblib** (`joblib`) | Persisting and loading the trained Isolation Forest + scaler baseline (`backend/models/isolation_forest.joblib`) |
| **NumPy & Pandas** (`numpy`, `pandas`) | Feature matrix construction, latency percentiles (p95), and RAGAS dataframe aggregation |
| **RAGAS** (`ragas`) | Reference-based and reference-free RAG evaluation (`faithfulness`, `answer_relevancy`, `context_precision`, `context_recall`) |
| **HuggingFace Datasets** (`datasets`) | Dataset wrapper required by `ragas.evaluate()` |

---

## 6. Frontend Dashboard (Node.js 24)
| Library / Tool | Purpose in SentinelAI |
| :--- | :--- |
| **Next.js 15** (`next`) | React full-stack framework (App Router, standalone Docker production build) |
| **React 19** (`react`, `react-dom`) | Interactive UI components for telemetry charts, anomalies, RAGAS scores, investigations, remediations, and simulations |
| **TypeScript** (`typescript`) | Static type safety across API clients and UI components |
| **Tailwind CSS v4** (`tailwindcss`, `@tailwindcss/postcss`) | Utility-first styling for the dark-mode observability dashboard |
| **Lucide React** (`lucide-react`) | UI icons |

---

## 7. Testing & Containerization
| Library / Tool | Purpose in SentinelAI |
| :--- | :--- |
| **Pytest** (`pytest`) | Automated test suite covering Days 1–5 (`test_day1_rag_observability.py` through `test_day5_simulations.py`) |
| **Docker & Docker Compose** | Containerizes `postgres`, `prometheus`, `backend` (FastAPI), and `frontend` (Next.js) with healthchecks and service networking |
