import os
from pathlib import Path
import tempfile

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.api.routes_rag import get_rag_pipeline, get_vectorstore
from app.db.models import Base
from app.db.session import get_db
from app.main import app
from app.rag.embeddings import DeterministicHashEmbeddings, get_embedding_provider
from app.rag.pipeline import FallbackLocalLLMProvider, RAGPipeline
from app.rag.vectorstore import ChromaVectorStore


@pytest.fixture()
def test_client(tmp_path: Path):
    """Create an isolated TestClient with temp DB and temp Chroma directory."""
    db_path = tmp_path / "test_sentinel.db"
    chroma_dir = tmp_path / "chroma"

    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    TestingSessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    Base.metadata.create_all(bind=engine)

    vectorstore = ChromaVectorStore(
        persist_dir=str(chroma_dir),
        collection_name="test_sentinel_kb",
    )
    embedder = DeterministicHashEmbeddings()
    llm = FallbackLocalLLMProvider()

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    def override_get_vectorstore():
        return vectorstore

    def override_get_pipeline():
        return RAGPipeline(
            vectorstore=vectorstore,
            embedding_provider=embedder,
            llm_provider=llm,
        )

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_vectorstore] = override_get_vectorstore
    app.dependency_overrides[get_embedding_provider] = lambda: embedder
    app.dependency_overrides[get_rag_pipeline] = override_get_pipeline

    with TestClient(app) as client:
        yield client

    app.dependency_overrides.clear()


def test_ingest_query_and_observability(test_client: TestClient):
    """Verify ingestion, RAG query, structured telemetry, Prometheus metrics, and OTel spans."""
    # 1. Ingest a document
    ingest_res = test_client.post(
        "/api/v1/ingest",
        json={
            "source_name": "sentinel_architecture.txt",
            "content": (
                "SentinelAI uses Prometheus for metrics, OpenTelemetry for tracing, "
                "LangSmith for LLM chain observability, and LangGraph for root-cause investigation."
            ),
        },
    )
    assert ingest_res.status_code == 200
    ingest_data = ingest_res.json()
    assert ingest_data["chunk_count"] >= 1
    assert ingest_data["source_name"] == "sentinel_architecture.txt"

    # 2. Query the RAG endpoint with a custom X-Request-ID
    query_res = test_client.post(
        "/api/v1/query",
        headers={"X-Request-ID": "req-day1-test-001"},
        json={"query": "What does SentinelAI use for tracing and metrics?", "top_k": 2},
    )
    assert query_res.status_code == 200
    assert query_res.headers["X-Request-ID"] == "req-day1-test-001"

    q_data = query_res.json()
    assert q_data["request_id"] == "req-day1-test-001"
    assert q_data["trace_id"] is not None
    assert len(q_data["retrieved_docs"]) >= 1
    assert q_data["metrics"]["input_tokens"] > 0
    assert q_data["metrics"]["output_tokens"] > 0
    assert q_data["metrics"]["total_latency_ms"] >= 0

    # 3. Verify Prometheus /metrics output
    metrics_res = test_client.get("/metrics")
    assert metrics_res.status_code == 200
    metrics_text = metrics_res.text
    assert "sentinel_request_latency_seconds" in metrics_text
    assert "sentinel_retrieval_latency_seconds" in metrics_text
    assert "sentinel_llm_latency_seconds" in metrics_text
    assert "sentinel_tokens_total" in metrics_text
    assert "sentinel_retrieval_score" in metrics_text
    assert "sentinel_requests_total" in metrics_text

    # 4. Verify OpenTelemetry spans captured
    traces_res = test_client.get("/api/v1/traces/recent")
    assert traces_res.status_code == 200
    span_names = {s["name"] for s in traces_res.json()}
    assert "rag.query" in span_names
    assert "rag.embed" in span_names
    assert "rag.retrieve" in span_names
    assert "rag.generate" in span_names

    # 5. Verify persisted telemetry record
    tel_res = test_client.get("/api/v1/telemetry/recent")
    assert tel_res.status_code == 200
    rows = tel_res.json()
    assert len(rows) >= 1
    assert rows[0]["request_id"] == "req-day1-test-001"
    assert rows[0]["status"] == "success"


def test_separate_gemini_api_keys():
    """Verify embedding and LLM keys can be configured independently or fall back to GEMINI_API_KEY."""
    from app.core.config import Settings

    shared = Settings(gemini_api_key="shared-key", gemini_embedding_api_key="", gemini_llm_api_key="")
    assert shared.effective_embedding_api_key == "shared-key"
    assert shared.effective_llm_api_key == "shared-key"

    split = Settings(
        gemini_api_key="shared-key",
        gemini_embedding_api_key="embed-key",
        gemini_llm_api_key="llm-key",
    )
    assert split.effective_embedding_api_key == "embed-key"
    assert split.effective_llm_api_key == "llm-key"


def test_external_telemetry_ingest(test_client: TestClient):
    """Verify external RAG apps can push telemetry via POST /api/v1/telemetry/ingest."""
    res = test_client.post(
        "/api/v1/telemetry/ingest",
        json={
            "request_id": "ext-rag-001",
            "query_text": "What is our SLA?",
            "response_text": "99.9% uptime.",
            "status": "success",
            "total_latency_ms": 420.0,
            "retrieval_latency_ms": 45.0,
            "llm_latency_ms": 360.0,
            "input_tokens": 210,
            "output_tokens": 55,
            "retrieved_doc_ids": ["sla::0", "sla::1"],
            "retrieval_scores": [0.88, 0.82],
            "llm_model": "external-gemini",
            "embedding_model": "external-embed",
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["request_id"] == "ext-rag-001"
    assert data["avg_retrieval_score"] == 0.85

    recent = test_client.get("/api/v1/telemetry/recent")
    assert any(r["request_id"] == "ext-rag-001" for r in recent.json())


def test_langsmith_sync_importer(tmp_path: Path):
    """Verify LangSmith run sync extracts latency, tokens, errors, and deduplicates."""
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from app.db.models import Base
    from app.observability.langsmith_client import sync_runs_from_langsmith

    engine = create_engine(f"sqlite:///{tmp_path / 'ls_sync.db'}")
    Base.metadata.create_all(bind=engine)
    db = sessionmaker(bind=engine)()

    now = datetime.now(timezone.utc)
    fake_runs = [
        SimpleNamespace(
            id="run-111",
            trace_id="trace-111",
            inputs={"question": "What is SentinelAI?"},
            outputs={"answer": "An AI reliability platform."},
            start_time=now,
            end_time=now + timedelta(milliseconds=450),
            prompt_tokens=120,
            completion_tokens=40,
            error=None,
        ),
        SimpleNamespace(
            id="run-222",
            trace_id="trace-222",
            inputs={"question": "Failing query"},
            outputs=None,
            start_time=now,
            end_time=now + timedelta(milliseconds=1200),
            prompt_tokens=80,
            completion_tokens=0,
            error="TimeoutError",
        ),
    ]

    class FakeLSClient:
        def list_runs(self, is_root=True, trace_id=None, **_kwargs):
            if is_root:
                return fake_runs
            if trace_id == "trace-111":
                return [
                    SimpleNamespace(
                        run_type="retriever",
                        start_time=now,
                        end_time=now + timedelta(milliseconds=65),
                        outputs={
                            "documents": [
                                {"id": "doc::0", "score": 0.91},
                                {"id": "doc::1", "score": 0.85},
                            ]
                        },
                    ),
                    SimpleNamespace(
                        run_type="llm",
                        start_time=now + timedelta(milliseconds=65),
                        end_time=now + timedelta(milliseconds=430),
                        outputs={},
                    ),
                ]
            return []

    first = sync_runs_from_langsmith(db=db, project_name="demo", client=FakeLSClient())
    assert first["ingested"] == 2
    assert first["skipped_duplicates"] == 0

    from app.db.models import RequestTelemetry
    synced_row = db.query(RequestTelemetry).filter_by(request_id="ls-run-111").first()
    assert synced_row is not None
    assert synced_row.retrieval_latency_ms == 65.0
    assert synced_row.llm_latency_ms == 365.0
    assert synced_row.avg_retrieval_score == 0.88
    assert synced_row.retrieved_doc_ids == ["doc::0", "doc::1"]

    second = sync_runs_from_langsmith(db=db, project_name="demo", client=FakeLSClient())
    assert second["ingested"] == 0
    assert second["skipped_duplicates"] == 2
    db.close()
