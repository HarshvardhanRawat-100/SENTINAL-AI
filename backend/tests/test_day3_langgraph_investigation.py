from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db.models import Base, RequestTelemetry
from app.db.session import get_db
from app.main import app


@pytest.fixture()
def day3_client(tmp_path: Path):
    """Create an isolated TestClient with normal + degraded retrieval telemetry."""
    db_path = tmp_path / "test_day3.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    TestingSessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    Base.metadata.create_all(bind=engine)

    db = TestingSessionLocal()
    for i in range(6):
        db.add(
            RequestTelemetry(
                request_id=f"d3-norm-{i}",
                endpoint="/api/v1/query",
                status="success",
                total_latency_ms=240.0,
                retrieval_latency_ms=30.0,
                llm_latency_ms=200.0,
                input_tokens=150,
                output_tokens=70,
                total_tokens=220,
                retrieved_doc_ids=["doc::chunk_0"],
                avg_retrieval_score=0.88,
            )
        )
    db.add(
        RequestTelemetry(
            request_id="d3-anom-embed",
            endpoint="/api/v1/query",
            status="success",
            total_latency_ms=310.0,
            retrieval_latency_ms=45.0,
            llm_latency_ms=250.0,
            input_tokens=160,
            output_tokens=75,
            total_tokens=235,
            retrieved_doc_ids=["doc::chunk_1"],
            avg_retrieval_score=0.18,
        )
    )
    db.commit()
    db.close()

    def override_get_db():
        session = TestingSessionLocal()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


def test_langgraph_investigation_and_deduplication(day3_client: TestClient):
    """Verify deployment logging, LangGraph RCA, hypothesis classification, and deduplication."""
    # 1. Record a recent embedding deployment
    dep = day3_client.post(
        "/api/v1/deployments",
        json={
            "component": "embedding",
            "change_summary": "Switched embedding model from text-embedding-004 to experimental-v1",
            "config_before": {"embedding_model": "models/text-embedding-004"},
            "config_after": {"embedding_model": "models/experimental-v1"},
        },
    )
    assert dep.status_code == 200

    # 2. Detect anomalies
    anom = day3_client.post("/api/v1/anomalies/detect")
    assert anom.status_code == 200

    # 3. Trigger LangGraph investigation
    inv = day3_client.post(
        "/api/v1/investigations/trigger",
        json={"trigger_request_id": "d3-anom-embed", "severity": "high", "use_llm": False},
    )
    assert inv.status_code == 200
    data = inv.json()
    assert data["deduplicated"] is False
    assert data["thread_id"].startswith("thread-")

    report = data["root_cause_report"]
    supported_cats = [h["category"] for h in report["supported_hypotheses"]]
    assert "embedding_model" in supported_cats
    assert len(report["unsupported_hypotheses"]) >= 1

    # 4. Verify stored incident retrieval
    fetched = day3_client.get(f"/api/v1/investigations/{data['incident_id']}")
    assert fetched.status_code == 200
    assert len(fetched.json()["hypotheses"]) == 4

    # 5. Verify duplicate investigation prevention
    dup = day3_client.post(
        "/api/v1/investigations/trigger",
        json={"trigger_request_id": "d3-anom-embed", "force": False},
    )
    assert dup.status_code == 200
    assert dup.json()["deduplicated"] is True
    assert dup.json()["incident_id"] == data["incident_id"]
