from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db.models import Base, RequestTelemetry
from app.db.session import get_db
from app.main import app


@pytest.fixture()
def day2_client(tmp_path: Path):
    """Create an isolated TestClient seeded with normal + anomalous RequestTelemetry rows."""
    db_path = tmp_path / "test_day2.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    TestingSessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    Base.metadata.create_all(bind=engine)

    # Seed 10 normal requests + 2 anomalous requests
    db = TestingSessionLocal()
    for i in range(10):
        db.add(
            RequestTelemetry(
                request_id=f"normal-{i}",
                endpoint="/api/v1/query",
                status="success",
                total_latency_ms=220.0 + i * 5,
                retrieval_latency_ms=25.0,
                llm_latency_ms=190.0 + i * 5,
                input_tokens=120,
                output_tokens=60,
                total_tokens=180,
                avg_retrieval_score=0.86,
            )
        )
    # Anomaly 1: extreme latency + token spike
    db.add(
        RequestTelemetry(
            request_id="anom-latency-tokens",
            endpoint="/api/v1/query",
            status="success",
            total_latency_ms=6500.0,
            retrieval_latency_ms=40.0,
            llm_latency_ms=6400.0,
            input_tokens=4500,
            output_tokens=1800,
            total_tokens=6300,
            avg_retrieval_score=0.82,
        )
    )
    # Anomaly 2: error + retrieval score drop
    db.add(
        RequestTelemetry(
            request_id="anom-error-retrieval",
            endpoint="/api/v1/query",
            status="error",
            error_type="RetrievalTimeout",
            total_latency_ms=3200.0,
            retrieval_latency_ms=3100.0,
            llm_latency_ms=0.0,
            input_tokens=100,
            output_tokens=0,
            total_tokens=100,
            avg_retrieval_score=0.12,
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


def test_monitoring_summary_and_timeseries(day2_client: TestClient):
    summary = day2_client.get("/api/v1/monitoring/summary")
    assert summary.status_code == 200
    data = summary.json()
    assert data["total_requests"] == 12
    assert data["error_count"] == 1
    assert data["avg_total_latency_ms"] > 0

    ts = day2_client.get("/api/v1/monitoring/timeseries")
    assert ts.status_code == 200
    assert len(ts.json()) == 12


def test_isolation_forest_vs_baseline_detection(day2_client: TestClient):
    res = day2_client.post("/api/v1/anomalies/detect")
    assert res.status_code == 200
    data = res.json()
    assert data["total_samples"] == 12
    assert data["isolation_forest_anomalies"] >= 2
    assert data["baseline_anomalies"] >= 2
    assert data["both_flagged"] >= 2
    assert 0.0 <= data["agreement_rate"] <= 1.0

    recent = day2_client.get("/api/v1/anomalies/recent")
    assert recent.status_code == 200
    assert len(recent.json()) >= 2

    train_res = day2_client.post("/api/v1/anomalies/train")
    assert train_res.status_code == 200
    assert train_res.json()["training_source"] == "telemetry"
    assert train_res.json()["sample_count"] == 11

    status_res = day2_client.get("/api/v1/anomalies/model-status")
    assert status_res.status_code == 200
    assert status_res.json()["exists"] is True


def test_ragas_evaluation_and_reliability_score(day2_client: TestClient):
    ev = day2_client.post(
        "/api/v1/evaluations/run",
        json={"dataset_name": "baseline", "use_ragas": False},
    )
    assert ev.status_code == 200
    ev_data = ev.json()
    assert ev_data["sample_count"] == 3
    assert 0.0 <= ev_data["faithfulness"] <= 1.0
    assert 0.0 <= ev_data["answer_relevancy"] <= 1.0
    assert 0.0 <= ev_data["context_precision"] <= 1.0
    assert 0.0 <= ev_data["context_recall"] <= 1.0

    hist = day2_client.get("/api/v1/evaluations/history")
    assert hist.status_code == 200
    assert len(hist.json()) == 1

    rel = day2_client.get("/api/v1/monitoring/reliability?persist=true")
    assert rel.status_code == 200
    rel_data = rel.json()
    assert 0.0 <= rel_data["score"] <= 100.0
    assert "formula" in rel_data
    assert len(rel_data["limitations"]) >= 1


def test_continuous_monitoring_worker(day2_client: TestClient):
    """Verify background worker toggle and immediate anomaly + auto-investigation pass."""
    toggle_off = day2_client.post("/api/v1/monitoring/worker/toggle?enabled=false")
    assert toggle_off.status_code == 200
    assert toggle_off.json()["enabled"] is False

    toggle_on = day2_client.post("/api/v1/monitoring/worker/toggle?enabled=true")
    assert toggle_on.status_code == 200
    assert toggle_on.json()["enabled"] is True

    run_res = day2_client.post("/api/v1/monitoring/worker/run-now")
    assert run_res.status_code == 200
    data = run_res.json()
    assert data["checked"] == 12
    assert data["new_anomalies"] >= 2
    assert data["investigations_triggered"] >= 2
