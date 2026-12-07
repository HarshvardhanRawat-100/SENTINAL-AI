from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db.models import Base, RequestTelemetry
from app.db.session import get_db
from app.main import app


@pytest.fixture()
def day4_client(tmp_path: Path):
    """Create an isolated TestClient with normal + degraded telemetry for Day 4 workflow."""
    db_path = tmp_path / "test_day4.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    TestingSessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    Base.metadata.create_all(bind=engine)

    db = TestingSessionLocal()
    for i in range(6):
        db.add(
            RequestTelemetry(
                request_id=f"d4-norm-{i}",
                endpoint="/api/v1/query",
                query_text="What tools does SentinelAI use?",
                response_text="Prometheus and OpenTelemetry.",
                status="success",
                total_latency_ms=250.0,
                retrieval_latency_ms=30.0,
                llm_latency_ms=210.0,
                input_tokens=140,
                output_tokens=60,
                total_tokens=200,
                retrieved_doc_ids=["doc::0"],
                avg_retrieval_score=0.87,
            )
        )
    db.add(
        RequestTelemetry(
            request_id="d4-anom-llm",
            endpoint="/api/v1/query",
            query_text="Explain SentinelAI anomaly detection.",
            response_text="Timeout occurred.",
            status="error",
            error_type="LLMTimeout",
            total_latency_ms=5200.0,
            retrieval_latency_ms=35.0,
            llm_latency_ms=5100.0,
            input_tokens=300,
            output_tokens=0,
            total_tokens=300,
            retrieved_doc_ids=["doc::1"],
            avg_retrieval_score=0.81,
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


def test_end_to_end_workflow_and_human_approval_gate(day4_client: TestClient):
    """Verify Detect -> Investigate -> Remediate -> Verify -> Human Approval."""
    # 1. Run end-to-end Day 4 workflow
    wf = day4_client.post("/api/v1/pipeline/incident-workflow", json={"window": 50, "use_llm": False})
    assert wf.status_code == 200
    data = wf.json()

    assert data["anomaly_summary"]["isolation_forest_anomalies"] >= 1
    assert data["incident"]["incident_id"].startswith("inc-")
    rem_id = data["remediation"]["remediation_id"]
    assert data["remediation"]["approval_status"] == "pending_approval"
    assert data["verification"]["passed"] is True
    assert data["verification"]["verification_status"] == "verified"

    # 2. Approve verified remediation
    approve_res = day4_client.post(
        f"/api/v1/remediations/{rem_id}/approve",
        json={"approved_by": "alice@sentinel.ai", "approval_note": "LGTM"},
    )
    assert approve_res.status_code == 200
    assert approve_res.json()["approval_status"] == "approved"
    assert approve_res.json()["approved_by"] == "alice@sentinel.ai"


def test_approval_blocked_until_verified(day4_client: TestClient):
    """Verify unverified remediation cannot be approved."""
    inv = day4_client.post(
        "/api/v1/investigations/trigger",
        json={"trigger_request_id": "d4-anom-llm", "use_llm": False},
    )
    inc_id = inv.json()["incident_id"]

    prop = day4_client.post("/api/v1/remediations/propose", json={"incident_id": inc_id})
    rem_id = prop.json()["remediation_id"]

    blocked = day4_client.post(
        f"/api/v1/remediations/{rem_id}/approve",
        json={"approved_by": "bob@sentinel.ai"},
    )
    assert blocked.status_code == 400
