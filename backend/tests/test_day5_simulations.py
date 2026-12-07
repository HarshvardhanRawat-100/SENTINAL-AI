from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db.models import Base
from app.db.session import get_db
from app.main import app


@pytest.fixture()
def day5_client(tmp_path: Path):
    db_path = tmp_path / "test_day5.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    TestingSessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    Base.metadata.create_all(bind=engine)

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


def test_all_four_failure_simulations(day5_client: TestClient):
    """Verify all 4 reproducible production incident scenarios end-to-end."""
    res = day5_client.post("/api/v1/simulations/run-all?use_llm=false")
    assert res.status_code == 200
    payload = res.json()
    assert payload["count"] == 4

    expected_scenarios = {
        "api_latency_spike",
        "retrieval_degradation",
        "token_consumption_spike",
        "tool_execution_failure",
    }
    seen = set()
    for item in payload["results"]:
        seen.add(item["scenario"])
        assert item["anomaly_detected"] is True
        assert item["incident"]["incident_id"].startswith("inc-")
        assert len(item["incident"]["root_cause_report"]["supported_hypotheses"]) >= 1
        assert item["remediation"]["remediation_id"].startswith("rem-")
        assert item["verification"]["passed"] is True

    assert seen == expected_scenarios
