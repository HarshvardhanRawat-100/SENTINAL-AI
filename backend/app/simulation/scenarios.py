import uuid
from typing import Any

from sqlalchemy.orm import Session

from app.anomaly.detector import compare_detectors, train_and_save_isolation_forest
from app.db.models import AnomalyRecord, DeploymentEvent, RequestTelemetry
from app.investigation.agent import investigate_incident
from app.observability.metrics import (
    ERRORS_TOTAL,
    LATEST_AVG_RETRIEVAL_SCORE,
    LLM_LATENCY_SECONDS,
    REQUEST_LATENCY_SECONDS,
    REQUESTS_TOTAL,
    RETRIEVAL_LATENCY_SECONDS,
    RETRIEVAL_SCORE,
    TOKENS_TOTAL,
)
from app.remediation.agent import propose_remediation
from app.remediation.regression import verify_remediation

SCENARIOS = {
    "retrieval_degradation",
    "api_latency_spike",
    "token_consumption_spike",
    "tool_execution_failure",
}


def _seed_healthy_window(db: Session, count: int = 8) -> None:
    """Seed a clean baseline window and ensure Isolation Forest is trained on healthy traffic."""
    healthy_rows: list[RequestTelemetry] = []
    for i in range(count):
        row = RequestTelemetry(
            request_id=f"sim-healthy-{uuid.uuid4().hex[:8]}-{i}",
            endpoint="/api/v1/query",
            query_text="How does SentinelAI monitor RAG reliability?",
            response_text="SentinelAI uses Prometheus, OpenTelemetry, LangSmith, and Isolation Forest.",
            status="success",
            total_latency_ms=260.0 + i * 8.0,
            retrieval_latency_ms=28.0,
            llm_latency_ms=220.0 + i * 8.0,
            input_tokens=150,
            output_tokens=70,
            total_tokens=220,
            retrieved_doc_ids=["sentinel_architecture.txt::chunk_0"],
            retrieval_scores=[0.88],
            avg_retrieval_score=0.88,
            llm_model="gemini-2.5-flash",
            embedding_model="models/text-embedding-004",
        )
        db.add(row)
        healthy_rows.append(row)
    db.commit()
    train_and_save_isolation_forest(rows=None)


def _record_prometheus_signal(row: RequestTelemetry) -> None:
    """Mirror simulated request telemetry into Prometheus metrics."""
    REQUEST_LATENCY_SECONDS.labels(endpoint=row.endpoint, status=row.status).observe(
        row.total_latency_ms / 1000.0
    )
    RETRIEVAL_LATENCY_SECONDS.labels(collection="sentinel_knowledge_base").observe(
        row.retrieval_latency_ms / 1000.0
    )
    LLM_LATENCY_SECONDS.labels(model=row.llm_model or "gemini-2.5-flash").observe(
        row.llm_latency_ms / 1000.0
    )
    REQUESTS_TOTAL.labels(endpoint=row.endpoint, status=row.status).inc()
    TOKENS_TOTAL.labels(direction="input", model=row.llm_model or "gemini-2.5-flash").inc(
        row.input_tokens
    )
    TOKENS_TOTAL.labels(direction="output", model=row.llm_model or "gemini-2.5-flash").inc(
        row.output_tokens
    )
    RETRIEVAL_SCORE.labels(collection="sentinel_knowledge_base").observe(row.avg_retrieval_score)
    LATEST_AVG_RETRIEVAL_SCORE.labels(collection="sentinel_knowledge_base").set(
        row.avg_retrieval_score
    )
    if row.status != "success":
        ERRORS_TOTAL.labels(
            endpoint=row.endpoint,
            error_type=row.error_type or "SimulatedError",
        ).inc()


def run_simulation(db: Session, scenario: str, use_llm: bool = False) -> dict[str, Any]:
    """Execute one of the 4 reproducible production incident scenarios end-to-end."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario '{scenario}'. Valid: {sorted(SCENARIOS)}")

    _seed_healthy_window(db, count=10)
    req_id = f"sim-{scenario}-{uuid.uuid4().hex[:8]}"

    if scenario == "retrieval_degradation":
        db.add(
            DeploymentEvent(
                deployment_id=f"dep-{uuid.uuid4().hex[:8]}",
                component="embedding",
                change_summary="Simulated embedding model switch causing vector drift",
                config_before={"embedding_model": "models/text-embedding-004"},
                config_after={"embedding_model": "models/experimental-embed-v0"},
            )
        )
        bad_row = RequestTelemetry(
            request_id=req_id,
            endpoint="/api/v1/query",
            query_text="Explain SentinelAI's human approval gate for remediation.",
            response_text="No relevant context retrieved.",
            status="success",
            total_latency_ms=340.0,
            retrieval_latency_ms=55.0,
            llm_latency_ms=270.0,
            input_tokens=160,
            output_tokens=45,
            total_tokens=205,
            retrieved_doc_ids=["unrelated::chunk_9"],
            retrieval_scores=[0.16],
            avg_retrieval_score=0.16,
            llm_model="gemini-2.5-flash",
            embedding_model="models/experimental-embed-v0",
        )
        severity = "high"

    elif scenario == "api_latency_spike":
        db.add(
            DeploymentEvent(
                deployment_id=f"dep-{uuid.uuid4().hex[:8]}",
                component="llm",
                change_summary="Simulated LLM provider latency spike / model timeout",
                config_before={"llm_model": "gemini-2.5-flash"},
                config_after={"llm_model": "gemini-2.5-pro-slow"},
            )
        )
        bad_row = RequestTelemetry(
            request_id=req_id,
            endpoint="/api/v1/query",
            query_text="Summarize RAG reliability runbook.",
            response_text="Delayed response due to upstream LLM slowdown.",
            status="success",
            total_latency_ms=5120.0,
            retrieval_latency_ms=32.0,
            llm_latency_ms=5040.0,
            input_tokens=210,
            output_tokens=140,
            total_tokens=350,
            retrieved_doc_ids=["rag_runbook.txt::chunk_0"],
            retrieval_scores=[0.84],
            avg_retrieval_score=0.84,
            llm_model="gemini-2.5-pro-slow",
            embedding_model="models/text-embedding-004",
        )
        severity = "high"

    elif scenario == "token_consumption_spike":
        db.add(
            DeploymentEvent(
                deployment_id=f"dep-{uuid.uuid4().hex[:8]}",
                component="retrieval",
                change_summary="Simulated top_k=25 and chunk_size=2500 inflation",
                config_before={"top_k": 4, "chunk_size": 500},
                config_after={"top_k": 25, "chunk_size": 2500},
            )
        )
        bad_row = RequestTelemetry(
            request_id=req_id,
            endpoint="/api/v1/query",
            query_text="List all SentinelAI observability layers.",
            response_text="Verbose generation from oversized retrieved context.",
            status="success",
            total_latency_ms=1450.0,
            retrieval_latency_ms=190.0,
            llm_latency_ms=1220.0,
            input_tokens=4600,
            output_tokens=950,
            total_tokens=5550,
            retrieved_doc_ids=["doc::0", "doc::1", "doc::2"],
            retrieval_scores=[0.74, 0.71, 0.69],
            avg_retrieval_score=0.7133,
            llm_model="gemini-2.5-flash",
            embedding_model="models/text-embedding-004",
        )
        severity = "high"

    else:  # tool_execution_failure
        db.add(
            DeploymentEvent(
                deployment_id=f"dep-{uuid.uuid4().hex[:8]}",
                component="index",
                change_summary="Simulated Chroma index corruption / tool execution failure",
                config_before={"collection_status": "healthy"},
                config_after={"collection_status": "corrupted"},
            )
        )
        bad_row = RequestTelemetry(
            request_id=req_id,
            endpoint="/api/v1/query",
            query_text="What causes retrieval quality deterioration?",
            response_text=None,
            status="error",
            error_type="RetrievalToolError",
            error_message="Vector store query failed: corrupted HNSW segment",
            total_latency_ms=980.0,
            retrieval_latency_ms=960.0,
            llm_latency_ms=0.0,
            input_tokens=110,
            output_tokens=0,
            total_tokens=110,
            retrieved_doc_ids=[],
            retrieval_scores=[],
            avg_retrieval_score=0.0,
            llm_model="gemini-2.5-flash",
            embedding_model="models/text-embedding-004",
        )
        severity = "critical"

    db.add(bad_row)
    db.commit()
    _record_prometheus_signal(bad_row)

    # Detect anomaly (order by id desc so newly inserted bad_row is always in window)
    recent = list(
        reversed(
            db.query(RequestTelemetry).order_by(RequestTelemetry.id.desc()).limit(30).all()
        )
    )
    detection = compare_detectors(recent)
    for f in detection["isolation_forest_findings"]:
        if f["request_id"] == req_id and f["is_anomaly"]:
            db.add(
                AnomalyRecord(
                    request_id=f["request_id"],
                    detector=f["detector"],
                    is_anomaly=True,
                    anomaly_score=f["anomaly_score"],
                    severity=f["severity"],
                    reasons=f["reasons"],
                    features=f["features"],
                )
            )
    db.commit()

    # Investigate -> Propose Remediation -> Verify Regression
    incident = investigate_incident(
        db=db,
        trigger_request_id=req_id,
        anomaly_summary=f"Simulated scenario: {scenario}",
        severity=severity,
        force=True,
        use_llm=use_llm,
    )
    remediation = propose_remediation(
        db=db,
        incident_id=incident["incident_id"],
        use_llm=use_llm,
    )
    verification = verify_remediation(
        db=db,
        remediation_id=remediation["remediation_id"],
    )

    return {
        "scenario": scenario,
        "injected_request_id": req_id,
        "anomaly_detected": any(
            f["request_id"] == req_id and f["is_anomaly"]
            for f in detection["isolation_forest_findings"]
        ),
        "incident": incident,
        "remediation": remediation,
        "verification": verification,
    }
