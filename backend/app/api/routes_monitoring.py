import numpy as np
from fastapi import APIRouter, Depends
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.db.models import EvaluationResult, ReliabilitySnapshot, RequestTelemetry
from app.db.session import get_db
from app.evaluation.reliability import compute_reliability_score
from app.monitoring_worker import get_monitoring_worker
from app.observability.prometheus_client import get_prometheus_health

router = APIRouter(prefix="/api/v1/monitoring", tags=["monitoring"])


@router.get("/summary")
def monitoring_summary(window: int = 100, db: Session = Depends(get_db)):
    """Return aggregated API latency, token consumption, error rate, and retrieval metrics."""
    rows = db.scalars(
        select(RequestTelemetry).order_by(desc(RequestTelemetry.created_at)).limit(min(window, 500))
    ).all()

    total = len(rows)
    if total == 0:
        return {
            "total_requests": 0,
            "error_count": 0,
            "error_rate": 0.0,
            "avg_total_latency_ms": 0.0,
            "p95_total_latency_ms": 0.0,
            "avg_retrieval_latency_ms": 0.0,
            "avg_llm_latency_ms": 0.0,
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "avg_retrieval_score": 0.0,
            "prometheus_healthy": get_prometheus_health(),
        }

    latencies = [float(r.total_latency_ms or 0.0) for r in rows]
    ret_latencies = [float(r.retrieval_latency_ms or 0.0) for r in rows]
    llm_latencies = [float(r.llm_latency_ms or 0.0) for r in rows]
    scores = [float(r.avg_retrieval_score or 0.0) for r in rows]
    errors = sum(1 for r in rows if r.status != "success")

    return {
        "total_requests": total,
        "error_count": errors,
        "error_rate": round(errors / total, 4),
        "avg_total_latency_ms": round(float(np.mean(latencies)), 2),
        "p95_total_latency_ms": round(float(np.percentile(latencies, 95)), 2),
        "avg_retrieval_latency_ms": round(float(np.mean(ret_latencies)), 2),
        "avg_llm_latency_ms": round(float(np.mean(llm_latencies)), 2),
        "total_input_tokens": sum(int(r.input_tokens or 0) for r in rows),
        "total_output_tokens": sum(int(r.output_tokens or 0) for r in rows),
        "avg_retrieval_score": round(float(np.mean(scores)), 4),
        "prometheus_healthy": get_prometheus_health(),
    }


@router.get("/timeseries")
def monitoring_timeseries(limit: int = 50, db: Session = Depends(get_db)):
    """Return chronological request telemetry points for dashboard charts."""
    rows = db.scalars(
        select(RequestTelemetry).order_by(desc(RequestTelemetry.created_at)).limit(min(limit, 200))
    ).all()
    rows = list(reversed(rows))
    return [
        {
            "request_id": r.request_id,
            "timestamp": r.created_at.isoformat() if r.created_at else None,
            "status": r.status,
            "total_latency_ms": r.total_latency_ms,
            "retrieval_latency_ms": r.retrieval_latency_ms,
            "llm_latency_ms": r.llm_latency_ms,
            "input_tokens": r.input_tokens,
            "output_tokens": r.output_tokens,
            "total_tokens": r.total_tokens,
            "avg_retrieval_score": r.avg_retrieval_score,
        }
        for r in rows
    ]


@router.get("/reliability")
def reliability_score(window: int = 100, persist: bool = False, db: Session = Depends(get_db)):
    """Compute SentinelAI's custom composite reliability score."""
    rows = db.scalars(
        select(RequestTelemetry).order_by(desc(RequestTelemetry.created_at)).limit(min(window, 500))
    ).all()
    latest_eval = db.scalar(
        select(EvaluationResult).order_by(desc(EvaluationResult.created_at)).limit(1)
    )

    total = len(rows)
    if total == 0:
        error_rate = 0.0
        avg_latency = 0.0
        avg_ret = 1.0
    else:
        error_rate = sum(1 for r in rows if r.status != "success") / total
        avg_latency = sum(float(r.total_latency_ms or 0.0) for r in rows) / total
        avg_ret = sum(float(r.avg_retrieval_score or 0.0) for r in rows) / total

    faithfulness = float(latest_eval.faithfulness) if latest_eval else 0.85

    report = compute_reliability_score(
        error_rate=error_rate,
        avg_latency_ms=avg_latency,
        avg_retrieval_score=avg_ret,
        faithfulness=faithfulness,
        window_size=total,
    )

    if persist:
        db.add(
            ReliabilitySnapshot(
                score=report.score,
                error_rate=report.error_rate,
                avg_latency_ms=report.avg_latency_ms,
                avg_retrieval_score=report.avg_retrieval_score,
                faithfulness=report.faithfulness,
                window_size=report.window_size,
            )
        )
        db.commit()

    return {
        "score": report.score,
        "error_rate": report.error_rate,
        "avg_latency_ms": report.avg_latency_ms,
        "avg_retrieval_score": report.avg_retrieval_score,
        "faithfulness": report.faithfulness,
        "window_size": report.window_size,
        "formula": report.formula,
        "limitations": report.limitations,
        "components": report.components,
    }


@router.get("/worker-status")
def worker_status():
    """Return continuous background monitoring worker status & recent auto-alerts."""
    return get_monitoring_worker().status()


@router.post("/worker/toggle")
def toggle_worker(enabled: bool):
    """Enable or pause continuous background monitoring."""
    worker = get_monitoring_worker()
    worker.enabled = enabled
    return worker.status()


@router.post("/worker/run-now")
def run_worker_now(db: Session = Depends(get_db)):
    """Trigger one continuous monitoring pass immediately."""
    worker = get_monitoring_worker()
    result = worker.run_once(db)
    return {**result, "worker": worker.status()}
