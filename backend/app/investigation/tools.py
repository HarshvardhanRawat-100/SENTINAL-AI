from typing import Any

import numpy as np
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.db.models import DeploymentEvent, RequestTelemetry
from app.evaluation.ragas_eval import run_rag_evaluation
from app.observability.tracing import get_recent_spans


def fetch_recent_logs(
    db: Session,
    limit: int = 20,
    status_filter: str | None = None,
) -> list[dict[str, Any]]:
    """Fetch real recent request logs & error details from PostgreSQL telemetry."""
    stmt = select(RequestTelemetry).order_by(desc(RequestTelemetry.created_at)).limit(min(limit, 100))
    if status_filter:
        stmt = (
            select(RequestTelemetry)
            .where(RequestTelemetry.status == status_filter)
            .order_by(desc(RequestTelemetry.created_at))
            .limit(min(limit, 100))
        )
    rows = db.scalars(stmt).all()
    return [
        {
            "request_id": r.request_id,
            "trace_id": r.trace_id,
            "endpoint": r.endpoint,
            "status": r.status,
            "error_type": r.error_type,
            "error_message": r.error_message,
            "total_latency_ms": r.total_latency_ms,
            "retrieval_latency_ms": r.retrieval_latency_ms,
            "llm_latency_ms": r.llm_latency_ms,
            "total_tokens": r.total_tokens,
            "avg_retrieval_score": r.avg_retrieval_score,
            "llm_model": r.llm_model,
            "embedding_model": r.embedding_model,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in rows
    ]


def get_trace_details(trace_id: str | None = None, limit: int = 25) -> list[dict[str, Any]]:
    """Fetch real OpenTelemetry spans from the in-memory ring buffer, optionally filtered by trace_id."""
    spans = get_recent_spans(limit=200)
    if trace_id:
        spans = [s for s in spans if s.get("trace_id") == trace_id]
    return spans[-min(limit, 100) :]


def get_latency_metrics(db: Session, window: int = 50) -> dict[str, Any]:
    """Compute real API, retrieval, and LLM latency metrics + baseline vs recent comparison."""
    rows = db.scalars(
        select(RequestTelemetry).order_by(desc(RequestTelemetry.created_at)).limit(min(window, 200))
    ).all()
    if not rows:
        return {
            "sample_count": 0,
            "avg_total_latency_ms": 0.0,
            "p95_total_latency_ms": 0.0,
            "avg_retrieval_latency_ms": 0.0,
            "avg_llm_latency_ms": 0.0,
            "recent_vs_baseline_ratio": 1.0,
        }

    chronological = list(reversed(rows))
    totals = [float(r.total_latency_ms or 0.0) for r in chronological]
    rets = [float(r.retrieval_latency_ms or 0.0) for r in chronological]
    llms = [float(r.llm_latency_ms or 0.0) for r in chronological]

    split = max(1, len(totals) // 2)
    baseline_avg = float(np.mean(totals[:split])) if totals[:split] else 1.0
    recent_avg = float(np.mean(totals[split:])) if totals[split:] else baseline_avg
    ratio = round(recent_avg / max(baseline_avg, 1e-3), 2)

    return {
        "sample_count": len(chronological),
        "avg_total_latency_ms": round(float(np.mean(totals)), 2),
        "p95_total_latency_ms": round(float(np.percentile(totals, 95)), 2),
        "max_total_latency_ms": round(float(np.max(totals)), 2),
        "avg_retrieval_latency_ms": round(float(np.mean(rets)), 2),
        "avg_llm_latency_ms": round(float(np.mean(llms)), 2),
        "baseline_avg_ms": round(baseline_avg, 2),
        "recent_avg_ms": round(recent_avg, 2),
        "recent_vs_baseline_ratio": ratio,
    }


def get_retrieval_scores(db: Session, window: int = 50) -> dict[str, Any]:
    """Compute real retrieval score statistics and low-score request IDs."""
    rows = db.scalars(
        select(RequestTelemetry).order_by(desc(RequestTelemetry.created_at)).limit(min(window, 200))
    ).all()
    if not rows:
        return {
            "sample_count": 0,
            "avg_retrieval_score": 0.0,
            "min_retrieval_score": 0.0,
            "low_score_requests": [],
            "empty_retrieval_requests": [],
        }

    scores = [float(r.avg_retrieval_score or 0.0) for r in rows]
    low_score_reqs = [
        {"request_id": r.request_id, "score": r.avg_retrieval_score, "doc_ids": r.retrieved_doc_ids}
        for r in rows
        if float(r.avg_retrieval_score or 0.0) < 0.40
    ]
    empty_reqs = [
        r.request_id for r in rows if not r.retrieved_doc_ids
    ]

    return {
        "sample_count": len(rows),
        "avg_retrieval_score": round(float(np.mean(scores)), 4),
        "min_retrieval_score": round(float(np.min(scores)), 4),
        "low_score_count": len(low_score_reqs),
        "low_score_requests": low_score_reqs[:10],
        "empty_retrieval_count": len(empty_reqs),
        "empty_retrieval_requests": empty_reqs[:10],
    }


def get_recent_deployments(db: Session, limit: int = 10) -> list[dict[str, Any]]:
    """Fetch recent configuration, model, or index deployment events from PostgreSQL."""
    rows = db.scalars(
        select(DeploymentEvent).order_by(desc(DeploymentEvent.created_at)).limit(min(limit, 50))
    ).all()
    return [
        {
            "deployment_id": d.deployment_id,
            "component": d.component,
            "change_summary": d.change_summary,
            "config_before": d.config_before,
            "config_after": d.config_after,
            "created_at": d.created_at.isoformat() if d.created_at else None,
        }
        for d in rows
    ]


def run_rag_evaluation_tool(
    db: Session,
    dataset_name: str = "baseline",
    use_ragas: bool = False,
) -> dict[str, Any]:
    """Run RAG evaluation on real baseline/incident data and return metrics."""
    return run_rag_evaluation(db=db, dataset_name=dataset_name, use_ragas=use_ragas)
