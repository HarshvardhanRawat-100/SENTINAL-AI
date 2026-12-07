from fastapi import APIRouter, Depends
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.anomaly.detector import (
    DEFAULT_MODEL_PATH,
    compare_detectors,
    load_or_train_artifact,
    train_and_save_isolation_forest,
)
from app.db.models import AnomalyRecord, RequestTelemetry
from app.db.session import get_db

router = APIRouter(prefix="/api/v1/anomalies", tags=["anomalies"])


@router.post("/train")
def train_isolation_forest(window: int = 500, db: Session = Depends(get_db)):
    """Train and persist Isolation Forest on healthy telemetry (or synthetic baseline if <10 healthy rows)."""
    rows = db.scalars(
        select(RequestTelemetry).order_by(desc(RequestTelemetry.created_at)).limit(min(window, 1000))
    ).all()
    return train_and_save_isolation_forest(rows=list(rows))


@router.get("/model-status")
def isolation_forest_status():
    """Return status of the persisted Isolation Forest baseline model."""
    artifact = load_or_train_artifact(DEFAULT_MODEL_PATH)
    return {
        "model_path": str(DEFAULT_MODEL_PATH),
        "exists": DEFAULT_MODEL_PATH.exists(),
        "sample_count": artifact.get("sample_count", 0),
        "training_source": artifact.get("training_source", "unknown"),
        "feature_names": artifact.get("feature_names", []),
    }


@router.post("/detect")
def detect_anomalies(window: int = 100, db: Session = Depends(get_db)):
    """Run Isolation Forest and statistical baseline detectors and persist results."""
    rows = db.scalars(
        select(RequestTelemetry).order_by(desc(RequestTelemetry.created_at)).limit(min(window, 500))
    ).all()
    rows = list(reversed(rows))
    comparison = compare_detectors(rows)

    for finding in comparison["isolation_forest_findings"]:
        if finding["is_anomaly"]:
            db.add(
                AnomalyRecord(
                    request_id=finding["request_id"],
                    detector=finding["detector"],
                    is_anomaly=finding["is_anomaly"],
                    anomaly_score=finding["anomaly_score"],
                    severity=finding["severity"],
                    reasons=finding["reasons"],
                    features=finding["features"],
                )
            )
    for finding in comparison["baseline_findings"]:
        if finding["is_anomaly"]:
            db.add(
                AnomalyRecord(
                    request_id=finding["request_id"],
                    detector=finding["detector"],
                    is_anomaly=finding["is_anomaly"],
                    anomaly_score=finding["anomaly_score"],
                    severity=finding["severity"],
                    reasons=finding["reasons"],
                    features=finding["features"],
                )
            )
    db.commit()
    return comparison


@router.get("/compare")
def compare_anomaly_detectors(window: int = 100, db: Session = Depends(get_db)):
    """Compare Isolation Forest vs Statistical Baseline without persisting."""
    rows = db.scalars(
        select(RequestTelemetry).order_by(desc(RequestTelemetry.created_at)).limit(min(window, 500))
    ).all()
    return compare_detectors(list(reversed(rows)))


@router.get("/recent")
def recent_anomalies(limit: int = 30, db: Session = Depends(get_db)):
    """Return recently persisted anomaly records."""
    rows = db.scalars(
        select(AnomalyRecord).order_by(desc(AnomalyRecord.created_at)).limit(min(limit, 100))
    ).all()
    return [
        {
            "id": r.id,
            "request_id": r.request_id,
            "detector": r.detector,
            "is_anomaly": r.is_anomaly,
            "anomaly_score": r.anomaly_score,
            "severity": r.severity,
            "reasons": r.reasons,
            "features": r.features,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in rows
    ]
