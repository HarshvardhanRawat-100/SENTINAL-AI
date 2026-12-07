import asyncio
from collections import deque
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.anomaly.detector import compare_detectors
from app.core.logging import get_logger
from app.db.models import AnomalyRecord, RequestTelemetry
from app.db.session import get_engine
from app.investigation.agent import investigate_incident

logger = get_logger(__name__)


class MonitoringWorker:
    """Background worker that periodically detects anomalies and auto-triggers LangGraph RCA."""

    def __init__(self, enabled: bool = True, interval_seconds: int = 60) -> None:
        self.enabled = enabled
        self.interval_seconds = max(10, interval_seconds)
        self._task: asyncio.Task | None = None
        self._running = False
        self.runs_completed = 0
        self.alerts_triggered = 0
        self.last_run_at: str | None = None
        self.recent_alerts: deque[dict[str, Any]] = deque(maxlen=20)

    def run_once(self, db: Session) -> dict[str, Any]:
        """Run one detection + auto-investigation pass over recent telemetry."""
        rows = db.scalars(
            select(RequestTelemetry).order_by(desc(RequestTelemetry.created_at)).limit(100)
        ).all()
        self.last_run_at = datetime.now(timezone.utc).isoformat()
        self.runs_completed += 1

        if not rows:
            return {"checked": 0, "new_anomalies": 0, "investigations_triggered": 0}

        comparison = compare_detectors(list(reversed(rows)))
        if_anomalies = [f for f in comparison["isolation_forest_findings"] if f["is_anomaly"]]

        new_anomalies = 0
        investigations_triggered = 0
        for f in if_anomalies:
            already_recorded = db.scalar(
                select(AnomalyRecord.id).where(
                    AnomalyRecord.request_id == f["request_id"],
                    AnomalyRecord.detector == "isolation_forest",
                )
            )
            if already_recorded:
                continue

            db.add(
                AnomalyRecord(
                    request_id=f["request_id"],
                    detector="isolation_forest",
                    is_anomaly=True,
                    anomaly_score=f["anomaly_score"],
                    severity=f["severity"],
                    reasons=f["reasons"],
                    features=f["features"],
                )
            )
            db.commit()
            new_anomalies += 1

            inc = investigate_incident(
                db=db,
                trigger_request_id=f["request_id"],
                anomaly_summary="; ".join(f["reasons"] or ["Auto-detected anomaly"]),
                severity=f["severity"],
                force=False,
                use_llm=False,
            )
            if not inc.get("deduplicated"):
                investigations_triggered += 1
                self.alerts_triggered += 1
                alert = {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "request_id": f["request_id"],
                    "incident_id": inc["incident_id"],
                    "severity": f["severity"],
                    "reasons": f["reasons"],
                }
                self.recent_alerts.appendleft(alert)
                logger.warning("AUTO-ALERT: Anomaly detected & investigated", extra={"extra_fields": alert})

        return {
            "checked": len(rows),
            "new_anomalies": new_anomalies,
            "investigations_triggered": investigations_triggered,
        }

    async def _loop(self) -> None:
        from sqlalchemy.orm import sessionmaker

        SessionLocal = sessionmaker(bind=get_engine(), autocommit=False, autoflush=False)
        while self._running:
            await asyncio.sleep(self.interval_seconds)
            if not self._running or not self.enabled:
                continue
            db = SessionLocal()
            try:
                self.run_once(db)
            except Exception as exc:
                logger.error("MonitoringWorker pass failed", extra={"extra_fields": {"error": str(exc)}})
            finally:
                db.close()

    def start(self) -> None:
        if self._task is None:
            self._running = True
            self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    def status(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "interval_seconds": self.interval_seconds,
            "runs_completed": self.runs_completed,
            "alerts_triggered": self.alerts_triggered,
            "last_run_at": self.last_run_at,
            "recent_alerts": list(self.recent_alerts),
        }


_worker: MonitoringWorker | None = None


def get_monitoring_worker() -> MonitoringWorker:
    """Return singleton MonitoringWorker."""
    global _worker
    if _worker is None:
        from app.core.config import get_settings

        s = get_settings()
        _worker = MonitoringWorker(
            enabled=s.auto_monitor_enabled,
            interval_seconds=s.auto_monitor_interval_seconds,
        )
    return _worker
