import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.db.models import DeploymentEvent, Incident, InvestigationHypothesis
from app.db.session import get_db
from app.investigation.agent import investigate_incident

router = APIRouter(prefix="/api/v1", tags=["investigations"])


class TriggerInvestigationRequest(BaseModel):
    trigger_request_id: str | None = None
    anomaly_summary: str | None = None
    severity: str = "high"
    force: bool = False
    use_llm: bool = False


class DeploymentCreateRequest(BaseModel):
    component: str = Field(..., pattern="^(embedding|retrieval|llm|index)$")
    change_summary: str = Field(..., min_length=1)
    config_before: dict[str, Any] = Field(default_factory=dict)
    config_after: dict[str, Any] = Field(default_factory=dict)


@router.post("/investigations/trigger")
def trigger_investigation(
    payload: TriggerInvestigationRequest = TriggerInvestigationRequest(),
    db: Session = Depends(get_db),
):
    """Trigger the LangGraph investigation agent for a detected anomaly."""
    return investigate_incident(
        db=db,
        trigger_request_id=payload.trigger_request_id,
        anomaly_summary=payload.anomaly_summary,
        severity=payload.severity,
        force=payload.force,
        use_llm=payload.use_llm,
    )


@router.get("/investigations")
def list_investigations(limit: int = 20, db: Session = Depends(get_db)):
    """List stored incident investigations."""
    rows = db.scalars(
        select(Incident).order_by(desc(Incident.created_at)).limit(min(limit, 100))
    ).all()
    return [
        {
            "incident_id": r.incident_id,
            "thread_id": r.thread_id,
            "trigger_request_id": r.trigger_request_id,
            "title": r.title,
            "severity": r.severity,
            "status": r.status,
            "anomaly_summary": r.anomaly_summary,
            "root_cause_report": r.root_cause_report,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in rows
    ]


@router.get("/investigations/{incident_id}")
def get_investigation(incident_id: str, db: Session = Depends(get_db)):
    """Return full incident details, hypotheses, and evidence-backed root-cause report."""
    inc = db.scalar(select(Incident).where(Incident.incident_id == incident_id))
    if not inc:
        raise HTTPException(status_code=404, detail="Incident not found")

    hyps = db.scalars(
        select(InvestigationHypothesis).where(InvestigationHypothesis.incident_id == incident_id)
    ).all()
    return {
        "incident_id": inc.incident_id,
        "thread_id": inc.thread_id,
        "trigger_request_id": inc.trigger_request_id,
        "title": inc.title,
        "severity": inc.severity,
        "status": inc.status,
        "anomaly_summary": inc.anomaly_summary,
        "evidence": inc.evidence,
        "root_cause_report": inc.root_cause_report,
        "hypotheses": [
            {
                "hypothesis_id": h.hypothesis_id,
                "title": h.title,
                "category": h.category,
                "status": h.status,
                "evidence_summary": h.evidence_summary,
                "reasoning": h.reasoning,
            }
            for h in hyps
        ],
        "created_at": inc.created_at.isoformat() if inc.created_at else None,
    }


@router.post("/deployments")
def create_deployment(payload: DeploymentCreateRequest, db: Session = Depends(get_db)):
    """Record a config/model/index deployment event for root-cause correlation."""
    dep_id = f"dep-{uuid.uuid4().hex[:8]}"
    row = DeploymentEvent(
        deployment_id=dep_id,
        component=payload.component,
        change_summary=payload.change_summary,
        config_before=payload.config_before,
        config_after=payload.config_after,
    )
    db.add(row)
    db.commit()
    return {
        "deployment_id": dep_id,
        "component": row.component,
        "change_summary": row.change_summary,
        "config_before": row.config_before,
        "config_after": row.config_after,
    }


@router.get("/deployments")
def list_deployments(limit: int = 20, db: Session = Depends(get_db)):
    """List recent deployment events."""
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
