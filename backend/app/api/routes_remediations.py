from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.anomaly.detector import compare_detectors
from app.db.models import AnomalyRecord, RegressionRun, RemediationPlan, RequestTelemetry
from app.db.session import get_db
from app.investigation.agent import investigate_incident
from app.remediation.agent import propose_remediation
from app.remediation.regression import verify_remediation

router = APIRouter(prefix="/api/v1", tags=["remediations"])


class ProposeRemediationRequest(BaseModel):
    incident_id: str
    use_llm: bool = False


class ApprovalRequest(BaseModel):
    approved_by: str = Field(..., min_length=1, max_length=128)
    approval_note: str = ""


class EndToEndWorkflowRequest(BaseModel):
    window: int = 100
    use_llm: bool = False


@router.post("/remediations/propose")
def propose_remediation_endpoint(
    payload: ProposeRemediationRequest,
    db: Session = Depends(get_db),
):
    """Generate a remediation plan for an investigated incident."""
    try:
        return propose_remediation(
            db=db,
            incident_id=payload.incident_id,
            use_llm=payload.use_llm,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/remediations/{remediation_id}/verify")
def verify_remediation_endpoint(remediation_id: str, db: Session = Depends(get_db)):
    """Run Baseline -> Proposed Fix -> Test Execution -> Evaluation -> Comparison."""
    try:
        return verify_remediation(db=db, remediation_id=remediation_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/remediations/{remediation_id}/approve")
def approve_remediation_endpoint(
    remediation_id: str,
    payload: ApprovalRequest,
    db: Session = Depends(get_db),
):
    """Human approval gate: requires regression verification to pass before approval."""
    plan = db.scalar(select(RemediationPlan).where(RemediationPlan.remediation_id == remediation_id))
    if not plan:
        raise HTTPException(status_code=404, detail="Remediation plan not found")
    if plan.verification_status != "verified":
        raise HTTPException(
            status_code=400,
            detail="Remediation must pass regression verification before human approval.",
        )
    plan.approval_status = "approved"
    plan.approved_by = payload.approved_by
    plan.approval_note = payload.approval_note
    db.commit()
    return {
        "remediation_id": plan.remediation_id,
        "approval_status": plan.approval_status,
        "approved_by": plan.approved_by,
        "approval_note": plan.approval_note,
    }


@router.post("/remediations/{remediation_id}/reject")
def reject_remediation_endpoint(
    remediation_id: str,
    payload: ApprovalRequest,
    db: Session = Depends(get_db),
):
    """Reject a proposed remediation plan."""
    plan = db.scalar(select(RemediationPlan).where(RemediationPlan.remediation_id == remediation_id))
    if not plan:
        raise HTTPException(status_code=404, detail="Remediation plan not found")
    plan.approval_status = "rejected"
    plan.approved_by = payload.approved_by
    plan.approval_note = payload.approval_note
    db.commit()
    return {
        "remediation_id": plan.remediation_id,
        "approval_status": plan.approval_status,
        "approved_by": plan.approved_by,
    }


@router.get("/remediations")
def list_remediations(limit: int = 20, db: Session = Depends(get_db)):
    """List remediation plans along with their latest regression verification run."""
    plans = db.scalars(
        select(RemediationPlan).order_by(desc(RemediationPlan.created_at)).limit(min(limit, 100))
    ).all()
    results = []
    for p in plans:
        latest_reg = db.scalar(
            select(RegressionRun)
            .where(RegressionRun.remediation_id == p.remediation_id)
            .order_by(desc(RegressionRun.created_at))
            .limit(1)
        )
        results.append(
            {
                "remediation_id": p.remediation_id,
                "incident_id": p.incident_id,
                "title": p.title,
                "rationale": p.rationale,
                "affected_components": p.affected_components,
                "suggested_config_changes": p.suggested_config_changes,
                "verification_status": p.verification_status,
                "approval_status": p.approval_status,
                "approved_by": p.approved_by,
                "approval_note": p.approval_note,
                "latest_regression": {
                    "run_id": latest_reg.run_id,
                    "baseline_metrics": latest_reg.baseline_metrics,
                    "proposed_fix_metrics": latest_reg.proposed_fix_metrics,
                    "comparison": latest_reg.comparison,
                    "passed": latest_reg.passed,
                }
                if latest_reg
                else None,
                "created_at": p.created_at.isoformat() if p.created_at else None,
            }
        )
    return results


@router.post("/pipeline/incident-workflow")
def run_end_to_end_incident_workflow(
    payload: EndToEndWorkflowRequest = EndToEndWorkflowRequest(),
    db: Session = Depends(get_db),
):
    """End-to-end Day 4 integration: Detect -> Investigate (LangGraph) -> Remediate -> Verify."""
    rows = db.scalars(
        select(RequestTelemetry).order_by(desc(RequestTelemetry.created_at)).limit(min(payload.window, 500))
    ).all()
    comparison = compare_detectors(list(reversed(rows)))

    if_anomalies = [f for f in comparison["isolation_forest_findings"] if f["is_anomaly"]]
    for f in if_anomalies:
        db.add(
            AnomalyRecord(
                request_id=f["request_id"],
                detector=f["detector"],
                is_anomaly=f["is_anomaly"],
                anomaly_score=f["anomaly_score"],
                severity=f["severity"],
                reasons=f["reasons"],
                features=f["features"],
            )
        )
    db.commit()

    trigger_req_id = if_anomalies[-1]["request_id"] if if_anomalies else None
    severity = if_anomalies[-1]["severity"] if if_anomalies else "medium"
    summary = "; ".join(if_anomalies[-1]["reasons"]) if if_anomalies else "Scheduled workflow check"

    incident = investigate_incident(
        db=db,
        trigger_request_id=trigger_req_id,
        anomaly_summary=summary,
        severity=severity,
        force=True,
        use_llm=payload.use_llm,
    )
    remediation = propose_remediation(
        db=db,
        incident_id=incident["incident_id"],
        use_llm=payload.use_llm,
    )
    verification = verify_remediation(
        db=db,
        remediation_id=remediation["remediation_id"],
    )

    return {
        "anomaly_summary": {
            "total_samples": comparison["total_samples"],
            "isolation_forest_anomalies": comparison["isolation_forest_anomalies"],
            "baseline_anomalies": comparison["baseline_anomalies"],
        },
        "incident": incident,
        "remediation": remediation,
        "verification": verification,
    }
