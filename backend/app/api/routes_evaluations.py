from typing import Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.db.models import EvaluationResult
from app.db.session import get_db
from app.evaluation.ragas_eval import run_rag_evaluation

router = APIRouter(prefix="/api/v1/evaluations", tags=["evaluations"])


class EvaluationRunRequest(BaseModel):
    dataset_name: str = "baseline"
    use_ragas: bool = True
    samples: list[dict[str, Any]] | None = None


@router.post("/run")
def run_evaluation_endpoint(
    payload: EvaluationRunRequest = EvaluationRunRequest(),
    db: Session = Depends(get_db),
):
    """Run RAGAS evaluation on baseline or custom samples and store results."""
    return run_rag_evaluation(
        db=db,
        samples=payload.samples,
        dataset_name=payload.dataset_name,
        use_ragas=payload.use_ragas,
    )


@router.get("/history")
def evaluation_history(limit: int = 20, db: Session = Depends(get_db)):
    """Return historical RAGAS evaluation runs."""
    rows = db.scalars(
        select(EvaluationResult).order_by(desc(EvaluationResult.created_at)).limit(min(limit, 100))
    ).all()
    return [
        {
            "run_id": r.run_id,
            "dataset_name": r.dataset_name,
            "sample_count": r.sample_count,
            "faithfulness": r.faithfulness,
            "answer_relevancy": r.answer_relevancy,
            "context_precision": r.context_precision,
            "context_recall": r.context_recall,
            "evaluator_mode": r.evaluator_mode,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in rows
    ]
