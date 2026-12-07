from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.simulation.scenarios import SCENARIOS, run_simulation

router = APIRouter(prefix="/api/v1/simulations", tags=["simulations"])


@router.post("/run-all")
def run_all_simulations(use_llm: bool = False, db: Session = Depends(get_db)):
    """Run all 4 reproducible failure scenarios sequentially."""
    results = [run_simulation(db=db, scenario=s, use_llm=use_llm) for s in sorted(SCENARIOS)]
    return {"count": len(results), "results": results}


@router.post("/{scenario}")
def run_single_simulation(scenario: str, use_llm: bool = False, db: Session = Depends(get_db)):
    """Run a single reproducible failure scenario."""
    try:
        return run_simulation(db=db, scenario=scenario, use_llm=use_llm)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
