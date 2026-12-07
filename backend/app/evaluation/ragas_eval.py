import json
import re
import uuid
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from app.core.config import ROOT_DIR, get_settings
from app.core.logging import get_logger
from app.db.models import EvaluationResult

logger = get_logger(__name__)

DEFAULT_DATASET_PATH = ROOT_DIR / "backend" / "data" / "eval_baseline.json"


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _overlap_ratio(a: str, b: str) -> float:
    ta = _tokenize(a)
    tb = _tokenize(b)
    if not ta or not tb:
        return 0.0
    return round(len(ta & tb) / len(ta), 4)


def load_eval_dataset(path: Path | None = None) -> list[dict[str, Any]]:
    """Load evaluation samples from JSON."""
    target = path or DEFAULT_DATASET_PATH
    with target.open("r", encoding="utf-8") as f:
        return json.load(f)


def _run_heuristic_eval(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Deterministic offline evaluation fallback mirroring RAGAS metrics."""
    per_sample: list[dict[str, Any]] = []
    for s in samples:
        question = s.get("question", "")
        answer = s.get("answer", "")
        contexts_text = " ".join(s.get("contexts", []))
        ground_truth = s.get("ground_truth", "")

        faithfulness = min(1.0, _overlap_ratio(answer, contexts_text) * 1.15)
        answer_relevancy = min(1.0, _overlap_ratio(question, answer) * 1.25)
        context_precision = min(1.0, _overlap_ratio(ground_truth, contexts_text) * 1.15)
        context_recall = min(1.0, _overlap_ratio(ground_truth, contexts_text) * 1.2)

        per_sample.append(
            {
                "question": question,
                "faithfulness": round(faithfulness, 4),
                "answer_relevancy": round(answer_relevancy, 4),
                "context_precision": round(context_precision, 4),
                "context_recall": round(context_recall, 4),
            }
        )

    n = max(1, len(per_sample))
    return {
        "evaluator_mode": "heuristic_offline",
        "faithfulness": round(sum(x["faithfulness"] for x in per_sample) / n, 4),
        "answer_relevancy": round(sum(x["answer_relevancy"] for x in per_sample) / n, 4),
        "context_precision": round(sum(x["context_precision"] for x in per_sample) / n, 4),
        "context_recall": round(sum(x["context_recall"] for x in per_sample) / n, 4),
        "details": per_sample,
    }


def _run_ragas_eval(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Run RAGAS evaluation using Gemini LLM + Gemini Embeddings."""
    from datasets import Dataset
    from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
    from ragas import evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        answer_relevancy,
        context_precision,
        context_recall,
        faithfulness,
    )

    settings = get_settings()
    llm_key = settings.effective_llm_api_key
    emb_key = settings.effective_embedding_api_key
    if not llm_key or not emb_key:
        raise RuntimeError("Gemini API key(s) required for live RAGAS evaluation")

    ragas_llm = LangchainLLMWrapper(
        ChatGoogleGenerativeAI(model=settings.gemini_llm_model, google_api_key=llm_key, temperature=0.0)
    )
    ragas_emb = LangchainEmbeddingsWrapper(
        GoogleGenerativeAIEmbeddings(model=settings.gemini_embedding_model, google_api_key=emb_key)
    )

    ds = Dataset.from_dict(
        {
            "question": [s["question"] for s in samples],
            "answer": [s["answer"] for s in samples],
            "contexts": [s["contexts"] for s in samples],
            "ground_truth": [s["ground_truth"] for s in samples],
        }
    )

    result = evaluate(
        ds,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=ragas_llm,
        embeddings=ragas_emb,
    )
    df = result.to_pandas()

    def _mean_col(col: str) -> float:
        if col in df.columns:
            vals = df[col].dropna().tolist()
            if vals:
                return round(float(sum(vals) / len(vals)), 4)
        return 0.0

    details = df.fillna(0.0).to_dict(orient="records")
    return {
        "evaluator_mode": "ragas",
        "faithfulness": _mean_col("faithfulness"),
        "answer_relevancy": _mean_col("answer_relevancy"),
        "context_precision": _mean_col("context_precision"),
        "context_recall": _mean_col("context_recall"),
        "details": details,
    }


def run_rag_evaluation(
    *,
    db: Session,
    samples: list[dict[str, Any]] | None = None,
    dataset_name: str = "baseline",
    use_ragas: bool = True,
) -> dict[str, Any]:
    """Evaluate RAG samples with RAGAS (or offline heuristic fallback) and persist to PostgreSQL."""
    eval_samples = samples if samples is not None else load_eval_dataset()
    settings = get_settings()

    if use_ragas and settings.effective_llm_api_key and settings.effective_embedding_api_key:
        try:
            outcome = _run_ragas_eval(eval_samples)
        except Exception as exc:
            logger.warning(
                "RAGAS evaluation failed, falling back to offline heuristic",
                extra={"extra_fields": {"error": str(exc)}},
            )
            outcome = _run_heuristic_eval(eval_samples)
    else:
        outcome = _run_heuristic_eval(eval_samples)

    run_id = str(uuid.uuid4())
    record = EvaluationResult(
        run_id=run_id,
        dataset_name=dataset_name,
        sample_count=len(eval_samples),
        faithfulness=outcome["faithfulness"],
        answer_relevancy=outcome["answer_relevancy"],
        context_precision=outcome["context_precision"],
        context_recall=outcome["context_recall"],
        evaluator_mode=outcome["evaluator_mode"],
        details=outcome["details"],
    )
    db.add(record)
    db.commit()

    return {
        "run_id": run_id,
        "dataset_name": dataset_name,
        "sample_count": len(eval_samples),
        **outcome,
    }
