from dataclasses import dataclass
from typing import Any


@dataclass
class ReliabilityReport:
    """Composite project-defined reliability indicator (0-100) and breakdown."""

    score: float
    error_rate: float
    avg_latency_ms: float
    avg_retrieval_score: float
    faithfulness: float
    window_size: int
    formula: str
    limitations: list[str]
    components: dict[str, float]


def compute_reliability_score(
    *,
    error_rate: float,
    avg_latency_ms: float,
    avg_retrieval_score: float,
    faithfulness: float,
    window_size: int,
) -> ReliabilityReport:
    """Compute SentinelAI's custom composite reliability score (0-100).

    Formula:
      reliability = 0.30 * error_health
                  + 0.25 * latency_health
                  + 0.25 * retrieval_health
                  + 0.20 * faithfulness_health
    where:
      - error_health = (1 - clamp(error_rate, 0, 1)) * 100
      - latency_health = clamp(1 - max(0, avg_latency_ms - 500) / 4500, 0, 1) * 100
      - retrieval_health = clamp(avg_retrieval_score, 0, 1) * 100
      - faithfulness_health = clamp(faithfulness, 0, 1) * 100
    """
    clamped_err = max(0.0, min(1.0, error_rate))
    error_health = (1.0 - clamped_err) * 100.0
    latency_health = max(0.0, min(1.0, 1.0 - max(0.0, avg_latency_ms - 500.0) / 4500.0)) * 100.0
    retrieval_health = max(0.0, min(1.0, avg_retrieval_score)) * 100.0
    faithfulness_health = max(0.0, min(1.0, faithfulness)) * 100.0

    composite = (
        0.30 * error_health
        + 0.25 * latency_health
        + 0.25 * retrieval_health
        + 0.20 * faithfulness_health
    )

    return ReliabilityReport(
        score=round(composite, 2),
        error_rate=round(clamped_err, 4),
        avg_latency_ms=round(avg_latency_ms, 2),
        avg_retrieval_score=round(avg_retrieval_score, 4),
        faithfulness=round(faithfulness, 4),
        window_size=window_size,
        formula=(
            "0.30*(1 - error_rate)*100 + 0.25*latency_health + "
            "0.25*avg_retrieval_score*100 + 0.20*faithfulness*100"
        ),
        limitations=[
            "Project-defined composite indicator, not a universal industry SLA metric.",
            "Latency health assumes <=500ms is optimal and >=5000ms is degraded; adjust per workload.",
            "Faithfulness component relies on the latest RAGAS evaluation window, which may lag real-time traffic.",
        ],
        components={
            "error_health": round(error_health, 2),
            "latency_health": round(latency_health, 2),
            "retrieval_health": round(retrieval_health, 2),
            "faithfulness_health": round(faithfulness_health, 2),
        },
    )
