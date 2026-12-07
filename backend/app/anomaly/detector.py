from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from app.core.config import ROOT_DIR
from app.db.models import RequestTelemetry

FEATURE_NAMES = [
    "total_latency_ms",
    "retrieval_latency_ms",
    "llm_latency_ms",
    "total_tokens",
    "error_flag",
    "avg_retrieval_score",
]

DEFAULT_MODEL_PATH = ROOT_DIR / "backend" / "models" / "isolation_forest.joblib"


@dataclass
class AnomalyFinding:
    """Normalized anomaly detection output for a single request."""

    request_id: str
    detector: str
    is_anomaly: bool
    anomaly_score: float
    severity: str
    reasons: list[str]
    features: dict[str, float]


def extract_feature_matrix(rows: list[RequestTelemetry]) -> tuple[np.ndarray, list[dict[str, float]]]:
    """Convert RequestTelemetry rows into a numeric feature matrix and feature dicts."""
    feature_dicts: list[dict[str, float]] = []
    matrix_rows: list[list[float]] = []
    for r in rows:
        feat = {
            "total_latency_ms": float(r.total_latency_ms or 0.0),
            "retrieval_latency_ms": float(r.retrieval_latency_ms or 0.0),
            "llm_latency_ms": float(r.llm_latency_ms or 0.0),
            "total_tokens": float(r.total_tokens or 0.0),
            "error_flag": 1.0 if r.status != "success" else 0.0,
            "avg_retrieval_score": float(r.avg_retrieval_score or 0.0),
        }
        feature_dicts.append(feat)
        matrix_rows.append([feat[k] for k in FEATURE_NAMES])
    return np.array(matrix_rows, dtype=float), feature_dicts


def generate_synthetic_healthy_baseline(n: int = 80, seed: int = 42) -> np.ndarray:
    """Generate a realistic healthy RAG telemetry baseline matrix."""
    rng = np.random.default_rng(seed)
    ret_lat = rng.uniform(15.0, 65.0, size=n)
    llm_lat = rng.uniform(180.0, 650.0, size=n)
    tot_lat = ret_lat + llm_lat + rng.uniform(5.0, 25.0, size=n)
    tokens = rng.uniform(140.0, 520.0, size=n)
    errors = np.zeros(n, dtype=float)
    ret_scores = rng.uniform(0.72, 0.96, size=n)
    return np.column_stack([tot_lat, ret_lat, llm_lat, tokens, errors, ret_scores])


def train_and_save_isolation_forest(
    rows: list[RequestTelemetry] | None = None,
    model_path: Path = DEFAULT_MODEL_PATH,
    contamination: float = 0.05,
) -> dict[str, Any]:
    """Train StandardScaler + IsolationForest on healthy telemetry (or synthetic baseline) and persist."""
    healthy_rows = [r for r in (rows or []) if r.status == "success"]
    if len(healthy_rows) >= 10:
        X, _ = extract_feature_matrix(healthy_rows)
        training_source = "telemetry"
    else:
        X = generate_synthetic_healthy_baseline(n=80)
        training_source = "synthetic_healthy_baseline"

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(
        contamination=min(0.45, max(0.01, contamination)),
        n_estimators=150,
        random_state=42,
    )
    model.fit(X_scaled)

    means = np.mean(X, axis=0)
    stds = np.std(X, axis=0)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "scaler": scaler,
        "model": model,
        "means": means,
        "stds": stds,
        "sample_count": int(X.shape[0]),
        "training_source": training_source,
        "feature_names": FEATURE_NAMES,
    }
    joblib.dump(artifact, model_path)

    return {
        "model_path": str(model_path),
        "sample_count": int(X.shape[0]),
        "training_source": training_source,
    }


def load_or_train_artifact(model_path: Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    """Load persisted Isolation Forest artifact, or train default healthy baseline if missing."""
    if not model_path.exists():
        train_and_save_isolation_forest(rows=None, model_path=model_path)
    return joblib.load(model_path)


def _assign_severity(score: float, feat: dict[str, float]) -> str:
    if feat.get("error_flag", 0.0) >= 1.0 or score >= 0.85:
        return "critical"
    if score >= 0.65:
        return "high"
    if score >= 0.45:
        return "medium"
    return "low"


def _explain_feature_deviations(feat: dict[str, float], means: np.ndarray, stds: np.ndarray) -> list[str]:
    reasons: list[str] = []
    if feat["error_flag"] >= 1.0:
        reasons.append("Request ended in error state")
    for idx, name in enumerate(FEATURE_NAMES):
        if name == "error_flag":
            continue
        std = float(stds[idx]) if stds[idx] > 1e-6 else 1.0
        mean = float(means[idx])
        val = feat[name]
        if name == "avg_retrieval_score":
            if val < mean - 1.5 * std or val < 0.35:
                reasons.append(f"Low retrieval score ({val:.3f} vs baseline {mean:.3f})")
        elif val > mean + 2.0 * std:
            reasons.append(f"Elevated {name} ({val:.1f} vs baseline {mean:.1f})")
    return reasons or ["Multivariate Isolation Forest outlier"]


class IsolationForestDetector:
    """Persistent Scikit-learn Isolation Forest anomaly detector."""

    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH) -> None:
        self.model_path = model_path

    def detect(self, rows: list[RequestTelemetry]) -> list[AnomalyFinding]:
        if not rows:
            return []

        artifact = load_or_train_artifact(self.model_path)
        scaler: StandardScaler = artifact["scaler"]
        model: IsolationForest = artifact["model"]
        means: np.ndarray = artifact["means"]
        stds: np.ndarray = artifact["stds"]

        X, feature_dicts = extract_feature_matrix(rows)
        X_scaled = scaler.transform(X)

        preds = model.predict(X_scaled)  # -1 = anomaly, 1 = normal
        raw_scores = model.decision_function(X_scaled)  # < 0 = anomaly, > 0 = normal

        findings: list[AnomalyFinding] = []
        for r, pred, raw_s, feat in zip(rows, preds, raw_scores, feature_dicts):
            # Map decision_function around 0.0 into [0, 1] where >= 0.5 is anomalous
            norm_score = round(max(0.0, min(1.0, 0.5 - float(raw_s) * 2.0)), 4)
            is_anom = bool(pred == -1 or feat["error_flag"] >= 1.0)
            reasons = _explain_feature_deviations(feat, means, stds) if is_anom else []
            findings.append(
                AnomalyFinding(
                    request_id=r.request_id,
                    detector="isolation_forest",
                    is_anomaly=is_anom,
                    anomaly_score=norm_score,
                    severity=_assign_severity(norm_score, feat) if is_anom else "low",
                    reasons=reasons,
                    features=feat,
                )
            )
        return findings


class StatisticalBaselineDetector:
    """Z-score + threshold statistical baseline detector for comparison with Isolation Forest."""

    def __init__(self, z_threshold: float = 2.2) -> None:
        self.z_threshold = z_threshold

    def detect(self, rows: list[RequestTelemetry]) -> list[AnomalyFinding]:
        if not rows:
            return []

        X, feature_dicts = extract_feature_matrix(rows)
        means = np.mean(X, axis=0)
        stds = np.std(X, axis=0)

        findings: list[AnomalyFinding] = []
        for r, feat in zip(rows, feature_dicts):
            reasons: list[str] = []
            max_z = 0.0

            if feat["error_flag"] >= 1.0:
                reasons.append("Error status recorded")
                max_z = max(max_z, 3.5)

            for idx, name in enumerate(FEATURE_NAMES):
                if name == "error_flag":
                    continue
                std = float(stds[idx])
                mean = float(means[idx])
                if std <= 1e-6:
                    continue
                z = (feat[name] - mean) / std
                if name == "avg_retrieval_score":
                    if -z >= self.z_threshold or feat[name] < 0.30:
                        reasons.append(f"Retrieval score drop ({feat[name]:.3f})")
                        max_z = max(max_z, abs(z))
                elif z >= self.z_threshold:
                    reasons.append(f"{name} z-score={z:.2f}")
                    max_z = max(max_z, z)

            is_anom = len(reasons) > 0
            norm_score = round(min(1.0, max_z / 4.0), 4) if is_anom else 0.05
            findings.append(
                AnomalyFinding(
                    request_id=r.request_id,
                    detector="statistical_baseline",
                    is_anomaly=is_anom,
                    anomaly_score=norm_score,
                    severity=_assign_severity(norm_score, feat) if is_anom else "low",
                    reasons=reasons,
                    features=feat,
                )
            )
        return findings


def compare_detectors(rows: list[RequestTelemetry]) -> dict[str, Any]:
    """Run both Isolation Forest and Statistical Baseline and return comparison metrics."""
    if_detector = IsolationForestDetector()
    stat_detector = StatisticalBaselineDetector()

    if_findings = if_detector.detect(rows)
    stat_findings = stat_detector.detect(rows)

    total = len(rows)
    if total == 0:
        return {
            "total_samples": 0,
            "isolation_forest_anomalies": 0,
            "baseline_anomalies": 0,
            "both_flagged": 0,
            "agreement_rate": 1.0,
            "isolation_forest_findings": [],
            "baseline_findings": [],
        }

    if_flags = [f.is_anomaly for f in if_findings]
    stat_flags = [f.is_anomaly for f in stat_findings]
    both_flagged = sum(1 for a, b in zip(if_flags, stat_flags) if a and b)
    agreements = sum(1 for a, b in zip(if_flags, stat_flags) if a == b)

    return {
        "total_samples": total,
        "isolation_forest_anomalies": sum(if_flags),
        "baseline_anomalies": sum(stat_flags),
        "both_flagged": both_flagged,
        "agreement_rate": round(agreements / total, 4),
        "isolation_forest_findings": [f.__dict__ for f in if_findings],
        "baseline_findings": [f.__dict__ for f in stat_findings],
    }
