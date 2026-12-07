import json
import os
from functools import wraps
from typing import Any, Callable, TypeVar

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.logging import get_logger
from app.db.models import RequestTelemetry
from app.observability.metrics import (
    ERRORS_TOTAL,
    REQUEST_LATENCY_SECONDS,
    REQUESTS_TOTAL,
    TOKENS_TOTAL,
)

logger = get_logger(__name__)
F = TypeVar("F", bound=Callable[..., Any])


def configure_langsmith() -> bool:
    """Configure LangSmith tracing mode.

    When OTel -> LangSmith OTLP export is active, native LANGCHAIN_TRACING_V2 is
    kept disabled to avoid duplicate disconnected traces per request.
    """
    settings = get_settings()
    if settings.langchain_api_key and settings.otel_export_to_langsmith:
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        logger.info(
            "LangSmith receiving unified OpenTelemetry OTLP traces",
            extra={"extra_fields": {"project": settings.langchain_project}},
        )
        return True

    if settings.langchain_api_key and settings.langchain_tracing_v2:
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_API_KEY"] = settings.langchain_api_key
        os.environ["LANGCHAIN_PROJECT"] = settings.langchain_project
        os.environ["LANGCHAIN_ENDPOINT"] = settings.langchain_endpoint
        logger.info(
            "LangSmith native tracing enabled",
            extra={"extra_fields": {"project": settings.langchain_project}},
        )
        return True

    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    logger.info("LangSmith API key not set; LangSmith remote tracing disabled")
    return False


def langsmith_traceable(name: str, run_type: str = "chain") -> Callable[[F], F]:
    """Decorator that wraps a function with langsmith.traceable when native tracing is active."""

    def decorator(func: F) -> F:
        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            settings = get_settings()
            if (
                settings.langchain_api_key
                and settings.langchain_tracing_v2
                and not settings.otel_export_to_langsmith
            ):
                try:
                    from langsmith import traceable

                    traced_fn = traceable(name=name, run_type=run_type)(func)
                    return traced_fn(*args, **kwargs)
                except Exception as exc:
                    logger.warning(
                        "LangSmith traceable fallback to direct call",
                        extra={"extra_fields": {"error": str(exc)}},
                    )
            return func(*args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorator


def _extract_text(payload: Any) -> str | None:
    if payload is None:
        return None
    if isinstance(payload, str):
        return payload
    if isinstance(payload, dict):
        for key in ("question", "query", "input", "answer", "output", "text", "content"):
            if key in payload and payload[key]:
                return str(payload[key])
        return json.dumps(payload, default=str)[:1000]
    return str(payload)[:1000]


def _extract_retriever_details(child_runs: list[Any]) -> tuple[float, list[str], list[float]]:
    """Extract retrieval latency, doc IDs, and similarity scores from LangSmith retriever spans."""
    ret_ms = 0.0
    doc_ids: list[str] = []
    scores: list[float] = []

    for child in child_runs:
        if getattr(child, "run_type", None) != "retriever":
            continue
        if getattr(child, "start_time", None) and getattr(child, "end_time", None):
            ret_ms += max(0.0, (child.end_time - child.start_time).total_seconds() * 1000.0)
        outputs = getattr(child, "outputs", None) or {}
        docs = outputs.get("documents", []) if isinstance(outputs, dict) else []
        for idx, doc in enumerate(docs):
            if isinstance(doc, dict):
                meta = doc.get("metadata") or {}
                doc_id = str(doc.get("id") or meta.get("id") or meta.get("source") or f"doc_{idx}")
                doc_ids.append(doc_id)
                score = doc.get("score") if doc.get("score") is not None else meta.get("score")
                if score is not None:
                    scores.append(round(float(score), 4))
    return round(ret_ms, 2), doc_ids, scores


def _extract_llm_latency(child_runs: list[Any]) -> float:
    """Sum LLM child span latencies in milliseconds."""
    llm_ms = 0.0
    for child in child_runs:
        if getattr(child, "run_type", None) != "llm":
            continue
        if getattr(child, "start_time", None) and getattr(child, "end_time", None):
            llm_ms += max(0.0, (child.end_time - child.start_time).total_seconds() * 1000.0)
    return round(llm_ms, 2)


def sync_runs_from_langsmith(
    *,
    db: Session,
    project_name: str,
    api_key: str | None = None,
    endpoint: str | None = None,
    limit: int = 25,
    client: Any = None,
) -> dict[str, Any]:
    """Pull recent root runs + child retriever/LLM spans from LangSmith into SentinelAI."""
    settings = get_settings()
    effective_key = (api_key or settings.langchain_api_key).strip()
    effective_endpoint = (endpoint or settings.langchain_endpoint).strip()

    if client is None:
        if not effective_key:
            raise ValueError("LangSmith API key is required to sync runs.")
        from langsmith import Client

        client = Client(api_key=effective_key, api_url=effective_endpoint)

    runs = list(client.list_runs(project_name=project_name, is_root=True, limit=min(limit, 100)))

    ingested = 0
    skipped = 0
    for run in runs:
        req_id = f"ls-{run.id}"
        exists = db.scalar(select(RequestTelemetry.id).where(RequestTelemetry.request_id == req_id))
        if exists:
            skipped += 1
            continue

        total_ms = 0.0
        if getattr(run, "start_time", None) and getattr(run, "end_time", None):
            total_ms = max(0.0, round((run.end_time - run.start_time).total_seconds() * 1000.0, 2))

        trace_id = str(getattr(run, "trace_id", "") or run.id)
        child_runs: list[Any] = []
        try:
            child_runs = list(
                client.list_runs(project_name=project_name, trace_id=trace_id, is_root=False, limit=25)
            )
        except Exception:
            child_runs = []

        ret_ms, doc_ids, scores = _extract_retriever_details(child_runs)
        llm_ms = _extract_llm_latency(child_runs)
        if llm_ms == 0.0 and total_ms > 0.0:
            llm_ms = round(max(0.0, total_ms - ret_ms), 2)
        avg_score = round(sum(scores) / len(scores), 4) if scores else 0.0

        in_tokens = int(getattr(run, "prompt_tokens", 0) or 0)
        out_tokens = int(getattr(run, "completion_tokens", 0) or 0)
        err = getattr(run, "error", None)
        status = "error" if err else "success"
        endpoint_label = f"/langsmith/{project_name}"

        REQUEST_LATENCY_SECONDS.labels(endpoint=endpoint_label, status=status).observe(total_ms / 1000.0)
        REQUESTS_TOTAL.labels(endpoint=endpoint_label, status=status).inc()
        TOKENS_TOTAL.labels(direction="input", model="langsmith-sync").inc(in_tokens)
        TOKENS_TOTAL.labels(direction="output", model="langsmith-sync").inc(out_tokens)
        if status != "success":
            ERRORS_TOTAL.labels(endpoint=endpoint_label, error_type="LangSmithRunError").inc()

        db.add(
            RequestTelemetry(
                request_id=req_id,
                trace_id=trace_id,
                endpoint=endpoint_label,
                query_text=_extract_text(getattr(run, "inputs", None)),
                response_text=_extract_text(getattr(run, "outputs", None)),
                status=status,
                error_type="LangSmithRunError" if err else None,
                error_message=str(err) if err else None,
                total_latency_ms=total_ms,
                retrieval_latency_ms=ret_ms,
                llm_latency_ms=llm_ms,
                input_tokens=in_tokens,
                output_tokens=out_tokens,
                total_tokens=in_tokens + out_tokens,
                retrieved_doc_ids=doc_ids,
                retrieval_scores=scores,
                avg_retrieval_score=avg_score,
                llm_model="langsmith-sync",
                embedding_model="langsmith-sync",
            )
        )
        ingested += 1

    db.commit()
    return {
        "project_name": project_name,
        "fetched": len(runs),
        "ingested": ingested,
        "skipped_duplicates": skipped,
    }
