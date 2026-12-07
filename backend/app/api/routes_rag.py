import uuid

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.db.models import RequestTelemetry
from app.db.session import get_db
from app.observability.langsmith_client import sync_runs_from_langsmith
from app.observability.metrics import (
    ERRORS_TOTAL,
    LATEST_AVG_RETRIEVAL_SCORE,
    LLM_LATENCY_SECONDS,
    REQUEST_LATENCY_SECONDS,
    REQUESTS_TOTAL,
    RETRIEVAL_LATENCY_SECONDS,
    RETRIEVAL_SCORE,
    TOKENS_TOTAL,
)
from app.observability.tracing import get_current_trace_id_hex, get_recent_spans, get_tracer
from app.rag.embeddings import EmbeddingProvider, get_embedding_provider
from app.rag.ingestion import ingest_document
from app.rag.pipeline import RAGPipeline
from app.rag.vectorstore import ChromaVectorStore

router = APIRouter(prefix="/api/v1", tags=["rag"])


class IngestRequest(BaseModel):
    source_name: str = Field(..., min_length=1, max_length=256)
    content: str = Field(..., min_length=1)
    chunk_size: int = Field(default=500, ge=100, le=4000)
    chunk_overlap: int = Field(default=80, ge=0, le=500)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=4, ge=1, le=20)


class ExternalTelemetryRequest(BaseModel):
    request_id: str | None = None
    trace_id: str | None = None
    endpoint: str = "/external/rag/query"
    query_text: str | None = None
    response_text: str | None = None
    status: str = Field(default="success", pattern="^(success|error)$")
    error_type: str | None = None
    error_message: str | None = None
    total_latency_ms: float = Field(..., ge=0.0)
    retrieval_latency_ms: float = Field(default=0.0, ge=0.0)
    llm_latency_ms: float = Field(default=0.0, ge=0.0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    retrieved_doc_ids: list[str] = Field(default_factory=list)
    retrieval_scores: list[float] = Field(default_factory=list)
    avg_retrieval_score: float | None = Field(default=None, ge=0.0, le=1.0)
    llm_model: str = "external-llm"
    embedding_model: str = "external-embedding"


class LangSmithSyncRequest(BaseModel):
    project_name: str = Field(..., min_length=1)
    api_key: str | None = None
    limit: int = Field(default=25, ge=1, le=100)


def get_vectorstore() -> ChromaVectorStore:
    """Return default Chroma vector store."""
    return ChromaVectorStore()


def get_rag_pipeline(
    vectorstore: ChromaVectorStore = Depends(get_vectorstore),
) -> RAGPipeline:
    """Return RAG pipeline instance."""
    return RAGPipeline(vectorstore=vectorstore)


@router.post("/ingest")
def ingest_endpoint(
    payload: IngestRequest,
    db: Session = Depends(get_db),
    vectorstore: ChromaVectorStore = Depends(get_vectorstore),
    embedding_provider: EmbeddingProvider = Depends(get_embedding_provider),
):
    """Ingest and index a document into Chroma."""
    return ingest_document(
        source_name=payload.source_name,
        content=payload.content,
        db=db,
        vectorstore=vectorstore,
        embedding_provider=embedding_provider,
        chunk_size=payload.chunk_size,
        chunk_overlap=payload.chunk_overlap,
    )


@router.post("/query")
def query_endpoint(
    payload: QueryRequest,
    db: Session = Depends(get_db),
    pipeline: RAGPipeline = Depends(get_rag_pipeline),
):
    """Run an observable RAG query."""
    try:
        return pipeline.run(query=payload.query, top_k=payload.top_k, db=db)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/telemetry/ingest")
def ingest_external_telemetry(
    payload: ExternalTelemetryRequest,
    db: Session = Depends(get_db),
):
    """Ingest per-request telemetry from any external RAG application (no OTel/Prometheus needed)."""
    req_id = payload.request_id or f"ext-{uuid.uuid4().hex[:12]}"
    avg_score = (
        payload.avg_retrieval_score
        if payload.avg_retrieval_score is not None
        else (
            round(sum(payload.retrieval_scores) / len(payload.retrieval_scores), 4)
            if payload.retrieval_scores
            else 0.0
        )
    )

    tracer = get_tracer("sentinel.external")
    with tracer.start_as_current_span("external.rag.ingest") as span:
        trace_id = payload.trace_id or get_current_trace_id_hex()
        span.set_attribute("sentinel.request_id", req_id)
        span.set_attribute("rag.endpoint", payload.endpoint)
        span.set_attribute("rag.avg_retrieval_score", avg_score)
        span.set_attribute("llm.model", payload.llm_model)

        REQUEST_LATENCY_SECONDS.labels(endpoint=payload.endpoint, status=payload.status).observe(
            payload.total_latency_ms / 1000.0
        )
        RETRIEVAL_LATENCY_SECONDS.labels(collection="external").observe(
            payload.retrieval_latency_ms / 1000.0
        )
        LLM_LATENCY_SECONDS.labels(model=payload.llm_model).observe(
            payload.llm_latency_ms / 1000.0
        )
        REQUESTS_TOTAL.labels(endpoint=payload.endpoint, status=payload.status).inc()
        TOKENS_TOTAL.labels(direction="input", model=payload.llm_model).inc(payload.input_tokens)
        TOKENS_TOTAL.labels(direction="output", model=payload.llm_model).inc(payload.output_tokens)
        for s in payload.retrieval_scores:
            RETRIEVAL_SCORE.labels(collection="external").observe(s)
        LATEST_AVG_RETRIEVAL_SCORE.labels(collection="external").set(avg_score)
        if payload.status != "success":
            ERRORS_TOTAL.labels(
                endpoint=payload.endpoint,
                error_type=payload.error_type or "ExternalError",
            ).inc()

    row = RequestTelemetry(
        request_id=req_id,
        trace_id=trace_id,
        endpoint=payload.endpoint,
        query_text=payload.query_text,
        response_text=payload.response_text,
        status=payload.status,
        error_type=payload.error_type,
        error_message=payload.error_message,
        total_latency_ms=payload.total_latency_ms,
        retrieval_latency_ms=payload.retrieval_latency_ms,
        llm_latency_ms=payload.llm_latency_ms,
        input_tokens=payload.input_tokens,
        output_tokens=payload.output_tokens,
        total_tokens=payload.input_tokens + payload.output_tokens,
        retrieved_doc_ids=payload.retrieved_doc_ids,
        retrieval_scores=payload.retrieval_scores,
        avg_retrieval_score=avg_score,
        llm_model=payload.llm_model,
        embedding_model=payload.embedding_model,
    )
    db.add(row)
    db.commit()

    return {
        "status": "ingested",
        "request_id": req_id,
        "trace_id": trace_id,
        "avg_retrieval_score": avg_score,
    }


@router.post("/telemetry/sync-langsmith")
def sync_langsmith_telemetry(
    payload: LangSmithSyncRequest,
    db: Session = Depends(get_db),
):
    """Pull recent root runs from an external LangSmith project into SentinelAI."""
    try:
        return sync_runs_from_langsmith(
            db=db,
            project_name=payload.project_name,
            api_key=payload.api_key,
            limit=payload.limit,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LangSmith sync failed: {exc}") from exc


@router.get("/telemetry/recent")
def recent_telemetry(limit: int = 20, db: Session = Depends(get_db)):
    """Return recent request telemetry rows from PostgreSQL."""
    rows = db.scalars(
        select(RequestTelemetry).order_by(desc(RequestTelemetry.created_at)).limit(min(limit, 100))
    ).all()
    return [
        {
            "request_id": r.request_id,
            "trace_id": r.trace_id,
            "endpoint": r.endpoint,
            "status": r.status,
            "total_latency_ms": r.total_latency_ms,
            "retrieval_latency_ms": r.retrieval_latency_ms,
            "llm_latency_ms": r.llm_latency_ms,
            "input_tokens": r.input_tokens,
            "output_tokens": r.output_tokens,
            "retrieved_doc_ids": r.retrieved_doc_ids,
            "avg_retrieval_score": r.avg_retrieval_score,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in rows
    ]


@router.get("/traces/recent")
def recent_traces(limit: int = 20):
    """Return recent OpenTelemetry spans from the in-memory ring buffer."""
    return get_recent_spans(limit=min(limit, 100))
