from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.db.models import RequestTelemetry
from app.db.session import get_db
from app.observability.tracing import get_recent_spans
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
