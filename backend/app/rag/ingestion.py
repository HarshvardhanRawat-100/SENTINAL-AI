from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy.orm import Session

from app.core.logging import get_logger, request_id_ctx
from app.db.models import IngestionRecord
from app.rag.embeddings import EmbeddingProvider, get_embedding_provider
from app.rag.vectorstore import ChromaVectorStore

logger = get_logger(__name__)


def ingest_document(
    *,
    source_name: str,
    content: str,
    db: Session,
    vectorstore: ChromaVectorStore,
    embedding_provider: EmbeddingProvider | None = None,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> dict:
    """Split a document into chunks, embed them, and store in Chroma + PostgreSQL."""
    embedder = embedding_provider or get_embedding_provider()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = [c.strip() for c in splitter.split_text(content) if c.strip()]
    if not chunks:
        return {"source_name": source_name, "chunk_count": 0, "doc_ids": []}

    embeddings = embedder.embed_documents(chunks)
    doc_ids = [f"{source_name}::chunk_{idx}" for idx in range(len(chunks))]
    metadatas = [
        {"source": source_name, "chunk_index": idx}
        for idx in range(len(chunks))
    ]

    vectorstore.upsert_chunks(
        ids=doc_ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    record = IngestionRecord(
        request_id=request_id_ctx.get(),
        source_name=source_name,
        chunk_count=len(chunks),
        embedding_model=embedder.model_name,
    )
    db.add(record)
    db.commit()

    logger.info(
        "Document ingested",
        extra={
            "extra_fields": {
                "source_name": source_name,
                "chunk_count": len(chunks),
                "embedding_model": embedder.model_name,
            }
        },
    )
    return {
        "source_name": source_name,
        "chunk_count": len(chunks),
        "doc_ids": doc_ids,
        "embedding_model": embedder.model_name,
    }
