from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb

from app.core.config import get_settings


@dataclass
class RetrievedChunk:
    """A single retrieved document chunk with similarity score."""

    doc_id: str
    content: str
    score: float
    metadata: dict[str, Any]


class ChromaVectorStore:
    """Persistent Chroma vector store wrapper using cosine similarity."""

    def __init__(self, persist_dir: str | None = None, collection_name: str | None = None) -> None:
        settings = get_settings()
        path = persist_dir or settings.chroma_persist_dir
        Path(path).mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name or settings.chroma_collection_name
        self._client = chromadb.PersistentClient(path=path)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_chunks(
        self,
        ids: list[str],
        documents: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict[str, Any]],
    ) -> None:
        """Insert or update document chunks in Chroma."""
        if not ids:
            return
        self._collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    def query(self, query_embedding: list[float], top_k: int = 4) -> list[RetrievedChunk]:
        """Query top-k similar chunks and convert cosine distance to similarity score."""
        count = self._collection.count()
        if count == 0:
            return []

        n_results = min(top_k, count)
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        ids = results.get("ids", [[]])[0]
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]

        chunks: list[RetrievedChunk] = []
        for doc_id, content, meta, dist in zip(ids, docs, metas, dists):
            # Cosine distance in Chroma is in [0, 2]; convert to clamped similarity [0, 1]
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            chunks.append(
                RetrievedChunk(
                    doc_id=doc_id,
                    content=content or "",
                    score=round(similarity, 4),
                    metadata=meta or {},
                )
            )
        return chunks

    def count(self) -> int:
        """Return total number of stored chunks."""
        return self._collection.count()
