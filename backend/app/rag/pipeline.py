import time
from dataclasses import dataclass
from typing import Protocol

from langchain_google_genai import ChatGoogleGenerativeAI
from opentelemetry.trace import Status, StatusCode
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.logging import get_logger, request_id_ctx
from app.db.models import RequestTelemetry
from app.observability.langsmith_client import langsmith_traceable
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
from app.observability.tracing import get_current_trace_id_hex, get_tracer
from app.rag.embeddings import EmbeddingProvider, get_embedding_provider
from app.rag.vectorstore import ChromaVectorStore, RetrievedChunk

logger = get_logger(__name__)
tracer = get_tracer("sentinel.rag.pipeline")


@dataclass
class LLMGenerationResult:
    """Result from an LLM generation call including token usage."""

    answer: str
    input_tokens: int
    output_tokens: int
    model_name: str


class LLMProvider(Protocol):
    """Protocol for LLM generation providers."""

    model_name: str

    def generate(self, query: str, contexts: list[RetrievedChunk]) -> LLMGenerationResult: ...


class GeminiLLMProvider:
    """Google Gemini chat model wrapper."""

    def __init__(self, api_key: str, model: str) -> None:
        self.model_name = model
        self._llm = ChatGoogleGenerativeAI(
            model=model,
            google_api_key=api_key,
            temperature=0.2,
        )

    def generate(self, query: str, contexts: list[RetrievedChunk]) -> LLMGenerationResult:
        context_block = "\n\n".join(
            f"[{c.doc_id} | score={c.score}] {c.content}" for c in contexts
        ) or "No relevant context found."

        prompt = (
            "You are SentinelAI's RAG assistant. Answer the user question using only the provided context. "
            "If the context does not contain the answer, state that clearly.\n\n"
            f"Context:\n{context_block}\n\n"
            f"Question: {query}\nAnswer:"
        )
        response = self._llm.invoke(prompt)
        answer = response.content if isinstance(response.content, str) else str(response.content)

        usage = getattr(response, "usage_metadata", None) or {}
        input_tokens = int(usage.get("input_tokens") or max(1, len(prompt.split()) * 4 // 3))
        output_tokens = int(usage.get("output_tokens") or max(1, len(answer.split()) * 4 // 3))

        return LLMGenerationResult(
            answer=answer,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model_name=self.model_name,
        )


class FallbackLocalLLMProvider:
    """Deterministic fallback responder when GEMINI_API_KEY is not configured."""

    def __init__(self) -> None:
        self.model_name = "local-fallback-test"

    def generate(self, query: str, contexts: list[RetrievedChunk]) -> LLMGenerationResult:
        if contexts:
            snippet = contexts[0].content[:240]
            answer = f"[Fallback Mode - No Gemini API Key] Based on {contexts[0].doc_id}: {snippet}"
        else:
            answer = "[Fallback Mode - No Gemini API Key] No matching documents found in the vector store."
        input_tokens = max(1, len(query.split()) + sum(len(c.content.split()) for c in contexts))
        output_tokens = max(1, len(answer.split()))
        return LLMGenerationResult(
            answer=answer,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model_name=self.model_name,
        )


def get_llm_provider() -> LLMProvider:
    """Return Gemini LLM when configured, otherwise deterministic fallback."""
    settings = get_settings()
    api_key = settings.effective_llm_api_key
    if api_key:
        return GeminiLLMProvider(
            api_key=api_key,
            model=settings.gemini_llm_model,
        )
    logger.warning("Gemini LLM API key not configured; using fallback local LLM responder")
    return FallbackLocalLLMProvider()


class RAGPipeline:
    """Observable RAG pipeline with OpenTelemetry, Prometheus, LangSmith, and PostgreSQL telemetry."""

    def __init__(
        self,
        vectorstore: ChromaVectorStore,
        embedding_provider: EmbeddingProvider | None = None,
        llm_provider: LLMProvider | None = None,
    ) -> None:
        self.vectorstore = vectorstore
        self.embedding_provider = embedding_provider or get_embedding_provider()
        self.llm_provider = llm_provider or get_llm_provider()

    @langsmith_traceable(name="sentinel_rag_retrieve", run_type="retriever")
    def _retrieve(self, query: str, top_k: int) -> tuple[list[RetrievedChunk], float]:
        with tracer.start_as_current_span("rag.retrieve") as span:
            span.set_attribute("rag.top_k", top_k)
            span.set_attribute("rag.collection", self.vectorstore.collection_name)
            start = time.perf_counter()
            with tracer.start_as_current_span("rag.embed") as embed_span:
                embed_span.set_attribute("embedding.model", self.embedding_provider.model_name)
                embed_start = time.perf_counter()
                query_vec = self.embedding_provider.embed_query(query)
                embed_ms = round((time.perf_counter() - embed_start) * 1000.0, 2)
                embed_span.set_attribute("embedding.latency_ms", embed_ms)
                embed_span.set_attribute("embedding.dimensions", len(query_vec))
            chunks = self.vectorstore.query(query_vec, top_k=top_k)
            elapsed_s = time.perf_counter() - start
            elapsed_ms = round(elapsed_s * 1000.0, 2)

            doc_ids = [c.doc_id for c in chunks]
            scores = [c.score for c in chunks]
            avg_score = round(sum(scores) / len(scores), 4) if scores else 0.0

            span.set_attribute("rag.retrieval_latency_ms", elapsed_ms)
            span.set_attribute("rag.retrieved_doc_ids", doc_ids)
            span.set_attribute("rag.avg_retrieval_score", avg_score)

            RETRIEVAL_LATENCY_SECONDS.labels(collection=self.vectorstore.collection_name).observe(elapsed_s)
            for score in scores:
                RETRIEVAL_SCORE.labels(collection=self.vectorstore.collection_name).observe(score)
            LATEST_AVG_RETRIEVAL_SCORE.labels(collection=self.vectorstore.collection_name).set(avg_score)

            return chunks, elapsed_ms

    @langsmith_traceable(name="sentinel_rag_generate", run_type="llm")
    def _generate(self, query: str, chunks: list[RetrievedChunk]) -> tuple[LLMGenerationResult, float]:
        with tracer.start_as_current_span("rag.generate") as span:
            span.set_attribute("llm.model", self.llm_provider.model_name)
            start = time.perf_counter()
            result = self.llm_provider.generate(query, chunks)
            elapsed_s = time.perf_counter() - start
            elapsed_ms = round(elapsed_s * 1000.0, 2)

            span.set_attribute("llm.latency_ms", elapsed_ms)
            span.set_attribute("llm.input_tokens", result.input_tokens)
            span.set_attribute("llm.output_tokens", result.output_tokens)

            LLM_LATENCY_SECONDS.labels(model=result.model_name).observe(elapsed_s)
            TOKENS_TOTAL.labels(direction="input", model=result.model_name).inc(result.input_tokens)
            TOKENS_TOTAL.labels(direction="output", model=result.model_name).inc(result.output_tokens)

            return result, elapsed_ms

    @langsmith_traceable(name="sentinel_rag_pipeline", run_type="chain")
    def run(self, *, query: str, top_k: int, db: Session, endpoint: str = "/api/v1/query") -> dict:
        """Execute full RAG flow and persist telemetry."""
        req_id = request_id_ctx.get()
        total_start = time.perf_counter()
        retrieval_ms = 0.0
        llm_ms = 0.0
        chunks: list[RetrievedChunk] = []
        gen_result: LLMGenerationResult | None = None
        status = "success"
        error_type: str | None = None
        error_message: str | None = None

        with tracer.start_as_current_span("rag.query") as root_span:
            trace_id = get_current_trace_id_hex()
            root_span.set_attribute("sentinel.request_id", req_id)
            root_span.set_attribute("rag.query_length", len(query))

            try:
                chunks, retrieval_ms = self._retrieve(query, top_k=top_k)
                gen_result, llm_ms = self._generate(query, chunks)
            except Exception as exc:
                status = "error"
                error_type = type(exc).__name__
                error_message = str(exc)
                root_span.record_exception(exc)
                root_span.set_status(Status(StatusCode.ERROR, error_message))
                ERRORS_TOTAL.labels(endpoint=endpoint, error_type=error_type).inc()
                logger.error(
                    "RAG pipeline execution failed",
                    extra={"extra_fields": {"error_type": error_type, "error": error_message}},
                )
            finally:
                total_s = time.perf_counter() - total_start
                total_ms = round(total_s * 1000.0, 2)
                REQUEST_LATENCY_SECONDS.labels(endpoint=endpoint, status=status).observe(total_s)
                REQUESTS_TOTAL.labels(endpoint=endpoint, status=status).inc()

                doc_ids = [c.doc_id for c in chunks]
                scores = [c.score for c in chunks]
                avg_score = round(sum(scores) / len(scores), 4) if scores else 0.0
                in_tokens = gen_result.input_tokens if gen_result else 0
                out_tokens = gen_result.output_tokens if gen_result else 0

                telemetry = RequestTelemetry(
                    request_id=req_id,
                    trace_id=trace_id,
                    endpoint=endpoint,
                    query_text=query,
                    response_text=gen_result.answer if gen_result else None,
                    status=status,
                    error_type=error_type,
                    error_message=error_message,
                    total_latency_ms=total_ms,
                    retrieval_latency_ms=retrieval_ms,
                    llm_latency_ms=llm_ms,
                    input_tokens=in_tokens,
                    output_tokens=out_tokens,
                    total_tokens=in_tokens + out_tokens,
                    retrieved_doc_ids=doc_ids,
                    retrieval_scores=scores,
                    avg_retrieval_score=avg_score,
                    llm_model=gen_result.model_name if gen_result else self.llm_provider.model_name,
                    embedding_model=self.embedding_provider.model_name,
                )
                db.add(telemetry)
                db.commit()

                logger.info(
                    "RAG request completed",
                    extra={
                        "extra_fields": {
                            "trace_id": trace_id,
                            "status": status,
                            "total_latency_ms": total_ms,
                            "retrieval_latency_ms": retrieval_ms,
                            "llm_latency_ms": llm_ms,
                            "input_tokens": in_tokens,
                            "output_tokens": out_tokens,
                            "retrieved_doc_ids": doc_ids,
                            "avg_retrieval_score": avg_score,
                        }
                    },
                )

            if status == "error":
                raise RuntimeError(f"RAG execution failed ({error_type}): {error_message}")

            return {
                "request_id": req_id,
                "trace_id": trace_id,
                "answer": gen_result.answer if gen_result else "",
                "retrieved_docs": [
                    {"doc_id": c.doc_id, "score": c.score, "content": c.content}
                    for c in chunks
                ],
                "metrics": {
                    "total_latency_ms": total_ms,
                    "retrieval_latency_ms": retrieval_ms,
                    "llm_latency_ms": llm_ms,
                    "input_tokens": in_tokens,
                    "output_tokens": out_tokens,
                    "avg_retrieval_score": avg_score,
                },
            }
