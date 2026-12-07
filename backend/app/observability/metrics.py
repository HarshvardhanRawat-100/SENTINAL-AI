from prometheus_client import Counter, Histogram, Gauge, CONTENT_TYPE_LATEST, generate_latest

# Consistent metric names, labels, and units (seconds for latency, tokens for token counts)
REQUEST_LATENCY_SECONDS = Histogram(
    "sentinel_request_latency_seconds",
    "Total RAG API request latency in seconds",
    labelnames=["endpoint", "status"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0),
)

RETRIEVAL_LATENCY_SECONDS = Histogram(
    "sentinel_retrieval_latency_seconds",
    "Vector store retrieval latency in seconds",
    labelnames=["collection"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
)

LLM_LATENCY_SECONDS = Histogram(
    "sentinel_llm_latency_seconds",
    "LLM generation latency in seconds",
    labelnames=["model"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0),
)

REQUESTS_TOTAL = Counter(
    "sentinel_requests_total",
    "Total number of RAG API requests",
    labelnames=["endpoint", "status"],
)

ERRORS_TOTAL = Counter(
    "sentinel_errors_total",
    "Total number of RAG API errors",
    labelnames=["endpoint", "error_type"],
)

TOKENS_TOTAL = Counter(
    "sentinel_tokens_total",
    "Total token consumption by direction and model",
    labelnames=["direction", "model"],
)

RETRIEVAL_SCORE = Histogram(
    "sentinel_retrieval_score",
    "Similarity scores of retrieved documents (0 to 1, higher is better)",
    labelnames=["collection"],
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)

LATEST_AVG_RETRIEVAL_SCORE = Gauge(
    "sentinel_latest_avg_retrieval_score",
    "Most recent average retrieval score for a query",
    labelnames=["collection"],
)


def render_metrics() -> tuple[bytes, str]:
    """Render Prometheus metrics payload and content type."""
    return generate_latest(), CONTENT_TYPE_LATEST
