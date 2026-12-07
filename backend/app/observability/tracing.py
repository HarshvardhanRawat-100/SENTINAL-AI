from collections import deque
from typing import Any
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)

from app.core.logging import get_logger

logger = get_logger(__name__)


class RingBufferSpanExporter(SpanExporter):
    """Keeps the most recent N spans in memory for local diagnostics and tests."""

    def __init__(self, maxlen: int = 500) -> None:
        self._spans: deque[dict[str, Any]] = deque(maxlen=maxlen)

    def export(self, spans: list[ReadableSpan]) -> SpanExportResult:
        for span in spans:
            ctx = span.get_span_context()
            self._spans.append(
                {
                    "name": span.name,
                    "trace_id": format(ctx.trace_id, "032x") if ctx else None,
                    "span_id": format(ctx.span_id, "016x") if ctx else None,
                    "parent_span_id": (
                        format(span.parent.span_id, "016x") if span.parent else None
                    ),
                    "attributes": dict(span.attributes) if span.attributes else {},
                    "status": span.status.status_code.name,
                    "start_time_ns": span.start_time,
                    "end_time_ns": span.end_time,
                }
            )
        return SpanExportResult.SUCCESS

    def get_recent_spans(self, limit: int = 50) -> list[dict[str, Any]]:
        items = list(self._spans)
        return items[-limit:]

    def clear(self) -> None:
        self._spans.clear()


_ring_exporter = RingBufferSpanExporter()
_initialized = False


def init_tracing(
    service_name: str,
    console_export: bool = False,
    otlp_endpoint: str = "",
    export_to_langsmith: bool = True,
    langsmith_api_key: str = "",
    langsmith_project: str = "SentinelAI",
    langsmith_endpoint: str = "https://api.smith.langchain.com",
) -> TracerProvider:
    """Initialize OpenTelemetry TracerProvider with local ring buffer and optional OTLP/LangSmith export."""
    global _initialized
    if _initialized:
        provider = trace.get_tracer_provider()
        if isinstance(provider, TracerProvider):
            return provider

    resource = Resource(attributes={"service.name": service_name})
    provider = TracerProvider(resource=resource)
    provider.add_span_processor(SimpleSpanProcessor(_ring_exporter))

    if console_export:
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))

    if export_to_langsmith and langsmith_api_key:
        ls_otlp_url = f"{langsmith_endpoint.rstrip('/')}/otel/v1/traces"
        ls_exporter = OTLPSpanExporter(
            endpoint=ls_otlp_url,
            headers={
                "x-api-key": langsmith_api_key,
                "Langsmith-Project": langsmith_project,
            },
        )
        provider.add_span_processor(BatchSpanProcessor(ls_exporter))
        logger.info(
            "OpenTelemetry OTLP export to LangSmith enabled",
            extra={"extra_fields": {"endpoint": ls_otlp_url, "project": langsmith_project}},
        )
    elif otlp_endpoint:
        otlp_exporter = OTLPSpanExporter(endpoint=otlp_endpoint)
        provider.add_span_processor(BatchSpanProcessor(otlp_exporter))
        logger.info(
            "OpenTelemetry OTLP export enabled",
            extra={"extra_fields": {"endpoint": otlp_endpoint}},
        )

    trace.set_tracer_provider(provider)
    _initialized = True
    return provider


def get_tracer(name: str = "sentinel.rag") -> trace.Tracer:
    """Return an OpenTelemetry tracer."""
    return trace.get_tracer(name)


def get_current_trace_id_hex() -> str | None:
    """Return the active OpenTelemetry trace_id as a 32-char hex string, if valid."""
    span = trace.get_current_span()
    ctx = span.get_span_context()
    if ctx and ctx.is_valid:
        return format(ctx.trace_id, "032x")
    return None


def get_recent_spans(limit: int = 50) -> list[dict[str, Any]]:
    """Return recently recorded OpenTelemetry spans from the in-memory ring buffer."""
    return _ring_exporter.get_recent_spans(limit=limit)
