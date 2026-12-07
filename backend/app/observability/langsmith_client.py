import os
from functools import wraps
from typing import Any, Callable, TypeVar

from app.core.config import get_settings
from app.core.logging import get_logger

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
