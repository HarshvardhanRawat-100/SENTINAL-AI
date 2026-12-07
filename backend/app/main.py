import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

from app.api.routes_anomalies import router as anomalies_router
from app.api.routes_evaluations import router as evaluations_router
from app.api.routes_investigations import router as investigations_router
from app.api.routes_monitoring import router as monitoring_router
from app.api.routes_rag import router as rag_router
from app.api.routes_remediations import router as remediations_router
from app.api.routes_simulations import router as simulations_router
from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger, request_id_ctx
from app.db.session import check_db_health, init_db
from app.monitoring_worker import get_monitoring_worker
from app.observability.langsmith_client import configure_langsmith
from app.observability.metrics import render_metrics
from app.observability.tracing import init_tracing

settings = get_settings()
configure_logging(settings.log_level)
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize database, OpenTelemetry, and LangSmith on startup."""
    init_tracing(
        service_name=settings.otel_service_name,
        console_export=settings.otel_console_export,
        otlp_endpoint=settings.otel_exporter_otlp_endpoint,
        export_to_langsmith=settings.otel_export_to_langsmith,
        langsmith_api_key=settings.langchain_api_key,
        langsmith_project=settings.langchain_project,
        langsmith_endpoint=settings.langchain_endpoint,
    )
    configure_langsmith()
    init_db()
    worker = get_monitoring_worker()
    worker.start()
    logger.info("SentinelAI backend started", extra={"extra_fields": {"env": settings.app_env}})
    yield
    await worker.stop()
    logger.info("SentinelAI backend shutting down")


app = FastAPI(
    title="SentinelAI",
    description="Autonomous Investigation and Reliability Platform for Production AI Systems",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    """Attach a unique request ID to contextvars and response headers."""
    req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    token = request_id_ctx.set(req_id)
    try:
        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        return response
    finally:
        request_id_ctx.reset(token)


FastAPIInstrumentor.instrument_app(app)

app.include_router(rag_router)
app.include_router(monitoring_router)
app.include_router(anomalies_router)
app.include_router(evaluations_router)
app.include_router(investigations_router)
app.include_router(remediations_router)
app.include_router(simulations_router)


@app.get("/health")
def health_check():
    """Health check endpoint verifying API and PostgreSQL status."""
    db_ok = check_db_health()
    return {
        "status": "ok" if db_ok else "degraded",
        "service": settings.app_name,
        "database": "connected" if db_ok else "unreachable",
    }


@app.get("/metrics")
def prometheus_metrics():
    """Prometheus scrape endpoint."""
    payload, content_type = render_metrics()
    return Response(content=payload, media_type=content_type)
