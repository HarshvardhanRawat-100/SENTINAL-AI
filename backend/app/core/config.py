from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT_DIR = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "SentinelAI"
    app_env: str = "development"
    log_level: str = "INFO"

    # PostgreSQL
    database_url: str = "postgresql+psycopg://sentinel:sentinel_pass@localhost:5433/sentinel_ai"

    # Gemini (supports shared GEMINI_API_KEY or separate keys per workload)
    gemini_api_key: str = ""
    gemini_embedding_api_key: str = ""
    gemini_llm_api_key: str = ""
    gemini_llm_model: str = "gemini-2.5-flash"
    gemini_embedding_model: str = "models/text-embedding-004"

    # Chroma
    chroma_persist_dir: str = str(ROOT_DIR / "backend" / "chroma_data")
    chroma_collection_name: str = "sentinel_knowledge_base"

    # LangSmith
    langchain_tracing_v2: bool = True
    langchain_api_key: str = ""
    langchain_project: str = "SentinelAI"
    langchain_endpoint: str = "https://api.smith.langchain.com"

    # OpenTelemetry
    otel_service_name: str = "sentinel-ai-backend"
    otel_exporter_otlp_endpoint: str = ""
    otel_export_to_langsmith: bool = True
    otel_console_export: bool = False

    # Prometheus
    prometheus_url: str = "http://localhost:9090"

    # Background Continuous Monitoring
    auto_monitor_enabled: bool = True
    auto_monitor_interval_seconds: int = 60

    @staticmethod
    def _clean_key(value: str) -> str:
        key = value.strip()
        return "" if not key or key.startswith("your_") else key

    @property
    def effective_embedding_api_key(self) -> str:
        """Return embedding-specific Gemini key, falling back to shared GEMINI_API_KEY."""
        return self._clean_key(self.gemini_embedding_api_key) or self._clean_key(self.gemini_api_key)

    @property
    def effective_llm_api_key(self) -> str:
        """Return LLM-specific Gemini key, falling back to shared GEMINI_API_KEY."""
        return self._clean_key(self.gemini_llm_api_key) or self._clean_key(self.gemini_api_key)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
