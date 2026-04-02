from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = BACKEND_DIR.parent
DEFAULT_LEGAL_WEB_ALLOWED_DOMAINS = (
    "egypt.gov.eg",
    "emj-eg.com",
    "esc.gov.eg",
    "hccourt.gov.eg",
    "lawegypt.net",
    "manshurat.org",
    "lawerlaws.com",
    "sajplus.com",
    "qanony.app",
    "moohamy.com",
    "estisharti.com",
    "guides.loc.gov",
    "egyptjustice.com",
    "egyptlaws.com",
    "nyulawglobal.org",
)


class Settings(BaseSettings):
    """Application settings loaded from `backend/.env`."""

    model_config = SettingsConfigDict(env_file=str(BACKEND_DIR / ".env"), extra="ignore")

    app_name: str = "Egyptian Legal Advisor"
    app_env: str = "development"
    database_url: str = "postgresql+psycopg2://postgres:postgres@127.0.0.1:5433/legal_advisor"
    cors_origins: str = "http://localhost:5173"
    frontend_dist: str | None = None
    upload_dir: str = "backend/uploads"
    max_upload_mb: int = 25
    embedding_dim: int = 1024

    default_provider: str = "gemini"
    default_embedding_provider: str = "gemini"
    default_vision_provider: str = "gemini"
    default_retrieval_mode: str = "hybrid"
    default_chat_model: str | None = None
    default_embedding_model: str | None = None
    default_vision_model: str | None = None

    mistral_api_key: str | None = None
    mistral_api_url: str = "https://api.mistral.ai/v1"
    mistral_chat_model: str | None = None
    mistral_embedding_model: str | None = None
    mistral_vision_model: str | None = None

    gemini_api_key: str | None = None
    gemini_api_url: str = "https://generativelanguage.googleapis.com/v1beta"
    gemini_chat_model: str | None = None
    gemini_embedding_model: str | None = None
    gemini_vision_model: str | None = None

    openai_compatible_api_key: str | None = None
    openai_compatible_api_url: str | None = None
    openai_compatible_chat_model: str | None = None
    openai_compatible_embedding_model: str | None = None

    search_backends: str = "serper|bing|duckduckgo"
    serper_api_key: str | None = None
    serper_api_url: str = "https://google.serper.dev/search"
    bing_api_key: str | None = None
    bing_api_url: str = "https://api.bing.microsoft.com/v7.0/search"
    duckduckgo_api_url: str = "https://html.duckduckgo.com/html/"
    search_timeout_seconds: float = 20.0
    search_max_results: int = 5
    local_top_k: int = 6
    web_top_k: int = 3
    legal_web_allowed_domains: str = Field(
        default=",".join(DEFAULT_LEGAL_WEB_ALLOWED_DOMAINS)
    )
    vision_native_text_threshold: int = 120
    vision_max_pages: int = 20
    chunk_size: int = 1200
    chunk_overlap: int = 160
    web_cache_ttl_hours: int = 24

    @property
    def upload_path(self) -> Path:
        """Return the absolute upload directory path."""
        path = Path(self.upload_dir)
        if not path.is_absolute():
            path = REPO_ROOT / path
        return path.resolve()

    @property
    def allowed_domains(self) -> list[str]:
        """Return normalized legal source domains allowed for web retrieval."""
        return [
            item.strip().lower()
            for item in self.legal_web_allowed_domains.split(",")
            if item.strip()
        ]

    @property
    def cors_origin_list(self) -> list[str]:
        """Return configured CORS origins as a normalized list."""
        return [item.strip() for item in self.cors_origins.split(",") if item.strip()]


@lru_cache
def get_settings() -> Settings:
    """Return the cached application settings instance."""
    return Settings()
