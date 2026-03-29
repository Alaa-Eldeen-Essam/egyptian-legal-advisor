from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from app.core.config import get_settings
from app.db.database import init_db
from app.routes import chat, conversations, documents


settings = get_settings()
app = FastAPI(title=settings.app_name)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list or ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup() -> None:
    """Prepare local storage and initialize the database schema.

    Returns:
        None
    """
    settings.upload_path.mkdir(parents=True, exist_ok=True)
    init_db()


@app.get("/health")
def health() -> dict[str, str]:
    """Return a simple readiness payload for local health checks.

    Returns:
        dict[str, str]: Minimal status payload used by local smoke tests.
    """
    return {"status": "ok"}


app.include_router(chat.router)
app.include_router(conversations.router)
app.include_router(documents.router)

frontend_dist = (
    Path(settings.frontend_dist).resolve()
    if settings.frontend_dist
    else Path(__file__).resolve().parents[2] / "frontend" / "dist"
)
if frontend_dist.exists():
    app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")
else:
    @app.get("/")
    def root_redirect() -> RedirectResponse:
        """Redirect the root path to the health endpoint in dev mode.

        Returns:
            RedirectResponse: Redirect response pointing to ``/health``.
        """
        return RedirectResponse(url="/health")
