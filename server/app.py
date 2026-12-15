"""FastAPI app: serves the browser client and the /ws endpoint."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .config import ROOT, Settings
from .core.session import SessionManager
from .transport.ws import router as ws_router

CLIENT_DIR = ROOT / "client"


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    settings.ensure_token()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.sessions = SessionManager(settings)
        app.state.sessions.start()
        try:
            yield
        finally:
            await app.state.sessions.shutdown()

    app = FastAPI(title="voice-agent", docs_url=None, redoc_url=None, lifespan=lifespan)
    app.state.settings = settings
    app.include_router(ws_router)
    app.mount("/static", StaticFiles(directory=CLIENT_DIR), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        # no-cache so a reload always picks up client changes during development
        return FileResponse(CLIENT_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/healthz")
    async def healthz() -> dict:
        return {"ok": True}

    return app
