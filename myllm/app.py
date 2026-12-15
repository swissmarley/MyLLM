"""FastAPI application factory."""

from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .api import admin, openai
from .backends.base import BackendError
from .config import Settings
from .platform import Platform
from .services import maintenance, system
from .services.jobs import JobRunner

WEB_DIR = Path(__file__).resolve().parent / "web"
log = logging.getLogger("myllm")


def create_app(settings: Settings | None = None, ollama_transport=None, service_transport=None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        platform = Platform.create(settings, ollama_transport=ollama_transport, service_transport=service_transport)
        runner = JobRunner(platform)
        app.state.platform = platform
        app.state.settings = settings
        app.state.db = platform.db
        app.state.runner = runner
        # after a restore / move: fix stored paths, then put missing models back into Ollama (in the background)
        app.state.maintenance = {"repaired_paths": maintenance.repair_paths(platform), "ollama_resync": None}

        async def resync() -> None:
            app.state.maintenance["ollama_resync"] = {"running": True}
            app.state.maintenance["ollama_resync"] = await maintenance.resync_on_startup(platform)

        await runner.start()
        probe = asyncio.create_task(system.training_environment(settings.python_executable))
        resync_task = asyncio.create_task(resync())
        log.info("MyLLM %s ready - data dir %s", __version__, settings.data_dir)
        if (settings.data_dir / "admin_token").exists() and not os.environ.get("MYLLM_ADMIN_TOKEN"):
            log.info("Admin token: run 'myllm token' or read %s", settings.data_dir / "admin_token")
        try:
            yield
        finally:
            probe.cancel()
            resync_task.cancel()
            await runner.stop()
            await platform.close()

    app = FastAPI(
        title="MyLLM",
        version=__version__,
        description="Self-hosted platform to develop, fine-tune, evaluate, deploy and serve your own LLMs.",
        lifespan=lifespan,
    )
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_methods=["*"],
            allow_headers=["*"],
            expose_headers=["X-MyLLM-Interaction-Id", "X-MyLLM-Model-Version"],
        )

    @app.exception_handler(BackendError)
    async def backend_error(request: Request, exc: BackendError):
        if request.url.path.startswith("/v1/"):
            return JSONResponse(status_code=exc.status,
                                content={"error": {"message": str(exc), "type": "invalid_request_error",
                                                   "code": exc.status}})
        return JSONResponse(status_code=exc.status, content={"detail": str(exc)})

    @app.get("/healthz", tags=["Health"])
    async def healthz():
        return {"ok": True, "version": __version__}

    app.include_router(openai.router)
    app.include_router(admin.router)
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
    return app
