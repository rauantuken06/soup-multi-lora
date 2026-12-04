"""FastAPI application factory and production entry point.

Production: ``uvicorn src.main:app --host 127.0.0.1 --port 8000 --workers 1``
(single process: job state lives in memory).

Tests build their own app with ``create_app(settings, engine=<test fake>)``.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.api.routes import router
from src.core.config import Settings
from src.core.service import Services
from src.engine.factory import build_production_engine
from src.engine.interfaces import TrainingEngine


def create_app(
    settings: Optional[Settings] = None,
    engine: Optional[TrainingEngine] = None,
    *,
    start_workers: bool = True,
) -> FastAPI:
    settings = settings or Settings.from_env()
    engine = engine if engine is not None else build_production_engine(settings)
    services = Services.build(settings, engine)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        services.start(start_workers=start_workers)
        if services.startup_failed and settings.exit_on_startup_failure:
            # Fail the process so run.sh can retry in a fresh one (CUDA errors can be sticky).
            services.stop()
            raise RuntimeError("GPU engine failed to start; exiting (SOUP_EXIT_ON_STARTUP_FAILURE=1)")
        try:
            yield
        finally:
            services.stop()

    app = FastAPI(title="Soup multi-LoRA backend", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.services = services
    app.include_router(router)

    @app.exception_handler(RequestValidationError)
    async def _validation_to_400(request: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [{"loc": [str(p) for p in e.get("loc", ())], "msg": str(e.get("msg", ""))} for e in exc.errors()]
        return JSONResponse(status_code=400, content={"detail": "invalid request", "errors": errors[:50]})

    return app


def _make_production_app() -> FastAPI:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return create_app()


# Imported by uvicorn ("src.main:app"). Construction is cheap; heavy work
# (model loading) happens in the lifespan startup hook.
app = _make_production_app()

__all__ = ["app", "create_app"]
