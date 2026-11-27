import secrets
from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

from dryads.api.exports import router as exports_router
from dryads.api.health import router as health_router
from dryads.api.jobs import router as jobs_router
from dryads.api.models import router as models_router
from dryads.api.simulations import router as simulations_router
from dryads.api.sources import router as sources_router
from dryads.api.ws import router as ws_router
from dryads.core.config import get_settings
from dryads.core.logging import configure_logging


def create_app() -> FastAPI:
    configure_logging()
    app = FastAPI(title="Dryads Companion App", version="0.1.0")

    @app.middleware("http")
    async def bearer_auth(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        # Optional shared token (§7). Unset = open API (the default).
        # /api/health stays open for Docker healthchecks.
        token = get_settings().api_token
        path = request.url.path
        if token and path.startswith("/api") and path != "/api/health":
            supplied = request.headers.get("authorization", "")
            if not secrets.compare_digest(supplied.encode(), f"Bearer {token}".encode()):
                return JSONResponse(
                    {"detail": "missing or invalid bearer token"}, status_code=401
                )
        return await call_next(request)

    app.include_router(health_router)
    app.include_router(models_router)
    app.include_router(sources_router)
    app.include_router(jobs_router)
    app.include_router(exports_router)
    app.include_router(simulations_router)
    app.include_router(ws_router)
    return app


app = create_app()
