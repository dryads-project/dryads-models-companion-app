from fastapi import APIRouter, Response, status
from sqlalchemy import text

from dryads.core.config import get_settings
from dryads.core.db import get_engine

router = APIRouter(prefix="/api")


@router.get("/health")
async def health(response: Response) -> dict[str, str]:
    """Liveness and database connectivity. 200 when healthy, 503 when the DB is unreachable.

    ``auth`` reports whether a bearer token is required ("token") or not ("open").
    """
    database = "up"
    try:
        async with get_engine().connect() as conn:
            await conn.execute(text("SELECT 1"))
    except Exception:
        database = "down"
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    settings = get_settings()
    return {
        "status": "ok" if database == "up" else "degraded",
        "database": database,
        "auth": "token" if settings.api_token else "open",
        "basemap_url": settings.basemap_url or "",
    }
