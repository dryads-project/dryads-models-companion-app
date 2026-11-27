import httpx
import pytest

from dryads.api.app import create_app
from dryads.core.config import get_settings


@pytest.fixture
def token_env(monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("DRYADS_API_TOKEN", "sekrit")
    get_settings.cache_clear()
    yield "sekrit"
    get_settings.cache_clear()


async def test_api_requires_token_when_set(token_env: str) -> None:
    transport = httpx.ASGITransport(app=create_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        assert (await client.get("/api/models")).status_code == 401
        assert (
            await client.get("/api/models", headers={"Authorization": "Bearer wrong"})
        ).status_code == 401
        assert (
            await client.get("/api/models", headers={"Authorization": "Bearer sekrit"})
        ).status_code == 200


async def test_health_stays_open(token_env: str) -> None:
    transport = httpx.ASGITransport(app=create_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/api/health")
        assert response.status_code in (200, 503)  # no 401: docker healthcheck path


async def test_open_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DRYADS_API_TOKEN", raising=False)
    get_settings.cache_clear()
    transport = httpx.ASGITransport(app=create_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        assert (await client.get("/api/models")).status_code == 200
    get_settings.cache_clear()
