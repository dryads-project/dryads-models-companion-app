from types import TracebackType

import httpx
import pytest

from dryads.api import health
from dryads.api.app import create_app
from dryads.core.config import get_settings


@pytest.fixture(autouse=True)
def _fresh_settings() -> None:
    """Health now reflects env-derived settings; rebuild them per test."""
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


class _FakeConnection:
    def __init__(self, fail: bool) -> None:
        self._fail = fail

    async def __aenter__(self) -> "_FakeConnection":
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        return None

    async def execute(self, statement: object) -> None:
        if self._fail:
            raise RuntimeError("database unreachable")


class _FakeEngine:
    def __init__(self, fail: bool) -> None:
        self._fail = fail

    def connect(self) -> _FakeConnection:
        return _FakeConnection(self._fail)


async def _get(monkeypatch: pytest.MonkeyPatch, fail: bool) -> httpx.Response:
    monkeypatch.setattr(health, "get_engine", lambda: _FakeEngine(fail))
    transport = httpx.ASGITransport(app=create_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.get("/api/health")


async def test_health_ok_when_database_up(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DRYADS_BASEMAP_URL", raising=False)
    response = await _get(monkeypatch, fail=False)
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "database": "up",
        "auth": "open",
        "basemap_url": "",
    }


async def test_health_503_when_database_down(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DRYADS_BASEMAP_URL", raising=False)
    response = await _get(monkeypatch, fail=True)
    assert response.status_code == 503
    assert response.json() == {
        "status": "degraded",
        "database": "down",
        "auth": "open",
        "basemap_url": "",
    }


async def test_health_reports_configured_basemap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRYADS_BASEMAP_URL", "https://tiles.example/{z}/{x}/{y}.png")
    get_settings.cache_clear()
    response = await _get(monkeypatch, fail=False)
    assert response.json()["basemap_url"] == "https://tiles.example/{z}/{x}/{y}.png"
