"""M7 acceptance plumbing: POST /api/simulations on the demo rasters -> worker
-> multi-step isochrones + COG rasters.

Uses a random-weight checkpoint built from the vendored architecture (strict
state_dict load), so this exercises the full pipeline without the real weights.
"""

import uuid
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest

from dryads.api.app import create_app
from dryads.tasks.simulation import execute_simulation_job

PAYLOAD = {
    "model_id": "sim-hybrid",
    "ignition": {"type": "Point", "coordinates": [23.7, 38.0]},
    "weather": [
        {"hour": 0, "temp_c": 32, "humidity_pct": 28, "wind_speed_kmh": 25, "wind_dir_deg": 270},
        {"hour": 3, "temp_c": 29, "humidity_pct": 40, "wind_speed_kmh": 15, "wind_dir_deg": 300},
    ],
    "duration_hours": 3,
    "timestep_minutes": 60,
}


@pytest.fixture
async def client(db_env: str, sim_env: Path) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=create_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


class TestSimulationContext:
    async def test_context_reports_raster_coverage(self, client: httpx.AsyncClient) -> None:
        context = (await client.get("/api/simulations/context")).json()
        west, south, east, north = context["bounds"]
        # Demo rasters: 220 cells at 0.001° around (38.0 N, 23.7 E) -> ±0.11°.
        assert west == pytest.approx(23.59, abs=0.01)
        assert east == pytest.approx(23.81, abs=0.01)
        assert south == pytest.approx(37.89, abs=0.01)
        assert north == pytest.approx(38.11, abs=0.01)
        assert context["center"][0] == pytest.approx(23.7, abs=0.01)
        assert context["center"][1] == pytest.approx(38.0, abs=0.01)

    async def test_preview_renders_png(self, client: httpx.AsyncClient) -> None:
        response = await client.get("/api/simulations/preview.png")
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/png"
        assert response.content[:8] == b"\x89PNG\r\n\x1a\n"
        assert len(response.content) > 10_000  # a real render, not a stub


class TestSimulationFlow:
    async def test_point_ignition_to_isochrones(self, client: httpx.AsyncClient) -> None:
        created = await client.post("/api/simulations", json=PAYLOAD)
        assert created.status_code == 201, created.text
        simulation = created.json()
        assert simulation["status"] == "queued"

        await execute_simulation_job(uuid.UUID(simulation["job_id"]))

        polled = (await client.get(f"/api/simulations/{simulation['id']}")).json()
        assert polled["status"] == "completed", polled["error"]
        assert polled["progress"] == 1.0

        iso = (await client.get(f"/api/simulations/{simulation['id']}/isochrones")).json()
        assert iso["type"] == "FeatureCollection"
        features = iso["features"]
        # 3 h at 60 min cadence -> steps at 60, 120, 180 minutes.
        minutes = [f["properties"]["attrs"]["minutes_from_ignition"] for f in features]
        assert minutes == [60, 120, 180]
        assert all(f["properties"]["kind"] == "isochrone" for f in features)
        assert all(
            f["properties"]["t"] < f["properties"]["t_end"] for f in features
        )
        geometries = [f["geometry"] for f in features if f["geometry"] is not None]
        assert geometries, "no georeferenced isochrones produced"
        assert geometries[0]["type"] in ("Polygon", "MultiPolygon")

        # Burned area never shrinks (physics is monotonic; fusion only adds).
        areas = [f["properties"]["attrs"]["burned_area_km2"] for f in features]
        assert areas == sorted(areas)
        assert areas[-1] > 0

        # The COGs are the scientific artifact: one raster asset per step.
        assets = (await client.get(f"/api/jobs/{simulation['job_id']}/assets")).json()
        rasters = [a for a in assets if a["kind"] == "raster"]
        assert [a["frame_index"] for a in rasters] == [60, 120, 180]
        assert all(a["content_type"] == "image/tiff" for a in rasters)

    async def test_detect_model_rejected(self, client: httpx.AsyncClient) -> None:
        response = await client.post(
            "/api/simulations", json={**PAYLOAD, "model_id": "toy-detect"}
        )
        assert response.status_code == 400
        assert "not a simulation model" in response.json()["detail"]

    async def test_unknown_model_rejected(self, client: httpx.AsyncClient) -> None:
        response = await client.post("/api/simulations", json={**PAYLOAD, "model_id": "ghost"})
        assert response.status_code == 400
