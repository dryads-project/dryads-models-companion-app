import uuid
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Response
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from dryads.api.jobs import _feature_geojson, query_features
from dryads.core.config import get_settings
from dryads.core.db import get_session
from dryads.models import Job, Simulation, Source
from dryads.models.schemas import SimulationCreate, SimulationOut
from dryads.registry import get_registry
from dryads.tasks import run_simulation_job

router = APIRouter(prefix="/api/simulations", tags=["simulations"])

SessionDep = Annotated[AsyncSession, Depends(get_session)]


def _raster_bounds_wgs84(path: Path) -> tuple[float, float, float, float] | None:
    if not path.is_file():
        return None
    import pyproj
    import rasterio

    with rasterio.open(path) as src:
        b = src.bounds
        if src.crs is not None and src.crs.to_epsg() != 4326:
            transformer = pyproj.Transformer.from_crs(src.crs, "EPSG:4326", always_xy=True)
            xs, ys = transformer.transform([b.left, b.right], [b.bottom, b.top])
            return (min(xs), min(ys), max(xs), max(ys))
        return (float(b.left), float(b.bottom), float(b.right), float(b.top))


def _coverage_bounds() -> list[float] | None:
    settings = get_settings()
    dem = _raster_bounds_wgs84(Path(settings.dem_path))
    landcover = _raster_bounds_wgs84(Path(settings.landcover_path))
    if dem is None or landcover is None:
        return None
    candidate = [
        max(dem[0], landcover[0]),
        max(dem[1], landcover[1]),
        min(dem[2], landcover[2]),
        min(dem[3], landcover[3]),
    ]
    if candidate[0] >= candidate[2] or candidate[1] >= candidate[3]:
        return None
    return candidate


_preview_cache: dict[tuple[str, float, str, float], bytes] = {}


# Literal paths declared before /{simulation_id}.
@router.get("/context")
async def simulation_context() -> dict[str, Any]:
    """Where a simulation can be started: WGS84 bounds covered by BOTH configured rasters."""
    bounds = await run_in_threadpool(_coverage_bounds)
    return {
        "bounds": bounds,  # [west, south, east, north] or null when rasters are missing
        "center": [(bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2] if bounds else None,
    }


@router.get("/preview.png")
async def simulation_preview() -> Response:
    """Hillshaded DEM + landcover render of the coverage area, for the map."""
    from dryads.geo.preview import render_preview_png

    settings = get_settings()
    bounds = await run_in_threadpool(_coverage_bounds)
    if bounds is None:
        raise HTTPException(status_code=404, detail="no simulation rasters configured")
    dem, landcover = Path(settings.dem_path), Path(settings.landcover_path)
    # Rendering warps both rasters; the result only changes when a file does.
    key = (str(dem), dem.stat().st_mtime, str(landcover), landcover.stat().st_mtime)
    png = _preview_cache.get(key)
    if png is None:
        png = await run_in_threadpool(
            render_preview_png, dem, landcover, (bounds[0], bounds[1], bounds[2], bounds[3])
        )
        _preview_cache.clear()
        _preview_cache[key] = png
    return Response(png, media_type="image/png", headers={"Cache-Control": "max-age=300"})


def _to_out(simulation: Simulation, job: Job) -> SimulationOut:
    return SimulationOut(
        id=simulation.id,
        job_id=job.id,
        model_id=simulation.model_id,
        status=job.status,
        progress=job.progress,
        error=job.error,
        params=simulation.params,
        created_at=simulation.created_at,
    )


@router.post("", status_code=201)
async def create_simulation(payload: SimulationCreate, session: SessionDep) -> SimulationOut:
    model = get_registry().get(payload.model_id)
    if model is None:
        raise HTTPException(status_code=400, detail=f"model '{payload.model_id}' is not registered")
    if model.manifest.task != "simulate" or model.manifest.simulation is None:
        raise HTTPException(
            status_code=400, detail=f"model '{payload.model_id}' is not a simulation model"
        )

    params = payload.model_dump(mode="json")
    source = Source(kind="simulation", uri=f"simulation:{payload.model_id}")
    session.add(source)
    await session.flush()
    job = Job(model_id=payload.model_id, source_id=source.id, params=params)
    session.add(job)
    await session.flush()
    simulation = Simulation(job_id=job.id, model_id=payload.model_id, params=params)
    session.add(simulation)
    await session.commit()
    await session.refresh(simulation)
    await session.refresh(job)

    run_simulation_job.send(str(job.id))
    return _to_out(simulation, job)


async def _get_simulation_or_404(
    session: AsyncSession, simulation_id: uuid.UUID
) -> tuple[Simulation, Job]:
    simulation = await session.get(Simulation, simulation_id)
    if simulation is None:
        raise HTTPException(status_code=404, detail=f"simulation {simulation_id} not found")
    job = await session.get(Job, simulation.job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"job for simulation {simulation_id} is gone")
    return simulation, job


@router.get("/{simulation_id}")
async def get_simulation(simulation_id: uuid.UUID, session: SessionDep) -> SimulationOut:
    simulation, job = await _get_simulation_or_404(session, simulation_id)
    return _to_out(simulation, job)


@router.get("/{simulation_id}/isochrones")
async def get_isochrones(simulation_id: uuid.UUID, session: SessionDep) -> dict[str, Any]:
    """GeoJSON FeatureCollection, one feature per timestep (§4.2)."""
    _, job = await _get_simulation_or_404(session, simulation_id)
    rows = await query_features(session, job.id, kind="isochrone")
    return {
        "type": "FeatureCollection",
        "features": [_feature_geojson(row, geom) for row, geom in rows],
    }


@router.get("")
async def list_simulations(session: SessionDep, limit: int = 50) -> list[SimulationOut]:
    stmt = (
        select(Simulation, Job)
        .join(Job, Job.id == Simulation.job_id)
        .order_by(Simulation.created_at.desc())
        .limit(max(1, min(limit, 200)))
    )
    rows = (await session.execute(stmt)).all()
    return [_to_out(simulation, job) for simulation, job in rows]
