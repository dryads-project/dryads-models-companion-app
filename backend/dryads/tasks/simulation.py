"""Simulation job execution: hybrid fire evolution -> COGs + isochrone features.

The COGs are the scientific artifact; the polygons are what the map animates (§5).
"""

import asyncio
import logging
import tempfile
import threading
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import dramatiq
from geoalchemy2 import WKTElement
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from dryads.core.config import get_settings
from dryads.geo.raster import write_mask_cog
from dryads.geo.vectorize import mask_to_polygons_wgs84
from dryads.models.orm import Asset, Feature, Job, Simulation
from dryads.models.schemas import SimulationCreate
from dryads.registry import get_registry
from dryads.runners.simulation.hybrid import CycleFrame, FineGrid, HybridSimulationRunner
from dryads.storage import get_storage

logger = logging.getLogger(__name__)


@dramatiq.actor(max_retries=0, time_limit=2 * 60 * 60 * 1000)
def run_simulation_job(job_id: str) -> None:
    asyncio.run(execute_simulation_job(uuid.UUID(job_id)))


async def execute_simulation_job(job_id: uuid.UUID) -> None:
    engine = create_async_engine(get_settings().database_url, pool_pre_ping=True)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    try:
        async with factory() as session:
            job = await session.get(Job, job_id)
            if job is None or job.status != "queued":
                logger.warning("simulation job %s missing or not queued; skipping", job_id)
                return
            job.status = "running"
            job.started_at = datetime.now(UTC)
            await session.commit()
            try:
                await _run(session, job)
            except _SimulationCancelled:
                logger.info("simulation job %s cancelled", job_id)
                await session.rollback()
            except Exception as exc:
                logger.exception("simulation job %s failed", job_id)
                await session.rollback()
                job = await session.get(Job, job_id)
                if job is not None:
                    job.status = "failed"
                    job.error = f"{type(exc).__name__}: {exc}"
                    job.finished_at = datetime.now(UTC)
                    await session.commit()
    finally:
        await engine.dispose()


class _SimulationCancelled(Exception):
    pass


async def _check_cancelled(session: AsyncSession, job_id: uuid.UUID) -> None:
    status = (
        await session.execute(select(Job.status).where(Job.id == job_id))
    ).scalar_one_or_none()
    if status is None or status == "cancelled":
        raise _SimulationCancelled


async def _run(session: AsyncSession, job: Job) -> None:
    simulation = (
        await session.execute(select(Simulation).where(Simulation.job_id == job.id))
    ).scalar_one_or_none()
    if simulation is None:
        raise ValueError(f"no simulation row for job {job.id}")

    model = get_registry().get(job.model_id)
    if model is None:
        raise ValueError(f"model '{job.model_id}' is not registered")

    settings = get_settings()
    runner = HybridSimulationRunner(
        model,
        dem_path=Path(settings.dem_path),
        landcover_path=Path(settings.landcover_path),
    )
    request = SimulationCreate.model_validate(job.params)
    started = job.started_at or datetime.now(UTC)
    total_cycles = runner.n_cycles(request.duration_hours)

    collected: list[CycleFrame] = []
    grid_holder: list[FineGrid] = []
    progress_holder = {"value": 0.0}
    stop = threading.Event()

    with tempfile.TemporaryDirectory(prefix="dryads-sim-") as tmp:
        # The runner is CPU-bound sync code; run it in a thread and stream its
        # stage progress into the job row so the UI moves during long cycles.
        def collect() -> None:
            for cycle, frames, cycle_grid in runner.iter_cycles(
                request,
                Path(tmp),
                on_progress=lambda fraction: progress_holder.__setitem__("value", fraction),
                should_continue=lambda: not stop.is_set(),
            ):
                if not grid_holder:
                    grid_holder.append(cycle_grid)
                collected.extend(frames)
                logger.info(
                    "simulation %s: cycle %d/%d done (%d frames)",
                    simulation.id,
                    cycle + 1,
                    total_cycles,
                    len(frames),
                )

        worker = asyncio.create_task(asyncio.to_thread(collect))
        try:
            while not worker.done():
                await asyncio.sleep(1.5)
                # Check for cancellation *before* touching the row: DELETE
                # removes it, and updating a deleted row raises.
                status = (
                    await session.execute(select(Job.status).where(Job.id == job.id))
                ).scalar_one_or_none()
                if status is None or status == "cancelled":
                    stop.set()
                    break
                job.progress = min(0.9, progress_holder["value"] * 0.9)
                await session.commit()
        except BaseException:
            stop.set()  # never leave the runner thread simulating for nobody
            raise
        finally:
            await worker  # propagate runner exceptions
        if stop.is_set():
            raise _SimulationCancelled

        if not grid_holder or not collected:
            raise ValueError("simulation produced no frames")

        await _write_outputs(session, job, request, started, collected, grid_holder[0], Path(tmp))

    job.status = "completed"
    job.progress = 1.0
    job.finished_at = datetime.now(UTC)
    await session.commit()


def _select_output_frames(frames: list[CycleFrame], timestep_minutes: int) -> list[CycleFrame]:
    by_minute: dict[int, CycleFrame] = {}
    for frame in frames:  # later roles (fused) win over plain physics at the same minute
        by_minute[frame.minutes] = frame
    minutes = sorted(by_minute)
    selected = [m for m in minutes if m % timestep_minutes == 0 and m > 0]
    if minutes and minutes[-1] not in selected:
        selected.append(minutes[-1])
    return [by_minute[m] for m in selected]


async def _write_outputs(
    session: AsyncSession,
    job: Job,
    request: SimulationCreate,
    started: datetime,
    frames: list[CycleFrame],
    grid: FineGrid,
    workdir: Path,
) -> None:
    storage = get_storage()
    outputs = _select_output_frames(frames, request.timestep_minutes)
    if not outputs:
        raise ValueError("no output frames at the requested timestep")
    cell_km2 = (grid.cell_m**2) / 1_000_000.0

    for index, frame in enumerate(outputs):
        await _check_cancelled(session, job.id)
        t = started + timedelta(minutes=frame.minutes)
        t_end = (
            started + timedelta(minutes=outputs[index + 1].minutes)
            if index + 1 < len(outputs)
            else t + timedelta(minutes=request.timestep_minutes)
        )

        cog_path = workdir / f"burned_t{frame.minutes:04d}.tif"
        write_mask_cog(cog_path, frame.mask, grid.transform)
        key = f"jobs/{job.id}/rasters/{cog_path.name}"
        storage.put_bytes(key, cog_path.read_bytes(), content_type="image/tiff")
        session.add(
            Asset(
                job_id=job.id,
                kind="raster",
                s3_key=key,
                content_type="image/tiff",
                frame_index=frame.minutes,
            )
        )

        geometry = mask_to_polygons_wgs84(frame.mask, grid.transform, simplify_m=grid.cell_m / 2)
        session.add(
            Feature(
                job_id=job.id,
                model_id=job.model_id,
                kind="isochrone",
                geom=WKTElement(geometry.wkt, srid=4326) if geometry is not None else None,
                frame_index=frame.minutes,
                t=t,
                t_end=t_end,
                attrs={
                    "minutes_from_ignition": frame.minutes,
                    "frame_role": frame.role,
                    "burned_area_km2": round(float(frame.mask.sum()) * cell_km2, 4),
                },
            )
        )
        await session.commit()
