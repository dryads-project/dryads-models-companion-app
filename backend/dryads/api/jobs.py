import json
import uuid
from datetime import datetime
from typing import Annotated, Any
from urllib.parse import urlsplit, urlunsplit

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from dryads.core.db import get_session
from dryads.geo import ProjectorConfigError, parse_projector_config
from dryads.models import Asset, AssetOut, Feature, Job, JobCreate, JobOut, Simulation, Source
from dryads.registry import get_registry
from dryads.storage import get_storage
from dryads.tasks import run_detection_job, run_stream_job

router = APIRouter(prefix="/api/jobs", tags=["jobs"])

SessionDep = Annotated[AsyncSession, Depends(get_session)]


@router.post("", status_code=201)
async def create_job(payload: JobCreate, session: SessionDep) -> JobOut:
    model = get_registry().get(payload.model_id)
    if model is None:
        raise HTTPException(status_code=400, detail=f"model '{payload.model_id}' is not registered")
    if model.manifest.task == "simulate":
        raise HTTPException(
            status_code=400,
            detail="simulation models run via POST /api/simulations, not jobs",
        )
    source = await session.get(Source, payload.source_id)
    if source is None:
        raise HTTPException(status_code=404, detail=f"source {payload.source_id} not found")
    if payload.params.get("projector") is not None:
        try:  # fail at submit time, not minutes later in the worker
            parse_projector_config(payload.params["projector"])
        except ProjectorConfigError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    job = Job(model_id=payload.model_id, source_id=payload.source_id, params=payload.params)
    session.add(job)
    await session.commit()
    await session.refresh(job)
    if source.kind == "stream":
        run_stream_job.send(str(job.id))
    else:
        run_detection_job.send(str(job.id))
    return JobOut.model_validate(job)


@router.get("")
async def list_jobs(
    session: SessionDep,
    status: str | None = None,
    model_id: str | None = None,
    limit: int = Query(default=100, le=1000),
) -> list[JobOut]:
    stmt = (
        select(Job, Source, Simulation.id)
        .join(Source, Source.id == Job.source_id)
        .outerjoin(Simulation, Simulation.job_id == Job.id)
        .order_by(Job.created_at.desc())
        .limit(limit)
    )
    if status is not None:
        stmt = stmt.where(Job.status == status)
    if model_id is not None:
        stmt = stmt.where(Job.model_id == model_id)
    out = []
    for job, source, simulation_id in (await session.execute(stmt)).all():
        item = JobOut.model_validate(job)
        item.source_kind = source.kind
        item.source_name = _source_display_name(source)
        item.simulation_id = simulation_id
        out.append(item)
    return out


def _source_display_name(source: Source) -> str | None:
    if source.filename:
        return source.filename
    if source.kind == "stream":
        # Camera URLs often embed credentials; never echo those into a listing.
        parts = urlsplit(source.uri)
        host = parts.hostname or ""
        if parts.port:
            host = f"{host}:{parts.port}"
        return urlunsplit((parts.scheme, host, parts.path, "", ""))
    return None


async def _get_job_or_404(session: AsyncSession, job_id: uuid.UUID) -> Job:
    job = await session.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"job {job_id} not found")
    return job


@router.get("/{job_id}")
async def get_job(job_id: uuid.UUID, session: SessionDep) -> JobOut:
    return JobOut.model_validate(await _get_job_or_404(session, job_id))


@router.delete("/{job_id}", status_code=204)
async def delete_job(job_id: uuid.UUID, session: SessionDep) -> None:
    """Cancel and cascade: features and assets go with the job row; objects go from MinIO."""
    job = await _get_job_or_404(session, job_id)
    # Mark cancelled first so a running worker stops at its next check, then delete.
    job.status = "cancelled"
    await session.commit()
    await session.delete(job)
    await session.commit()
    await run_in_threadpool(get_storage().delete_prefix, f"jobs/{job_id}/")


def _feature_geojson(row: Feature, geometry_json: str | None) -> dict[str, Any]:
    return {
        "type": "Feature",
        "id": row.id,
        "geometry": json.loads(geometry_json) if geometry_json else None,
        "properties": {
            "job_id": str(row.job_id),
            "model_id": row.model_id,
            "kind": row.kind,
            "class_id": row.class_id,
            "class_name": row.class_name,
            "confidence": row.confidence,
            "pixel_bbox": row.pixel_bbox,
            "frame_index": row.frame_index,
            "t": row.t.isoformat() if row.t else None,
            "t_end": row.t_end.isoformat() if row.t_end else None,
            "attrs": row.attrs,
        },
    }


async def query_features(
    session: AsyncSession,
    job_id: uuid.UUID,
    bbox: str | None = None,
    t_start: datetime | None = None,
    t_end: datetime | None = None,
    min_conf: float | None = None,
    class_id: int | None = None,
    frame: int | None = None,
    kind: str | None = None,
    class_ids: list[int] | None = None,
) -> list[tuple[Feature, str | None]]:
    stmt = (
        select(Feature, func.ST_AsGeoJSON(Feature.geom))
        .where(Feature.job_id == job_id)
        .order_by(Feature.id)
    )
    if kind is not None:
        stmt = stmt.where(Feature.kind == kind)
    if bbox is not None:
        try:
            minx, miny, maxx, maxy = (float(v) for v in bbox.split(","))
        except ValueError:
            raise HTTPException(
                status_code=422, detail="bbox must be 'minx,miny,maxx,maxy'"
            ) from None
        stmt = stmt.where(
            func.ST_Intersects(Feature.geom, func.ST_MakeEnvelope(minx, miny, maxx, maxy, 4326))
        )
    if t_start is not None:
        stmt = stmt.where(Feature.t >= t_start)
    if t_end is not None:
        stmt = stmt.where(Feature.t <= t_end)
    if min_conf is not None:
        stmt = stmt.where(Feature.confidence >= min_conf)
    if class_id is not None:
        stmt = stmt.where(Feature.class_id == class_id)
    if class_ids:
        stmt = stmt.where(Feature.class_id.in_(class_ids))
    if frame is not None:
        stmt = stmt.where(Feature.frame_index == frame)
    result = await session.execute(stmt)
    return [(row[0], row[1]) for row in result.all()]


@router.get("/{job_id}/features")
async def get_features(
    job_id: uuid.UUID,
    session: SessionDep,
    bbox: str | None = None,
    t_start: datetime | None = None,
    t_end: datetime | None = None,
    min_conf: float | None = None,
    class_id: int | None = None,
    frame: int | None = None,
) -> dict[str, Any]:
    """GeoJSON FeatureCollection. Non-georeferenced features have null geometry —
    that is legal GeoJSON and the normal case; their pixel box is in properties."""
    await _get_job_or_404(session, job_id)
    rows = await query_features(session, job_id, bbox, t_start, t_end, min_conf, class_id, frame)
    return {
        "type": "FeatureCollection",
        "features": [_feature_geojson(row, geom) for row, geom in rows],
    }


@router.get("/{job_id}/assets")
async def list_assets(job_id: uuid.UUID, session: SessionDep) -> list[AssetOut]:
    await _get_job_or_404(session, job_id)
    stmt = (
        select(Asset)
        .where(Asset.job_id == job_id)
        .order_by(Asset.kind, Asset.frame_index, Asset.created_at)
    )
    assets = (await session.execute(stmt)).scalars().all()
    storage = get_storage()
    # Presigning is local HMAC work; do the whole batch in one threadpool hop
    # rather than one per asset (a video job has two assets per frame).
    urls = await run_in_threadpool(lambda: [storage.presigned_get(a.s3_key) for a in assets])
    return [
        AssetOut(
            id=asset.id,
            kind=asset.kind,
            s3_key=asset.s3_key,
            content_type=asset.content_type,
            frame_index=asset.frame_index,
            created_at=asset.created_at,
            url=url,
        )
        for asset, url in zip(assets, urls, strict=True)
    ]
