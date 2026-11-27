import uuid
from pathlib import PurePosixPath
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from dryads.core.db import get_session
from dryads.models import Source, SourceOut, StreamSourceIn
from dryads.storage import get_storage

router = APIRouter(prefix="/api/sources", tags=["sources"])

SessionDep = Annotated[AsyncSession, Depends(get_session)]


@router.post("", status_code=201)
async def upload_source(file: UploadFile, session: SessionDep) -> SourceOut:
    """Multipart upload -> MinIO. The stored object key becomes the source uri."""
    source_id = uuid.uuid4()
    # The client controls this string and it becomes part of an object key and,
    # in the worker, a local path: keep only the final path component.
    raw_name = (file.filename or "").replace("\\", "/")
    filename = PurePosixPath(raw_name).name or "upload.bin"
    key = f"sources/{source_id}/{filename}"
    storage = get_storage()
    size = await run_in_threadpool(storage.put_stream, key, file.file, file.content_type)
    source = Source(
        id=source_id,
        kind="upload",
        uri=key,
        filename=filename,
        content_type=file.content_type,
        size_bytes=size,
    )
    session.add(source)
    await session.commit()
    await session.refresh(source)
    return SourceOut.model_validate(source)


@router.post("/stream", status_code=201)
async def register_stream(payload: StreamSourceIn, session: SessionDep) -> SourceOut:
    """Register an RTSP/RTMP URL as a source (consumed by the Monitor runner, M5)."""
    if not payload.url.lower().startswith(("rtsp://", "rtmp://")):
        raise HTTPException(status_code=422, detail="stream url must be rtsp:// or rtmp://")
    source = Source(kind="stream", uri=payload.url, filename=payload.name)
    session.add(source)
    await session.commit()
    await session.refresh(source)
    return SourceOut.model_validate(source)


@router.get("")
async def list_sources(session: SessionDep, kind: str | None = None) -> list[SourceOut]:
    stmt = select(Source).order_by(Source.created_at.desc()).limit(200)
    if kind is not None:
        stmt = stmt.where(Source.kind == kind)
    sources = (await session.execute(stmt)).scalars().all()
    return [SourceOut.model_validate(source) for source in sources]


@router.get("/{source_id}")
async def get_source(source_id: uuid.UUID, session: SessionDep) -> SourceOut:
    source = await session.get(Source, source_id)
    if source is None:
        raise HTTPException(status_code=404, detail=f"source {source_id} not found")
    return SourceOut.model_validate(source)
