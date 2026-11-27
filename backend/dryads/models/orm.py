"""ORM mappings for the feature store spine and its thin supporting tables.

The interesting data lives in ``features`` (PROJECT_BRIEF.md §3.2); sources, jobs,
assets, and simulations stay deliberately thin.
"""

import uuid
from datetime import datetime
from typing import Any

from geoalchemy2 import Geometry, WKBElement
from sqlalchemy import REAL, BigInteger, ForeignKey, Integer, Text, text
from sqlalchemy.dialects.postgresql import JSONB, TIMESTAMP
from sqlalchemy.orm import Mapped, mapped_column

from dryads.core.db import Base

_TSTZ = TIMESTAMP(timezone=True)


class Source(Base):
    __tablename__ = "sources"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    kind: Mapped[str] = mapped_column(Text)  # 'upload' | 'stream'
    uri: Mapped[str] = mapped_column(Text)  # object key for uploads, URL for streams
    filename: Mapped[str | None] = mapped_column(Text)
    content_type: Mapped[str | None] = mapped_column(Text)
    size_bytes: Mapped[int | None] = mapped_column(BigInteger)
    created_at: Mapped[datetime] = mapped_column(_TSTZ, server_default=text("now()"))


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    model_id: Mapped[str] = mapped_column(Text)
    source_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("sources.id", ondelete="CASCADE")
    )
    # 'queued' | 'running' | 'completed' | 'failed' | 'cancelled'
    status: Mapped[str] = mapped_column(Text, default="queued", server_default=text("'queued'"))
    params: Mapped[dict[str, Any]] = mapped_column(
        JSONB, default=dict, server_default=text("'{}'::jsonb")
    )
    progress: Mapped[float] = mapped_column(REAL, default=0.0, server_default=text("0"))
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(_TSTZ, server_default=text("now()"))
    started_at: Mapped[datetime | None] = mapped_column(_TSTZ)
    finished_at: Mapped[datetime | None] = mapped_column(_TSTZ)


class Feature(Base):
    __tablename__ = "features"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    job_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"))
    model_id: Mapped[str] = mapped_column(Text)
    kind: Mapped[str] = mapped_column(Text)  # 'detection' | 'isochrone' | 'perimeter'
    class_id: Mapped[int | None] = mapped_column(Integer)
    class_name: Mapped[str | None] = mapped_column(Text)
    confidence: Mapped[float | None] = mapped_column(REAL)
    # NULL when not georeferenced — the normal case, not an error.
    geom: Mapped[WKBElement | None] = mapped_column(
        Geometry(geometry_type="GEOMETRY", srid=4326, spatial_index=False), nullable=True
    )
    pixel_bbox: Mapped[list[float] | None] = mapped_column(JSONB)  # [x1, y1, x2, y2]
    frame_index: Mapped[int | None] = mapped_column(Integer)
    t: Mapped[datetime | None] = mapped_column(_TSTZ)  # valid-from
    t_end: Mapped[datetime | None] = mapped_column(_TSTZ)  # valid-to, isochrones only
    attrs: Mapped[dict[str, Any]] = mapped_column(
        JSONB, default=dict, server_default=text("'{}'::jsonb")
    )


class Asset(Base):
    __tablename__ = "assets"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    job_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"))
    # 'frame' (original) | 'annotated_image' | 'annotated_video' | 'raster' | …
    kind: Mapped[str] = mapped_column(Text)
    s3_key: Mapped[str] = mapped_column(Text)
    content_type: Mapped[str | None] = mapped_column(Text)
    frame_index: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(_TSTZ, server_default=text("now()"))


class Simulation(Base):
    """Thin link between a simulation request and the job executing it (extended in M7)."""

    __tablename__ = "simulations"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    job_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("jobs.id", ondelete="CASCADE"), unique=True
    )
    model_id: Mapped[str] = mapped_column(Text)
    params: Mapped[dict[str, Any]] = mapped_column(
        JSONB, default=dict, server_default=text("'{}'::jsonb")
    )
    created_at: Mapped[datetime] = mapped_column(_TSTZ, server_default=text("now()"))
