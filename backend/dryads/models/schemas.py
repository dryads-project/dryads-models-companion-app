"""Pydantic request/response schemas for the API."""

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SourceOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    kind: str
    uri: str
    filename: str | None
    content_type: str | None
    size_bytes: int | None
    created_at: datetime


class StreamSourceIn(BaseModel):
    url: str
    name: str | None = None


class JobCreate(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_id: str
    source_id: uuid.UUID
    params: dict[str, Any] = {}


class JobOut(BaseModel):
    model_config = ConfigDict(from_attributes=True, protected_namespaces=())

    id: uuid.UUID
    model_id: str
    source_id: uuid.UUID
    status: str
    progress: float
    params: dict[str, Any]
    error: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    # Filled by the job listing only (joined from sources / simulations), so a
    # jobs table can say what each job is and reopen it without extra requests.
    source_kind: str | None = None  # 'upload' | 'stream' | 'simulation'
    source_name: str | None = None
    simulation_id: uuid.UUID | None = None


class WeatherPoint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hour: float = Field(default=0.0, ge=0, description="hours after ignition")
    temp_c: float = Field(ge=-50, le=60)
    humidity_pct: float = Field(ge=0, le=100)
    wind_speed_kmh: float = Field(ge=0, le=300)
    wind_dir_deg: float = Field(ge=0, lt=360, description="direction the wind blows FROM, ° from N")


class IgnitionGeometry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["Point", "Polygon"]
    coordinates: Any  # GeoJSON coordinates; structure checked by the runner


class SimulationCreate(BaseModel):
    model_config = ConfigDict(protected_namespaces=(), extra="forbid")

    model_id: str
    ignition: IgnitionGeometry
    # One entry = constant conditions; several = piecewise-linear series by hour.
    weather: list[WeatherPoint] = Field(min_length=1)
    duration_hours: float = Field(default=3.0, gt=0, le=24)
    timestep_minutes: int = Field(default=30, gt=0, description="isochrone output cadence")

    @model_validator(mode="after")
    def _weather_sorted(self) -> "SimulationCreate":
        hours = [w.hour for w in self.weather]
        if sorted(hours) != hours or len(set(hours)) != len(hours):
            raise ValueError("weather entries must have strictly increasing 'hour' values")
        return self


class SimulationOut(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    id: uuid.UUID
    job_id: uuid.UUID
    model_id: str
    status: str
    progress: float
    error: str | None
    params: dict[str, Any]
    created_at: datetime


class AssetOut(BaseModel):
    id: uuid.UUID
    kind: str
    s3_key: str
    content_type: str | None
    frame_index: int | None
    created_at: datetime
    url: str  # presigned download URL
