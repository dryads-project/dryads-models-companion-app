"""Projectors: pixel coordinates -> WGS84 (§3.3).

Three implementations behind one protocol. ``project`` returns ``(lon, lat)``
(GeoJSON axis order) or ``None`` when the pixel cannot be georeferenced —
which for the pinhole model means the ray does not descend to the ground
(at or above the horizon).

Detections are projected from the **bottom-centre** of their bounding box —
the point most likely to touch the ground plane.

The local tangent-plane conversion uses a spherical earth of WGS84 semi-major
radius; the error is negligible at camera-view scales (sub-kilometre offsets).
"""

import math
from typing import Literal, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, ValidationError

R_EARTH = 6378137.0  # WGS84 semi-major axis


class ProjectorConfigError(Exception):
    """Raised when a projector configuration cannot be parsed or fitted."""


class Projector(Protocol):
    def project(self, px: float, py: float) -> tuple[float, float] | None: ...


class ElevationSampler(Protocol):
    """Terrain elevation (metres ASL) at a WGS84 position; None outside coverage."""

    def elevation(self, lon: float, lat: float) -> float | None: ...


class NullProjector:
    """The default: nothing is georeferenced. That is normal, not an error."""

    def project(self, px: float, py: float) -> tuple[float, float] | None:
        return None


def _offset_lonlat(lat0: float, lon0: float, north_m: float, east_m: float) -> tuple[float, float]:
    lat = lat0 + math.degrees(north_m / R_EARTH)
    lon = lon0 + math.degrees(east_m / (R_EARTH * math.cos(math.radians(lat0))))
    return lon, lat


def _yaw_pitch_roll_matrix(yaw: float, pitch: float, roll: float) -> NDArray[np.float64]:
    """Body-to-NED rotation, aviation ZYX order. Angles in degrees.

    NED world: x north, y east, z down. Yaw is heading (clockwise from north),
    pitch positive nose-up (a camera looking straight down has pitch -90),
    roll positive right-wing-down.
    """
    y, p, r = (math.radians(v) for v in (yaw, pitch, roll))
    cy, sy = math.cos(y), math.sin(y)
    cp, sp = math.cos(p), math.sin(p)
    cr, sr = math.cos(r), math.sin(r)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    return np.asarray(rz @ ry @ rx, dtype=np.float64)


# Camera frame (x right, y down, z forward) -> body frame (x forward, y right, z down).
_CAM_TO_BODY = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=np.float64)


class PinholeProjector:
    """Camera intrinsics + platform pose, ray-cast to the ground.

    Flat ground plane at ``alt`` metres below the camera by default; with a
    ``dem`` the ray is marched until it meets the terrain.
    """

    def __init__(
        self,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        lat: float,
        lon: float,
        alt: float,
        yaw: float = 0.0,
        pitch: float = 0.0,
        roll: float = 0.0,
        dem: ElevationSampler | None = None,
    ) -> None:
        self.fx, self.fy, self.cx, self.cy = fx, fy, cx, cy
        self.lat, self.lon, self.alt = lat, lon, alt
        self.dem = dem
        self._rotation = _yaw_pitch_roll_matrix(yaw, pitch, roll) @ _CAM_TO_BODY

    def _ray_ned(self, px: float, py: float) -> NDArray[np.float64]:
        d_cam = np.array([(px - self.cx) / self.fx, (py - self.cy) / self.fy, 1.0])
        return np.asarray(self._rotation @ d_cam, dtype=np.float64)

    def project(self, px: float, py: float) -> tuple[float, float] | None:
        ray = self._ray_ned(px, py)
        if ray[2] <= 1e-9:  # at or above the horizon
            return None
        if self.dem is None:
            t = self.alt / ray[2]
            return _offset_lonlat(self.lat, self.lon, t * ray[0], t * ray[1])
        return self._march_dem(ray)

    def _march_dem(self, ray: NDArray[np.float64]) -> tuple[float, float] | None:
        """Step along the ray until it drops below the terrain, then bisect."""
        ground = self.dem.elevation(self.lon, self.lat) if self.dem else None
        if ground is None:
            return None
        camera_asl = ground + self.alt

        def height_above_terrain(t: float) -> float | None:
            lon, lat = _offset_lonlat(self.lat, self.lon, t * ray[0], t * ray[1])
            terrain = self.dem.elevation(lon, lat) if self.dem else None
            if terrain is None:
                return None
            return float(camera_asl - t * ray[2]) - terrain

        t_flat = self.alt / ray[2]
        step = t_flat / 50
        low = 0.0
        t = step
        while t <= t_flat * 4:  # generous margin for terrain below the camera's base
            h = height_above_terrain(t)
            if h is None:
                return None
            if h <= 0:
                for _ in range(30):  # bisect [low, t]
                    mid = (low + t) / 2
                    h_mid = height_above_terrain(mid)
                    if h_mid is None:
                        return None
                    if h_mid <= 0:
                        t = mid
                    else:
                        low = mid
                return _offset_lonlat(self.lat, self.lon, t * ray[0], t * ray[1])
            low = t
            t += step
        return None


class HomographyProjector:
    """Four or more pixel <-> lon/lat correspondences. For fixed cameras."""

    def __init__(self, points: list[tuple[float, float, float, float]]) -> None:
        if len(points) < 4:
            raise ProjectorConfigError("homography needs at least 4 point correspondences")
        src = np.array([[px, py] for px, py, _, _ in points], dtype=np.float64)
        dst = np.array([[lon, lat] for _, _, lon, lat in points], dtype=np.float64)
        # Centre the degree coordinates so the fit isn't degraded by tiny
        # relative differences on large absolute values.
        self._offset = dst.mean(axis=0)
        matrix, _ = cv2.findHomography(src, dst - self._offset, method=0)
        if matrix is None:
            raise ProjectorConfigError("homography could not be fitted (degenerate points?)")
        self._matrix = np.asarray(matrix, dtype=np.float64)

    def project(self, px: float, py: float) -> tuple[float, float] | None:
        v = self._matrix @ np.array([px, py, 1.0])
        if abs(v[2]) < 1e-12:
            return None
        lon = float(v[0] / v[2] + self._offset[0])
        lat = float(v[1] / v[2] + self._offset[1])
        return lon, lat


def bottom_centre(bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    x1, _, x2, y2 = bbox
    return (x1 + x2) / 2, y2


# --- configuration (job params `projector` block) -----------------------------


class PinholeIntrinsics(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fx: float = Field(gt=0)
    fy: float = Field(gt=0)
    cx: float
    cy: float


class PinholePose(BaseModel):
    model_config = ConfigDict(extra="forbid")
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    alt: float = Field(gt=0, description="metres above ground level")
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0


class PinholeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["pinhole"]
    intrinsics: PinholeIntrinsics
    pose: PinholePose


class HomographyPoint(BaseModel):
    model_config = ConfigDict(extra="forbid")
    px: float
    py: float
    lon: float = Field(ge=-180, le=180)
    lat: float = Field(ge=-90, le=90)


class HomographyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["homography"]
    points: list[HomographyPoint] = Field(min_length=4)


ProjectorConfig = PinholeConfig | HomographyConfig


def parse_projector_config(raw: object) -> ProjectorConfig:
    if not isinstance(raw, dict):
        raise ProjectorConfigError("projector config must be a mapping with a 'type' field")
    kind = raw.get("type")
    model: type[PinholeConfig] | type[HomographyConfig]
    if kind == "pinhole":
        model = PinholeConfig
    elif kind == "homography":
        model = HomographyConfig
    else:
        raise ProjectorConfigError(
            f"unknown projector type {kind!r} (expected 'pinhole' or 'homography')"
        )
    try:
        return model.model_validate(raw)
    except ValidationError as exc:
        raise ProjectorConfigError(f"invalid {kind} projector config: {exc}") from exc


def build_projector(raw: object | None, dem: ElevationSampler | None = None) -> Projector:
    """Projector from a job's `params.projector` block; NullProjector when absent."""
    if raw is None:
        return NullProjector()
    config = parse_projector_config(raw)
    if isinstance(config, PinholeConfig):
        return PinholeProjector(
            fx=config.intrinsics.fx,
            fy=config.intrinsics.fy,
            cx=config.intrinsics.cx,
            cy=config.intrinsics.cy,
            lat=config.pose.lat,
            lon=config.pose.lon,
            alt=config.pose.alt,
            yaw=config.pose.yaw,
            pitch=config.pose.pitch,
            roll=config.pose.roll,
            dem=dem,
        )
    return HomographyProjector([(p.px, p.py, p.lon, p.lat) for p in config.points])
