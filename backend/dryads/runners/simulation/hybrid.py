"""Hybrid fire evolution runner: the stack's orchestration around the vendored
deliverable (docs/fire-evolution-analysis.md).

Replaces the delivery's data-acquisition layer (Copernicus STAC + Open-Meteo)
with local rasters and user-supplied weather (M6 review decision), then drives
the vendored physics + transformer + fusion pipeline cycle by cycle:

  one cycle = physics 0..T (dt 5 min) -> transformer horizons -> fuse ->
  physics restart -> fuse -> fused fine-grid timeline; the fused final frame
  seeds the next cycle.
"""

import logging
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyproj
import rasterio
from numpy.typing import NDArray
from shapely.geometry import Point as ShapelyPoint
from shapely.geometry import shape as shapely_shape

import dryads.runners.simulation.vendor  # noqa: F401  (installs the flat-import path)
from dryads.models.schemas import SimulationCreate, WeatherPoint
from dryads.registry.loader import RegisteredModel

logger = logging.getLogger(__name__)

_TO_MERCATOR = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
_TO_WGS84 = pyproj.Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)


class SimulationError(Exception):
    """User-visible simulation failure (bad inputs, missing coverage, …)."""


@dataclass(frozen=True)
class FineGrid:
    """The fine physics grid: r/c indices with both CRS representations."""

    size: int
    cell_m: float
    origin_x: float  # EPSG:3857, top-left corner
    origin_y: float
    lats: NDArray[np.float64]  # flattened row-major, size*size
    lons: NDArray[np.float64]
    rows: NDArray[np.int32]
    cols: NDArray[np.int32]

    @property
    def transform(self) -> Any:
        from rasterio.transform import from_origin

        return from_origin(self.origin_x, self.origin_y, self.cell_m, self.cell_m)


@dataclass(frozen=True)
class CycleFrame:
    minutes: int  # absolute minutes from simulation start
    role: str  # 'physics' | 'fused_overlap' | ...
    mask: NDArray[np.bool_]  # fine grid, True = burned


def build_fine_grid(center_lat: float, center_lon: float, area_m: float, cell_m: float) -> FineGrid:
    size = int(round(area_m / cell_m))
    cx, cy = _TO_MERCATOR.transform(center_lon, center_lat)
    half = area_m / 2
    origin_x, origin_y = cx - half, cy + half

    cols_1d = origin_x + (np.arange(size) + 0.5) * cell_m
    rows_1d = origin_y - (np.arange(size) + 0.5) * cell_m
    xs, ys = np.meshgrid(cols_1d, rows_1d)
    lons, lats = _TO_WGS84.transform(xs.ravel(), ys.ravel())
    rr, cc = np.mgrid[0:size, 0:size]
    return FineGrid(
        size=size,
        cell_m=cell_m,
        origin_x=origin_x,
        origin_y=origin_y,
        lats=np.asarray(lats, dtype=np.float64),
        lons=np.asarray(lons, dtype=np.float64),
        rows=rr.ravel().astype(np.int32),
        cols=cc.ravel().astype(np.int32),
    )


def sample_raster(
    path: Path, lons: NDArray[np.float64], lats: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Sample a single-band raster (any CRS) at WGS84 positions."""
    if not path.is_file():
        raise SimulationError(f"raster not found: {path}")
    with rasterio.open(path) as src:
        if src.crs is not None and src.crs.to_epsg() != 4326:
            to_src = pyproj.Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
            qx, qy = to_src.transform(lons, lats)
        else:
            qx, qy = lons, lats
        values = np.asarray(
            [v[0] for v in src.sample(zip(qx, qy, strict=True))], dtype=np.float64
        )
        nodata = src.nodata
    if nodata is not None:
        values[values == nodata] = np.nan
    valid = np.isfinite(values)
    if valid.sum() < values.size * 0.5:
        raise SimulationError(
            f"raster {path.name} covers less than half of the simulation area — "
            "supply DEM/landcover rasters covering the ignition surroundings "
            "(see docs/simulation-data.md)"
        )
    if not valid.all():
        values[~valid] = float(np.nanmedian(values))
    return values


def weather_at(points: list[WeatherPoint], hour: float) -> dict[str, float]:
    """Piecewise-linear interpolation; wind direction interpolated circularly."""
    if len(points) == 1 or hour <= points[0].hour:
        p = points[0]
    elif hour >= points[-1].hour:
        p = points[-1]
    else:
        p = None
    if p is not None:
        return {
            "temp": p.temp_c,
            "humidity": p.humidity_pct,
            "windspeed": p.wind_speed_kmh,
            "winddir": p.wind_dir_deg % 360.0,
        }

    hours = [w.hour for w in points]
    idx = int(np.searchsorted(hours, hour) - 1)
    a, b = points[idx], points[idx + 1]
    frac = (hour - a.hour) / (b.hour - a.hour)

    def lerp(x: float, y: float) -> float:
        return x + (y - x) * frac

    sin = lerp(math.sin(math.radians(a.wind_dir_deg)), math.sin(math.radians(b.wind_dir_deg)))
    cos = lerp(math.cos(math.radians(a.wind_dir_deg)), math.cos(math.radians(b.wind_dir_deg)))
    direction = math.degrees(math.atan2(sin, cos)) % 360.0
    if direction >= 360.0 - 1e-9:  # float dust from atan2 must not escape [0, 360)
        direction = 0.0
    return {
        "temp": lerp(a.temp_c, b.temp_c),
        "humidity": lerp(a.humidity_pct, b.humidity_pct),
        "windspeed": lerp(a.wind_speed_kmh, b.wind_speed_kmh),
        "winddir": direction,
    }


def ignition_mask(grid: FineGrid, geometry: dict[str, Any]) -> NDArray[np.bool_]:
    mask = np.zeros(grid.size * grid.size, dtype=bool)
    kind = geometry.get("type")
    if kind == "Point":
        lon, lat = float(geometry["coordinates"][0]), float(geometry["coordinates"][1])
        x, y = _TO_MERCATOR.transform(lon, lat)
        gx, gy = _TO_MERCATOR.transform(grid.lons, grid.lats)
        nearest = int(np.argmin((gx - x) ** 2 + (gy - y) ** 2))
        distance = math.hypot(float(gx[nearest] - x), float(gy[nearest] - y))
        if distance > grid.cell_m * 2:
            raise SimulationError(
                "ignition point lies outside the simulation grid — this should not happen "
                "(the grid is centred on the ignition)"
            )
        mask[nearest] = True
    elif kind == "Polygon":
        polygon = shapely_shape(geometry)
        if polygon.is_empty:
            raise SimulationError("ignition polygon is empty")
        inside = [
            i
            for i in range(mask.size)
            if polygon.contains(ShapelyPoint(grid.lons[i], grid.lats[i]))
        ]
        if not inside:
            raise SimulationError("ignition polygon covers no grid cells (too small or outside)")
        mask[inside] = True
    else:
        raise SimulationError(f"ignition geometry must be Point or Polygon, got {kind!r}")
    return mask


def ignition_centroid(geometry: dict[str, Any]) -> tuple[float, float]:
    geom = shapely_shape(geometry)
    centroid = geom.centroid
    return float(centroid.y), float(centroid.x)  # (lat, lon)


class HybridSimulationRunner:
    """Drives the vendored pipeline for one registered simulation model."""

    def __init__(self, model: RegisteredModel, dem_path: Path, landcover_path: Path) -> None:
        manifest = model.manifest
        if manifest.simulation is None:
            raise SimulationError(f"model '{manifest.id}' is not a simulation model")
        self.spec = manifest.simulation
        self.model_dir = model.path
        self.dem_path = dem_path
        self.landcover_path = landcover_path

    # -- schedule ---------------------------------------------------------

    @property
    def cycle_minutes(self) -> int:
        time = self.spec.time
        return time.history_offsets_min[-1] + time.horizons_min[-1]

    def n_cycles(self, duration_hours: float) -> int:
        return max(1, math.ceil(duration_hours * 60 / self.cycle_minutes))

    # -- static assembly --------------------------------------------------

    def _static_fields(self, grid: FineGrid) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        elevation = sample_raster(self.dem_path, grid.lons, grid.lats)
        landcover = np.round(sample_raster(self.landcover_path, grid.lons, grid.lats))
        return elevation, landcover

    def _grid_records(
        self,
        grid: FineGrid,
        elevation: NDArray[np.float64],
        landcover: NDArray[np.float64],
        fire: NDArray[np.bool_],
        weather: list[WeatherPoint],
        cycle_start_hour: float,
        cycle_start_ts: Any,
        offsets_min: list[int],
    ) -> Any:
        import pandas as pd

        frames = []
        for offset in offsets_min:
            w = weather_at(weather, cycle_start_hour + offset / 60)
            frame = pd.DataFrame(
                {
                    "datetime": cycle_start_ts + pd.Timedelta(minutes=offset),
                    "r": grid.rows,
                    "c": grid.cols,
                    "latitude": grid.lats,
                    "longitude": grid.lons,
                    "Landcover": landcover,
                    "Elevation": elevation,
                    "temp": w["temp"],
                    "humidity": w["humidity"],
                    "windspeed": w["windspeed"],
                    "winddir": w["winddir"],
                    "fire_merged": fire.astype(np.float64) if offset == 0 else 0.0,
                }
            )
            frames.append(frame)
        return pd.concat(frames, ignore_index=True)

    # -- one cycle: vendored physics + transformer + fusion ---------------

    def _run_cycle(
        self,
        grid: FineGrid,
        grid_data: Any,
        cycle_start_ts: Any,
        workdir: Path,
        progress: Callable[[float], None] = lambda fraction: None,
    ) -> list[tuple[int, str, Any]]:
        """Returns [(offset_min, role, fine frame df)] for one cycle.

        ``progress`` receives the within-cycle completion fraction after each
        expensive stage (physics, inference passes, fusion).
        """
        import pandas as pd
        from fire_spread_model import HybridFireSpreadModel, HybridSpreadConfig
        from fire_spread_model_predict import generate_predict_bundle
        from grid_resolution import aggregate_fine_frame_to_coarse
        from inference import run_inference_from_csv
        from run_full_pipeline import (
            _build_feedback_override_for_second_horizon,
            _coarse_mask_from_fine_frame,
            _frames_by_offset,
            _fuse_overlap_frame,
            _make_final_fused_timeline,
            _prediction_paths_by_offset,
        )

        time_cfg = self.spec.time
        grid_cfg = self.spec.grid
        fine_size = int(round(grid_cfg.area_m / grid_cfg.fine_cell_m))
        coarse_size = int(round(grid_cfg.area_m / grid_cfg.coarse_cell_m))
        history = list(time_cfg.history_offsets_min)
        horizons = list(time_cfg.horizons_min)
        abs_future = [history[-1] + h for h in horizons]
        physics_offsets = list(range(0, self.cycle_minutes + 1, time_cfg.physics_dt_min))
        aggregation = "component_area"

        # Physics over the whole cycle (mirrors main.py step 4).
        physics = HybridFireSpreadModel(
            cfg=HybridSpreadConfig(
                cell_m_fallback=grid_cfg.fine_cell_m,
                dt_minutes_default=float(time_cfg.physics_dt_min),
                cleanup_islands=True,
                use_existing_rc_grid=True,
                monotonic_growth=True,
            )
        )
        bundle = generate_predict_bundle(
            grid_data=grid_data,
            time_steps=physics_offsets,
            spread_steps=len(physics_offsets),
            cleanup_islands=True,
            model=physics,
        )
        raw_frames = bundle["results_list"]
        if not raw_frames:
            raise SimulationError("physics produced no frames")
        progress(0.45)

        # Coarse transformer frames (mirrors main.build_transformer_frames_from_fine_physics).
        by_offset = _frames_by_offset(raw_frames, cycle_start_ts)
        ml_frames = []
        for index, offset in enumerate(history):
            coarse = aggregate_fine_frame_to_coarse(
                by_offset[offset],
                fine_grid_size=fine_size,
                coarse_grid_size=coarse_size,
                fire_aggregation=aggregation,
            )
            coarse["frame_role"] = "transformer_history_from_fine_physics"
            coarse["minutes_from_ignition"] = offset
            coarse["history_index"] = index
            ml_frames.append(coarse)
        for offset, horizon in zip(abs_future, horizons, strict=True):
            coarse = aggregate_fine_frame_to_coarse(
                by_offset[offset],
                fine_grid_size=fine_size,
                coarse_grid_size=coarse_size,
                fire_aggregation=aggregation,
            )
            coarse["fire_merged"] = 0.0
            coarse["frame_role"] = "transformer_future_placeholder"
            coarse["minutes_from_ignition"] = offset
            coarse["pred_horizon_min"] = horizon
            ml_frames.append(coarse)

        columns = [
            "datetime", "r", "c", "latitude", "longitude", "Landcover",
            "Elevation", "temp", "humidity", "windspeed", "winddir", "fire_merged",
        ]
        ml_concat = (
            pd.concat([f[columns] for f in ml_frames], ignore_index=True)
            .sort_values(["datetime", "r", "c"])
            .reset_index(drop=True)
        )
        csv_path = workdir / "ml_inference_input.csv"
        ml_concat.to_csv(csv_path, index=False)

        run_info = {
            "ignition_timestamp": cycle_start_ts.isoformat(),
            "history_steps_min": history,
            "pred_horizons_min_relative_to_last_history": horizons,
            "fine_grid": {
                "grid_size": fine_size,
                "cell_size_m": grid_cfg.fine_cell_m,
                "dt_minutes": time_cfg.physics_dt_min,
            },
            "coarse_transformer_grid": {
                "grid_size": coarse_size,
                "fire_aggregation": aggregation,
            },
            "cleanup_islands": True,
        }

        # Steps 5-7 of run_full_pipeline: initial inference, fuse first overlap,
        # second inference with fused feedback, final fused timeline.
        initial_pred_paths = run_inference_from_csv(
            csv_path, workdir / "inference_initial", self.model_dir, device_str="cpu"
        )
        progress(0.7)
        initial_by_offset = _prediction_paths_by_offset(
            initial_pred_paths, ignition_ts=cycle_start_ts
        )
        first_offset = abs_future[0]
        previous_offset = first_offset - time_cfg.physics_dt_min
        if previous_offset not in by_offset:
            previous_offset = history[-1]
        previous_coarse = _coarse_mask_from_fine_frame(
            by_offset[previous_offset],
            fine_grid_size=fine_size,
            coarse_grid_size=coarse_size,
            fire_aggregation=aggregation,
        )
        _, fused_first_coarse, _ = _fuse_overlap_frame(
            physics_fine_frame=by_offset[first_offset],
            transformer_pred_path=initial_by_offset[first_offset],
            previous_coarse_mask=previous_coarse,
            previous_fine_frame=by_offset[previous_offset],
            offset_min=first_offset,
            horizon_min=horizons[0],
            fine_grid_size=fine_size,
            coarse_grid_size=coarse_size,
            fine_cell_size_m=grid_cfg.fine_cell_m,
            fire_aggregation=aggregation,
        )
        feedback, feedback_valid = _build_feedback_override_for_second_horizon(
            fused_first_coarse_mask=fused_first_coarse,
            t_out=len(horizons),
        )
        final_pred_paths = run_inference_from_csv(
            csv_path,
            workdir / "inference_final",
            self.model_dir,
            device_str="cpu",
            feedback_acc_override=feedback,
            feedback_override_valid=feedback_valid,
        )
        progress(0.9)
        final_frames, _, _, _ = _make_final_fused_timeline(
            raw_frames=raw_frames,
            initial_pred_paths=initial_pred_paths,
            final_pred_paths=final_pred_paths,
            backend_run_info=run_info,
        )
        progress(1.0)

        out = []
        for frame in final_frames:
            offset = int(
                round(
                    (pd.Timestamp(frame["datetime"].iloc[0]) - cycle_start_ts).total_seconds() / 60
                )
            )
            role = str(frame["frame_role"].iloc[0]) if "frame_role" in frame.columns else "physics"
            out.append((offset, role, frame))
        out.sort(key=lambda item: item[0])
        return out

    @staticmethod
    def _frame_to_mask(frame: Any, size: int) -> NDArray[np.bool_]:
        import pandas as pd

        fire_col = "fire_merged" if "fire_merged" in frame.columns else "fire"
        mask = np.zeros((size, size), dtype=bool)
        rr = frame["r"].to_numpy(dtype=np.int64)
        cc = frame["c"].to_numpy(dtype=np.int64)
        vals = pd.to_numeric(frame[fire_col], errors="coerce").fillna(0).to_numpy() > 0
        mask[rr[vals], cc[vals]] = True
        return mask

    # -- top-level loop ---------------------------------------------------

    def iter_cycles(
        self,
        request: SimulationCreate,
        workdir: Path,
        on_progress: Callable[[float], None] | None = None,
        should_continue: Callable[[], bool] | None = None,
    ) -> Iterator[tuple[int, list[CycleFrame], FineGrid]]:
        """Yields (cycle_index, frames-with-absolute-minutes, grid) per cycle.

        ``on_progress`` receives overall completion in [0, 1] as stages finish;
        ``should_continue`` is consulted between cycles (False stops early).
        """
        import pandas as pd

        grid_cfg = self.spec.grid
        center_lat, center_lon = ignition_centroid(request.ignition.model_dump())
        grid = build_fine_grid(center_lat, center_lon, grid_cfg.area_m, grid_cfg.fine_cell_m)
        elevation, landcover = self._static_fields(grid)
        fire = ignition_mask(grid, request.ignition.model_dump())

        start_ts = pd.Timestamp(datetime.now(UTC).replace(tzinfo=None, second=0, microsecond=0))
        total_minutes = int(round(request.duration_hours * 60))
        total_cycles = self.n_cycles(request.duration_hours)

        for cycle in range(total_cycles):
            if should_continue is not None and not should_continue():
                return
            cycle_offset_min = cycle * self.cycle_minutes
            cycle_ts = start_ts + pd.Timedelta(minutes=cycle_offset_min)
            cycle_dir = workdir / f"cycle_{cycle:02d}"
            cycle_dir.mkdir(parents=True, exist_ok=True)

            grid_data = self._grid_records(
                grid,
                elevation,
                landcover,
                fire,
                request.weather,
                cycle_start_hour=cycle_offset_min / 60,
                cycle_start_ts=cycle_ts,
                offsets_min=list(range(0, self.cycle_minutes + 1, self.spec.time.physics_dt_min)),
            )
            def report(fraction: float, completed_cycles: int = cycle) -> None:
                if on_progress is not None:
                    on_progress((completed_cycles + fraction) / total_cycles)

            frames = self._run_cycle(grid, grid_data, cycle_ts, cycle_dir, progress=report)

            cycle_frames = [
                CycleFrame(
                    minutes=cycle_offset_min + offset,
                    role=role,
                    mask=self._frame_to_mask(frame, grid.size),
                )
                for offset, role, frame in frames
                # Later cycles re-simulate from the fused state; offset 0 repeats
                # the previous cycle's final state, so skip it after cycle 0.
                if (cycle == 0 or offset > 0) and cycle_offset_min + offset <= total_minutes
            ]
            yield cycle, cycle_frames, grid

            final_offset, _, final_frame = frames[-1]
            fire = self._frame_to_mask(final_frame, grid.size).ravel()
            if cycle_offset_min + final_offset >= total_minutes:
                break
