
"""
fire_spread_model.py
--------------------
Hybrid wildfire spread physics core for backend integration.

This version preserves continuous front progress across steps.

Main design choice
------------------
We initialize phi from the ignition mask only once, then keep evolving phi
continuously over time. We do NOT rebuild phi from the binary mask after each
step, because that destroys sub-cell front progress and can freeze spread when
growth per frame is smaller than one full cell.

Expected canonical internal columns
-----------------------------------
datetime, r, c, latitude, longitude,
landcover, elevation, temp, humidity, windspeed, winddir, fire

Accepted aliases on input
-------------------------
Landcover / Elevation / fire_merged / fire / lat / lon / etc.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.ndimage import (
    binary_dilation,
    distance_transform_edt,
    generate_binary_structure,
    label as cc_label,
)

EPS = 1e-8


# =============================================================================
# Canonical columns
# =============================================================================
DT_COL = "datetime"
R_COL = "r"
C_COL = "c"
LAT_COL = "latitude"
LON_COL = "longitude"

FIRE_COL = "fire"
LC_COL = "landcover"
EL_COL = "elevation"
WS_COL = "windspeed"
WD_COL = "winddir"
TP_COL = "temp"
RH_COL = "humidity"


# =============================================================================
# Input column aliases
# =============================================================================
COLUMN_ALIASES = {
    "datetime": DT_COL,
    "timestamp": DT_COL,
    "time": DT_COL,

    "r": R_COL,
    "row": R_COL,
    "grid_row": R_COL,

    "c": C_COL,
    "col": C_COL,
    "column": C_COL,
    "grid_col": C_COL,

    "latitude": LAT_COL,
    "lat": LAT_COL,

    "longitude": LON_COL,
    "lon": LON_COL,
    "lng": LON_COL,

    "landcover": LC_COL,
    "Landcover": LC_COL,
    "land_cover": LC_COL,

    "elevation": EL_COL,
    "Elevation": EL_COL,
    "dem": EL_COL,

    "temp": TP_COL,
    "temperature": TP_COL,

    "humidity": RH_COL,
    "rh": RH_COL,

    "windspeed": WS_COL,
    "wind_speed": WS_COL,
    "ws": WS_COL,

    "winddir": WD_COL,
    "wind_dir": WD_COL,
    "wd": WD_COL,

    "fire": FIRE_COL,
    "fire_merged": FIRE_COL,
    "firemask": FIRE_COL,
    "fire_mask": FIRE_COL,
}


# =============================================================================
# Dataclasses
# =============================================================================
@dataclass
class Grid:
    lon: np.ndarray
    lat: np.ndarray
    dx_row_m: np.ndarray
    dy_m: float
    bbox: Tuple[float, float, float, float]
    dlon: float
    dlat: float
    lon_min: float
    lat_min: float
    H: int
    W: int
    r_values: Optional[np.ndarray] = None
    c_values: Optional[np.ndarray] = None

    @property
    def shape(self) -> Tuple[int, int]:
        return (self.H, self.W)


@dataclass
class Params:
    # Numerics
    cfl_target: float = 0.7
    max_speed_cap: float = 0.8
    use_godunov: bool = True

    # IMPORTANT:
    # Keep zero so phi is not periodically reset during a step.
    reinit_every_substeps: int = 0

    # Spread model factors
    slope_k: float = 0.03
    temp_k: float = 0.02
    rh_k: float = 0.25

    # Directional spread factors
    R_head: float = 1.3
    R_flank: float = 0.15
    R_back: float = 0.03

    # Wind-to-base spread
    base_c0: float = 0.005
    base_c1: float = 0.09
    base_ws_norm: float = 5.0

    # Ignition dilation on grid cells
    ignition_dilate_iters: int = 1


@dataclass
class HybridSpreadConfig:
    cell_m_fallback: float = 100.0
    dt_minutes_default: float = 30.0
    cleanup_islands: bool = True
    fire_threshold: float = 0.5
    use_existing_rc_grid: bool = True
    monotonic_growth: bool = True


@dataclass
class HybridFireState:
    grid: Grid
    phi: np.ndarray
    cur_mask: np.ndarray
    land: np.ndarray
    elev: np.ndarray
    ws: np.ndarray
    wd: np.ndarray
    tp: np.ndarray
    rh: np.ndarray
    timestamp: Optional[datetime] = None

    @property
    def shape(self) -> Tuple[int, int]:
        return self.grid.shape


# =============================================================================
# Small helpers
# =============================================================================
def _coerce_dataframe(data: Any) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        return data.copy()
    if isinstance(data, list):
        return pd.DataFrame(data)
    if isinstance(data, tuple):
        return pd.DataFrame(list(data))
    raise TypeError(f"Expected DataFrame or list-of-dicts, got {type(data)!r}")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    # Rename columns to canonical names
    new_cols = []
    for c in out.columns:
        c0 = str(c).strip()
        key = c0 if c0 in COLUMN_ALIASES else c0.lower()
        new_cols.append(COLUMN_ALIASES.get(key, c0.lower()))
    out.columns = new_cols

    cols = list(out.columns)

    def _collapse_duplicate_numeric(col_name: str, reducer: str = "max") -> None:
        nonlocal out, cols

        idxs = [i for i, c in enumerate(cols) if c == col_name]
        if len(idxs) <= 1:
            return

        parts = []
        for idx in idxs:
            ser = pd.to_numeric(out.iloc[:, idx], errors="coerce")
            parts.append(ser)

        stacked = pd.concat(parts, axis=1)

        if reducer == "max":
            merged = stacked.fillna(0.0).max(axis=1)
        elif reducer == "mean":
            merged = stacked.mean(axis=1)
        elif reducer == "first":
            merged = stacked.bfill(axis=1).iloc[:, 0]
        else:
            raise ValueError(f"Unsupported reducer: {reducer}")

        keep_mask = np.ones(len(cols), dtype=bool)
        for idx in idxs:
            keep_mask[idx] = False

        out = out.iloc[:, keep_mask].copy()
        out[col_name] = merged
        cols = list(out.columns)

    _collapse_duplicate_numeric(FIRE_COL, reducer="max")
    _collapse_duplicate_numeric(WS_COL, reducer="mean")
    _collapse_duplicate_numeric(WD_COL, reducer="mean")
    _collapse_duplicate_numeric(TP_COL, reducer="mean")
    _collapse_duplicate_numeric(RH_COL, reducer="mean")
    _collapse_duplicate_numeric(EL_COL, reducer="mean")

    return out


def _parse_timestamp(
    ts: Union[str, datetime, pd.Timestamp, np.datetime64, None]
) -> Optional[datetime]:
    if ts is None:
        return None
    if isinstance(ts, datetime):
        return ts
    if isinstance(ts, pd.Timestamp):
        return ts.to_pydatetime()
    if isinstance(ts, np.datetime64):
        return pd.Timestamp(ts).to_pydatetime()
    if isinstance(ts, str):
        s = ts.strip()
        if not s:
            return None
        return pd.Timestamp(s).to_pydatetime()
    raise TypeError(f"Unsupported timestamp type: {type(ts)!r}")


def _ensure_datetime(df: pd.DataFrame, col: str = DT_COL) -> pd.DataFrame:
    out = df.copy()
    if col in out.columns:
        out[col] = pd.to_datetime(out[col], errors="coerce")
    return out


def _mode_or_nan(x: pd.Series) -> float:
    s = pd.to_numeric(x, errors="coerce").dropna()
    if s.empty:
        return np.nan
    m = s.mode()
    if m.empty:
        return float(s.iloc[0])
    return float(m.iloc[0])


def _fill_nan_with_stat(arr: np.ndarray, mode: str = "median") -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64).copy()
    if not np.isnan(out).any():
        return out

    if mode == "median":
        v = np.nanmedian(out)
    elif mode == "mean":
        v = np.nanmean(out)
    elif mode == "zero":
        v = 0.0
    else:
        raise ValueError(f"Unknown fill mode '{mode}'")

    if not np.isfinite(v):
        v = 0.0
    out[np.isnan(out)] = v
    return out


def _meters_per_degree(lat_mid: float) -> Tuple[float, float]:
    m_per_deg_lat = 111_320.0
    m_per_deg_lon = m_per_deg_lat * math.cos(math.radians(lat_mid))
    return m_per_deg_lat, m_per_deg_lon


def _median_abs_diff(vals: np.ndarray, fallback: float) -> float:
    vals = np.asarray(vals, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size < 2:
        return float(fallback)
    diffs = np.diff(np.sort(vals))
    diffs = np.abs(diffs[np.isfinite(diffs)])
    diffs = diffs[diffs > 0]
    if diffs.size == 0:
        return float(fallback)
    return float(np.median(diffs))


def _select_single_timestamp(
    df: pd.DataFrame,
    timestamp: Optional[Union[str, datetime, pd.Timestamp]] = None,
) -> pd.DataFrame:
    if DT_COL not in df.columns:
        return df.copy()

    out = _ensure_datetime(df, DT_COL)
    if timestamp is None:
        uniq = sorted(out[DT_COL].dropna().unique())
        if len(uniq) == 0:
            raise ValueError("No valid datetime values found")
        t = pd.Timestamp(uniq[-1])
    else:
        t = pd.Timestamp(timestamp)

    sub = out[out[DT_COL] == t].copy()
    if sub.empty:
        raise ValueError(f"No rows found for timestamp {t}")
    return sub


def _dedup_single_timestep(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()

    use_rc = (R_COL in df.columns) and (C_COL in df.columns)
    group_keys = [R_COL, C_COL] if use_rc else [LAT_COL, LON_COL]

    agg = {}
    for c in [DT_COL, LAT_COL, LON_COL, FIRE_COL, LC_COL, EL_COL, WS_COL, WD_COL, TP_COL, RH_COL]:
        if c not in df.columns or c in group_keys:
            continue
        if c == FIRE_COL:
            agg[c] = "max"
        elif c == LC_COL:
            agg[c] = _mode_or_nan
        elif c == DT_COL:
            agg[c] = "first"
        else:
            agg[c] = "mean"

    out = df.groupby(group_keys, sort=False, as_index=False).agg(agg)
    return out


# =============================================================================
# Grid construction
# =============================================================================
def build_grid_from_points_approx_cell(
    lon: np.ndarray,
    lat: np.ndarray,
    cell_m: float = 100.0,
) -> Tuple[Grid, np.ndarray, np.ndarray]:
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)

    lon_min_c = float(np.nanmin(lon))
    lat_min_c = float(np.nanmin(lat))
    lat_max_c = float(np.nanmax(lat))

    lat_mid = 0.5 * (lat_min_c + lat_max_c)
    m_per_deg_lat, m_per_deg_lon = _meters_per_degree(lat_mid)

    dlat = float(cell_m) / max(m_per_deg_lat, EPS)
    dlon = float(cell_m) / max(m_per_deg_lon, EPS)

    lon_bin = np.floor((lon - lon_min_c) / dlon).astype(np.int64)
    lat_bin = np.floor((lat - lat_min_c) / dlat).astype(np.int64)

    H = int(lat_bin.max() + 1)
    W = int(lon_bin.max() + 1)

    lats = lat_min_c + (np.arange(H) + 0.5) * dlat
    lons = lon_min_c + (np.arange(W) + 0.5) * dlon
    lon_grid, lat_grid = np.meshgrid(lons, lats)

    dx_row_m = (111_320.0 * np.cos(np.deg2rad(lat_grid[:, 0])) * dlon).astype(np.float64)
    dy_m = float(abs(dlat) * 111_320.0)

    lon_min_edge = float(lon_grid.min() - 0.5 * dlon)
    lat_min_edge = float(lat_grid.min() - 0.5 * dlat)

    grid = Grid(
        lon=lon_grid.astype(np.float64),
        lat=lat_grid.astype(np.float64),
        dx_row_m=dx_row_m,
        dy_m=dy_m,
        bbox=(
            lon_min_edge,
            lat_min_edge,
            float(lon_grid.max() + 0.5 * dlon),
            float(lat_grid.max() + 0.5 * dlat),
        ),
        dlon=float(dlon),
        dlat=float(dlat),
        lon_min=lon_min_edge,
        lat_min=lat_min_edge,
        H=H,
        W=W,
        r_values=None,
        c_values=None,
    )

    valid = (lon_bin >= 0) & (lon_bin < W) & (lat_bin >= 0) & (lat_bin < H)
    flat = lat_bin * W + lon_bin
    return grid, flat.astype(np.int64), valid.astype(bool)


def build_grid_from_existing_rc(
    df_t: pd.DataFrame,
    *,
    cell_m_fallback: float = 100.0,
) -> Tuple[Grid, np.ndarray, np.ndarray]:
    if R_COL not in df_t.columns or C_COL not in df_t.columns:
        raise KeyError("build_grid_from_existing_rc requires r and c columns")
    if LAT_COL not in df_t.columns or LON_COL not in df_t.columns:
        raise KeyError("build_grid_from_existing_rc requires latitude and longitude columns")

    rr_raw = pd.to_numeric(df_t[R_COL], errors="coerce").to_numpy(np.int64, copy=False)
    cc_raw = pd.to_numeric(df_t[C_COL], errors="coerce").to_numpy(np.int64, copy=False)
    lat_raw = pd.to_numeric(df_t[LAT_COL], errors="coerce").to_numpy(np.float64, copy=False)
    lon_raw = pd.to_numeric(df_t[LON_COL], errors="coerce").to_numpy(np.float64, copy=False)

    if np.isnan(lat_raw).any() or np.isnan(lon_raw).any():
        raise ValueError("Invalid latitude/longitude values while building rc grid")

    r_values = np.sort(np.unique(rr_raw))
    c_values = np.sort(np.unique(cc_raw))

    r_map = {int(v): i for i, v in enumerate(r_values.tolist())}
    c_map = {int(v): i for i, v in enumerate(c_values.tolist())}

    rr = np.array([r_map[int(x)] for x in rr_raw], dtype=np.int64)
    cc = np.array([c_map[int(x)] for x in cc_raw], dtype=np.int64)

    H = len(r_values)
    W = len(c_values)

    lat_grid = np.full((H, W), np.nan, dtype=np.float64)
    lon_grid = np.full((H, W), np.nan, dtype=np.float64)

    tmp = pd.DataFrame({
        "_rr": rr,
        "_cc": cc,
        LAT_COL: lat_raw,
        LON_COL: lon_raw,
    }).groupby(["_rr", "_cc"], as_index=False).mean()

    for _, row in tmp.iterrows():
        r = int(row["_rr"])
        c = int(row["_cc"])
        lat_grid[r, c] = float(row[LAT_COL])
        lon_grid[r, c] = float(row[LON_COL])

    if np.isnan(lat_grid).any() or np.isnan(lon_grid).any():
        raise ValueError("Provided r/c grid is incomplete; missing some cells")

    lat_mid = float(np.nanmean(lat_grid))
    m_per_deg_lat, _ = _meters_per_degree(lat_mid)

    dlat_fallback = float(cell_m_fallback) / max(m_per_deg_lat, EPS)
    dlat = _median_abs_diff(lat_grid[:, 0], dlat_fallback)

    dlon_candidates = []
    for r in range(H):
        dlon_candidates.append(_median_abs_diff(lon_grid[r], np.nan))
    dlon_candidates = np.array(dlon_candidates, dtype=np.float64)
    dlon_candidates = dlon_candidates[np.isfinite(dlon_candidates) & (dlon_candidates > 0)]

    if dlon_candidates.size == 0:
        _, m_per_deg_lon = _meters_per_degree(lat_mid)
        dlon = float(cell_m_fallback) / max(m_per_deg_lon, EPS)
    else:
        dlon = float(np.median(dlon_candidates))

    dx_row_m = (111_320.0 * np.cos(np.deg2rad(lat_grid[:, 0])) * dlon).astype(np.float64)
    dy_m = float(abs(dlat) * 111_320.0)

    lon_min_edge = float(np.nanmin(lon_grid) - 0.5 * dlon)
    lat_min_edge = float(np.nanmin(lat_grid) - 0.5 * dlat)

    grid = Grid(
        lon=lon_grid,
        lat=lat_grid,
        dx_row_m=dx_row_m,
        dy_m=dy_m,
        bbox=(
            lon_min_edge,
            lat_min_edge,
            float(np.nanmax(lon_grid) + 0.5 * dlon),
            float(np.nanmax(lat_grid) + 0.5 * dlat),
        ),
        dlon=float(dlon),
        dlat=float(dlat),
        lon_min=lon_min_edge,
        lat_min=lat_min_edge,
        H=H,
        W=W,
        r_values=r_values.astype(np.int64),
        c_values=c_values.astype(np.int64),
    )

    flat = rr * W + cc
    valid = np.ones_like(flat, dtype=bool)
    return grid, flat.astype(np.int64), valid


# =============================================================================
# Rasterization / alignment
# =============================================================================
def _flat_scatter_mean(flat_idx: np.ndarray, values: np.ndarray, grid_size: int) -> np.ndarray:
    sums = np.zeros(grid_size, dtype=np.float64)
    cnts = np.zeros(grid_size, dtype=np.float64)

    valid = np.isfinite(values)
    np.add.at(sums, flat_idx[valid], values[valid])
    np.add.at(cnts, flat_idx[valid], 1.0)

    out = np.full(grid_size, np.nan, dtype=np.float64)
    good = cnts > 0
    out[good] = sums[good] / cnts[good]
    return out


def _flat_scatter_max_binary(flat_idx: np.ndarray, values: np.ndarray, grid_size: int) -> np.ndarray:
    out = np.zeros(grid_size, dtype=np.uint8)
    vals = (np.asarray(values, dtype=np.float64) > 0).astype(np.uint8)
    np.maximum.at(out, flat_idx, vals)
    return out


def _map_rows_to_grid_flat(df_t: pd.DataFrame, grid: Grid) -> Tuple[np.ndarray, np.ndarray]:
    if grid.r_values is not None and grid.c_values is not None and R_COL in df_t.columns and C_COL in df_t.columns:
        r_map = {int(v): i for i, v in enumerate(grid.r_values.tolist())}
        c_map = {int(v): i for i, v in enumerate(grid.c_values.tolist())}

        rr_src = pd.to_numeric(df_t[R_COL], errors="coerce").to_numpy()
        cc_src = pd.to_numeric(df_t[C_COL], errors="coerce").to_numpy()

        rr = np.array([r_map.get(int(x), -1) if np.isfinite(x) else -1 for x in rr_src], dtype=np.int64)
        cc = np.array([c_map.get(int(x), -1) if np.isfinite(x) else -1 for x in cc_src], dtype=np.int64)

        valid = (rr >= 0) & (rr < grid.H) & (cc >= 0) & (cc < grid.W)
        flat = rr * grid.W + cc
        return flat.astype(np.int64), valid.astype(bool)

    if LAT_COL not in df_t.columns or LON_COL not in df_t.columns:
        raise KeyError("Need either (r,c) or (latitude,longitude) to align rows to grid")

    lat = pd.to_numeric(df_t[LAT_COL], errors="coerce").to_numpy(np.float64, copy=False)
    lon = pd.to_numeric(df_t[LON_COL], errors="coerce").to_numpy(np.float64, copy=False)

    rr = np.floor((lat - grid.lat_min) / max(grid.dlat, EPS)).astype(np.int64)
    cc = np.floor((lon - grid.lon_min) / max(grid.dlon, EPS)).astype(np.int64)

    valid = (rr >= 0) & (rr < grid.H) & (cc >= 0) & (cc < grid.W)
    flat = rr * grid.W + cc
    return flat.astype(np.int64), valid.astype(bool)


def _rasterize_state_fields(df_t: pd.DataFrame, grid: Grid) -> Dict[str, np.ndarray]:
    flat_idx, valid = _map_rows_to_grid_flat(df_t, grid)
    if not bool(np.all(valid)):
        raise ValueError("Some rows could not be aligned to the simulation grid")

    dfv = df_t.loc[valid].copy()
    flatv = flat_idx[valid]
    grid_size = grid.H * grid.W

    if FIRE_COL in dfv.columns:
        fire_series = pd.to_numeric(dfv[FIRE_COL], errors="coerce").fillna(0.0)
    else:
        fire_series = pd.Series(np.zeros(len(dfv), dtype=np.float64), index=dfv.index)

    fire_flat = _flat_scatter_max_binary(
        flatv,
        fire_series.to_numpy(np.float64, copy=False),
        grid_size,
    ).reshape(grid.H, grid.W).astype(np.uint8)

    land_vals = pd.to_numeric(dfv[LC_COL], errors="coerce").to_numpy(np.float64, copy=False)
    elev_vals = pd.to_numeric(dfv[EL_COL], errors="coerce").to_numpy(np.float64, copy=False)

    land_flat = _fill_nan_with_stat(_flat_scatter_mean(flatv, land_vals, grid_size), mode="median")
    elev_flat = _fill_nan_with_stat(_flat_scatter_mean(flatv, elev_vals, grid_size), mode="median")

    ws_vals = pd.to_numeric(dfv[WS_COL], errors="coerce").to_numpy(np.float64, copy=False)
    wd_vals = pd.to_numeric(dfv[WD_COL], errors="coerce").to_numpy(np.float64, copy=False)
    tp_vals = pd.to_numeric(dfv[TP_COL], errors="coerce").to_numpy(np.float64, copy=False)
    rh_vals = pd.to_numeric(dfv[RH_COL], errors="coerce").to_numpy(np.float64, copy=False)

    ws_flat = _fill_nan_with_stat(_flat_scatter_mean(flatv, ws_vals, grid_size), mode="mean")
    wd_flat = _fill_nan_with_stat(_flat_scatter_mean(flatv, wd_vals, grid_size), mode="mean")
    tp_flat = _fill_nan_with_stat(_flat_scatter_mean(flatv, tp_vals, grid_size), mode="mean")
    rh_flat = _fill_nan_with_stat(_flat_scatter_mean(flatv, rh_vals, grid_size), mode="mean")

    return {
        FIRE_COL: fire_flat,
        LC_COL: land_flat.reshape(grid.H, grid.W).astype(np.float32),
        EL_COL: elev_flat.reshape(grid.H, grid.W).astype(np.float32),
        WS_COL: ws_flat.reshape(grid.H, grid.W).astype(np.float32),
        WD_COL: wd_flat.reshape(grid.H, grid.W).astype(np.float32),
        TP_COL: tp_flat.reshape(grid.H, grid.W).astype(np.float32),
        RH_COL: rh_flat.reshape(grid.H, grid.W).astype(np.float32),
    }


def _extract_step_overrides(df_t: pd.DataFrame, state: HybridFireState) -> Dict[str, Any]:
    flat_idx, valid = _map_rows_to_grid_flat(df_t, state.grid)
    if not bool(np.all(valid)):
        raise ValueError("Some future-step rows could not be aligned to the simulation grid")

    dfv = df_t.loc[valid].copy()
    flatv = flat_idx[valid]
    H, W = state.shape
    grid_size = H * W

    out: Dict[str, Any] = {}

    for col, fill_mode in [(WS_COL, "mean"), (WD_COL, "mean"), (TP_COL, "mean"), (RH_COL, "mean")]:
        if col not in dfv.columns:
            raise KeyError(f"Missing required future-step column '{col}'")
        vals = pd.to_numeric(dfv[col], errors="coerce").to_numpy(np.float64, copy=False)
        arr = _fill_nan_with_stat(_flat_scatter_mean(flatv, vals, grid_size), mode=fill_mode)
        out[col] = arr.reshape(H, W).astype(np.float32)

    if LC_COL in dfv.columns:
        vals = pd.to_numeric(dfv[LC_COL], errors="coerce").to_numpy(np.float64, copy=False)
        arr = _fill_nan_with_stat(_flat_scatter_mean(flatv, vals, grid_size), mode="median")
        out[LC_COL] = arr.reshape(H, W).astype(np.float32)

    if EL_COL in dfv.columns:
        vals = pd.to_numeric(dfv[EL_COL], errors="coerce").to_numpy(np.float64, copy=False)
        arr = _fill_nan_with_stat(_flat_scatter_mean(flatv, vals, grid_size), mode="median")
        out[EL_COL] = arr.reshape(H, W).astype(np.float32)

    ts = None
    if DT_COL in dfv.columns:
        uniq = sorted(pd.to_datetime(dfv[DT_COL], errors="coerce").dropna().unique())
        if len(uniq) > 0:
            ts = pd.Timestamp(uniq[0]).to_pydatetime()
    out[DT_COL] = ts

    return out


# =============================================================================
# Morphology / cleanup
# =============================================================================
def reinitialize_phi_from_mask(mask: np.ndarray, dx_row_m: np.ndarray, dy_m: float) -> np.ndarray:
    dx_for_edt = float(np.mean(dx_row_m))
    d_out = distance_transform_edt(mask == 0, sampling=(dy_m, dx_for_edt))
    d_in = distance_transform_edt(mask == 1, sampling=(dy_m, dx_for_edt))
    return (d_out - d_in).astype(np.float32)


def keep_connected_to_anchors(mask: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    if int(mask.sum()) == 0:
        return mask.astype(np.uint8)

    lab, n = cc_label(mask.astype(np.uint8), structure=np.ones((3, 3), dtype=np.int8))
    if n <= 1:
        return mask.astype(np.uint8)

    anchor_labels = np.unique(lab[anchors.astype(bool)])
    anchor_labels = anchor_labels[anchor_labels != 0]

    if anchor_labels.size > 0:
        return np.isin(lab, anchor_labels).astype(np.uint8)

    counts = np.bincount(lab.ravel())
    counts[0] = 0
    best = counts.argmax()
    return (lab == best).astype(np.uint8)


def enforce_no_water(mask: np.ndarray, landcover: np.ndarray) -> np.ndarray:
    return np.where(np.round(landcover).astype(np.int32) == 6, 0, mask).astype(np.uint8)


def rasterize_ignitions_rc(
    ignitions_rc: Optional[Iterable[Tuple[int, int]]],
    *,
    shape: Tuple[int, int],
    dilate_iters: int = 1,
) -> np.ndarray:
    H, W = shape
    mask = np.zeros((H, W), dtype=np.uint8)
    if ignitions_rc is None:
        return mask

    for r, c in ignitions_rc:
        rr, cc = int(r), int(c)
        if 0 <= rr < H and 0 <= cc < W:
            mask[rr, cc] = 1

    if dilate_iters > 0 and mask.any():
        struct = generate_binary_structure(2, 2)
        mask = binary_dilation(mask, structure=struct, iterations=int(dilate_iters)).astype(np.uint8)
    return mask


def _enforce_phi_sign_consistency(
    phi: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """
    Preserve continuous phi as much as possible.
    Only repair cells whose sign is inconsistent with the final mask.
    This is the key piece that lets the model remember sub-cell front progress.
    """
    out = np.asarray(phi, dtype=np.float32).copy()
    eps_phi = np.float32(1e-4)

    inside = mask > 0
    outside = ~inside

    bad_inside = inside & (out >= 0.0)
    bad_outside = outside & (out <= 0.0)

    out[bad_inside] = -eps_phi
    out[bad_outside] = eps_phi
    return out.astype(np.float32)


# =============================================================================
# Physics core
# =============================================================================
def grad_centered(phi: np.ndarray, dx_row_m: np.ndarray, dy_m: float) -> Tuple[np.ndarray, np.ndarray]:
    ph = np.pad(phi, ((1, 1), (1, 1)), mode="edge")
    dphidx = (ph[1:-1, 2:] - ph[1:-1, :-2]) / (2.0 * dx_row_m[:, None])
    dphidy = (ph[2:, 1:-1] - ph[:-2, 1:-1]) / (2.0 * dy_m)
    return dphidx, dphidy


def grad_godunov(phi: np.ndarray, dx_row_m: np.ndarray, dy_m: float) -> np.ndarray:
    ph = np.pad(phi, ((1, 1), (1, 1)), mode="edge")
    dphx_f = (ph[1:-1, 2:] - ph[1:-1, 1:-1]) / (dx_row_m[:, None] + EPS)
    dphx_b = (ph[1:-1, 1:-1] - ph[1:-1, :-2]) / (dx_row_m[:, None] + EPS)
    dphy_f = (ph[2:, 1:-1] - ph[1:-1, 1:-1]) / (dy_m + EPS)
    dphy_b = (ph[1:-1, 1:-1] - ph[:-2, 1:-1]) / (dy_m + EPS)

    phi_pos = phi > 0
    gradx_sq = np.where(
        phi_pos,
        np.maximum(np.maximum(dphx_b, 0.0) ** 2, np.minimum(dphx_f, 0.0) ** 2),
        np.maximum(np.maximum(dphx_f, 0.0) ** 2, np.minimum(dphx_b, 0.0) ** 2),
    )
    grady_sq = np.where(
        phi_pos,
        np.maximum(np.maximum(dphy_b, 0.0) ** 2, np.minimum(dphy_f, 0.0) ** 2),
        np.maximum(np.maximum(dphy_f, 0.0) ** 2, np.minimum(dphy_b, 0.0) ** 2),
    )
    return np.sqrt(gradx_sq + grady_sq) + EPS


def slope_grad(elev: np.ndarray, dx_row_m: np.ndarray, dy_m: float) -> np.ndarray:
    dzdx, dzdy = grad_centered(elev, dx_row_m, dy_m)
    return np.sqrt(dzdx ** 2 + dzdy ** 2)


def compute_fire_speed(
    phi: np.ndarray,
    U: np.ndarray,
    V: np.ndarray,
    landcover: np.ndarray,
    elev: np.ndarray,
    temp_c: np.ndarray,
    rh_pct: np.ndarray,
    grid: Grid,
    params: Params,
) -> np.ndarray:
    dphidx, dphidy = grad_centered(phi, grid.dx_row_m, grid.dy_m)
    grad_abs = np.sqrt(dphidx ** 2 + dphidy ** 2) + EPS
    nx, ny = dphidx / grad_abs, dphidy / grad_abs

    Wmag = np.hypot(U, V) + EPS
    wx, wy = U / Wmag, V / Wmag

    dot = np.clip(nx * wx + ny * wy, -1.0, 1.0)
    dot = np.sign(dot) * (np.abs(dot) ** 1.5)

    head = np.clip(dot, 0.0, 1.0)
    back = np.clip(-dot, 0.0, 1.0)
    flank = 1.0 - head - back
    dir_factor = params.R_head * head + params.R_flank * flank + params.R_back * back

    lc = np.round(landcover).astype(np.int32)

    fuel = np.where(
        lc == 6, 0.0,
        np.where(lc == 4, 1.0, np.where(lc == 5, 0.5, 0.25))
    )

    slope = 1.0 + params.slope_k * slope_grad(elev, grid.dx_row_m, grid.dy_m)
    temp_fac = 1.0 + params.temp_k * (temp_c - 25.0)
    rh_fac = 1.0 - params.rh_k * (np.clip(rh_pct, 0.0, 100.0) / 100.0)

    base = params.base_c0 + params.base_c1 * (Wmag / max(params.base_ws_norm, EPS))
    speed = base * dir_factor * fuel * slope * temp_fac * rh_fac
    speed = np.where(lc == 6, 0.0, speed)

    return np.clip(speed, 0.0, params.max_speed_cap).astype(np.float32)


def evolve_levelset_CFL(
    phi: np.ndarray,
    speed: np.ndarray,
    dt_seconds: float,
    grid: Grid,
    params: Params,
) -> np.ndarray:
    vmax = float(np.nanmax(speed))
    if vmax <= 1e-12:
        return phi.copy().astype(np.float32)

    dx_min = float(min(np.min(grid.dx_row_m), grid.dy_m))
    max_dt = params.cfl_target * dx_min / (vmax + EPS)
    n_sub = max(1, int(math.ceil(dt_seconds / max_dt)))
    dt_sub = float(dt_seconds) / n_sub

    phi_new = phi.copy().astype(np.float32)

    for k in range(n_sub):
        if params.use_godunov:
            grad_phi = grad_godunov(phi_new, grid.dx_row_m, grid.dy_m)
        else:
            gx, gy = grad_centered(phi_new, grid.dx_row_m, grid.dy_m)
            grad_phi = np.sqrt(gx * gx + gy * gy) + EPS

        phi_new = phi_new - dt_sub * speed * grad_phi

        if params.reinit_every_substeps > 0 and ((k + 1) % params.reinit_every_substeps == 0):
            mask_tmp = (phi_new < 0).astype(np.uint8)
            phi_new = reinitialize_phi_from_mask(mask_tmp, grid.dx_row_m, grid.dy_m)

    return phi_new.astype(np.float32)


def step_fire(
    phi: np.ndarray,
    prev_mask: np.ndarray,
    ws_kmh: np.ndarray,
    wd_deg: np.ndarray,
    temp_c: np.ndarray,
    rh_pct: np.ndarray,
    landcover: np.ndarray,
    elev: np.ndarray,
    grid: Grid,
    params: Params,
    dt_minutes: float,
    *,
    monotonic_growth: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    theta = np.deg2rad(wd_deg)
    WS = ws_kmh / 3.6

    # Meteorological direction -> flow vector
    U = -np.sin(theta) * WS
    V = -np.cos(theta) * WS

    speed = compute_fire_speed(phi, U, V, landcover, elev, temp_c, rh_pct, grid, params)
    phi_evolved = evolve_levelset_CFL(phi, speed, float(dt_minutes) * 60.0, grid, params)

    mask = (phi_evolved < 0).astype(np.uint8)

    if monotonic_growth:
        mask = np.maximum(mask, prev_mask).astype(np.uint8)

    mask = enforce_no_water(mask, landcover)

    # IMPORTANT:
    # We do not rebuild phi from mask here.
    return phi_evolved.astype(np.float32), mask.astype(np.uint8)


# =============================================================================
# Main service class
# =============================================================================
class HybridFireSpreadModel:
    def __init__(
        self,
        cfg: Optional[HybridSpreadConfig] = None,
        params: Optional[Params] = None,
    ) -> None:
        self.cfg = cfg or HybridSpreadConfig()
        self.params = params or Params()

    def normalize_input(self, data: Any) -> pd.DataFrame:
        df = _coerce_dataframe(data)
        df = normalize_columns(df)
        df = _ensure_datetime(df, DT_COL)
        return df

    def build_state_from_dataframe(
        self,
        data: Any,
        *,
        timestamp: Optional[Union[str, datetime, pd.Timestamp]] = None,
        ignitions_rc: Optional[Iterable[Tuple[int, int]]] = None,
        ignore_input_fire: bool = False,
    ) -> HybridFireState:
        df = self.normalize_input(data)
        df_t = _select_single_timestamp(df, timestamp=timestamp) if DT_COL in df.columns else df.copy()
        df_t = _dedup_single_timestep(df_t)

        required = [LAT_COL, LON_COL, LC_COL, EL_COL, WS_COL, WD_COL, TP_COL, RH_COL]
        missing = [c for c in required if c not in df_t.columns]
        if missing:
            raise KeyError(f"Missing required columns for state build: {missing}")

        if self.cfg.use_existing_rc_grid and R_COL in df_t.columns and C_COL in df_t.columns:
            grid, _, valid = build_grid_from_existing_rc(
                df_t,
                cell_m_fallback=float(self.cfg.cell_m_fallback),
            )
        else:
            lon = pd.to_numeric(df_t[LON_COL], errors="coerce").to_numpy(np.float64, copy=False)
            lat = pd.to_numeric(df_t[LAT_COL], errors="coerce").to_numpy(np.float64, copy=False)
            grid, _, valid = build_grid_from_points_approx_cell(
                lon,
                lat,
                cell_m=float(self.cfg.cell_m_fallback),
            )

        if not bool(np.all(valid)):
            raise ValueError("Some rows were invalid during grid construction")

        fields = _rasterize_state_fields(df_t, grid)

        cur_mask = fields[FIRE_COL].copy()
        if ignore_input_fire:
            cur_mask = np.zeros_like(cur_mask, dtype=np.uint8)

        if ignitions_rc is not None:
            ign_mask = rasterize_ignitions_rc(
                ignitions_rc,
                shape=grid.shape,
                dilate_iters=int(self.params.ignition_dilate_iters),
            )
            cur_mask = np.maximum(cur_mask, ign_mask).astype(np.uint8)

        # Only initial phi comes from mask
        phi = reinitialize_phi_from_mask(cur_mask, grid.dx_row_m, grid.dy_m)

        ts = None
        if DT_COL in df_t.columns:
            uniq = sorted(pd.to_datetime(df_t[DT_COL], errors="coerce").dropna().unique())
            if len(uniq) > 0:
                ts = pd.Timestamp(uniq[0]).to_pydatetime()

        return HybridFireState(
            grid=grid,
            phi=phi.astype(np.float32),
            cur_mask=cur_mask.astype(np.uint8),
            land=fields[LC_COL].astype(np.float32),
            elev=fields[EL_COL].astype(np.float32),
            ws=fields[WS_COL].astype(np.float32),
            wd=fields[WD_COL].astype(np.float32),
            tp=fields[TP_COL].astype(np.float32),
            rh=fields[RH_COL].astype(np.float32),
            timestamp=ts,
        )

    def extract_step_overrides(
        self,
        data: Any,
        *,
        template_state: HybridFireState,
        timestamp: Optional[Union[str, datetime, pd.Timestamp]] = None,
    ) -> Dict[str, Any]:
        df = self.normalize_input(data)
        df_t = _select_single_timestamp(df, timestamp=timestamp) if DT_COL in df.columns else df.copy()
        df_t = _dedup_single_timestep(df_t)
        return _extract_step_overrides(df_t, template_state)

    def predict_next_step(
        self,
        state: HybridFireState,
        *,
        dt_minutes: Optional[float] = None,
        cleanup_islands: Optional[bool] = None,
        step_df: Optional[Any] = None,
        step_overrides: Optional[Mapping[str, Any]] = None,
        return_aux: bool = False,
    ) -> Tuple[np.ndarray, HybridFireState, Optional[Dict[str, Any]]]:
        if step_df is not None and step_overrides is not None:
            raise ValueError("Provide either step_df or step_overrides, not both")

        dt_use = float(self.cfg.dt_minutes_default if dt_minutes is None else dt_minutes)
        do_cleanup = self.cfg.cleanup_islands if cleanup_islands is None else bool(cleanup_islands)

        if step_df is not None:
            overrides = self.extract_step_overrides(step_df, template_state=state)
        elif step_overrides is not None:
            overrides = dict(step_overrides)
        else:
            overrides = {}

        ws = np.asarray(overrides.get(WS_COL, state.ws), dtype=np.float32)
        wd = np.asarray(overrides.get(WD_COL, state.wd), dtype=np.float32)
        tp = np.asarray(overrides.get(TP_COL, state.tp), dtype=np.float32)
        rh = np.asarray(overrides.get(RH_COL, state.rh), dtype=np.float32)

        land = np.asarray(overrides.get(LC_COL, state.land), dtype=np.float32)
        elev = np.asarray(overrides.get(EL_COL, state.elev), dtype=np.float32)

        for name, arr in [
            ("windspeed", ws),
            ("winddir", wd),
            ("temp", tp),
            ("humidity", rh),
            ("landcover", land),
            ("elevation", elev),
        ]:
            if arr.shape != state.shape:
                raise ValueError(f"{name} override has shape {arr.shape}, expected {state.shape}")

        prev_mask = state.cur_mask.copy()

        phi_evolved, next_mask = step_fire(
            phi=state.phi,
            prev_mask=prev_mask,
            ws_kmh=ws,
            wd_deg=wd,
            temp_c=tp,
            rh_pct=rh,
            landcover=land,
            elev=elev,
            grid=state.grid,
            params=self.params,
            dt_minutes=dt_use,
            monotonic_growth=bool(self.cfg.monotonic_growth),
        )

        if do_cleanup:
            next_mask = keep_connected_to_anchors(next_mask, prev_mask)

        next_mask = enforce_no_water(next_mask, land)

        # IMPORTANT:
        # Preserve the evolved continuous front. Only repair sign mismatches.
        phi_next = _enforce_phi_sign_consistency(phi_evolved, next_mask)

        ts_next = overrides.get(DT_COL, None)
        if ts_next is None:
            ts_next = state.timestamp + timedelta(minutes=dt_use) if state.timestamp is not None else None

        next_state = HybridFireState(
            grid=state.grid,
            phi=phi_next.astype(np.float32),
            cur_mask=next_mask.astype(np.uint8),
            land=land.astype(np.float32),
            elev=elev.astype(np.float32),
            ws=ws.astype(np.float32),
            wd=wd.astype(np.float32),
            tp=tp.astype(np.float32),
            rh=rh.astype(np.float32),
            timestamp=_parse_timestamp(ts_next),
        )

        aux = None
        if return_aux:
            new_cells = int(((next_mask > 0) & (prev_mask == 0)).sum())
            aux = {
                "current_timestamp": state.timestamp,
                "next_timestamp": next_state.timestamp,
                "dt_minutes": dt_use,
                "burned_cells": int(next_mask.sum()),
                "new_cells": new_cells,
                "grid_shape": list(state.shape),
            }

        return next_mask.astype(np.float32), next_state, aux

    def state_to_frame(
        self,
        state: HybridFireState,
        *,
        fire_col_out: str = "fire",
        landcover_col_out: str = "Landcover",
        elevation_col_out: str = "Elevation",
    ) -> pd.DataFrame:
        H, W = state.shape
        rr_local = np.repeat(np.arange(H), W)
        cc_local = np.tile(np.arange(W), H)

        if state.grid.r_values is not None:
            r_out = state.grid.r_values[rr_local]
        else:
            r_out = rr_local

        if state.grid.c_values is not None:
            c_out = state.grid.c_values[cc_local]
        else:
            c_out = cc_local

        ts_val = pd.Timestamp(state.timestamp) if state.timestamp is not None else pd.NaT

        frame = pd.DataFrame({
            DT_COL: [ts_val] * (H * W),
            R_COL: r_out.astype(np.int64),
            C_COL: c_out.astype(np.int64),
            LAT_COL: state.grid.lat.reshape(-1).astype(np.float64),
            LON_COL: state.grid.lon.reshape(-1).astype(np.float64),
            landcover_col_out: np.round(state.land.reshape(-1)).astype(np.int32),
            elevation_col_out: state.elev.reshape(-1).astype(np.float32),
            TP_COL: state.tp.reshape(-1).astype(np.float32),
            RH_COL: state.rh.reshape(-1).astype(np.float32),
            WS_COL: state.ws.reshape(-1).astype(np.float32),
            WD_COL: state.wd.reshape(-1).astype(np.float32),
            fire_col_out: state.cur_mask.reshape(-1).astype(np.float32),
        })

        frame = frame.sort_values([R_COL, C_COL]).reset_index(drop=True)
        return frame

    def frame_to_results_list(self, frame: pd.DataFrame) -> List[Dict[str, Any]]:
        out = frame.copy()
        if DT_COL in out.columns:
            out[DT_COL] = out[DT_COL].astype(str)
        return out.to_dict(orient="records")

    def rollout(
        self,
        state: HybridFireState,
        *,
        steps: Optional[int] = None,
        future_steps: Optional[Sequence[Any]] = None,
        dt_minutes: Optional[float] = None,
        cleanup_islands: Optional[bool] = None,
        fire_col_out: str = "fire",
        landcover_col_out: str = "Landcover",
        elevation_col_out: str = "Elevation",
        return_aux: bool = True,
    ) -> Dict[str, Any]:
        if future_steps is None and steps is None:
            raise ValueError("Provide either future_steps or steps")

        if future_steps is not None:
            n_steps = int(len(future_steps))
        else:
            n_steps = int(steps)

        if n_steps <= 0:
            raise ValueError(f"n_steps must be > 0, got {n_steps}")

        states: List[HybridFireState] = []
        frames: List[pd.DataFrame] = []
        results_list: List[List[Dict[str, Any]]] = []
        aux_list: List[Dict[str, Any]] = []

        cur = state
        for i in range(n_steps):
            step_data = None if future_steps is None else future_steps[i]

            _, nxt, aux = self.predict_next_step(
                cur,
                dt_minutes=dt_minutes,
                cleanup_islands=cleanup_islands,
                step_df=step_data,
                step_overrides=None,
                return_aux=True,
            )

            frame = self.state_to_frame(
                nxt,
                fire_col_out=fire_col_out,
                landcover_col_out=landcover_col_out,
                elevation_col_out=elevation_col_out,
            )

            states.append(nxt)
            frames.append(frame)
            results_list.append(self.frame_to_results_list(frame))
            aux_list.append(aux if aux is not None else {})
            cur = nxt

        out: Dict[str, Any] = {
            "states": states,
            "frames": frames,
            "results_list": results_list,
        }
        if return_aux:
            out["aux"] = aux_list
        return out

    def rollout_from_full_dataframe(
        self,
        data: Any,
        *,
        history_timestamp: Union[str, datetime, pd.Timestamp],
        future_timestamps: Optional[Sequence[Union[str, datetime, pd.Timestamp]]] = None,
        steps: Optional[int] = None,
        ignitions_rc: Optional[Iterable[Tuple[int, int]]] = None,
        ignore_input_fire: bool = False,
        dt_minutes: Optional[float] = None,
        cleanup_islands: Optional[bool] = None,
        fire_col_out: str = "fire",
        landcover_col_out: str = "Landcover",
        elevation_col_out: str = "Elevation",
    ) -> Dict[str, Any]:
        df = self.normalize_input(data)
        if DT_COL not in df.columns:
            raise KeyError("rollout_from_full_dataframe requires datetime column")

        history_t = pd.Timestamp(history_timestamp)
        df_hist = df[df[DT_COL] == history_t].copy()
        if df_hist.empty:
            raise ValueError(f"No rows found for history_timestamp={history_t}")

        state0 = self.build_state_from_dataframe(
            df_hist,
            timestamp=history_t,
            ignitions_rc=ignitions_rc,
            ignore_input_fire=ignore_input_fire,
        )

        if future_timestamps is None:
            all_future = sorted(t for t in df[DT_COL].dropna().unique() if pd.Timestamp(t) > history_t)
            if steps is not None:
                all_future = all_future[:int(steps)]
            chosen_future = [pd.Timestamp(t) for t in all_future]
        else:
            chosen_future = [pd.Timestamp(t) for t in future_timestamps]

        future_steps = [df[df[DT_COL] == t].copy() for t in chosen_future]
        return self.rollout(
            state=state0,
            future_steps=future_steps,
            dt_minutes=dt_minutes,
            cleanup_islands=cleanup_islands,
            fire_col_out=fire_col_out,
            landcover_col_out=landcover_col_out,
            elevation_col_out=elevation_col_out,
            return_aux=True,
        )


# =============================================================================
# Optional top-level wrapper
# =============================================================================
def run_hybrid_fire_spread(
    data: Any,
    *,
    history_timestamp: Union[str, datetime, pd.Timestamp],
    future_timestamps: Optional[Sequence[Union[str, datetime, pd.Timestamp]]] = None,
    steps: Optional[int] = None,
    ignitions_rc: Optional[Iterable[Tuple[int, int]]] = None,
    ignore_input_fire: bool = False,
    dt_minutes: float = 30.0,
    fire_col_out: str = "fire",
) -> Dict[str, Any]:
    model = HybridFireSpreadModel()
    return model.rollout_from_full_dataframe(
        data=data,
        history_timestamp=history_timestamp,
        future_timestamps=future_timestamps,
        steps=steps,
        ignitions_rc=ignitions_rc,
        ignore_input_fire=ignore_input_fire,
        dt_minutes=dt_minutes,
        fire_col_out=fire_col_out,
    )