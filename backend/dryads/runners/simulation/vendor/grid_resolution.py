from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd


FIRE_COLUMNS = ("fire_merged", "fire", "pred_fire_merged", "pred_accum_bin")
MEAN_COLUMNS = (
    "latitude",
    "longitude",
    "Elevation",
    "temp",
    "humidity",
    "windspeed",
    "precipitation",
    "solar_radiation",
    "cloud_cover",
    "precip_history_72h",
    "ndvi",
)
FIRST_COLUMNS = (
    "datetime",
    "frame_role",
    "minutes_from_ignition",
    "history_index",
    "pred_horizon_min",
)


def infer_square_grid_size(df: pd.DataFrame, *, r_col: str = "r", c_col: str = "c") -> int:
    if r_col not in df.columns or c_col not in df.columns:
        raise ValueError(f"DataFrame must contain '{r_col}' and '{c_col}' columns")

    r_max = int(pd.to_numeric(df[r_col], errors="raise").max())
    c_max = int(pd.to_numeric(df[c_col], errors="raise").max())
    size = max(r_max, c_max) + 1
    expected = size * size
    if len(df) != expected:
        raise ValueError(f"Expected {expected} rows for {size}x{size} grid, got {len(df)}")
    return size


def resolution_factor(fine_grid_size: int, coarse_grid_size: int) -> int:
    fine = int(fine_grid_size)
    coarse = int(coarse_grid_size)
    if fine <= 0 or coarse <= 0:
        raise ValueError("Grid sizes must be positive")
    if fine % coarse != 0:
        raise ValueError(f"fine_grid_size={fine} is not divisible by coarse_grid_size={coarse}")
    return fine // coarse


def _mode_int(values: pd.Series) -> int:
    vals = pd.to_numeric(values, errors="coerce").dropna().round().astype(np.int32)
    if vals.empty:
        return 0
    counts = vals.value_counts()
    max_count = int(counts.max())
    winners = sorted(int(k) for k, v in counts.items() if int(v) == max_count)
    return winners[0]


def _circular_mean_degrees(values: pd.Series) -> float:
    arr = pd.to_numeric(values, errors="coerce").dropna().to_numpy(np.float64)
    if arr.size == 0:
        return 0.0
    theta = np.deg2rad(np.mod(arr, 360.0))
    s = float(np.sin(theta).mean())
    c = float(np.cos(theta).mean())
    if abs(s) < 1e-12 and abs(c) < 1e-12:
        return float(np.mod(arr.mean(), 360.0))
    return float(np.mod(np.rad2deg(np.arctan2(s, c)), 360.0))


def _first_value(values: pd.Series):
    non_na = values.dropna()
    if non_na.empty:
        return np.nan
    return non_na.iloc[0]


def _build_agg_spec(df: pd.DataFrame, extra_first_cols: Iterable[str] = ()) -> dict:
    agg = {}
    for col in MEAN_COLUMNS:
        if col in df.columns:
            agg[col] = "mean"
    for col in FIRST_COLUMNS:
        if col in df.columns:
            agg[col] = _first_value
    for col in extra_first_cols:
        if col in df.columns:
            agg[col] = _first_value
    if "Landcover" in df.columns:
        agg["Landcover"] = _mode_int
    if "Landcover_original" in df.columns:
        agg["Landcover_original"] = _mode_int
    if "winddir" in df.columns:
        agg["winddir"] = _circular_mean_degrees
    for col in FIRE_COLUMNS:
        if col in df.columns:
            agg[col] = "max"
    return agg


def _validate_fire_aggregation_mode(mode: str) -> str:
    normalized = str(mode).strip().lower()
    aliases = {
        "or": "block_or",
        "max": "block_or",
        "block": "block_or",
        "block_or": "block_or",
        "component": "component_area",
        "component_area": "component_area",
        "component-aware": "component_area",
        "component_aware": "component_area",
        "area": "component_area",
        "area_preserving": "component_area",
        "component_centroid": "component_area",
    }
    if normalized not in aliases:
        raise ValueError(
            "fire_aggregation must be one of 'block_or' or 'component_area', "
            f"got {mode!r}"
        )
    return aliases[normalized]


def _component_area_coarse_mask(
    fine_mask: np.ndarray,
    *,
    coarse_grid_size: int,
    factor: int,
) -> np.ndarray:
    """Map fine-fire components to an area-preserving coarse mask.

    Each connected component gets ceil(n_fine_cells / fine_cells_per_coarse)
    coarse cells. The selected coarse cells are those with the largest actual
    fine-cell overlap, with centroid distance used only as a tie breaker.
    """
    burned = np.asarray(fine_mask, dtype=np.uint8) > 0
    out = np.zeros((int(coarse_grid_size), int(coarse_grid_size)), dtype=np.uint8)
    if not burned.any():
        return out

    visited = np.zeros_like(burned, dtype=bool)
    rows, cols = np.nonzero(burned)
    neighbors = (
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1),
    )
    n_rows, n_cols = burned.shape

    for start_r, start_c in zip(rows, cols):
        sr = int(start_r)
        sc = int(start_c)
        if visited[sr, sc]:
            continue

        stack = [(sr, sc)]
        visited[sr, sc] = True
        comp_r: list[int] = []
        comp_c: list[int] = []

        while stack:
            r, c = stack.pop()
            comp_r.append(r)
            comp_c.append(c)
            for dr, dc in neighbors:
                nr = r + dr
                nc = c + dc
                if nr < 0 or nr >= n_rows or nc < 0 or nc >= n_cols:
                    continue
                if visited[nr, nc] or not burned[nr, nc]:
                    continue
                visited[nr, nc] = True
                stack.append((nr, nc))

        arr_r = np.asarray(comp_r, dtype=np.int32)
        arr_c = np.asarray(comp_c, dtype=np.int32)
        comp_size = int(arr_r.size)
        coarse_r = arr_r // int(factor)
        coarse_c = arr_c // int(factor)
        unique, counts = np.unique(
            np.column_stack([coarse_r, coarse_c]),
            axis=0,
            return_counts=True,
        )

        fine_per_coarse = int(factor) * int(factor)
        n_select = int(np.ceil(comp_size / float(fine_per_coarse)))
        n_select = max(1, min(int(unique.shape[0]), n_select))

        centroid_r = float((arr_r.astype(np.float64) + 0.5).mean())
        centroid_c = float((arr_c.astype(np.float64) + 0.5).mean())
        candidates = []
        for (cr, cc), count in zip(unique, counts):
            center_r = (float(cr) + 0.5) * float(factor)
            center_c = (float(cc) + 0.5) * float(factor)
            dist2 = (center_r - centroid_r) ** 2 + (center_c - centroid_c) ** 2
            candidates.append((int(count), float(dist2), int(cr), int(cc)))

        candidates.sort(key=lambda x: (-x[0], x[1], x[2], x[3]))
        for _, _, cr, cc in candidates[:n_select]:
            out[cr, cc] = 1

    return out


def aggregate_fine_frame_to_coarse(
    fine_df: pd.DataFrame,
    *,
    fine_grid_size: int | None = None,
    coarse_grid_size: int = 30,
    extra_first_cols: Sequence[str] = (),
    fire_aggregation: str = "block_or",
) -> pd.DataFrame:
    """Aggregate one fine-grid frame into one coarse transformer frame.

    Landcover uses integer mode. Continuous/static fields use mean, except
    wind direction which uses circular mean. Fire-like columns use either
    block OR or area-preserving connected-component aggregation.
    """
    if fine_grid_size is None:
        fine_grid_size = infer_square_grid_size(fine_df)
    factor = resolution_factor(int(fine_grid_size), int(coarse_grid_size))
    fire_aggregation = _validate_fire_aggregation_mode(fire_aggregation)

    df = fine_df.copy()
    df["r"] = pd.to_numeric(df["r"], errors="raise").astype(np.int32)
    df["c"] = pd.to_numeric(df["c"], errors="raise").astype(np.int32)
    df["_coarse_r"] = (df["r"] // factor).astype(np.int32)
    df["_coarse_c"] = (df["c"] // factor).astype(np.int32)

    if df["_coarse_r"].min() < 0 or df["_coarse_c"].min() < 0:
        raise ValueError("Fine frame has negative r/c values")
    if df["_coarse_r"].max() >= int(coarse_grid_size) or df["_coarse_c"].max() >= int(coarse_grid_size):
        raise ValueError("Fine frame contains cells outside target coarse grid")

    agg = _build_agg_spec(df, extra_first_cols=extra_first_cols)
    out = (
        df.groupby(["_coarse_r", "_coarse_c"], as_index=False)
        .agg(agg)
        .rename(columns={"_coarse_r": "r", "_coarse_c": "c"})
    )

    expected = int(coarse_grid_size) * int(coarse_grid_size)
    if len(out) != expected:
        raise ValueError(f"Aggregated frame has {len(out)} rows, expected {expected}")

    out = out.sort_values(["r", "c"]).reset_index(drop=True)
    out["r"] = out["r"].astype(np.int32)
    out["c"] = out["c"].astype(np.int32)

    out_r = pd.to_numeric(out["r"], errors="raise").astype(np.int32).to_numpy()
    out_c = pd.to_numeric(out["c"], errors="raise").astype(np.int32).to_numpy()
    fine_r = pd.to_numeric(df["r"], errors="raise").astype(np.int32).to_numpy()
    fine_c = pd.to_numeric(df["c"], errors="raise").astype(np.int32).to_numpy()

    for col in FIRE_COLUMNS:
        if col not in out.columns:
            continue
        if fire_aggregation == "block_or":
            out[col] = (pd.to_numeric(out[col], errors="coerce").fillna(0.0) > 0).astype(np.float32)
            continue

        fine_vals = pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy(np.float32)
        fine_mask = np.zeros((int(fine_grid_size), int(fine_grid_size)), dtype=np.uint8)
        fine_mask[fine_r, fine_c] = (fine_vals > 0).astype(np.uint8)
        coarse_mask = aggregate_fine_mask_to_coarse(
            fine_mask,
            coarse_grid_size=int(coarse_grid_size),
            fire_aggregation=fire_aggregation,
        )
        out[col] = coarse_mask[out_r, out_c].astype(np.float32)

    if "fire_merged" not in out.columns and "fire" in out.columns:
        out["fire_merged"] = out["fire"]
    if "fire" not in out.columns and "fire_merged" in out.columns:
        out["fire"] = out["fire_merged"]

    return out


def frame_to_mask(
    df: pd.DataFrame,
    *,
    grid_size: int | None = None,
    fire_col: str = "fire_merged",
) -> np.ndarray:
    if grid_size is None:
        grid_size = infer_square_grid_size(df)
    if fire_col not in df.columns:
        raise ValueError(f"DataFrame has no fire column '{fire_col}'")

    rr = pd.to_numeric(df["r"], errors="raise").astype(np.int32).to_numpy()
    cc = pd.to_numeric(df["c"], errors="raise").astype(np.int32).to_numpy()
    vals = pd.to_numeric(df[fire_col], errors="coerce").fillna(0.0).to_numpy(np.float32)

    mask = np.zeros((int(grid_size), int(grid_size)), dtype=np.uint8)
    mask[rr, cc] = (vals > 0).astype(np.uint8)
    return mask


def mask_to_frame_fire(
    template_df: pd.DataFrame,
    mask: np.ndarray,
    *,
    fire_col: str = "fire_merged",
) -> pd.DataFrame:
    out = template_df.copy()
    grid_size = infer_square_grid_size(out)
    if tuple(mask.shape) != (grid_size, grid_size):
        raise ValueError(f"Mask shape {tuple(mask.shape)} does not match frame grid {grid_size}x{grid_size}")

    rr = pd.to_numeric(out["r"], errors="raise").astype(np.int32).to_numpy()
    cc = pd.to_numeric(out["c"], errors="raise").astype(np.int32).to_numpy()
    vals = mask.astype(np.uint8)[rr, cc].astype(np.float32)
    out[fire_col] = vals
    if fire_col == "fire_merged":
        out["fire"] = vals
    return out


def expand_coarse_mask_to_fine(
    coarse_mask: np.ndarray,
    *,
    factor: int,
) -> np.ndarray:
    if coarse_mask.ndim != 2:
        raise ValueError(f"coarse_mask must be 2D, got shape {coarse_mask.shape}")
    f = int(factor)
    if f <= 0:
        raise ValueError("factor must be positive")
    return np.repeat(np.repeat((coarse_mask > 0).astype(np.uint8), f, axis=0), f, axis=1)


def aggregate_fine_mask_to_coarse(
    fine_mask: np.ndarray,
    *,
    coarse_grid_size: int,
    fire_aggregation: str = "block_or",
) -> np.ndarray:
    if fine_mask.ndim != 2:
        raise ValueError(f"fine_mask must be 2D, got shape {fine_mask.shape}")
    fine_grid_size = int(fine_mask.shape[0])
    if fine_mask.shape[0] != fine_mask.shape[1]:
        raise ValueError(f"fine_mask must be square, got shape {fine_mask.shape}")
    factor = resolution_factor(fine_grid_size, int(coarse_grid_size))
    fire_aggregation = _validate_fire_aggregation_mode(fire_aggregation)
    if fire_aggregation == "component_area":
        return _component_area_coarse_mask(
            fine_mask,
            coarse_grid_size=int(coarse_grid_size),
            factor=int(factor),
        )

    reshaped = fine_mask.reshape(int(coarse_grid_size), factor, int(coarse_grid_size), factor)
    return (reshaped.max(axis=(1, 3)) > 0).astype(np.uint8)


def fuse_fine_mask_with_coarse_prediction(
    fine_mask: np.ndarray,
    coarse_mask: np.ndarray,
    *,
    coarse_grid_size: int = 30,
) -> np.ndarray:
    if fine_mask.ndim != 2 or fine_mask.shape[0] != fine_mask.shape[1]:
        raise ValueError(f"fine_mask must be square 2D, got shape {fine_mask.shape}")
    factor = resolution_factor(int(fine_mask.shape[0]), int(coarse_grid_size))
    expanded = expand_coarse_mask_to_fine(coarse_mask, factor=factor)
    if expanded.shape != fine_mask.shape:
        raise ValueError(f"Expanded coarse mask {expanded.shape} does not match fine mask {fine_mask.shape}")
    return np.logical_or(fine_mask > 0, expanded > 0).astype(np.uint8)
