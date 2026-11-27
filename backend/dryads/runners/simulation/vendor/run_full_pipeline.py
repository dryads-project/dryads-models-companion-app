
from __future__ import annotations

import argparse
import json
from datetime import datetime
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from fire_spread_model import HybridFireSpreadModel, HybridSpreadConfig
from grid_resolution import (
    aggregate_fine_mask_to_coarse,
    expand_coarse_mask_to_fine,
    frame_to_mask,
    mask_to_frame_fire,
    resolution_factor,
)


# =========================================================
# Constants
# =========================================================
DT_COL = "datetime"

REQ_ML_COLS = [
    "datetime",
    "r",
    "c",
    "latitude",
    "longitude",
    "Landcover",
    "Elevation",
    "temp",
    "humidity",
    "windspeed",
    "winddir",
    "fire_merged",
]


# =========================================================
# Small helpers
# =========================================================
def _json_default(obj: Any):
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, datetime):
        return obj.isoformat()
    return str(obj)


def _ensure_dir(path: Union[str, Path]) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _coerce_df(x: Any, *, name: str) -> pd.DataFrame:
    if isinstance(x, pd.DataFrame):
        return x.copy()
    raise TypeError(f"{name} must be a pandas DataFrame, got {type(x)!r}")


def _coerce_df_list(items: Any, *, name: str) -> List[pd.DataFrame]:
    if items is None:
        return []

    if not isinstance(items, list):
        raise TypeError(f"{name} must be a list of DataFrames, got {type(items)!r}")

    out: List[pd.DataFrame] = []
    for i, it in enumerate(items):
        out.append(_coerce_df(it, name=f"{name}[{i}]"))
    return out


def _sort_frames_by_time(frames: List[pd.DataFrame]) -> List[pd.DataFrame]:
    if not frames:
        return []

    def _key(df: pd.DataFrame):
        if DT_COL not in df.columns:
            return pd.Timestamp.max
        ts = pd.to_datetime(df[DT_COL], errors="coerce")
        if ts.isna().all():
            return pd.Timestamp.max
        return pd.Timestamp(ts.min())

    return sorted(frames, key=_key)


def _validate_ml_frames(frames: List[pd.DataFrame]) -> None:
    if not frames:
        raise ValueError("No ML frames were returned from main.run_pipeline()")

    for i, df in enumerate(frames):
        missing = [c for c in REQ_ML_COLS if c not in df.columns]
        if missing:
            raise ValueError(f"ML frame {i} is missing required columns: {missing}")

        tmp = df.copy()
        tmp[DT_COL] = pd.to_datetime(tmp[DT_COL], errors="coerce")
        if tmp[DT_COL].isna().any():
            raise ValueError(f"ML frame {i} contains invalid datetime values")

        dup = int(tmp.duplicated(["datetime", "r", "c"]).sum())
        if dup > 0:
            raise ValueError(f"ML frame {i} contains duplicate (datetime,r,c) rows: {dup}")


def _concat_ml_frames(frames: List[pd.DataFrame]) -> pd.DataFrame:
    _validate_ml_frames(frames)

    ordered = _sort_frames_by_time(frames)
    out = pd.concat([df.copy() for df in ordered], axis=0, ignore_index=True)
    out[DT_COL] = pd.to_datetime(out[DT_COL], errors="coerce")
    out = out.sort_values([DT_COL, "r", "c"]).reset_index(drop=True)

    dup = int(out.duplicated(["datetime", "r", "c"]).sum())
    if dup > 0:
        raise ValueError(f"Concatenated ML input has duplicate (datetime,r,c) rows: {dup}")

    return out


def _save_frames(frames: List[pd.DataFrame], out_dir: Path, prefix: str) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    for i, df in enumerate(frames):
        df_out = df.copy()

        ts_suffix = ""
        if DT_COL in df_out.columns:
            df_out[DT_COL] = pd.to_datetime(df_out[DT_COL], errors="coerce")
            if not df_out[DT_COL].isna().all():
                ts_suffix = "_" + pd.Timestamp(df_out[DT_COL].iloc[0]).strftime("%Y%m%d_%H%M%S")

        path = out_dir / f"{prefix}_{i:03d}{ts_suffix}.csv"
        df_out.to_csv(path, index=False)
        saved.append(path)

    return saved


# =========================================================
# Paths
# =========================================================
@dataclass
class RunPaths:
    run_root: Path
    backend_dir: Path
    raw_frames_dir: Path
    ml_frames_dir: Path
    ml_input_csv: Path
    run_info_json: Path
    final_frames_dir: Path
    inference_initial_dir: Path
    inference_dir: Path


def build_run_paths(run_root: Union[str, Path]) -> RunPaths:
    root = _ensure_dir(run_root)
    backend_dir = _ensure_dir(root / "backend")
    inference_dir = _ensure_dir(root / "inference")

    return RunPaths(
        run_root=root,
        backend_dir=backend_dir,
        raw_frames_dir=_ensure_dir(backend_dir / "raw_frames"),
        ml_frames_dir=_ensure_dir(backend_dir / "ml_frames"),
        ml_input_csv=backend_dir / "ml_inference_input.csv",
        run_info_json=backend_dir / "run_info.json",
        final_frames_dir=_ensure_dir(root / "final_frames"),
        inference_initial_dir=_ensure_dir(root / "inference_initial"),
        inference_dir=inference_dir,
    )


# =========================================================
# Backend bundle loader
# =========================================================
def _run_backend_bundle() -> Dict[str, Any]:
    """
    Expects local main.py to expose:

        run_pipeline() -> {
            "raw_frames": [...],
            "ml_frames": [...],
            "ml_concat_df": pd.DataFrame,
            "run_info": {...},
            "results_list": [...]
        }
    """
    import main as backend_main

    fn = getattr(backend_main, "run_pipeline", None)
    if not callable(fn):
        raise AttributeError("Could not find callable run_pipeline() in main.py")

    bundle = fn()

    if not isinstance(bundle, dict):
        raise TypeError(f"main.run_pipeline() must return a dict bundle, got {type(bundle)!r}")

    raw_frames = _coerce_df_list(bundle.get("raw_frames", []), name="raw_frames")
    ml_frames = _coerce_df_list(bundle.get("ml_frames", []), name="ml_frames")

    ml_concat_df_raw = bundle.get("ml_concat_df", None)
    if ml_concat_df_raw is not None:
        ml_concat_df = _coerce_df(ml_concat_df_raw, name="ml_concat_df")
    else:
        ml_concat_df = None

    run_info = bundle.get("run_info", {})
    if run_info is None:
        run_info = {}
    if not isinstance(run_info, dict):
        raise TypeError("bundle['run_info'] must be a dict")

    return {
        "raw_frames": _sort_frames_by_time(raw_frames),
        "ml_frames": _sort_frames_by_time(ml_frames),
        "ml_concat_df": ml_concat_df,
        "run_info": run_info,
    }


# =========================================================
# Inference adapter
# =========================================================
def _run_inference(
    *,
    ml_input_csv: Path,
    inference_dir: Path,
    model_dir: Union[str, Path],
    device_str: str = "",
    feedback_acc_override: Optional[np.ndarray] = None,
    feedback_inc_override: Optional[np.ndarray] = None,
    feedback_override_valid: Optional[np.ndarray] = None,
) -> List[Path]:
    from inference import run_inference_from_csv

    pred_paths = run_inference_from_csv(
        csv_path=ml_input_csv,
        out_dir=inference_dir,
        model_dir=model_dir,
        device_str=device_str,
        feedback_acc_override=feedback_acc_override,
        feedback_inc_override=feedback_inc_override,
        feedback_override_valid=feedback_override_valid,
    )

    if pred_paths is None:
        pred_paths = []

    return [Path(p) for p in pred_paths]


# =========================================================
# Hybrid fusion helpers
# =========================================================
def _frame_offset_min(df: pd.DataFrame, ignition_ts: pd.Timestamp) -> int:
    if "minutes_from_ignition" in df.columns:
        vals = pd.to_numeric(df["minutes_from_ignition"], errors="coerce").dropna()
        if not vals.empty:
            return int(round(float(vals.iloc[0])))

    ts = pd.Timestamp(pd.to_datetime(df[DT_COL], errors="raise").iloc[0])
    return int(round((ts - ignition_ts).total_seconds() / 60.0))


def _frames_by_offset(frames: List[pd.DataFrame], ignition_ts: pd.Timestamp) -> Dict[int, pd.DataFrame]:
    out: Dict[int, pd.DataFrame] = {}
    for df in frames:
        out[_frame_offset_min(df, ignition_ts)] = df.copy()
    return out


def _infer_grid_size_from_frame(df: pd.DataFrame) -> int:
    r_max = int(pd.to_numeric(df["r"], errors="raise").max())
    c_max = int(pd.to_numeric(df["c"], errors="raise").max())
    return max(r_max, c_max) + 1


def _prediction_mask_from_csv(path: Path, *, coarse_grid_size: int) -> Tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_csv(path)
    fire_col = None
    for candidate in ("pred_fire_merged", "pred_accum_bin", "fire_merged", "fire"):
        if candidate in df.columns:
            fire_col = candidate
            break
    if fire_col is None:
        raise ValueError(f"Prediction file has no usable fire mask column: {path}")

    mask = frame_to_mask(
        df,
        grid_size=int(coarse_grid_size),
        fire_col=fire_col,
    )
    return df, mask


def _prediction_paths_by_offset(
    pred_paths: List[Path],
    *,
    ignition_ts: pd.Timestamp,
) -> Dict[int, Path]:
    out: Dict[int, Path] = {}
    for path in pred_paths:
        df = pd.read_csv(path, usecols=[DT_COL])
        ts = pd.Timestamp(pd.to_datetime(df[DT_COL], errors="raise").iloc[0])
        offset = int(round((ts - ignition_ts).total_seconds() / 60.0))
        out[offset] = Path(path)
    return out


def _ensure_fire_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "fire_merged" not in out.columns:
        if "fire" in out.columns:
            out["fire_merged"] = pd.to_numeric(out["fire"], errors="coerce").fillna(0.0)
        else:
            out["fire_merged"] = 0.0
    out["fire"] = pd.to_numeric(out["fire_merged"], errors="coerce").fillna(0.0)
    return out


def _with_frame_metadata(
    df: pd.DataFrame,
    *,
    frame_role: str,
    minutes_from_ignition: int,
    pred_horizon_min: Optional[int] = None,
) -> pd.DataFrame:
    out = df.copy()
    out["frame_role"] = str(frame_role)
    out["minutes_from_ignition"] = int(minutes_from_ignition)
    out["history_index"] = np.nan
    out["pred_horizon_min"] = np.nan if pred_horizon_min is None else int(pred_horizon_min)
    return out


def _shift_bool(mask: np.ndarray, dr: int, dc: int, *, fill: bool = False) -> np.ndarray:
    src = np.asarray(mask, dtype=bool)
    out = np.full(src.shape, bool(fill), dtype=bool)

    r_src_start = max(0, -int(dr))
    r_src_end = src.shape[0] - max(0, int(dr))
    c_src_start = max(0, -int(dc))
    c_src_end = src.shape[1] - max(0, int(dc))

    r_dst_start = max(0, int(dr))
    r_dst_end = src.shape[0] - max(0, -int(dr))
    c_dst_start = max(0, int(dc))
    c_dst_end = src.shape[1] - max(0, -int(dc))

    if r_src_start < r_src_end and c_src_start < c_src_end:
        out[r_dst_start:r_dst_end, c_dst_start:c_dst_end] = src[
            r_src_start:r_src_end,
            c_src_start:c_src_end,
        ]
    return out


def _binary_dilate_square(mask: np.ndarray, *, radius_cells: int) -> np.ndarray:
    radius = int(radius_cells)
    if radius < 0:
        raise ValueError(f"radius_cells must be >= 0, got {radius}")
    src = np.asarray(mask, dtype=bool)
    out = src.copy()
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            out |= _shift_bool(src, dr, dc, fill=False)
    return out


def _fire_front(mask: np.ndarray) -> np.ndarray:
    burned = np.asarray(mask, dtype=bool)
    if not burned.any():
        return np.zeros_like(burned, dtype=bool)

    all_neighbors_burned = burned.copy()
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            all_neighbors_burned &= _shift_bool(burned, dr, dc, fill=False)
    return burned & (~all_neighbors_burned)


def _coarse_mask_from_fine_frame(
    frame: pd.DataFrame,
    *,
    fine_grid_size: int,
    coarse_grid_size: int,
    fire_aggregation: str = "block_or",
) -> np.ndarray:
    fine_mask = frame_to_mask(
        _ensure_fire_columns(frame),
        grid_size=int(fine_grid_size),
        fire_col="fire_merged",
    )
    return aggregate_fine_mask_to_coarse(
        fine_mask,
        coarse_grid_size=int(coarse_grid_size),
        fire_aggregation=fire_aggregation,
    )


def _fine_mask_from_frame(
    frame: pd.DataFrame,
    *,
    fine_grid_size: int,
) -> np.ndarray:
    return frame_to_mask(
        _ensure_fire_columns(frame),
        grid_size=int(fine_grid_size),
        fire_col="fire_merged",
    )


def _project_fused_coarse_to_fine(
    *,
    accepted_transformer_coarse_mask: np.ndarray,
    physics_fine_mask: np.ndarray,
    fine_grid_size: int,
    coarse_grid_size: int,
) -> np.ndarray:
    factor = resolution_factor(int(fine_grid_size), int(coarse_grid_size))
    transformer_only_fine = expand_coarse_mask_to_fine(
        accepted_transformer_coarse_mask > 0,
        factor=int(factor),
    )
    # The 100 m component_area mask is an area-preserving comparison proxy,
    # not a lossless spatial support mask. Keep the full accepted physics
    # 20 m detail and only project transformer fire cells explicitly accepted
    # by the conflict rule.
    fused_fine = (physics_fine_mask > 0) | (transformer_only_fine > 0)
    return fused_fine.astype(np.uint8)


def _fuse_overlap_frame(
    *,
    physics_fine_frame: pd.DataFrame,
    transformer_pred_path: Path,
    previous_coarse_mask: np.ndarray,
    previous_fine_frame: Optional[pd.DataFrame] = None,
    offset_min: int,
    horizon_min: int,
    fine_grid_size: int,
    coarse_grid_size: int,
    fine_cell_size_m: float,
    conflict_radius_cells: int = 1,
    fire_aggregation: str = "block_or",
) -> Tuple[pd.DataFrame, np.ndarray, Dict[str, Any]]:
    physics_fine_frame = _ensure_fire_columns(physics_fine_frame)
    physics_mask = frame_to_mask(
        physics_fine_frame,
        grid_size=int(fine_grid_size),
        fire_col="fire_merged",
    )
    previous_fine_mask = None
    if previous_fine_frame is not None:
        previous_fine_mask = _fine_mask_from_frame(
            previous_fine_frame,
            fine_grid_size=int(fine_grid_size),
        )

    physics_coarse_mask = aggregate_fine_mask_to_coarse(
        physics_mask,
        coarse_grid_size=int(coarse_grid_size),
        fire_aggregation=fire_aggregation,
    )
    _, transformer_mask = _prediction_mask_from_csv(
        transformer_pred_path,
        coarse_grid_size=int(coarse_grid_size),
    )

    previous = np.asarray(previous_coarse_mask, dtype=np.uint8)
    if previous.shape != (int(coarse_grid_size), int(coarse_grid_size)):
        raise ValueError(
            f"previous_coarse_mask has shape {previous.shape}, expected "
            f"{(int(coarse_grid_size), int(coarse_grid_size))}"
        )

    physics_bool = physics_coarse_mask > 0
    transformer_bool = transformer_mask > 0
    previous_bool = previous > 0

    front = _fire_front(previous_bool)
    near_front = _binary_dilate_square(front, radius_cells=int(conflict_radius_cells))

    agree_fire = physics_bool & transformer_bool
    agree_no_fire = (~physics_bool) & (~transformer_bool)
    conflict = physics_bool ^ transformer_bool
    physics_decision = conflict & near_front
    transformer_decision = conflict & (~near_front)

    fused_coarse_mask = (
        previous_bool
        | agree_fire
        | (physics_decision & physics_bool)
        | (transformer_decision & transformer_bool)
    ).astype(np.uint8)
    accepted_transformer_coarse = transformer_decision & transformer_bool

    fused_mask = _project_fused_coarse_to_fine(
        accepted_transformer_coarse_mask=accepted_transformer_coarse,
        physics_fine_mask=physics_mask,
        fine_grid_size=int(fine_grid_size),
        coarse_grid_size=int(coarse_grid_size),
    )

    monotonic_added = 0
    if previous_fine_mask is not None:
        missing_previous = (previous_fine_mask > 0) & (fused_mask == 0)
        monotonic_added = int(missing_previous.sum())
        fused_mask = ((fused_mask > 0) | (previous_fine_mask > 0)).astype(np.uint8)

    if "Landcover" in physics_fine_frame.columns:
        land = pd.to_numeric(physics_fine_frame["Landcover"], errors="coerce").fillna(-1).round().to_numpy()
        water_mask = (land.reshape(int(fine_grid_size), int(fine_grid_size)) == 6)
        fused_mask[water_mask] = 0
    fused_coarse_mask = aggregate_fine_mask_to_coarse(
        fused_mask,
        coarse_grid_size=int(coarse_grid_size),
        fire_aggregation=fire_aggregation,
    )

    fused_frame = mask_to_frame_fire(
        physics_fine_frame,
        fused_mask,
        fire_col="fire_merged",
    )
    fused_frame = _with_frame_metadata(
        fused_frame,
        frame_role="fused_overlap",
        minutes_from_ignition=int(offset_min),
        pred_horizon_min=int(horizon_min),
    )

    transformer_only_projected = (fused_mask > 0) & (physics_mask == 0)
    cell_area_km2 = (float(fine_cell_size_m) ** 2) / 1_000_000.0
    summary = {
        "offset_min": int(offset_min),
        "pred_horizon_min": int(horizon_min),
        "common_grid_cell_size_m": 100,
        "fine_to_coarse_fire_aggregation": str(fire_aggregation),
        "conflict_radius_cells": int(conflict_radius_cells),
        "transformer_prediction_csv": str(transformer_pred_path),
        "physics_fine_cells": int(physics_mask.sum()),
        "physics_coarse_cells": int(physics_coarse_mask.sum()),
        "transformer_coarse_cells": int(transformer_mask.sum()),
        "previous_fine_cells": int(previous_fine_mask.sum()) if previous_fine_mask is not None else None,
        "previous_coarse_cells": int(previous_bool.sum()),
        "monotonic_added_fine_cells": int(monotonic_added),
        "front_coarse_cells": int(front.sum()),
        "near_front_coarse_cells": int(near_front.sum()),
        "agreement_fire_coarse_cells": int(agree_fire.sum()),
        "agreement_no_fire_coarse_cells": int(agree_no_fire.sum()),
        "conflict_coarse_cells": int(conflict.sum()),
        "physics_decision_conflict_cells": int(physics_decision.sum()),
        "transformer_decision_conflict_cells": int(transformer_decision.sum()),
        "physics_conflict_fire_wins": int((physics_decision & physics_bool).sum()),
        "physics_conflict_no_fire_wins": int((physics_decision & (~physics_bool)).sum()),
        "transformer_conflict_fire_wins": int((transformer_decision & transformer_bool).sum()),
        "transformer_conflict_no_fire_wins": int((transformer_decision & (~transformer_bool)).sum()),
        "fused_coarse_cells": int(fused_coarse_mask.sum()),
        "fused_fine_cells": int(fused_mask.sum()),
        "added_fine_cells_from_transformer_projection": int(transformer_only_projected.sum()),
        "fused_area_km2": float(fused_mask.sum() * cell_area_km2),
        "added_area_km2_from_transformer_projection": float(transformer_only_projected.sum() * cell_area_km2),
    }
    return fused_frame, fused_coarse_mask, summary


def _rerun_physics_from_fused_frame(
    *,
    start_frame: pd.DataFrame,
    template_by_offset: Dict[int, pd.DataFrame],
    start_offset_min: int,
    end_offset_min: int,
    dt_minutes: int,
    fine_cell_size_m: float,
    cleanup_islands: bool,
) -> Dict[int, pd.DataFrame]:
    cfg = HybridSpreadConfig(
        cell_m_fallback=float(fine_cell_size_m),
        dt_minutes_default=float(dt_minutes),
        cleanup_islands=bool(cleanup_islands),
        use_existing_rc_grid=True,
        monotonic_growth=True,
    )
    model = HybridFireSpreadModel(cfg=cfg)
    state = model.build_state_from_dataframe(
        _ensure_fire_columns(start_frame),
        timestamp=pd.Timestamp(start_frame[DT_COL].iloc[0]),
        ignore_input_fire=False,
    )

    out: Dict[int, pd.DataFrame] = {}
    for offset in range(int(start_offset_min) + int(dt_minutes), int(end_offset_min) + 1, int(dt_minutes)):
        if offset not in template_by_offset:
            raise ValueError(f"Missing fine physics template for T+{offset} min")
        template = template_by_offset[offset].copy()
        _, state, _ = model.predict_next_step(
            state,
            dt_minutes=float(dt_minutes),
            cleanup_islands=bool(cleanup_islands),
            step_df=template,
            return_aux=True,
        )
        frame = mask_to_frame_fire(
            _ensure_fire_columns(template),
            state.cur_mask.astype(np.uint8),
            fire_col="fire_merged",
        )
        frame = _with_frame_metadata(
            frame,
            frame_role="physics_after_fused_restart",
            minutes_from_ignition=int(offset),
            pred_horizon_min=None,
        )
        out[int(offset)] = frame

    return out


def _build_feedback_override_for_second_horizon(
    *,
    fused_first_coarse_mask: np.ndarray,
    t_out: int,
) -> Tuple[np.ndarray, np.ndarray]:
    if int(t_out) < 2:
        raise ValueError("Need at least 2 transformer output steps for fused feedback override")

    H, W = fused_first_coarse_mask.shape
    feedback = np.zeros((int(t_out), H, W), dtype=np.float32)
    valid = np.zeros((int(t_out),), dtype=bool)
    feedback[1] = (fused_first_coarse_mask > 0).astype(np.float32)
    valid[1] = True
    return feedback, valid


def _make_final_fused_timeline(
    *,
    raw_frames: List[pd.DataFrame],
    initial_pred_paths: List[Path],
    final_pred_paths: List[Path],
    backend_run_info: Dict[str, Any],
) -> Tuple[List[pd.DataFrame], np.ndarray, np.ndarray, Dict[str, Any]]:
    ignition_ts = pd.Timestamp(backend_run_info["ignition_timestamp"])
    history_steps = [int(x) for x in backend_run_info["history_steps_min"]]
    horizons = [int(x) for x in backend_run_info["pred_horizons_min_relative_to_last_history"]]
    overlap_offsets = [history_steps[-1] + h for h in horizons]

    fine_grid = backend_run_info.get("fine_grid", {})
    coarse_grid = backend_run_info.get("coarse_transformer_grid", {})
    fine_grid_size = int(fine_grid.get("grid_size", _infer_grid_size_from_frame(raw_frames[0])))
    coarse_grid_size = int(coarse_grid.get("grid_size", 30))
    fine_cell_size_m = float(fine_grid.get("cell_size_m", 20.0))
    fire_aggregation = str(coarse_grid.get("fire_aggregation", "block_or"))
    dt_minutes = int(fine_grid.get("dt_minutes", 5))
    cleanup_islands = bool(backend_run_info.get("cleanup_islands", True))

    by_offset = _frames_by_offset(raw_frames, ignition_ts)
    initial_pred_by_offset = _prediction_paths_by_offset(initial_pred_paths, ignition_ts=ignition_ts)
    final_pred_by_offset = _prediction_paths_by_offset(final_pred_paths, ignition_ts=ignition_ts)

    first_offset = int(overlap_offsets[0])
    second_offset = int(overlap_offsets[1])
    first_horizon = int(horizons[0])
    second_horizon = int(horizons[1])

    if first_offset not in by_offset:
        raise ValueError(f"Missing physics frame for first overlap T+{first_offset}")
    if first_offset not in initial_pred_by_offset:
        raise ValueError(f"Missing initial transformer prediction for T+{first_offset}")

    previous_history_offset = int(first_offset) - int(dt_minutes)
    if previous_history_offset not in by_offset:
        previous_history_offset = int(history_steps[-1])
    if previous_history_offset not in by_offset:
        raise ValueError(f"Missing previous final frame T+{previous_history_offset}")
    previous_history_coarse_mask = _coarse_mask_from_fine_frame(
        by_offset[previous_history_offset],
        fine_grid_size=fine_grid_size,
        coarse_grid_size=coarse_grid_size,
        fire_aggregation=fire_aggregation,
    )

    fused_first_frame, fused_first_coarse_mask, first_summary = _fuse_overlap_frame(
        physics_fine_frame=by_offset[first_offset],
        transformer_pred_path=initial_pred_by_offset[first_offset],
        previous_coarse_mask=previous_history_coarse_mask,
        previous_fine_frame=by_offset[previous_history_offset],
        offset_min=first_offset,
        horizon_min=first_horizon,
        fine_grid_size=fine_grid_size,
        coarse_grid_size=coarse_grid_size,
        fine_cell_size_m=fine_cell_size_m,
        fire_aggregation=fire_aggregation,
    )

    restarted_frames = _rerun_physics_from_fused_frame(
        start_frame=fused_first_frame,
        template_by_offset=by_offset,
        start_offset_min=first_offset,
        end_offset_min=second_offset,
        dt_minutes=dt_minutes,
        fine_cell_size_m=fine_cell_size_m,
        cleanup_islands=cleanup_islands,
    )

    if second_offset not in restarted_frames:
        raise ValueError(f"Restarted physics did not produce T+{second_offset}")
    if second_offset not in final_pred_by_offset:
        raise ValueError(f"Missing final transformer prediction for T+{second_offset}")

    previous_second_offset = int(second_offset) - int(dt_minutes)
    if previous_second_offset not in restarted_frames:
        previous_second_offset = int(first_offset)
    if previous_second_offset not in restarted_frames and previous_second_offset != int(first_offset):
        raise ValueError(f"Missing previous final frame T+{previous_second_offset}")
    previous_second_frame = (
        restarted_frames[previous_second_offset]
        if previous_second_offset in restarted_frames
        else fused_first_frame
    )
    previous_second_coarse_mask = _coarse_mask_from_fine_frame(
        previous_second_frame,
        fine_grid_size=fine_grid_size,
        coarse_grid_size=coarse_grid_size,
        fire_aggregation=fire_aggregation,
    )

    fused_second_frame, fused_second_coarse_mask, second_summary = _fuse_overlap_frame(
        physics_fine_frame=restarted_frames[second_offset],
        transformer_pred_path=final_pred_by_offset[second_offset],
        previous_coarse_mask=previous_second_coarse_mask,
        previous_fine_frame=previous_second_frame,
        offset_min=second_offset,
        horizon_min=second_horizon,
        fine_grid_size=fine_grid_size,
        coarse_grid_size=coarse_grid_size,
        fine_cell_size_m=fine_cell_size_m,
        fire_aggregation=fire_aggregation,
    )

    final_by_offset: Dict[int, pd.DataFrame] = {}
    for offset, frame in by_offset.items():
        if offset < first_offset:
            final_by_offset[int(offset)] = _with_frame_metadata(
                _ensure_fire_columns(frame),
                frame_role="physics",
                minutes_from_ignition=int(offset),
                pred_horizon_min=None,
            )
    final_by_offset[first_offset] = fused_first_frame
    for offset, frame in restarted_frames.items():
        if first_offset < offset < second_offset:
            final_by_offset[int(offset)] = frame
    final_by_offset[second_offset] = fused_second_frame

    final_frames = [final_by_offset[k] for k in sorted(final_by_offset)]

    summary = {
        "enabled": True,
        "fusion_rule": (
            "Compare physics and transformer on the 100m common grid. Agreement is kept. "
            "Conflicts within conflict_radius_cells of the previous synchronized fire front use "
            "physics; farther conflicts use transformer. Previous synchronized burned cells are preserved."
        ),
        "fine_projection_rule": (
            "Accepted physics fire keeps its full 20m detail. "
            "Transformer-only winning coarse cells are projected to full fine 5x5 blocks."
        ),
        "fine_to_coarse_fire_aggregation": str(fire_aggregation),
        "physics_restart": {
            "enabled": True,
            "restart_offset_min": int(first_offset),
            "end_offset_min": int(second_offset),
            "dt_minutes": int(dt_minutes),
            "note": "Level-set phi is rebuilt from the fused mask at restart.",
        },
        "overlap_summaries": [first_summary, second_summary],
        "final_frame_offsets_min": sorted(int(k) for k in final_by_offset.keys()),
    }
    return final_frames, fused_first_coarse_mask, fused_second_coarse_mask, summary


# =========================================================
# Public API
# =========================================================
def run_full_pipeline(
    *,
    run_root: Union[str, Path],
    model_dir: Union[str, Path],
    device_str: str = "",
) -> Dict[str, Any]:
    """
    End-to-end runner.

    Flow:
      1) call main.run_pipeline()
      2) save backend raw frames
      3) save backend ML frames
      4) save ml_inference_input.csv
      5) run initial transformer inference
      6) fuse first overlap and rerun transformer with fused feedback
      7) restart fine physics from first fused overlap and save final frames
      8) save backend/run_info.json

    Returns
    -------
    Dict with output paths.
    """
    paths = build_run_paths(run_root)

    # -----------------------------------------------------
    # 1) Run backend/main pipeline
    # -----------------------------------------------------
    backend_bundle = _run_backend_bundle()

    raw_frames = backend_bundle["raw_frames"]
    ml_frames = backend_bundle["ml_frames"]
    ml_concat_df = backend_bundle["ml_concat_df"]
    backend_run_info = backend_bundle["run_info"]

    if not ml_frames:
        raise RuntimeError("main.run_pipeline() returned no ml_frames")

    if ml_concat_df is None:
        ml_concat_df = _concat_ml_frames(ml_frames)
    else:
        ml_concat_df = ml_concat_df.copy()
        ml_concat_df[DT_COL] = pd.to_datetime(ml_concat_df[DT_COL], errors="coerce")
        if ml_concat_df[DT_COL].isna().any():
            raise ValueError("ml_concat_df contains invalid datetime values")
        dup = int(ml_concat_df.duplicated(["datetime", "r", "c"]).sum())
        if dup > 0:
            raise ValueError(f"ml_concat_df contains duplicate (datetime,r,c) rows: {dup}")
        ml_concat_df = ml_concat_df.sort_values([DT_COL, "r", "c"]).reset_index(drop=True)

    # -----------------------------------------------------
    # 2) Save backend raw frames
    # -----------------------------------------------------
    raw_frame_paths = _save_frames(
        raw_frames,
        paths.raw_frames_dir,
        prefix="raw_frame",
    )

    # -----------------------------------------------------
    # 3) Save backend ML frames
    # -----------------------------------------------------
    ml_frame_paths = _save_frames(
        ml_frames,
        paths.ml_frames_dir,
        prefix="ml_frame",
    )

    # -----------------------------------------------------
    # 4) Save concatenated ML inference input
    # -----------------------------------------------------
    ml_concat_df.to_csv(paths.ml_input_csv, index=False)

    # -----------------------------------------------------
    # 5) Run initial ML inference
    # -----------------------------------------------------
    initial_pred_paths = _run_inference(
        ml_input_csv=paths.ml_input_csv,
        inference_dir=paths.inference_initial_dir,
        model_dir=model_dir,
        device_str=device_str,
    )

    # -----------------------------------------------------
    # 6) Fuse first overlap, then rerun ML with fused feedback
    # -----------------------------------------------------
    ignition_ts = pd.Timestamp(backend_run_info["ignition_timestamp"])
    history_steps = [int(x) for x in backend_run_info["history_steps_min"]]
    pred_horizons = [int(x) for x in backend_run_info["pred_horizons_min_relative_to_last_history"]]
    overlap_offsets = [history_steps[-1] + h for h in pred_horizons]

    fine_grid = backend_run_info.get("fine_grid", {})
    coarse_grid = backend_run_info.get("coarse_transformer_grid", {})
    fine_grid_size = int(fine_grid.get("grid_size", _infer_grid_size_from_frame(raw_frames[0])))
    coarse_grid_size = int(coarse_grid.get("grid_size", 30))
    fine_cell_size_m = float(fine_grid.get("cell_size_m", 20.0))
    fire_aggregation = str(coarse_grid.get("fire_aggregation", "block_or"))
    dt_minutes = int(fine_grid.get("dt_minutes", 5))

    raw_by_offset = _frames_by_offset(raw_frames, ignition_ts)
    initial_pred_by_offset = _prediction_paths_by_offset(initial_pred_paths, ignition_ts=ignition_ts)
    first_overlap_offset = int(overlap_offsets[0])
    first_overlap_horizon = int(pred_horizons[0])

    if first_overlap_offset not in raw_by_offset:
        raise ValueError(f"Missing raw physics frame for first overlap T+{first_overlap_offset}")
    if first_overlap_offset not in initial_pred_by_offset:
        raise ValueError(f"Missing initial transformer prediction for T+{first_overlap_offset}")

    first_previous_offset = int(first_overlap_offset) - int(dt_minutes)
    if first_previous_offset not in raw_by_offset:
        first_previous_offset = int(history_steps[-1])
    if first_previous_offset not in raw_by_offset:
        raise ValueError(f"Missing previous synchronized frame T+{first_previous_offset}")
    first_previous_coarse_mask = _coarse_mask_from_fine_frame(
        raw_by_offset[first_previous_offset],
        fine_grid_size=fine_grid_size,
        coarse_grid_size=coarse_grid_size,
        fire_aggregation=fire_aggregation,
    )

    _, fused_first_coarse_mask, first_feedback_summary = _fuse_overlap_frame(
        physics_fine_frame=raw_by_offset[first_overlap_offset],
        transformer_pred_path=initial_pred_by_offset[first_overlap_offset],
        previous_coarse_mask=first_previous_coarse_mask,
        previous_fine_frame=raw_by_offset[first_previous_offset],
        offset_min=first_overlap_offset,
        horizon_min=first_overlap_horizon,
        fine_grid_size=fine_grid_size,
        coarse_grid_size=coarse_grid_size,
        fine_cell_size_m=fine_cell_size_m,
        fire_aggregation=fire_aggregation,
    )
    feedback_acc_override, feedback_override_valid = _build_feedback_override_for_second_horizon(
        fused_first_coarse_mask=fused_first_coarse_mask,
        t_out=len(pred_horizons),
    )

    pred_paths = _run_inference(
        ml_input_csv=paths.ml_input_csv,
        inference_dir=paths.inference_dir,
        model_dir=model_dir,
        device_str=device_str,
        feedback_acc_override=feedback_acc_override,
        feedback_override_valid=feedback_override_valid,
    )

    # -----------------------------------------------------
    # 7) Build final fused fine-resolution timeline
    # -----------------------------------------------------
    final_frames, _, _, fusion_summary = _make_final_fused_timeline(
        raw_frames=raw_frames,
        initial_pred_paths=initial_pred_paths,
        final_pred_paths=pred_paths,
        backend_run_info=backend_run_info,
    )
    final_frame_paths = _save_frames(
        final_frames,
        paths.final_frames_dir,
        prefix="final_frame",
    )

    # -----------------------------------------------------
    # 8) Save run info
    # -----------------------------------------------------
    run_info = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "run_root": str(paths.run_root),
        "backend": {
            "raw_frames_dir": str(paths.raw_frames_dir),
            "ml_frames_dir": str(paths.ml_frames_dir),
            "ml_inference_input_csv": str(paths.ml_input_csv),
            "n_raw_frames": len(raw_frame_paths),
            "n_ml_frames": len(ml_frame_paths),
            "raw_frame_files": [str(p) for p in raw_frame_paths],
            "ml_frame_files": [str(p) for p in ml_frame_paths],
            "backend_run_info": backend_run_info,
        },
        "hybrid_fusion": {
            "first_feedback_summary": first_feedback_summary,
            "fusion_summary": fusion_summary,
            "final_frames_dir": str(paths.final_frames_dir),
            "n_final_frames": len(final_frame_paths),
            "final_frame_files": [str(p) for p in final_frame_paths],
        },
        "initial_inference": {
            "out_dir": str(paths.inference_initial_dir),
            "prediction_files": [str(p) for p in initial_pred_paths],
        },
        "inference": {
            "out_dir": str(paths.inference_dir),
            "feedback_override": {
                "enabled": True,
                "valid_decoder_steps": [
                    int(i) for i, is_valid in enumerate(feedback_override_valid.tolist()) if bool(is_valid)
                ],
                "meaning": (
                    "Decoder step 1 uses the fused first overlap mask as previous accumulated fire "
                    "state for the second transformer horizon."
                ),
            },
            "prediction_files": [str(p) for p in pred_paths],
        },
    }

    with open(paths.run_info_json, "w", encoding="utf-8") as f:
        json.dump(run_info, f, indent=2, ensure_ascii=False, default=_json_default)

    return {
        "run_root": paths.run_root,
        "backend_raw_frames_dir": paths.raw_frames_dir,
        "backend_ml_frames_dir": paths.ml_frames_dir,
        "ml_inference_input_csv": paths.ml_input_csv,
        "initial_inference_dir": paths.inference_initial_dir,
        "inference_dir": paths.inference_dir,
        "final_frames_dir": paths.final_frames_dir,
        "prediction_files": pred_paths,
        "initial_prediction_files": initial_pred_paths,
        "final_frame_files": final_frame_paths,
        "run_info_json": paths.run_info_json,
    }


# =========================================================
# CLI
# =========================================================
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--run_root",
        type=str,
        required=True,
        help="Output root folder for one end-to-end run, e.g. /home/vibro/.../run_001",
    )
    ap.add_argument(
        "--model_dir",
        type=str,
        required=True,
        help="Directory containing best.pt, run_metadata.json, preprocess_spec.json",
    )
    ap.add_argument(
        "--device",
        type=str,
        default="",
        help="Optional torch device, e.g. cuda or cpu",
    )
    args = ap.parse_args()

    out = run_full_pipeline(
        run_root=args.run_root,
        model_dir=args.model_dir,
        device_str=args.device,
    )

    print("\n[done] full pipeline completed")
    print(f"run_root:              {out['run_root']}")
    print(f"backend_raw_frames:    {out['backend_raw_frames_dir']}")
    print(f"backend_ml_frames:     {out['backend_ml_frames_dir']}")
    print(f"ml_inference_input:    {out['ml_inference_input_csv']}")
    print(f"initial_inference_dir: {out['initial_inference_dir']}")
    print(f"inference_dir:         {out['inference_dir']}")
    print(f"final_frames_dir:      {out['final_frames_dir']}")
    print(f"run_info_json:         {out['run_info_json']}")
    print("initial_prediction_files:")
    for p in out["initial_prediction_files"]:
        print(f"  - {p}")
    print("prediction_files:")
    for p in out["prediction_files"]:
        print(f"  - {p}")
    print("final_frame_files:")
    for p in out["final_frame_files"]:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
