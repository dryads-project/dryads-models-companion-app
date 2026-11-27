from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from fire_spread_model import HybridFireSpreadModel


# =========================================================
# Canonical ML-facing columns
# =========================================================
REQ_COLS = [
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
]

ML_COLS = REQ_COLS + ["fire_merged"]


# =========================================================
# Config
# =========================================================
@dataclass
class FireSpreadPredictConfig:
    fire_col_out: str = "fire_merged"
    min_total_frames: int = 2
    keep_extra_columns: bool = True


# =========================================================
# Basic helpers
# =========================================================
def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    rename_map: Dict[str, str] = {}
    for c in out.columns:
        cl = str(c).strip().lower()

        if cl == "landcover":
            rename_map[c] = "Landcover"
        elif cl == "elevation":
            rename_map[c] = "Elevation"
        elif cl in {"lat", "latitude"}:
            rename_map[c] = "latitude"
        elif cl in {"lon", "lng", "longitude"}:
            rename_map[c] = "longitude"
        elif cl == "fire":
            rename_map[c] = "fire"
        elif cl == "fire_merged":
            rename_map[c] = "fire_merged"
        elif cl in {
            "datetime", "r", "c", "temp", "humidity", "windspeed", "winddir",
            "ndvi", "precipitation", "solar_radiation", "cloud_cover",
            "precip_history_72h", "frame_role", "minutes_from_ignition",
            "history_index", "pred_horizon_min"
        }:
            rename_map[c] = cl

    out = out.rename(columns=rename_map)
    return out


def _ensure_fire_merged(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    if "fire_merged" not in out.columns:
        if "fire" in out.columns:
            out["fire_merged"] = pd.to_numeric(out["fire"], errors="coerce").fillna(0.0)
        else:
            out["fire_merged"] = 0.0

    if "fire" not in out.columns:
        out["fire"] = pd.to_numeric(out["fire_merged"], errors="coerce").fillna(0.0)

    return out


def _validate_input_df(df: pd.DataFrame) -> pd.DataFrame:
    out = _normalize_columns(df)
    out = _ensure_fire_merged(out)

    missing = [c for c in REQ_COLS if c not in out.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    out["datetime"] = pd.to_datetime(out["datetime"], errors="coerce")
    if out["datetime"].isna().any():
        n_bad = int(out["datetime"].isna().sum())
        raise ValueError(f"Found {n_bad} invalid datetime rows")

    numeric_cols = [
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
        "fire",
    ]
    for c in numeric_cols:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")

    bad_cols = [c for c in numeric_cols if c in out.columns and out[c].isna().any()]
    if bad_cols:
        raise ValueError(f"Found invalid numeric values in columns: {bad_cols}")

    out["r"] = out["r"].astype(np.int32)
    out["c"] = out["c"].astype(np.int32)

    dup = int(out.duplicated(["datetime", "r", "c"]).sum())
    if dup > 0:
        raise ValueError(f"Found duplicate rows for (datetime, r, c): {dup}")

    counts = out.groupby("datetime").size().sort_index()
    if len(counts) == 0:
        raise ValueError("No timestamps found in dataframe")

    expected = int(counts.iloc[0])
    bad = counts[counts != expected]
    if not bad.empty:
        msg = ", ".join(f"{str(k)} -> {int(v)} rows" for k, v in bad.items())
        raise ValueError(f"Each timestamp must contain the same number of rows. Bad timestamps: {msg}")

    out = out.sort_values(["datetime", "r", "c"]).reset_index(drop=True)
    return out


def _sorted_unique_timestamps(df: pd.DataFrame) -> List[pd.Timestamp]:
    return sorted(pd.Timestamp(t) for t in df["datetime"].dropna().unique())


def _select_timestamp(df: pd.DataFrame, ts: pd.Timestamp) -> pd.DataFrame:
    out = (
        df[df["datetime"] == ts]
        .copy()
        .sort_values(["r", "c"])
        .reset_index(drop=True)
    )
    if out.empty:
        raise ValueError(f"No rows found for timestamp {ts}")
    return out


def _minutes_between(t_prev: pd.Timestamp, t_cur: pd.Timestamp) -> float:
    return float((t_cur - t_prev).total_seconds() / 60.0)


def _finalize_frame(df: pd.DataFrame, fire_col_out: str = "fire_merged") -> pd.DataFrame:
    out = df.copy()

    out = _ensure_fire_merged(out)

    out[fire_col_out] = pd.to_numeric(out[fire_col_out], errors="coerce").fillna(0.0).astype(np.float32)
    out["fire"] = pd.to_numeric(out[fire_col_out], errors="coerce").fillna(0.0).astype(np.float32)

    out["datetime"] = pd.to_datetime(out["datetime"], errors="coerce")
    out = out.sort_values(["datetime", "r", "c"]).reset_index(drop=True)

    return out


def _annotate_frame_metadata(
    df: pd.DataFrame,
    *,
    frame_role: str,
    ignition_ts: pd.Timestamp,
    history_index: Optional[int],
    pred_horizon_min: Optional[int],
) -> pd.DataFrame:
    out = df.copy()
    if out.empty:
        return out

    cur_ts = pd.Timestamp(out["datetime"].iloc[0])
    mins = int(round((cur_ts - ignition_ts).total_seconds() / 60.0))

    out["frame_role"] = frame_role
    out["minutes_from_ignition"] = mins
    out["history_index"] = np.nan if history_index is None else int(history_index)
    out["pred_horizon_min"] = np.nan if pred_horizon_min is None else int(pred_horizon_min)
    return out


def _merge_predicted_fire_into_template(
    template_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    fire_col_out: str,
) -> pd.DataFrame:
    """
    Keep all original template columns, but overwrite fire_merged with predicted fire.
    """
    tpl = template_df.copy()
    prd = pred_df.copy()

    keep_cols = ["r", "c", fire_col_out]
    prd_small = prd[keep_cols].copy()

    tpl = tpl.drop(columns=[fire_col_out], errors="ignore")
    tpl = tpl.drop(columns=["fire"], errors="ignore")

    out = tpl.merge(prd_small, on=["r", "c"], how="left", validate="one_to_one")
    out["fire"] = out[fire_col_out]

    return _finalize_frame(out, fire_col_out=fire_col_out)


def _make_placeholder_future_frame(
    template_df: pd.DataFrame,
    fire_col_out: str,
) -> pd.DataFrame:
    out = template_df.copy()
    out[fire_col_out] = 0.0
    out["fire"] = 0.0
    return _finalize_frame(out, fire_col_out=fire_col_out)


def _concat_frames(frames: List[pd.DataFrame]) -> pd.DataFrame:
    if not frames:
        return pd.DataFrame(columns=ML_COLS)

    out = pd.concat(frames, axis=0, ignore_index=True)
    out["datetime"] = pd.to_datetime(out["datetime"], errors="coerce")
    out = out.sort_values(["datetime", "r", "c"]).reset_index(drop=True)
    return out


# =========================================================
# Main adapter
# =========================================================
class FireSpreadPredictor:
    """
    Adapter between:
      revised landcover_grid.py
      hybrid fire_spread_model.py
      backend/main.py

    Semantics of spread_steps
    -------------------------
    spread_steps counts TOTAL early frames handled by ignition/hybrid spread,
    including the first ignition frame itself.

    Example:
      timestamps = [t0, t15, t30, t90, t150]
      spread_steps = 3

      output:
        t0   -> ignition frame (real fire kept)
        t15  -> hybrid simulated history
        t30  -> hybrid simulated history
        t90  -> ML placeholder (fire_merged = 0)
        t150 -> ML placeholder (fire_merged = 0)
    """

    def __init__(
        self,
        model: Optional[HybridFireSpreadModel] = None,
        cfg: Optional[FireSpreadPredictConfig] = None,
    ) -> None:
        self.cfg = cfg or FireSpreadPredictConfig()
        self.model = model or HybridFireSpreadModel()

    def run(
        self,
        df: pd.DataFrame,
        *,
        spread_steps: int,
        cleanup_islands: Optional[bool] = None,
    ) -> Dict[str, Any]:
        df = _validate_input_df(df)
        timestamps = _sorted_unique_timestamps(df)

        if len(timestamps) < int(self.cfg.min_total_frames):
            raise ValueError(
                f"Need at least {self.cfg.min_total_frames} timestamps, found {len(timestamps)}"
            )

        spread_steps = int(spread_steps)
        if spread_steps < 1:
            raise ValueError(f"spread_steps must be >= 1, got {spread_steps}")
        if spread_steps > len(timestamps):
            raise ValueError(
                f"spread_steps={spread_steps} is larger than number of timestamps={len(timestamps)}"
            )

        ignition_ts = timestamps[0]
        last_history_ts = timestamps[spread_steps - 1]

        # Frame 0: ignition / seed frame
        first_ts = timestamps[0]
        first_df = _select_timestamp(df, first_ts)
        first_df = _finalize_frame(first_df, fire_col_out=self.cfg.fire_col_out)
        first_df = _annotate_frame_metadata(
            first_df,
            frame_role="history_real",
            ignition_ts=ignition_ts,
            history_index=0,
            pred_horizon_min=None,
        )

        frames: List[pd.DataFrame] = [first_df]

        # Initial physics state built from the ignition frame
        state = self.model.build_state_from_dataframe(
            first_df,
            timestamp=first_ts,
            ignitions_rc=None,
            ignore_input_fire=False,
        )

        # Subsequent timestamps
        for i in range(1, len(timestamps)):
            cur_ts = timestamps[i]
            prev_ts = timestamps[i - 1]
            template_df = _select_timestamp(df, cur_ts)

            if i < spread_steps:
                dt_minutes = _minutes_between(prev_ts, cur_ts)
                if dt_minutes <= 0:
                    raise ValueError(
                        f"Non-positive dt between {prev_ts} and {cur_ts}: {dt_minutes} minutes"
                    )

                _, next_state, _ = self.model.predict_next_step(
                    state,
                    dt_minutes=dt_minutes,
                    cleanup_islands=cleanup_islands,
                    step_df=template_df,
                    step_overrides=None,
                    return_aux=True,
                )

                pred_frame = self.model.state_to_frame(
                    next_state,
                    fire_col_out=self.cfg.fire_col_out,
                    landcover_col_out="Landcover",
                    elevation_col_out="Elevation",
                )

                out_frame = _merge_predicted_fire_into_template(
                    template_df=template_df,
                    pred_df=pred_frame,
                    fire_col_out=self.cfg.fire_col_out,
                )
                out_frame = _annotate_frame_metadata(
                    out_frame,
                    frame_role="history_simulated",
                    ignition_ts=ignition_ts,
                    history_index=i,
                    pred_horizon_min=None,
                )

                state = next_state

            else:
                pred_horizon_min = int(round((cur_ts - last_history_ts).total_seconds() / 60.0))
                out_frame = _make_placeholder_future_frame(
                    template_df=template_df,
                    fire_col_out=self.cfg.fire_col_out,
                )
                out_frame = _annotate_frame_metadata(
                    out_frame,
                    frame_role="future_placeholder",
                    ignition_ts=ignition_ts,
                    history_index=None,
                    pred_horizon_min=pred_horizon_min,
                )

            frames.append(out_frame)

        prediction_df = _concat_frames(frames)

        history_timestamps = timestamps[:spread_steps]
        future_timestamps = timestamps[spread_steps:]

        return {
            "results_list": frames,      # list[pd.DataFrame]
            "ml_frames": frames,         # identical for now
            "prediction_df": prediction_df,
            "timestamps": timestamps,
            "history_timestamps": history_timestamps,
            "future_timestamps": future_timestamps,
            "spread_steps": spread_steps,
        }


# =========================================================
# Backend-facing convenience functions
# =========================================================
def generate_predict_dataframes(
    grid_data: Any,
    time_steps: Optional[Sequence[int]] = None,
    *,
    spread_steps: int = 4,
    cleanup_islands: Optional[bool] = None,
    model: Optional[HybridFireSpreadModel] = None,
) -> List[pd.DataFrame]:
    df = pd.DataFrame(grid_data) if not isinstance(grid_data, pd.DataFrame) else grid_data.copy()

    predictor = FireSpreadPredictor(model=model)
    out = predictor.run(
        df,
        spread_steps=spread_steps,
        cleanup_islands=cleanup_islands,
    )

    frames = out["results_list"]

    if time_steps is not None:
        if len(frames) != len(list(time_steps)):
            raise ValueError(
                f"Generated {len(frames)} frames, but time_steps has length {len(list(time_steps))}"
            )

    return frames


def generate_predict_bundle(
    grid_data: Any,
    time_steps: Optional[Sequence[int]] = None,
    *,
    spread_steps: int = 4,
    cleanup_islands: Optional[bool] = None,
    model: Optional[HybridFireSpreadModel] = None,
) -> Dict[str, Any]:
    df = pd.DataFrame(grid_data) if not isinstance(grid_data, pd.DataFrame) else grid_data.copy()

    predictor = FireSpreadPredictor(model=model)
    out = predictor.run(
        df,
        spread_steps=spread_steps,
        cleanup_islands=cleanup_islands,
    )

    if time_steps is not None:
        if len(out["results_list"]) != len(list(time_steps)):
            raise ValueError(
                f"Generated {len(out['results_list'])} frames, but time_steps has length {len(list(time_steps))}"
            )

    return out


# =========================================================
# Compatibility wrappers
# =========================================================
def run_fire_spread_prediction(
    grid_df: pd.DataFrame,
    *,
    spread_steps: int = 4,
    cleanup_islands: Optional[bool] = None,
    model: Optional[HybridFireSpreadModel] = None,
) -> List[pd.DataFrame]:
    return generate_predict_dataframes(
        grid_data=grid_df,
        time_steps=None,
        spread_steps=spread_steps,
        cleanup_islands=cleanup_islands,
        model=model,
    )


def run_fire_spread_prediction_bundle(
    grid_df: pd.DataFrame,
    *,
    spread_steps: int = 4,
    cleanup_islands: Optional[bool] = None,
    model: Optional[HybridFireSpreadModel] = None,
) -> Dict[str, Any]:
    return generate_predict_bundle(
        grid_data=grid_df,
        time_steps=None,
        spread_steps=spread_steps,
        cleanup_islands=cleanup_islands,
        model=model,
    )