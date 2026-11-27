'''for manual run
python inference.py \
  --csv /path/to/run_xxx/backend/ml_inference_input.csv \
  --model_dir /home/vibro/Dryads/model_scripts/fire_model_with_compression/inference \
  --out_dir /path/to/run_xxx/inference'''

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from fire_model import FireSpatioTemporalModel, FireModelConfig
from train_utils_tiles import (
    rollout_autoregressive_increment,
)
from tile_training.masks import _accumulate

# =========================================================
# Canonical columns expected from backend CSV
# =========================================================
CANONICAL_COLS = [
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

COLUMN_ALIASES = {
    "datetime": ["datetime"],
    "r": ["r"],
    "c": ["c"],
    "latitude": ["latitude", "lat"],
    "longitude": ["longitude", "lon"],
    "Landcover": ["Landcover", "landcover"],
    "Elevation": ["Elevation", "elevation"],
    "temp": ["temp"],
    "humidity": ["humidity"],
    "windspeed": ["windspeed"],
    "winddir": ["winddir"],
    "fire_merged": ["fire_merged", "fire"],
}


# =========================================================
# Basic IO
# =========================================================
def load_json(path: str | Path) -> Dict:
    return json.loads(Path(path).read_text())


def load_checkpoint_strict(
    model: torch.nn.Module,
    ckpt_path: str | Path,
    device: torch.device,
) -> torch.nn.Module:
    ckpt = torch.load(str(ckpt_path), map_location=device)

    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        ckpt = ckpt["state_dict"]

    if not isinstance(ckpt, dict):
        raise RuntimeError(f"Checkpoint at {ckpt_path} is not a valid state_dict")

    cleaned = {}
    for k, v in ckpt.items():
        nk = k[7:] if k.startswith("module.") else k
        cleaned[nk] = v

    model.load_state_dict(cleaned, strict=True)
    return model


# =========================================================
# Column normalization / validation
# =========================================================
def canonicalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    lower_to_real = {str(c).strip().lower(): c for c in df.columns}

    rename_map = {}
    missing = []

    for canon, aliases in COLUMN_ALIASES.items():
        found = None
        for a in aliases:
            if a.lower() in lower_to_real:
                found = lower_to_real[a.lower()]
                break
        if found is None:
            missing.append(canon)
        else:
            rename_map[found] = canon

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.rename(columns=rename_map)

    # keep only canonical names as-is, but allow extra columns too
    return df


def validate_inference_csv(
    df: pd.DataFrame,
    tile_size: int,
    expected_t_out: int,
) -> pd.DataFrame:
    df = canonicalize_columns(df)

    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    if df["datetime"].isna().any():
        bad = int(df["datetime"].isna().sum())
        raise ValueError(f"Found {bad} invalid datetime values")

    numeric_cols = [
        "r", "c", "latitude", "longitude",
        "Landcover", "Elevation",
        "temp", "humidity", "windspeed", "winddir", "fire_merged",
    ]
    for c in numeric_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    bad_num = [c for c in numeric_cols if df[c].isna().any()]
    if bad_num:
        raise ValueError(f"Found NaNs/non-numeric values in columns: {bad_num}")

    df["r"] = df["r"].astype(np.int32)
    df["c"] = df["c"].astype(np.int32)

    dup = int(df.duplicated(["datetime", "r", "c"]).sum())
    if dup > 0:
        raise ValueError(f"Found duplicate rows for (datetime, r, c): {dup}")

    expected_rows = tile_size * tile_size
    counts = df.groupby("datetime").size()
    bad_counts = counts[counts != expected_rows]
    if not bad_counts.empty:
        msg = ", ".join(f"{str(k)} -> {int(v)} rows" for k, v in bad_counts.items())
        raise ValueError(
            f"Each timestamp must contain exactly {expected_rows} rows. Bad timestamps: {msg}"
        )

    unique_times = sorted(pd.Timestamp(t) for t in df["datetime"].unique())
    if len(unique_times) < expected_t_out + 2:
        raise ValueError(
            f"CSV must contain at least 2 history timestamps + {expected_t_out} future timestamps. "
            f"Found only {len(unique_times)} timestamps."
        )

    history_times = unique_times[:-expected_t_out]
    future_times = unique_times[-expected_t_out:]

    if len(history_times) < 2:
        raise ValueError(
            f"History length must be at least 2. Found history length={len(history_times)}"
        )

    anchor_t = history_times[-1]
    for t in future_times:
        if t <= anchor_t:
            raise ValueError("Future timestamps must be strictly after the last history timestamp")

    return df


# =========================================================
# Preprocess helpers
# =========================================================
def get_stat(stats: Dict, key: str) -> Dict:
    aliases = {
        "Elevation": ["Elevation", "elevation"],
        "temp": ["temp"],
        "humidity": ["humidity"],
        "windspeed": ["windspeed"],
    }
    for cand in aliases.get(key, [key]):
        if cand in stats:
            st = dict(stats[cand])
            std = float(st.get("std", 1.0))
            if abs(std) < 1e-12:
                st["std"] = 1.0
            return st
    raise KeyError(f"Missing normalization stats for '{key}'")


def normalize_grid(arr: np.ndarray, stat: Dict) -> np.ndarray:
    arr = arr.astype(np.float32, copy=False)
    mean = np.float32(stat["mean"])
    std = np.float32(stat["std"])
    clip_lo = np.float32(stat["clip_lo"])
    clip_hi = np.float32(stat["clip_hi"])

    arr = np.where(np.isfinite(arr), arr, mean)
    arr = np.clip(arr, clip_lo, clip_hi)
    arr = (arr - mean) / max(std, np.float32(1e-8))
    return arr.astype(np.float32)


def winddir_to_sin_cos(arr_deg: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    arr_deg = np.where(np.isfinite(arr_deg), arr_deg, 0.0).astype(np.float32)
    arr_deg = np.mod(arr_deg, 360.0)
    rad = np.deg2rad(arr_deg).astype(np.float32)
    return np.sin(rad).astype(np.float32), np.cos(rad).astype(np.float32)


def remap_local_rc(sub: pd.DataFrame, tile_size: int) -> Tuple[np.ndarray, np.ndarray]:
    r0 = int(sub["r"].min())
    c0 = int(sub["c"].min())

    rr = (sub["r"].to_numpy(np.int32) - r0).astype(np.int32)
    cc = (sub["c"].to_numpy(np.int32) - c0).astype(np.int32)

    if rr.min() < 0 or cc.min() < 0 or rr.max() >= tile_size or cc.max() >= tile_size:
        raise ValueError("r/c out of tile bounds after local remap")

    return rr, cc


def scatter(rr: np.ndarray, cc: np.ndarray, vals: np.ndarray, tile_size: int) -> np.ndarray:
    g = np.zeros((tile_size, tile_size), dtype=np.float32)
    g[rr, cc] = vals.astype(np.float32)
    return g


def extract_landcover_classes(encoder_feature_names: List[str]) -> List[int]:
    out = []
    for name in encoder_feature_names:
        if str(name).startswith("lc_"):
            out.append(int(str(name).split("_", 1)[1]))
    return out


# =========================================================
# Exact channel-order builders
# =========================================================
def build_encoder_frame(
    sub: pd.DataFrame,
    encoder_feature_names: List[str],
    continuous_stats: Dict,
    tile_size: int,
) -> np.ndarray:
    rr, cc = remap_local_rc(sub, tile_size)

    landcover = pd.to_numeric(sub["Landcover"], errors="coerce").fillna(-1).round().astype(np.int32).to_numpy()
    elevation = pd.to_numeric(sub["Elevation"], errors="coerce").to_numpy(np.float32)
    temp = pd.to_numeric(sub["temp"], errors="coerce").to_numpy(np.float32)
    humidity = pd.to_numeric(sub["humidity"], errors="coerce").to_numpy(np.float32)
    windspeed = pd.to_numeric(sub["windspeed"], errors="coerce").to_numpy(np.float32)
    winddir = pd.to_numeric(sub["winddir"], errors="coerce").to_numpy(np.float32)
    fire = pd.to_numeric(sub["fire_merged"], errors="coerce").fillna(0).to_numpy(np.float32)
    fire = (fire > 0).astype(np.float32)

    elevation_z = normalize_grid(elevation, get_stat(continuous_stats, "Elevation"))
    temp_z = normalize_grid(temp, get_stat(continuous_stats, "temp"))
    humidity_z = normalize_grid(humidity, get_stat(continuous_stats, "humidity"))
    windspeed_z = normalize_grid(windspeed, get_stat(continuous_stats, "windspeed"))
    winddir_sin, winddir_cos = winddir_to_sin_cos(winddir)

    channels: List[np.ndarray] = []

    for feat in encoder_feature_names:
        if feat.startswith("lc_"):
            lc_val = int(feat.split("_", 1)[1])
            channels.append(scatter(rr, cc, (landcover == lc_val).astype(np.float32), tile_size))
        elif feat == "elevation_z":
            channels.append(scatter(rr, cc, elevation_z, tile_size))
        elif feat == "temp_z":
            channels.append(scatter(rr, cc, temp_z, tile_size))
        elif feat == "humidity_z":
            channels.append(scatter(rr, cc, humidity_z, tile_size))
        elif feat == "windspeed_z":
            channels.append(scatter(rr, cc, windspeed_z, tile_size))
        elif feat == "winddir_sin":
            channels.append(scatter(rr, cc, winddir_sin, tile_size))
        elif feat == "winddir_cos":
            channels.append(scatter(rr, cc, winddir_cos, tile_size))
        elif feat == "fire_merged":
            channels.append(scatter(rr, cc, fire, tile_size))
        else:
            raise ValueError(f"Unsupported encoder feature in run metadata: {feat}")

    x = np.stack(channels, axis=0).astype(np.float32)
    return x


def build_decoder_frame(
    sub: pd.DataFrame,
    decoder_feature_names: List[str],
    continuous_stats: Dict,
    tile_size: int,
) -> np.ndarray:
    rr, cc = remap_local_rc(sub, tile_size)

    temp = pd.to_numeric(sub["temp"], errors="coerce").to_numpy(np.float32)
    humidity = pd.to_numeric(sub["humidity"], errors="coerce").to_numpy(np.float32)
    windspeed = pd.to_numeric(sub["windspeed"], errors="coerce").to_numpy(np.float32)
    winddir = pd.to_numeric(sub["winddir"], errors="coerce").to_numpy(np.float32)

    temp_z = normalize_grid(temp, get_stat(continuous_stats, "temp"))
    humidity_z = normalize_grid(humidity, get_stat(continuous_stats, "humidity"))
    windspeed_z = normalize_grid(windspeed, get_stat(continuous_stats, "windspeed"))
    winddir_sin, winddir_cos = winddir_to_sin_cos(winddir)

    # decoder fire slot is overwritten online by rollout_autoregressive_increment
    fire_placeholder = np.zeros((tile_size, tile_size), dtype=np.float32)

    channels: List[np.ndarray] = []

    for feat in decoder_feature_names:
        if feat == "temp_z":
            channels.append(scatter(rr, cc, temp_z, tile_size))
        elif feat == "humidity_z":
            channels.append(scatter(rr, cc, humidity_z, tile_size))
        elif feat == "windspeed_z":
            channels.append(scatter(rr, cc, windspeed_z, tile_size))
        elif feat == "winddir_sin":
            channels.append(scatter(rr, cc, winddir_sin, tile_size))
        elif feat == "winddir_cos":
            channels.append(scatter(rr, cc, winddir_cos, tile_size))
        elif feat == "fire_merged":
            channels.append(fire_placeholder)
        else:
            raise ValueError(f"Unsupported decoder feature in run metadata: {feat}")

    x = np.stack(channels, axis=0).astype(np.float32)
    return x


# =========================================================
# Build model-ready tensors from backend CSV
# =========================================================
def split_history_and_future_times(
    df: pd.DataFrame,
    t_out: int,
) -> Tuple[List[pd.Timestamp], List[pd.Timestamp]]:
    times = sorted(pd.Timestamp(t) for t in df["datetime"].unique())
    history_times = times[:-t_out]
    future_times = times[-t_out:]
    return history_times, future_times


def build_inference_tensors_from_backend_csv(
    df: pd.DataFrame,
    run_metadata: Dict,
    preprocess_spec: Dict,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[pd.Timestamp], List[pd.Timestamp]]:
    data_cfg = run_metadata["data"]
    tile_size = int(data_cfg["grid_size"])
    t_out = int(data_cfg["T_out"])

    encoder_feature_names = list(data_cfg["encoder_feature_names"])
    decoder_feature_names = list(data_cfg["decoder_feature_names"])
    continuous_stats = preprocess_spec["continuous_stats"]

    history_times, future_times = split_history_and_future_times(df, t_out=t_out)
    anchor_time = history_times[-1]

    x_enc_list = []
    rel_enc_list = []

    for t in history_times:
        sub = (
            df[df["datetime"] == t]
            .copy()
            .sort_values(["r", "c"])
            .reset_index(drop=True)
        )
        x_enc_list.append(
            build_encoder_frame(
                sub=sub,
                encoder_feature_names=encoder_feature_names,
                continuous_stats=continuous_stats,
                tile_size=tile_size,
            )
        )
        rel_h = (anchor_time - t).total_seconds() / 3600.0
        rel_enc_list.append([float(rel_h)])

    x_dec_list = []
    rel_dec_list = []

    for t in future_times:
        sub = (
            df[df["datetime"] == t]
            .copy()
            .sort_values(["r", "c"])
            .reset_index(drop=True)
        )
        x_dec_list.append(
            build_decoder_frame(
                sub=sub,
                decoder_feature_names=decoder_feature_names,
                continuous_stats=continuous_stats,
                tile_size=tile_size,
            )
        )
        rel_h = (t - anchor_time).total_seconds() / 3600.0
        rel_dec_list.append([float(rel_h)])

    x_enc = torch.from_numpy(np.stack(x_enc_list, axis=0)).unsqueeze(0).float()      # [1,T_hist,C,H,W]
    rel_enc = torch.from_numpy(np.asarray(rel_enc_list, dtype=np.float32)).unsqueeze(0).float()  # [1,T_hist,1]
    x_dec = torch.from_numpy(np.stack(x_dec_list, axis=0)).unsqueeze(0).float()       # [1,T_out,C_dec_raw,H,W]
    rel_dec = torch.from_numpy(np.asarray(rel_dec_list, dtype=np.float32)).unsqueeze(0).float()  # [1,T_out,1]

    return x_enc, rel_enc, x_dec, rel_dec, history_times, future_times


# =========================================================
# Model build
# =========================================================
def build_model_from_run_metadata(
    run_metadata: Dict,
    device: torch.device,
) -> FireSpatioTemporalModel:
    data_cfg = run_metadata["data"]
    model_cfg = run_metadata["model"]

    cfg = FireModelConfig(
        grid_size=int(data_cfg["grid_size"]),
        in_channels=int(data_cfg["C_in"]),
        future_steps=int(data_cfg["T_out"]),
        dec_in_channels=int(data_cfg["C_dec_model"]),
        require_decoder_inputs=True,
        return_aux=False,
    )

    model = FireSpatioTemporalModel(
        cfg=cfg,
        spatial_kwargs=model_cfg["spatial"],
        temporal_kwargs=model_cfg["temporal"],
        decoder_kwargs=model_cfg["decoder"],
    ).to(device)

    return model


# =========================================================
# Export
# =========================================================
def minutes_from_anchor(anchor_time: pd.Timestamp, future_time: pd.Timestamp) -> int:
    mins = int(round((future_time - anchor_time).total_seconds() / 60.0))
    return mins


def export_prediction_csvs(
    df: pd.DataFrame,
    history_times: List[pd.Timestamp],
    future_times: List[pd.Timestamp],
    pred_inc_prob: np.ndarray,   # [T,H,W]
    pred_acc_prob: np.ndarray,   # [T,H,W]
    threshold: float,
    out_dir: Path,
) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)

    anchor_time = history_times[-1]
    out_paths: List[Path] = []

    for i, t in enumerate(future_times):
        base = (
            df[df["datetime"] == t]
            .copy()
            .sort_values(["r", "c"])
            .reset_index(drop=True)
        )

        inc_prob = pred_inc_prob[i].reshape(-1)
        acc_prob = pred_acc_prob[i].reshape(-1)
        inc_bin = (inc_prob >= float(threshold)).astype(np.int32)
        acc_bin = (acc_prob >= float(threshold)).astype(np.int32)

        base["pred_increment_prob"] = inc_prob
        base["pred_increment_bin"] = inc_bin
        base["pred_accum_prob"] = acc_prob
        base["pred_accum_bin"] = acc_bin

        # convenience aliases for downstream use
        base["pred_fire_merged_prob"] = acc_prob
        base["pred_fire_merged"] = acc_bin

        horizon_min = minutes_from_anchor(anchor_time, t)
        out_path = out_dir / f"pred_h{horizon_min}.csv"
        base.to_csv(out_path, index=False)
        out_paths.append(out_path)

    return out_paths


def _accumulated_probs_with_feedback_override(
    *,
    pred_inc_prob: torch.Tensor,
    seed_mask: torch.Tensor,
    accum_mode: str,
    feedback_acc_override: Optional[torch.Tensor],
    feedback_override_valid: Optional[torch.Tensor],
    threshold: float,
) -> torch.Tensor:
    """Build exported accumulated masks using the same feedback timing as rollout.

    feedback_acc_override[:, t] is the previous accumulated state supplied to
    decoder output step t. The first output step normally uses the encoder seed.
    """
    if pred_inc_prob.dim() != 4:
        raise ValueError(f"pred_inc_prob must be [B,T,H,W], got {tuple(pred_inc_prob.shape)}")
    if seed_mask.dim() != 3:
        raise ValueError(f"seed_mask must be [B,H,W], got {tuple(seed_mask.shape)}")

    B, T_out, H, W = pred_inc_prob.shape
    if tuple(seed_mask.shape) != (B, H, W):
        raise ValueError(f"seed_mask must be [B,H,W]={B,H,W}, got {tuple(seed_mask.shape)}")

    override = None
    valid = None
    if feedback_acc_override is not None:
        if tuple(feedback_acc_override.shape) != (B, T_out, H, W):
            raise ValueError(
                "feedback_acc_override must be "
                f"[B,T,H,W]={B,T_out,H,W}, got {tuple(feedback_acc_override.shape)}"
            )
        override = feedback_acc_override.to(
            device=pred_inc_prob.device,
            dtype=pred_inc_prob.dtype,
        ).clamp(0.0, 1.0)
        if feedback_override_valid is None:
            valid = torch.ones((B, T_out), device=pred_inc_prob.device, dtype=torch.bool)
        else:
            valid = feedback_override_valid.to(device=pred_inc_prob.device)
            if valid.dim() == 1:
                valid = valid.view(1, T_out).expand(B, T_out)
            elif valid.dim() == 2:
                if tuple(valid.shape) != (B, T_out):
                    raise ValueError(
                        "feedback_override_valid must be "
                        f"[B,T]={B,T_out}, got {tuple(valid.shape)}"
                    )
            else:
                raise ValueError(
                    "feedback_override_valid must be [T] or [B,T], "
                    f"got {tuple(valid.shape)}"
                )
            valid = valid.bool()

    prev = seed_mask.to(device=pred_inc_prob.device, dtype=pred_inc_prob.dtype).clamp(0.0, 1.0)
    out = []
    for t in range(int(T_out)):
        prev_for_acc = prev
        if override is not None and valid is not None and bool(torch.any(valid[:, t]).item()):
            valid_hw = valid[:, t].view(B, 1, 1)
            prev_for_acc = torch.where(valid_hw, override[:, t], prev_for_acc)

        acc = _accumulate(prev_for_acc, pred_inc_prob[:, t], mode=str(accum_mode)).clamp(0.0, 1.0)
        out.append(acc)
        prev = (acc >= float(threshold)).to(dtype=pred_inc_prob.dtype)

    return torch.stack(out, dim=1)


def _feedback_override_to_tensor(
    value: Optional[np.ndarray],
    *,
    name: str,
    t_out: int,
    tile_size: int,
    device: torch.device,
) -> Optional[torch.Tensor]:
    if value is None:
        return None

    arr = np.asarray(value, dtype=np.float32)
    if arr.shape == (t_out, tile_size, tile_size):
        arr = arr[None, ...]
    elif arr.shape != (1, t_out, tile_size, tile_size):
        raise ValueError(
            f"{name} must have shape [T_out,H,W] or [1,T_out,H,W]; "
            f"expected {(t_out, tile_size, tile_size)} or {(1, t_out, tile_size, tile_size)}, "
            f"got {arr.shape}"
        )

    return torch.from_numpy(np.clip(arr, 0.0, 1.0)).to(device=device, dtype=torch.float32)


def _feedback_valid_to_tensor(
    value: Optional[np.ndarray],
    *,
    t_out: int,
    device: torch.device,
) -> Optional[torch.Tensor]:
    if value is None:
        return None

    arr = np.asarray(value)
    if arr.shape == (t_out,):
        arr = arr[None, ...]
    elif arr.shape != (1, t_out):
        raise ValueError(
            f"feedback_override_valid must have shape [T_out] or [1,T_out]; "
            f"expected {(t_out,)} or {(1, t_out)}, got {arr.shape}"
        )

    return torch.from_numpy(arr.astype(bool)).to(device=device)


# =========================================================
# Public API for run_full_pipeline.py
# =========================================================
def run_inference_from_csv(
    csv_path: str | Path,
    out_dir: str | Path,
    model_dir: str | Path,
    device_str: str = "",
    feedback_acc_override: Optional[np.ndarray] = None,
    feedback_inc_override: Optional[np.ndarray] = None,
    feedback_override_valid: Optional[np.ndarray] = None,
) -> List[Path]:
    csv_path = Path(csv_path)
    out_dir = Path(out_dir)
    model_dir = Path(model_dir)

    if not csv_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {csv_path}")
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")

    ckpt_path = model_dir / "best.pt"
    run_metadata_path = model_dir / "run_metadata.json"
    preprocess_spec_path = model_dir / "preprocess_spec.json"

    for p in [ckpt_path, run_metadata_path, preprocess_spec_path]:
        if not p.exists():
            raise FileNotFoundError(f"Missing required inference file: {p}")

    if device_str:
        device = torch.device(device_str)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_metadata = load_json(run_metadata_path)
    preprocess_spec = load_json(preprocess_spec_path)

    tile_size = int(run_metadata["data"]["grid_size"])
    t_out = int(run_metadata["data"]["T_out"])

    df = pd.read_csv(csv_path)
    df = validate_inference_csv(df, tile_size=tile_size, expected_t_out=t_out)

    x_enc, rel_enc, x_dec, rel_dec, history_times, future_times = build_inference_tensors_from_backend_csv(
        df=df,
        run_metadata=run_metadata,
        preprocess_spec=preprocess_spec,
    )

    x_enc = x_enc.to(device)
    rel_enc = rel_enc.to(device)
    x_dec = x_dec.to(device)
    rel_dec = rel_dec.to(device)

    lengths = torch.tensor([x_enc.shape[1]], dtype=torch.long, device=device)

    model = build_model_from_run_metadata(run_metadata, device=device)
    model = load_checkpoint_strict(model, ckpt_path, device)
    model.eval()

    data_cfg = run_metadata["data"]
    train_cfg = run_metadata["train"]
    loss_cfg = run_metadata["loss"]

    encoder_fire_channel_idx = int(data_cfg["encoder_fire_channel_idx"])
    decoder_fire_slot = int(data_cfg["decoder_fire_slot"])
    use_frontier_channel = bool(data_cfg.get("use_frontier_channel", False))
    frontier_radius = int(data_cfg.get("frontier_radius", 1))
    use_prev_increment_channel = bool(data_cfg.get("use_prev_increment_channel", False))
    prev_increment_channel_mode = str(data_cfg.get("prev_increment_channel_mode", "candidate"))
    previnc_candidate_ring1_weight = float(data_cfg.get("prev_increment_candidate_ring1_weight", 1.0))
    previnc_candidate_ring2_weight = float(data_cfg.get("prev_increment_candidate_ring2_weight", 0.5))
    previnc_candidate_ring3_weight = float(data_cfg.get("prev_increment_candidate_ring3_weight", 0.25))
    previnc_candidate_radius = int(data_cfg.get("prev_increment_candidate_radius", 3))
    previnc_candidate_fire_threshold = float(data_cfg.get("prev_increment_candidate_fire_threshold", 0.40))

    target_mask_dummy = torch.zeros(
        (1, t_out, tile_size, tile_size),
        dtype=torch.float32,
        device=device,
    )
    feedback_acc_override_t = _feedback_override_to_tensor(
        feedback_acc_override,
        name="feedback_acc_override",
        t_out=t_out,
        tile_size=tile_size,
        device=device,
    )
    feedback_inc_override_t = _feedback_override_to_tensor(
        feedback_inc_override,
        name="feedback_inc_override",
        t_out=t_out,
        tile_size=tile_size,
        device=device,
    )
    feedback_override_valid_t = _feedback_valid_to_tensor(
        feedback_override_valid,
        t_out=t_out,
        device=device,
    )

    with torch.no_grad():
        logits_new, fb = rollout_autoregressive_increment(
            model=model,
            fire_seq=x_enc,
            rel_enc=rel_enc,
            lengths=lengths,
            dec_in_gt=x_dec,
            rel_dec=rel_dec,
            teacher_forcing_ratio=0.0,
            rollout_mode="free_run",
            encoder_fire_channel_idx=encoder_fire_channel_idx,
            decoder_fire_slot=decoder_fire_slot,
            feedback_ch=0,
            out_mask_mode=str(loss_cfg["out_mask_mode"]),
            mask_threshold=float(loss_cfg["eval_mask_threshold"]),
            accum_mode=str(loss_cfg["accum_mode"]),
            feedback_detach=bool(train_cfg.get("feedback_detach", False)),
            feedback_temp=float(loss_cfg.get("feedback_temp", 1.0)),
            feedback_low_cutoff=float(loss_cfg.get("feedback_low_cutoff", 0.0)),
            feedback_power=float(loss_cfg.get("feedback_power", 1.0)),
            target_mask=target_mask_dummy,
            decoder_zero_channels=data_cfg.get("decoder_zero_channels", []),
            use_frontier_channel=use_frontier_channel,
            frontier_radius=frontier_radius,
            use_prev_increment_channel=use_prev_increment_channel,
            prev_increment_channel_mode=prev_increment_channel_mode,
            previnc_candidate_ring1_weight=previnc_candidate_ring1_weight,
            previnc_candidate_ring2_weight=previnc_candidate_ring2_weight,
            previnc_candidate_ring3_weight=previnc_candidate_ring3_weight,
            previnc_candidate_radius=previnc_candidate_radius,
            previnc_candidate_fire_threshold=previnc_candidate_fire_threshold,
            feedback_acc_override=feedback_acc_override_t,
            feedback_inc_override=feedback_inc_override_t,
            feedback_override_valid=feedback_override_valid_t,
        )

        b_idx = torch.arange(1, device=device)
        t_idx = (lengths.clamp_min(1) - 1).long()
        seed_hw = x_enc[b_idx, t_idx, fb].clamp(0.0, 1.0)

        pred_inc_prob = torch.sigmoid(logits_new)
        pred_acc_prob = _accumulated_probs_with_feedback_override(
            pred_inc_prob=pred_inc_prob,
            seed_mask=seed_hw,
            accum_mode=str(loss_cfg["accum_mode"]),
            feedback_acc_override=feedback_acc_override_t,
            feedback_override_valid=feedback_override_valid_t,
            threshold=float(loss_cfg["eval_mask_threshold"]),
        )

    pred_inc_prob_np = pred_inc_prob[0].detach().cpu().numpy()
    pred_acc_prob_np = pred_acc_prob[0].detach().cpu().numpy()

    out_paths = export_prediction_csvs(
        df=df,
        history_times=history_times,
        future_times=future_times,
        pred_inc_prob=pred_inc_prob_np,
        pred_acc_prob=pred_acc_prob_np,
        threshold=float(loss_cfg["eval_mask_threshold"]),
        out_dir=out_dir,
    )

    return out_paths


# =========================================================
# CLI
# =========================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, required=True, help="Backend-generated ml_inference_input.csv")
    ap.add_argument(
        "--model_dir",
        type=str,
        default=str(Path(__file__).resolve().parent),
        help="Directory containing best.pt, run_metadata.json, preprocess_spec.json",
    )
    ap.add_argument("--out_dir", type=str, required=True, help="Output directory, e.g. run_xxx/inference")
    ap.add_argument("--device", type=str, default="", help="Optional torch device, e.g. cuda or cpu")
    args = ap.parse_args()

    out_paths = run_inference_from_csv(
        csv_path=args.csv,
        out_dir=args.out_dir,
        model_dir=args.model_dir,
        device_str=args.device,
    )

    print("[done] wrote prediction CSVs:")
    for p in out_paths:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
