from __future__ import annotations

from .constants import *
from .io_utils import *

@dataclass
class FeatureAblationConfig:
    group: str
    mode: str = "zero"
    seed: int = 123

@dataclass
class EncoderMemoryAblationConfig:
    mode: str = "none"
    seed: int = 123

def _metadata_data_cfg(metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not metadata:
        return {}
    if isinstance(metadata.get("data", None), dict):
        return metadata["data"]
    return metadata

def _norm_name(x: Any) -> str:
    return str(x).strip().lower()

def _indices_matching(names: List[str], aliases: List[str]) -> List[int]:
    alias_set = {_norm_name(a) for a in aliases}
    return [i for i, n in enumerate(names) if _norm_name(n) in alias_set]

def _indices_matching_prefix(names: List[str], prefixes: List[str]) -> List[int]:
    pref = tuple(_norm_name(p) for p in prefixes)
    return [i for i, n in enumerate(names) if _norm_name(n).startswith(pref)]

def _encoder_feature_names_from_metadata(metadata: Optional[Dict[str, Any]]) -> List[str]:
    data = _metadata_data_cfg(metadata)
    for key in ("encoder_model_feature_names", "encoder_feature_names", "input_feature_names", "feature_names"):
        vals = data.get(key, None)
        if vals:
            return [str(x) for x in vals]

    c_model = int(data.get("C_in_model", data.get("C_in", data.get("C_enc_infer", 0)) or 0))
    if c_model <= 0:
        return []
    c_raw = int(data.get("C_in_raw", data.get("C_enc_infer", c_model)) or 0)
    if c_raw <= 0:
        c_raw = c_model

    n_lc = max(0, c_raw - 7)
    names = [f"lc_{i}" for i in range(n_lc)] + [
        "elevation_z",
        "temp_z",
        "humidity_z",
        "windspeed_z",
        "winddir_sin",
        "winddir_cos",
        "fire_merged",
    ]
    return names[:c_model]

def resolve_encoder_ablation_indices(group: str, metadata: Optional[Dict[str, Any]]) -> List[int]:
    data = _metadata_data_cfg(metadata)
    names = _encoder_feature_names_from_metadata(metadata)
    group = str(group).strip()

    if group == "enc_fire_merged":
        return _indices_matching(names, ["fire_merged"])
    if group == "enc_temp":
        return _indices_matching(names, ["temp_z", "temp"])
    if group == "enc_humidity":
        return _indices_matching(names, ["humidity_z", "humidity"])
    if group == "enc_windspeed":
        return _indices_matching(names, ["windspeed_z", "windspeed"])
    if group == "enc_winddir":
        return _indices_matching(names, ["winddir_sin", "winddir_cos"])
    if group == "enc_weather_all":
        return _indices_matching(
            names,
            ["temp_z", "temp", "humidity_z", "humidity", "windspeed_z", "windspeed", "winddir_sin", "winddir_cos"],
        )
    if group == "enc_elevation":
        return _indices_matching(names, ["elevation_z", "elevation"])
    if group == "enc_landcover_all":
        idxs = _indices_matching_prefix(names, ["landcover", "lc_"])
        if idxs:
            return idxs
        c_model = int(data.get("C_in_model", data.get("C_in", len(names))) or len(names))
        c_raw = int(data.get("C_in_raw", c_model) or 0)
        n_lc = max(0, c_raw - 7)
        return list(range(n_lc))
    return []

def resolve_decoder_ablation_indices(group: str, metadata: Optional[Dict[str, Any]]) -> List[int]:
    data = _metadata_data_cfg(metadata)
    group = str(group).strip()
    base = {
        "dec_temp": [0],
        "dec_humidity": [1],
        "dec_windspeed": [2],
        "dec_winddir": [3, 4],
        "dec_fire_merged": [5],
        "dec_weather_all": [0, 1, 2, 3, 4],
    }
    if group in base:
        return list(base[group])

    extra = resolve_decoder_ablation_metadata(metadata)
    frontier_idx = extra["decoder_frontier_channel_index"]
    previnc_idx = extra["decoder_previnc_channel_index"]
    previnc_mode = str(extra["prev_increment_channel_mode_resolved"])

    if group == "dec_frontier_channel":
        return [] if frontier_idx is None else [frontier_idx]
    if group == "dec_previnc_channel":
        return [] if previnc_idx is None else [previnc_idx]
    if group == "dec_candidate_previnc_channel":
        return [previnc_idx] if previnc_idx is not None and previnc_mode == "candidate" else []
    if group == "dec_raw_previnc_channel":
        return [previnc_idx] if previnc_idx is not None and previnc_mode == "raw" else []
    if group == "dec_frontier_plus_previnc":
        out = []
        if frontier_idx is not None:
            out.append(frontier_idx)
        if previnc_idx is not None:
            out.append(previnc_idx)
        return out
    if group == "dec_frontier_plus_candidate":
        if previnc_mode != "candidate":
            return []
        out = []
        if frontier_idx is not None:
            out.append(frontier_idx)
        if previnc_idx is not None:
            out.append(previnc_idx)
        return out
    if group == "dec_frontier_plus_raw_previnc":
        if previnc_mode != "raw":
            return []
        out = []
        if frontier_idx is not None:
            out.append(frontier_idx)
        if previnc_idx is not None:
            out.append(previnc_idx)
        return out
    return []

def resolve_decoder_ablation_metadata(metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    data = _metadata_data_cfg(metadata)
    c_dec_raw = int(data.get("C_dec_raw", 6) or 6)
    next_idx = c_dec_raw

    use_frontier = bool(data.get("use_frontier_channel", False))
    use_previnc = bool(data.get("use_prev_increment_channel", False))

    frontier_idx = None
    if use_frontier:
        frontier_idx = next_idx
        next_idx += 1

    previnc_idx = None
    previnc_mode = "none"
    if use_previnc:
        previnc_idx = next_idx
        mode_val = data.get("prev_increment_channel_mode", None)
        previnc_mode = "candidate" if str(mode_val).lower().strip() == "candidate" else "raw"
        next_idx += 1

    if use_frontier:
        frontier_mode = str(data.get("frontier_channel_mode", "")).strip()
        if not frontier_mode:
            frontier_mode = "dilate_previous_increment_minus_previous_increment"
    else:
        frontier_mode = "none"

    return {
        "prev_increment_channel_mode_resolved": previnc_mode,
        "frontier_channel_mode_resolved": frontier_mode,
        "decoder_previnc_channel_index": previnc_idx,
        "decoder_frontier_channel_index": frontier_idx,
    }

def _ablate_tensor_channels(
    x: torch.Tensor,
    channel_indices: List[int],
    *,
    mode: str,
    seed: int,
) -> torch.Tensor:
    if not channel_indices:
        return x
    if x.ndim == 5:
        cdim = 2
    elif x.ndim == 4:
        cdim = 1
    else:
        raise ValueError(f"Unsupported tensor shape for ablation: {tuple(x.shape)}")

    C = int(x.size(cdim))
    idxs = [int(i) for i in channel_indices if 0 <= int(i) < C]
    if not idxs:
        return x

    y = x.clone()
    idx = torch.as_tensor(idxs, device=y.device, dtype=torch.long)
    mode_norm = str(mode).lower().strip()

    if mode_norm == "zero":
        y.index_fill_(cdim, idx, 0.0)
        return y

    if mode_norm == "mean":
        for ch in idxs:
            slicer = [slice(None)] * y.ndim
            slicer[cdim] = ch
            vals = y[tuple(slicer)]
            y[tuple(slicer)] = vals.mean()
        return y

    if mode_norm == "shuffle":
        gen_device = y.device if y.device.type == "cuda" else torch.device("cpu")
        g = torch.Generator(device=gen_device)
        g.manual_seed(int(seed))
        for ch in idxs:
            slicer = [slice(None)] * y.ndim
            slicer[cdim] = ch
            vals = y[tuple(slicer)]
            flat = vals.reshape(-1)
            perm = torch.randperm(flat.numel(), device=y.device, generator=g)
            y[tuple(slicer)] = flat[perm].reshape_as(vals)
        return y

    raise ValueError(f"Unknown ablation mode: {mode}")

def apply_feature_ablation(
    *,
    enc_x: Optional[torch.Tensor],
    dec_x: Optional[torch.Tensor],
    ablation_cfg: Optional[FeatureAblationConfig],
    metadata: Optional[Dict[str, Any]],
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    if ablation_cfg is None:
        return enc_x, dec_x
    group = str(ablation_cfg.group).strip()
    if group in ("", "none", "baseline"):
        return enc_x, dec_x

    if group.startswith("enc_"):
        if enc_x is None:
            return enc_x, dec_x
        idxs = resolve_encoder_ablation_indices(group, metadata)
        if idxs:
            enc_x = _ablate_tensor_channels(enc_x, idxs, mode=ablation_cfg.mode, seed=ablation_cfg.seed)
        return enc_x, dec_x

    if group.startswith("dec_"):
        if dec_x is None:
            return enc_x, dec_x
        idxs = resolve_decoder_ablation_indices(group, metadata)
        if idxs:
            dec_x = _ablate_tensor_channels(dec_x, idxs, mode=ablation_cfg.mode, seed=ablation_cfg.seed)
        return enc_x, dec_x

    raise ValueError(f"Unknown ablation group: {group}")

def apply_encoder_memory_ablation(
    mem: torch.Tensor,
    mem_kpm: Optional[torch.Tensor],
    cfg: Optional[EncoderMemoryAblationConfig],
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    if cfg is None:
        return mem, mem_kpm

    mode = str(cfg.mode).lower().strip()
    if mode in ("", "none", "baseline"):
        return mem, mem_kpm

    if mem.dim() != 3:
        raise ValueError(f"encoder memory must be [B,K,D], got {tuple(mem.shape)}")

    if mode == "zero":
        return torch.zeros_like(mem), mem_kpm

    if mode == "mean":
        return mem.mean(dim=0, keepdim=True).expand_as(mem).clone(), mem_kpm

    if mode == "shuffle":
        B = int(mem.size(0))
        if B <= 1:
            return mem.clone(), mem_kpm
        gen_device = mem.device if mem.device.type == "cuda" else torch.device("cpu")
        g = torch.Generator(device=gen_device)
        g.manual_seed(int(cfg.seed))
        perm = torch.randperm(B, device=mem.device, generator=g)
        out_kpm = mem_kpm[perm].contiguous() if mem_kpm is not None else None
        return mem[perm].contiguous(), out_kpm

    if mode == "detach":
        return mem.detach(), mem_kpm

    raise ValueError(f"Unknown encoder memory ablation mode: {cfg.mode}")


# =========================================================
# FIRE-CHANNEL FALLBACK / TARGETS
# =========================================================

__all__ = [
    "FeatureAblationConfig",
    "EncoderMemoryAblationConfig",
    "_metadata_data_cfg",
    "_norm_name",
    "_indices_matching",
    "_indices_matching_prefix",
    "_encoder_feature_names_from_metadata",
    "resolve_encoder_ablation_indices",
    "resolve_decoder_ablation_indices",
    "resolve_decoder_ablation_metadata",
    "_ablate_tensor_channels",
    "apply_feature_ablation",
    "apply_encoder_memory_ablation",
]
