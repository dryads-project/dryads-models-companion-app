from __future__ import annotations

from .constants import *

def _safe_torch_load_sequences(path: str, map_location="cpu", retries: int = 5, sleep_s: float = 1.0):
    import os
    import time

    path_str = os.fspath(path)
    last_err = None

    for attempt in range(1, int(retries) + 1):
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    category=FutureWarning,
                    message=r"You are using `torch\.load` with `weights_only=False`.*",
                )
                return torch.load(path_str, map_location=map_location)

        except (OSError, EOFError, RuntimeError) as e:
            last_err = e
            wait_s = float(sleep_s) * attempt

            print(
                f"[load][WARN] failed to load sequence shard "
                f"attempt {attempt}/{retries}: {repr(path_str)}"
            )
            print(f"[load][WARN] error: {repr(e)}")

            if attempt < int(retries):
                print(f"[load][WARN] retrying in {wait_s:.1f}s...")
                time.sleep(wait_s)

    raise RuntimeError(
        f"Failed to load sequence shard after {retries} attempts: {repr(path_str)}. "
        f"Last error: {repr(last_err)}"
    ) from last_err

def unwrap_model(m):
    return m.module if hasattr(m, "module") else m

def _to_list(v: SeqNum) -> List[float]:
    if isinstance(v, (float, int)):
        return [float(v)]
    if isinstance(v, torch.Tensor):
        return [float(x) for x in v.detach().cpu().flatten().tolist()]
    if isinstance(v, np.ndarray):
        return [float(x) for x in v.reshape(-1).tolist()]
    if isinstance(v, (list, tuple)):
        return [float(x) for x in v]
    raise TypeError(f"Unsupported type: {type(v)}")

def _expand_per_t(v: SeqNum, T: int, *, cast=float, name: str = "param") -> List:
    if isinstance(v, (float, int)):
        return [cast(v) for _ in range(T)]
    xs = _to_list(v)
    if len(xs) == 1:
        return [cast(xs[0]) for _ in range(T)]
    if len(xs) != T:
        raise ValueError(f"{name} must be scalar or length-T={T}, got len={len(xs)}")
    return [cast(x) for x in xs]

def _resolve_feedback_ch_fixed(ch: int, C: int) -> int:
    ch = int(ch)
    if ch < 0:
        ch = C + ch
    if not (0 <= ch < C):
        raise ValueError(f"channel={ch} out of range for C={C}")
    return ch

def _resolve_channel_list(channels, C: int) -> List[int]:
    if channels is None:
        return []
    if isinstance(channels, (int, float)):
        channels = [int(channels)]
    elif isinstance(channels, torch.Tensor):
        channels = [int(x) for x in channels.detach().cpu().flatten().tolist()]
    elif isinstance(channels, np.ndarray):
        channels = [int(x) for x in channels.reshape(-1).tolist()]
    elif isinstance(channels, (list, tuple)):
        channels = [int(x) for x in channels]
    else:
        raise TypeError(f"Unsupported channel list type: {type(channels)}")

    out = []
    for ch in channels:
        c = int(ch)
        if c < 0:
            c = C + c
        if not (0 <= c < C):
            raise ValueError(f"decoder_zero_channels entry {ch} resolved to {c}, out of range for C={C}")
        if c not in out:
            out.append(c)
    return sorted(out)

def _zero_decoder_channels(x: torch.Tensor, zero_channels: List[int]) -> torch.Tensor:
    if not zero_channels:
        return x
    out = x.clone()
    if out.dim() == 4:
        out[:, zero_channels] = 0.0
    elif out.dim() == 5:
        out[:, :, zero_channels] = 0.0
    else:
        raise ValueError(f"_zero_decoder_channels expects 4D or 5D tensor, got {tuple(out.shape)}")
    return out

def _append_zero_decoder_channel(x: torch.Tensor) -> torch.Tensor:
    if x.dim() == 5:
        z = torch.zeros(
            x.size(0), x.size(1), 1, x.size(3), x.size(4),
            device=x.device, dtype=x.dtype
        )
        return torch.cat([x, z], dim=2)
    if x.dim() == 4:
        z = torch.zeros(
            x.size(0), 1, x.size(2), x.size(3),
            device=x.device, dtype=x.dtype
        )
        return torch.cat([x, z], dim=1)
    raise ValueError(f"_append_zero_decoder_channel expects 4D or 5D tensor, got {tuple(x.shape)}")

def _get_dataset_attr_from_loader(dataloader, name: str, default=None):
    ds = getattr(dataloader, "dataset", None)
    if ds is None:
        return default
    if hasattr(ds, name):
        return getattr(ds, name)
    inner = getattr(ds, "dataset", None)
    if inner is not None and hasattr(inner, name):
        return getattr(inner, name)
    return default

__all__ = [
    "_safe_torch_load_sequences",
    "unwrap_model",
    "_to_list",
    "_expand_per_t",
    "_resolve_feedback_ch_fixed",
    "_resolve_channel_list",
    "_zero_decoder_channels",
    "_append_zero_decoder_channel",
    "_get_dataset_attr_from_loader",
]
