from __future__ import annotations

from .constants import *
from .io_utils import *
from .masks import *

@torch.no_grad()
def infer_fire_channel_from_encoder_iou(
    fire_seq: torch.Tensor,
    target: torch.Tensor,
    *,
    lengths: Optional[torch.Tensor] = None,
    thr: float = 0.5,
) -> int:
    if fire_seq.dim() == 4:
        last_enc = fire_seq[-1]
        tgt0 = target[0]
        enc_bin = (last_enc > thr).float().unsqueeze(0)
        tgt_bin = (tgt0 > thr).float().unsqueeze(0)
    elif fire_seq.dim() == 5:
        B, T_in, _, _, _ = fire_seq.shape
        if lengths is None:
            t_idx = torch.full((B,), T_in - 1, device=fire_seq.device, dtype=torch.long)
        else:
            t_idx = lengths.to(device=fire_seq.device, dtype=torch.long).clamp_min(1).clamp_max(T_in) - 1
        b_idx = torch.arange(B, device=fire_seq.device)
        last_enc = fire_seq[b_idx, t_idx]
        tgt0 = target[:, 0]
        enc_bin = (last_enc > thr).float()
        tgt_bin = (tgt0 > thr).float()
    else:
        raise ValueError(f"fire_seq must be [T,C,H,W] or [B,T,C,H,W], got {tuple(fire_seq.shape)}")

    B, C = enc_bin.shape[0], enc_bin.shape[1]
    enc_f = enc_bin.reshape(B, C, -1)
    tgt_f = tgt_bin.reshape(B, 1, -1).expand(B, C, -1)
    inter = (enc_f * tgt_f).sum(dim=-1)
    union = (enc_f + tgt_f - enc_f * tgt_f).sum(dim=-1).clamp_min(1e-8)
    return int(torch.argmax((inter / union).mean(dim=0)).item())

def build_gt_new(targets_mask: torch.Tensor, seed_mask: torch.Tensor) -> torch.Tensor:
    if targets_mask.dim() != 4:
        raise ValueError(f"targets_mask must be [B,T,H,W], got {tuple(targets_mask.shape)}")
    if seed_mask.dim() != 3:
        raise ValueError(f"seed_mask must be [B,H,W], got {tuple(seed_mask.shape)}")

    B, T, H, W = targets_mask.shape
    if seed_mask.shape != (B, H, W):
        raise ValueError("seed_mask shape mismatch")

    prev = torch.empty_like(targets_mask)
    prev[:, 0] = seed_mask.float()
    if T > 1:
        prev[:, 1:] = targets_mask[:, :-1].float()

    return ((targets_mask > 0.5) & ~(prev > 0.5)).float()

def _prev_acc_from_seed_and_targets(targets_mask: torch.Tensor, seed_mask: torch.Tensor) -> torch.Tensor:
    B, T, H, W = targets_mask.shape
    prev = torch.empty_like(targets_mask)
    prev[:, 0] = seed_mask
    if T > 1:
        prev[:, 1:] = targets_mask[:, :-1]
    return prev

def last_encoder_increment_from_history(
    fire_seq: torch.Tensor,
    lengths: torch.Tensor,
    fire_channel_idx: int,
    *,
    thr: float = 0.5,
) -> torch.Tensor:
    """
    Compute the last encoder increment online.

    fire_seq: [B,T,C,H,W]
    lengths : [B]
    returns : [B,H,W]

    If a sample has effective encoder length 1, its last encoder increment is zeros.
    """
    if fire_seq.dim() != 5:
        raise ValueError(f"fire_seq must be [B,T,C,H,W], got {tuple(fire_seq.shape)}")
    if lengths.dim() != 1 or lengths.size(0) != fire_seq.size(0):
        raise ValueError(f"lengths must be [B], got {tuple(lengths.shape)}")

    B, T, C, H, W = fire_seq.shape
    ch = _resolve_feedback_ch_fixed(int(fire_channel_idx), C)

    lengths = lengths.to(device=fire_seq.device, dtype=torch.long).clamp_min(1).clamp_max(T)
    b_idx = torch.arange(B, device=fire_seq.device)
    t_last = lengths - 1
    t_prev = (lengths - 2).clamp_min(0)

    last_acc = fire_seq[b_idx, t_last, ch].clamp(0.0, 1.0)
    prev_acc = fire_seq[b_idx, t_prev, ch].clamp(0.0, 1.0)

    inc = ((last_acc > float(thr)) & ~(prev_acc > float(thr))).float()
    has_prev = (lengths > 1).view(B, 1, 1).float()
    return inc * has_prev


# =========================================================
# LOSS BUILDING BLOCKS
# =========================================================

__all__ = [
    "infer_fire_channel_from_encoder_iou",
    "build_gt_new",
    "_prev_acc_from_seed_and_targets",
    "last_encoder_increment_from_history",
]
