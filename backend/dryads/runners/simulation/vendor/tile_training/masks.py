from __future__ import annotations

from .constants import *
from .io_utils import *

def infer_water_channel_from_feature_names(
    feature_names: Optional[List[str]],
    *,
    water_class_id: int = DEFAULT_WATER_CLASS_ID,
) -> Optional[int]:
    """
    Find the encoder one-hot landcover channel corresponding to water class.
    Expected names typically look like:
      landcover_6
      lc_6
      landcover_class_6
      landcover_onehot_6
    """
    if not feature_names:
        return None

    cid = str(int(water_class_id))

    for i, name in enumerate(feature_names):
        s = str(name).strip().lower()
        s = re.sub(r"[\s:=\-]+", "_", s)

        if s in {f"landcover_{cid}", f"lc_{cid}", f"landcover{cid}", f"lc{cid}"}:
            return i

        if ("landcover" in s or s.startswith("lc")) and s.endswith(f"_{cid}"):
            return i

    return None

def water_mask_from_encoder_onehot(
    fire_seq: torch.Tensor,
    lengths: torch.Tensor,
    water_channel_idx: int,
    *,
    thr: float = DEFAULT_WATER_MASK_THRESHOLD,
) -> torch.Tensor:
    """
    fire_seq: [B,T,C,H,W]
    lengths : [B]
    return  : [B,H,W] bool mask, True where landcover water exists
    """
    if fire_seq.dim() != 5:
        raise ValueError(f"fire_seq must be [B,T,C,H,W], got {tuple(fire_seq.shape)}")
    if lengths.dim() != 1 or lengths.size(0) != fire_seq.size(0):
        raise ValueError(f"lengths must be [B], got {tuple(lengths.shape)}")

    B, T, C, H, W = fire_seq.shape
    ch = _resolve_feedback_ch_fixed(int(water_channel_idx), C)

    lengths = lengths.to(device=fire_seq.device, dtype=torch.long).clamp_min(1).clamp_max(T)
    b_idx = torch.arange(B, device=fire_seq.device)
    t_idx = lengths - 1

    water_hw = fire_seq[b_idx, t_idx, ch]
    return water_hw >= float(thr)

def _mask_state_on_forbidden(x: torch.Tensor, forbidden_mask_hw: Optional[torch.Tensor]) -> torch.Tensor:
    """
    x: [B,H,W] or [B,T,H,W]
    forbidden_mask_hw: [B,H,W] bool/0-1, True means forbidden
    """
    if forbidden_mask_hw is None:
        return x

    forbid = (forbidden_mask_hw > 0.5).to(device=x.device)
    allow = (~forbid).to(dtype=x.dtype)

    if x.dim() == 3:
        return x * allow
    if x.dim() == 4:
        return x * allow.unsqueeze(1)

    raise ValueError(f"_mask_state_on_forbidden expects [B,H,W] or [B,T,H,W], got {tuple(x.shape)}")

def _mask_logits_on_forbidden(
    logits: torch.Tensor,
    forbidden_mask_hw: Optional[torch.Tensor],
    *,
    fill_logit: float = DEFAULT_WATER_FILL_LOGIT,
) -> torch.Tensor:
    """
    logits: [B,H,W] or [B,T,H,W]
    forbidden cells get a very negative logit => probability ~ 0
    """
    if forbidden_mask_hw is None:
        return logits

    forbid = (forbidden_mask_hw > 0.5).to(device=logits.device)
    fill = torch.full_like(logits, float(fill_logit))

    if logits.dim() == 3:
        return torch.where(forbid, fill, logits)
    if logits.dim() == 4:
        return torch.where(forbid.unsqueeze(1), fill, logits)

    raise ValueError(f"_mask_logits_on_forbidden expects [B,H,W] or [B,T,H,W], got {tuple(logits.shape)}")

def _timestep_weights(
    T: int,
    device: torch.device,
    dtype: torch.dtype,
    max_time_weight: float = 1.0,
    time_weight_power: float = 1.0,
) -> torch.Tensor:
    tlin = torch.linspace(0.0, 1.0, steps=T, device=device, dtype=dtype)
    return 1.0 + (float(max_time_weight) - 1.0) * (tlin ** float(time_weight_power))

def _tfr_at_step(tfr: _TFR, t: int) -> float:
    if isinstance(tfr, (float, int)):
        return float(tfr)
    if isinstance(tfr, torch.Tensor):
        tfr = tfr.detach().cpu().tolist()
    if isinstance(tfr, np.ndarray):
        tfr = tfr.tolist()
    if isinstance(tfr, (list, tuple)):
        if not tfr:
            return 0.0
        return float(tfr[t] if t < len(tfr) else tfr[-1])
    raise TypeError(f"Unsupported teacher_forcing_ratio type: {type(tfr)}")

def _sample_teacher_forcing_selector(B: int, device: torch.device, tfr_t: float) -> torch.Tensor:
    if float(tfr_t) >= 1.0:
        return torch.ones((B, 1, 1, 1), device=device)
    if float(tfr_t) <= 0.0:
        return torch.zeros((B, 1, 1, 1), device=device)
    return (torch.rand((B,), device=device) < float(tfr_t)).float().view(B, 1, 1, 1)

def _mix_with_teacher_forcing_selector(gt_frame: torch.Tensor, pred_frame: torch.Tensor, use_gt: torch.Tensor) -> torch.Tensor:
    return use_gt * gt_frame + (1.0 - use_gt) * pred_frame

def _normalize_stage_mode(stage_mode: str) -> str:
    s = str(stage_mode).lower().strip()
    if s in ("a", "stage_a", "stagea", "teacher_forced", "tf"):
        return "stage_a"
    if s in ("b", "stage_b", "stageb", "scheduled_sampling", "ss", "ar", "autoregressive"):
        return "stage_b"
    raise ValueError(f"Unknown stage_mode='{stage_mode}'")

def _normalize_rollout_mode(rollout_mode: str) -> str:
    s = str(rollout_mode).lower().strip()
    if s in ("teacher_forced", "teacher-forcing", "tf"):
        return "teacher_forced"
    if s in ("scheduled_sampling", "scheduled-sampling", "ss"):
        return "scheduled_sampling"
    if s in ("free_run", "freerun", "ar", "autoregressive"):
        return "free_run"
    raise ValueError(
        f"Unknown rollout_mode='{rollout_mode}'. "
        "Use teacher_forced, scheduled_sampling, or free_run."
    )

def _resolve_train_rollout_mode(stage_mode: str, rollout_mode: Optional[str]) -> str:
    if rollout_mode is not None:
        return _normalize_rollout_mode(rollout_mode)
    return "teacher_forced" if _normalize_stage_mode(stage_mode) == "stage_a" else "scheduled_sampling"

def _resolve_eval_rollout_mode(stage_mode: str, eval_rollout_mode: Optional[str], rollout_mode: Optional[str]) -> str:
    if eval_rollout_mode is not None:
        return _normalize_rollout_mode(eval_rollout_mode)
    if rollout_mode is not None:
        return _normalize_rollout_mode(rollout_mode)
    return "teacher_forced" if _normalize_stage_mode(stage_mode) == "stage_a" else "free_run"


# =========================================================
# ACCUMULATION / FEEDBACK
# =========================================================

def _accumulate(prev_prob: torch.Tensor, new_prob: torch.Tensor, mode: str) -> torch.Tensor:
    mode = str(mode).lower().strip()
    if mode == "max":
        return torch.maximum(prev_prob, new_prob)
    if mode in ("soft_or", "softor"):
        return 1.0 - (1.0 - prev_prob) * (1.0 - new_prob)
    raise ValueError(f"Unknown accum_mode='{mode}'")

def _prob_to_mask_frame(prob_hw: torch.Tensor, mode: str, threshold: float) -> torch.Tensor:
    mode = str(mode).lower().strip()
    if mode == "prob":
        return prob_hw.unsqueeze(1)
    if mode == "binary":
        return (prob_hw >= float(threshold)).float().unsqueeze(1)
    raise ValueError(f"out_mask_mode must be 'prob' or 'binary', got {mode}")

def _logit_from_prob(p: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    p = p.clamp(eps, 1.0 - eps)
    return torch.log(p) - torch.log1p(1.0 - p)

def apply_prob_feedback_transform(
    prob_hw: torch.Tensor,
    temp: float = 1.0,
    low_cutoff: float = 0.0,
    power: float = DEFAULT_FEEDBACK_POWER,
    eps: float = 1e-6,
) -> torch.Tensor:
    out = prob_hw.clamp(0.0, 1.0)
    if float(temp) != 1.0:
        out = torch.sigmoid(_logit_from_prob(out, eps=eps) / float(temp))
    if float(power) != 1.0:
        out = out.clamp_min(0.0).pow(float(power))
    if float(low_cutoff) > 0.0:
        out = torch.where(out < float(low_cutoff), torch.zeros_like(out), out)
    return out.clamp(0.0, 1.0)

def _maybe_apply_feedback_transform(
    prob_hw: torch.Tensor,
    *,
    out_mask_mode: str,
    feedback_temp: float,
    feedback_low_cutoff: float,
    feedback_power: float,
) -> torch.Tensor:
    if str(out_mask_mode).lower().strip() != "prob":
        return prob_hw
    if float(feedback_temp) == 1.0 and float(feedback_low_cutoff) <= 0.0 and float(feedback_power) == 1.0:
        return prob_hw
    return apply_prob_feedback_transform(
        prob_hw,
        temp=float(feedback_temp),
        low_cutoff=float(feedback_low_cutoff),
        power=float(feedback_power),
    )


# =========================================================
# MORPHOLOGY
# =========================================================

def _ensure_bchw(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 3:
        return x.unsqueeze(1)
    if x.ndim == 4 and x.shape[1] == 1:
        return x
    raise ValueError(f"Expected [B,H,W] or [B,1,H,W], got shape={tuple(x.shape)}")

def dilate_binary_mask(mask: torch.Tensor, radius: int) -> torch.Tensor:
    if int(radius) <= 0:
        return _ensure_bchw(mask)[:, 0]

    x = _ensure_bchw(mask).float()
    k = 2 * int(radius) + 1
    y = F.max_pool2d(x, kernel_size=k, stride=1, padding=int(radius))
    return y[:, 0]

def _dilate_bool_mask(mask_b1_hw: torch.Tensor, radius: int) -> torch.Tensor:
    r = int(radius)
    if r <= 0:
        return mask_b1_hw > 0.5
    x = (mask_b1_hw > 0.5).float()
    k = 2 * r + 1
    y = F.max_pool2d(x, kernel_size=k, stride=1, padding=r)
    return y > 0.5

def _dilate_float01_mask_per_step(gt_new_exact: torch.Tensor, radii: List[int]) -> torch.Tensor:
    outs = []
    for t in range(int(gt_new_exact.size(1))):
        r = int(radii[t])
        m = gt_new_exact[:, t:t + 1]
        outs.append(_dilate_bool_mask(m, r).float() if r > 0 else (m > 0.5).float())
    return torch.cat(outs, dim=1)

def frontier_from_prev_increment(
    prev_inc_hw: torch.Tensor,
    radius: int = DEFAULT_FRONTIER_RADIUS,
    thr: float = 0.5,
) -> torch.Tensor:
    """
    prev_inc_hw: [B,H,W] previous increment state
    returns: [B,H,W] binary ring outside previous increment:
             Dilate(prev_inc, r) - prev_inc
    """
    prev_inc_bin = (prev_inc_hw >= float(thr)).float().unsqueeze(1)
    dil = _dilate_bool_mask(prev_inc_bin, int(radius)).float()
    frontier = (dil - prev_inc_bin).clamp(0.0, 1.0)
    return frontier[:, 0]

def masked_frontier_from_prev_increment(
    prev_inc_hw: torch.Tensor,
    *,
    radius: int = DEFAULT_FRONTIER_RADIUS,
    thr: float = 0.5,
    forbidden_mask_hw: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    fr = frontier_from_prev_increment(
        prev_inc_hw,
        radius=int(radius),
        thr=float(thr),
    )
    return _mask_state_on_forbidden(fr, forbidden_mask_hw)

def build_prev_increment_candidate_channel(
    prev_increment: torch.Tensor,
    prev_accum: torch.Tensor,
    *,
    fire_threshold: float = DEFAULT_PREVINC_CANDIDATE_FIRE_THRESHOLD,
    candidate_radius: int = DEFAULT_PREVINC_CANDIDATE_RADIUS,
    ring1_weight: float = DEFAULT_PREVINC_CANDIDATE_RING1_WEIGHT,
    ring2_weight: float = DEFAULT_PREVINC_CANDIDATE_RING2_WEIGHT,
    ring3_weight: float = DEFAULT_PREVINC_CANDIDATE_RING3_WEIGHT,
) -> torch.Tensor:
    """
    Build a weighted candidate-next channel from the previous increment.

    Returns [B,H,W] with weighted unburned rings around the previous increment.
    The default is ring1=1.0, ring2=0.5, ring3=0.25.
    """
    g_prev = (_ensure_bchw(prev_increment)[:, 0] > float(fire_threshold)).float()
    a_prev = (_ensure_bchw(prev_accum)[:, 0] > float(fire_threshold)).float()

    radius = max(1, int(candidate_radius))
    not_burned = (a_prev <= 0.0).float()
    d1 = dilate_binary_mask(g_prev, radius=1)
    ring1 = (d1 > 0.0).float() * not_burned

    candidate = float(ring1_weight) * ring1

    if radius >= 2 and float(ring2_weight) != 0.0:
        d2 = dilate_binary_mask(g_prev, radius=2)
        ring2 = ((d2 > 0.0).float() - (d1 > 0.0).float()).clamp(min=0.0) * not_burned
        candidate = candidate + float(ring2_weight) * ring2

    if radius >= 3 and float(ring3_weight) != 0.0:
        d_prev = dilate_binary_mask(g_prev, radius=2)
        d3 = dilate_binary_mask(g_prev, radius=3)
        ring3 = ((d3 > 0.0).float() - (d_prev > 0.0).float()).clamp(min=0.0) * not_burned
        candidate = candidate + float(ring3_weight) * ring3

    return candidate.clamp(0.0, 1.0)

def prev_increment_decoder_channel(
    prev_increment: torch.Tensor,
    prev_accum: torch.Tensor,
    *,
    mode: str = DEFAULT_PREV_INCREMENT_CHANNEL_MODE,
    fire_threshold: float = DEFAULT_PREVINC_CANDIDATE_FIRE_THRESHOLD,
    candidate_radius: int = DEFAULT_PREVINC_CANDIDATE_RADIUS,
    ring1_weight: float = DEFAULT_PREVINC_CANDIDATE_RING1_WEIGHT,
    ring2_weight: float = DEFAULT_PREVINC_CANDIDATE_RING2_WEIGHT,
    ring3_weight: float = DEFAULT_PREVINC_CANDIDATE_RING3_WEIGHT,
    forbidden_mask_hw: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    mode_norm = str(mode).lower().strip()
    if mode_norm == "raw":
        ch = _ensure_bchw(prev_increment)[:, 0].float().clamp(0.0, 1.0)
    elif mode_norm == "candidate":
        ch = build_prev_increment_candidate_channel(
            prev_increment=prev_increment,
            prev_accum=prev_accum,
            fire_threshold=float(fire_threshold),
            candidate_radius=int(candidate_radius),
            ring1_weight=float(ring1_weight),
            ring2_weight=float(ring2_weight),
            ring3_weight=float(ring3_weight),
        )
    else:
        raise ValueError(f"prev_increment_channel_mode must be 'raw' or 'candidate', got {mode!r}")
    return _mask_state_on_forbidden(ch, forbidden_mask_hw)


# =========================================================
# FEATURE ABLATION DIAGNOSTICS
# =========================================================

__all__ = [
    "infer_water_channel_from_feature_names",
    "water_mask_from_encoder_onehot",
    "_mask_state_on_forbidden",
    "_mask_logits_on_forbidden",
    "_timestep_weights",
    "_tfr_at_step",
    "_sample_teacher_forcing_selector",
    "_mix_with_teacher_forcing_selector",
    "_normalize_stage_mode",
    "_normalize_rollout_mode",
    "_resolve_train_rollout_mode",
    "_resolve_eval_rollout_mode",
    "_accumulate",
    "_prob_to_mask_frame",
    "_logit_from_prob",
    "apply_prob_feedback_transform",
    "_maybe_apply_feedback_transform",
    "_ensure_bchw",
    "dilate_binary_mask",
    "_dilate_bool_mask",
    "_dilate_float01_mask_per_step",
    "frontier_from_prev_increment",
    "masked_frontier_from_prev_increment",
    "build_prev_increment_candidate_channel",
    "prev_increment_decoder_channel",
]
