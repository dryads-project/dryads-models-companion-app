from __future__ import annotations

from .constants import *
from .io_utils import *
from .masks import *
from .targets import *

def _bce_posweight_time_raw(logits, targets, time_w, *, pos_weight: float):
    pw = torch.tensor(float(pos_weight), device=logits.device, dtype=logits.dtype)
    raw = F.binary_cross_entropy_with_logits(logits, targets.float(), reduction="none", pos_weight=pw)
    w = time_w.view(1, -1, 1, 1)
    return (w * raw).mean() / w.mean().clamp_min(1e-8)

def _focal_bce_with_logits_time_raw(logits, targets, time_w, *, gamma: float, alpha_pos: float, alpha_neg: float, eps: float = 1e-6):
    targets = targets.float()
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p = torch.sigmoid(logits)
    p_t = (targets * p + (1.0 - targets) * (1.0 - p)).clamp(eps, 1.0 - eps)
    focal = (1.0 - p_t) ** float(gamma)
    alpha_t = targets * float(alpha_pos) + (1.0 - targets) * float(alpha_neg)
    raw = alpha_t * focal * bce
    w = time_w.view(1, -1, 1, 1)
    return (w * raw).mean() / w.mean().clamp_min(1e-8)

def _tversky_loss_time_nonempty_per_step(probs, targets, time_w, *, alpha_list, beta_list, eps: float = 1e-6):
    targets = targets.float()
    B, T, _, _ = targets.shape
    total = probs.new_tensor(0.0)
    wsum = probs.new_tensor(0.0)

    for t in range(T):
        y = targets[:, t].reshape(B, -1)
        p = probs[:, t].reshape(B, -1)
        keep = y.sum(dim=-1) > 0
        if not torch.any(keep):
            continue

        yk = y[keep]
        pk = p[keep]
        a = float(alpha_list[t])
        b = float(beta_list[t])

        tp = (pk * yk).sum(dim=-1)
        fp = (pk * (1.0 - yk)).sum(dim=-1)
        fn = ((1.0 - pk) * yk).sum(dim=-1)

        ti = (tp + eps) / (tp + a * fp + b * fn + eps)
        total = total + float(time_w[t].item()) * (1.0 - ti).mean()
        wsum = wsum + float(time_w[t].item())

    return total / wsum.clamp_min(1e-8)

def _probs_for_tversky(
    probs: torch.Tensor,
    *,
    mode: str,
    threshold: float,
    tau: float,
) -> torch.Tensor:
    mode = str(mode or DEFAULT_TVERSKY_PROB_MODE).lower().strip()
    if mode == "raw":
        return probs
    if mode == "threshold":
        tau = max(float(tau), 1e-6)
        return torch.sigmoid((probs - float(threshold)) / tau)
    raise ValueError(f"Unknown tversky_prob_mode='{mode}'. Expected 'raw' or 'threshold'.")

def _soft_active_count_from_logits(
    logits_new: torch.Tensor,
    *,
    threshold: float,
    tau: float,
    mode: str = DEFAULT_COUNT_SOFT_MODE,
    power: float = DEFAULT_COUNT_SOFT_POWER,
    eps: float = 1e-8,
) -> torch.Tensor:
    p = torch.sigmoid(logits_new)
    mode = str(mode).lower().strip()

    if mode == "hinge":
        x = (p - float(threshold)) / max(1.0 - float(threshold), eps)
        x = x.clamp(0.0, 1.0)
        return x.pow(float(power)) if float(power) != 1.0 else x
    if mode in ("calibrated_sigmoid", "sigmoid"):
        tau = max(1e-6, float(tau))
        z = torch.sigmoid((p - float(threshold)) / tau)
        z0 = torch.sigmoid(torch.tensor((-float(threshold)) / tau, device=logits_new.device, dtype=logits_new.dtype))
        z = ((z - z0) / (1.0 - z0).clamp_min(eps)).clamp(0.0, 1.0)
        return z.pow(float(power)) if float(power) != 1.0 else z
    raise ValueError(f"Unknown count_soft_mode='{mode}'")

def _count_band_loss_per_step(pred_count_bt, gt_count_bt, time_w, *, tol_under_list, tol_over_list, under_weight_list, over_weight_list, eps: float = 1e-8):
    total = pred_count_bt.new_tensor(0.0)
    wsum = pred_count_bt.new_tensor(0.0)
    _, T = pred_count_bt.shape

    for t in range(T):
        gt_t = gt_count_bt[:, t]
        keep = gt_t > 0
        if not torch.any(keep):
            continue
        gt_k = gt_t[keep].float()
        pr_k = pred_count_bt[:, t][keep].float()

        low = (1.0 - max(0.0, float(tol_under_list[t]))) * gt_k
        high = (1.0 + max(0.0, float(tol_over_list[t]))) * gt_k

        under_rel = F.relu(low - pr_k) / gt_k.clamp_min(1.0)
        over_rel = F.relu(pr_k - high) / high.clamp_min(1.0)
        over_pen = over_rel + over_rel.pow(2.0)

        loss_b = max(0.0, float(under_weight_list[t])) * under_rel + max(0.0, float(over_weight_list[t])) * over_pen
        total = total + float(time_w[t].item()) * loss_b.mean()
        wsum = wsum + float(time_w[t].item())

    return total / wsum.clamp_min(eps)

def _prob_mass_over_cap_loss_per_step(pred_mass_bt, gt_count_bt, time_w, *, over_ratio: float, over_power: float, eps: float = 1e-8):
    total = pred_mass_bt.new_tensor(0.0)
    wsum = pred_mass_bt.new_tensor(0.0)
    _, T = pred_mass_bt.shape
    over_ratio = max(1.0, float(over_ratio))
    over_power = max(1.0, float(over_power))

    for t in range(T):
        gt_t = gt_count_bt[:, t]
        keep = gt_t > 0
        if not torch.any(keep):
            continue
        gt_k = gt_t[keep].float()
        pr_k = pred_mass_bt[:, t][keep].float()
        cap = over_ratio * gt_k.clamp_min(1.0)
        over_rel = (F.relu(pr_k - cap) / cap).pow(over_power)
        total = total + float(time_w[t].item()) * over_rel.mean()
        wsum = wsum + float(time_w[t].item())

    return total / wsum.clamp_min(eps)

def _growth_floor_loss_per_step(pred_count_bt, gt_count_bt, time_w, *, growth_floor_ratio: float, growth_cap_ratio: float, eps: float = 1e-8):
    total = pred_count_bt.new_tensor(0.0)
    wsum = pred_count_bt.new_tensor(0.0)
    _, T = pred_count_bt.shape

    for t in range(T):
        gt_t = gt_count_bt[:, t]
        keep = gt_t > 0
        if not torch.any(keep):
            continue
        gt_k = gt_t[keep].float()
        pr_k = pred_count_bt[:, t][keep].float()

        low = float(growth_floor_ratio) * gt_k
        high = float(growth_cap_ratio) * gt_k
        under_rel = F.relu(low - pr_k) / gt_k.clamp_min(1.0)
        over_rel = F.relu(pr_k - high) / high.clamp_min(1.0)

        loss_b = under_rel + 0.25 * (over_rel + over_rel.pow(2.0))
        total = total + float(time_w[t].item()) * loss_b.mean()
        wsum = wsum + float(time_w[t].item())

    return total / wsum.clamp_min(eps)

def _presence_loss_per_step(pred_count_bt, gt_count_bt, time_w, *, presence_min_count: float, eps: float = 1e-8):
    total = pred_count_bt.new_tensor(0.0)
    wsum = pred_count_bt.new_tensor(0.0)
    _, T = pred_count_bt.shape
    need = max(float(presence_min_count), 1e-6)

    for t in range(T):
        gt_t = gt_count_bt[:, t]
        keep = gt_t > 0
        if not torch.any(keep):
            continue
        pr_k = pred_count_bt[:, t][keep].float()
        deficit_rel = F.relu(need - pr_k) / need
        total = total + float(time_w[t].item()) * deficit_rel.mean()
        wsum = wsum + float(time_w[t].item())

    return total / wsum.clamp_min(eps)

def _gt_pos_mass_floor_loss_per_step(pred_mass_on_gt_bt, gt_count_bt, time_w, *, ratio: float, eps: float = 1e-8):
    total = pred_mass_on_gt_bt.new_tensor(0.0)
    wsum = pred_mass_on_gt_bt.new_tensor(0.0)
    _, T = pred_mass_on_gt_bt.shape
    ratio = max(0.0, float(ratio))

    for t in range(T):
        gt_t = gt_count_bt[:, t]
        keep = gt_t > 0
        if not torch.any(keep):
            continue
        gt_k = gt_t[keep].float()
        pr_k = pred_mass_on_gt_bt[:, t][keep].float()
        need = (ratio * gt_k).clamp_min(1e-6)
        deficit_rel = F.relu(need - pr_k) / need
        total = total + float(time_w[t].item()) * deficit_rel.mean()
        wsum = wsum + float(time_w[t].item())

    return total / wsum.clamp_min(eps)

def _far_fp_only_penalty_per_step(
    probs_new,
    prev_acc_gt,
    gt_new_exact,
    time_w,
    *,
    far_weight_list,
    radius_list,
    power_list,
    fp_ramp_ratio_thr_list,
    fp_ramp_k_list,
    eps: float = 1e-8,
):
    total = probs_new.new_tensor(0.0)
    wsum = probs_new.new_tensor(0.0)
    _, T, _, _ = probs_new.shape

    for t in range(T):
        w_step = float(far_weight_list[t])
        if w_step <= 0.0:
            continue

        prev_bin = (prev_acc_gt[:, t:t + 1] > 0.5).float()
        allowed = _dilate_bool_mask(prev_bin, radius=int(radius_list[t]))[:, 0]
        outside = (~allowed).float() * (1.0 - gt_new_exact[:, t].float())

        p = probs_new[:, t].clamp(0.0, 1.0)
        pw = float(power_list[t])
        if pw != 1.0:
            p = p ** pw

        raw = (p * outside).mean(dim=(1, 2))

        thr = float(fp_ramp_ratio_thr_list[t])
        if thr > 0.0:
            gt_cnt = gt_new_exact[:, t].sum(dim=(1, 2)).clamp_min(1.0)
            pred_cnt = probs_new[:, t].sum(dim=(1, 2))
            ratio = pred_cnt / gt_cnt
            k = float(fp_ramp_k_list[t])
            raw = raw * (1.0 + k * F.relu(ratio - thr) / max(thr, 1e-6))

        total = total + float(time_w[t].item()) * w_step * raw.mean()
        wsum = wsum + float(time_w[t].item()) * w_step

    return total / wsum.clamp_min(eps)


def _fn_threshold_push_loss_per_step(
    probs_new,
    gt_new_exact,
    time_w,
    *,
    target_level: float,
    power: float,
    eps: float = 1e-8,
):
    gt_new_exact = gt_new_exact.float()
    B, T, _, _ = gt_new_exact.shape
    total = probs_new.new_tensor(0.0)
    wsum = probs_new.new_tensor(0.0)
    target_level = float(target_level)
    power = float(power)

    for t in range(T):
        g = gt_new_exact[:, t].reshape(B, -1)
        p = probs_new[:, t].reshape(B, -1)
        pos_count = g.sum(dim=-1)

        deficit = g * F.relu(target_level - p).pow(power)
        per_sample = torch.where(
            pos_count > 0,
            deficit.sum(dim=-1) / pos_count.clamp_min(1.0),
            torch.zeros_like(pos_count),
        )

        total = total + float(time_w[t].item()) * per_sample.mean()
        wsum = wsum + float(time_w[t].item())

    return total / wsum.clamp_min(eps)


# =========================================================
# MAIN LOSS
# =========================================================

def compute_increment_and_aux_losses(
    logits_new: torch.Tensor,
    targets_mask: torch.Tensor,
    seed_mask: torch.Tensor,
    *,
    focal_weight: float = DEFAULT_FOCAL_WEIGHT,
    tversky_weight: float = DEFAULT_TVERSKY_WEIGHT,
    focal_gamma: float = DEFAULT_FOCAL_GAMMA,
    alpha_pos: float = DEFAULT_ALPHA_POS,
    alpha_neg: float = DEFAULT_ALPHA_NEG,
    tversky_alpha: SeqNum = DEFAULT_TVERSKY_ALPHA,
    tversky_beta: SeqNum = DEFAULT_TVERSKY_BETA,
    tversky_prob_mode: str = DEFAULT_TVERSKY_PROB_MODE,
    tversky_threshold_tau: float = DEFAULT_TVERSKY_THRESHOLD_TAU,
    exact_bce_weight: float = DEFAULT_EXACT_BCE_WEIGHT,
    exact_bce_pos_weight: float = DEFAULT_EXACT_BCE_POS_WEIGHT,
    use_time_weighted_loss: bool = True,
    max_time_weight: float = 1.0,
    time_weight_power: float = 1.0,
    seg_dilate_weight: float = DEFAULT_SEG_DILATE_WEIGHT,
    mass_loss_weight: float = DEFAULT_MASS_LOSS_WEIGHT,
    mass_tol_under: SeqNum = DEFAULT_MASS_TOL_UNDER,
    mass_tol_over: SeqNum = DEFAULT_MASS_TOL_OVER,
    mass_under_weight: SeqNum = DEFAULT_MASS_UNDER_WEIGHT,
    mass_over_weight: SeqNum = DEFAULT_MASS_OVER_WEIGHT,
    growth_floor_weight: float = DEFAULT_GROWTH_FLOOR_WEIGHT,
    growth_floor_ratio: float = DEFAULT_GROWTH_FLOOR_RATIO,
    growth_cap_ratio: float = DEFAULT_GROWTH_CAP_RATIO,
    threshold_count_tau: float = DEFAULT_THRESHOLD_COUNT_TAU,
    presence_loss_weight: float = DEFAULT_PRESENCE_LOSS_WEIGHT,
    presence_min_count: float = DEFAULT_PRESENCE_MIN_COUNT,
    gt_pos_mass_weight: float = DEFAULT_GT_POS_MASS_WEIGHT,
    gt_pos_mass_ratio: float = DEFAULT_GT_POS_MASS_RATIO,
    far_weight: SeqNum = DEFAULT_FAR_WEIGHT,
    far_radius: SeqNum = DEFAULT_FAR_RADIUS,
    far_power: SeqNum = DEFAULT_FAR_POWER,
    inc_dilate_radius: SeqNum = DEFAULT_INC_DILATE_RADIUS,
    fp_ramp_ratio_thr: SeqNum = DEFAULT_FP_RAMP_RATIO_THR,
    fp_ramp_k: SeqNum = DEFAULT_FP_RAMP_K,
    mask_threshold: float = 0.5,
    count_soft_mode: str = DEFAULT_COUNT_SOFT_MODE,
    count_soft_power: float = DEFAULT_COUNT_SOFT_POWER,
    prob_mass_over_weight: float = DEFAULT_PROB_MASS_OVER_WEIGHT,
    prob_mass_over_ratio: float = DEFAULT_PROB_MASS_OVER_RATIO,
    prob_mass_over_power: float = DEFAULT_PROB_MASS_OVER_POWER,
    fn_push_weight: float = DEFAULT_FN_PUSH_WEIGHT,
    fn_push_margin: float = DEFAULT_FN_PUSH_MARGIN,
    fn_push_power: float = DEFAULT_FN_PUSH_POWER,
    eps: float = 1e-6,
) -> Dict[str, torch.Tensor]:
    if logits_new.shape != targets_mask.shape:
        raise ValueError(f"logits_new {tuple(logits_new.shape)} != targets_mask {tuple(targets_mask.shape)}")

    targets_mask = targets_mask.float()
    seed_mask = seed_mask.float()
    _, T, _, _ = targets_mask.shape

    time_w = (
        _timestep_weights(T, logits_new.device, logits_new.dtype, max_time_weight, time_weight_power)
        if bool(use_time_weighted_loss)
        else torch.ones((T,), device=logits_new.device, dtype=logits_new.dtype)
    )

    gt_new_exact = build_gt_new(targets_mask, seed_mask)
    probs_new = torch.sigmoid(logits_new)
    probs_for_tversky = _probs_for_tversky(
        probs_new,
        mode=str(tversky_prob_mode),
        threshold=float(mask_threshold),
        tau=float(tversky_threshold_tau),
    )
    gt_count_bt = gt_new_exact.sum(dim=(2, 3))

    dil_r = _expand_per_t(inc_dilate_radius, T, cast=int, name="inc_dilate_radius")
    gt_new_dilated = _dilate_float01_mask_per_step(gt_new_exact, dil_r)

    a_list = _expand_per_t(tversky_alpha, T, cast=float, name="tversky_alpha")
    b_list = _expand_per_t(tversky_beta, T, cast=float, name="tversky_beta")

    exact_bce = _bce_posweight_time_raw(logits_new, gt_new_exact, time_w, pos_weight=float(exact_bce_pos_weight))
    exact_focal = _focal_bce_with_logits_time_raw(logits_new, gt_new_exact, time_w, gamma=float(focal_gamma), alpha_pos=float(alpha_pos), alpha_neg=float(alpha_neg), eps=eps)
    exact_tv = _tversky_loss_time_nonempty_per_step(probs_for_tversky, gt_new_exact, time_w, alpha_list=a_list, beta_list=b_list, eps=eps)

    dil_focal = _focal_bce_with_logits_time_raw(logits_new, gt_new_dilated, time_w, gamma=float(focal_gamma), alpha_pos=float(alpha_pos), alpha_neg=float(alpha_neg), eps=eps)
    dil_tv = _tversky_loss_time_nonempty_per_step(probs_for_tversky, gt_new_dilated, time_w, alpha_list=a_list, beta_list=b_list, eps=eps)

    where_exact_bce_raw = float(exact_bce_weight) * exact_bce
    where_focal_raw = float(focal_weight) * exact_focal
    where_tversky_raw = float(tversky_weight) * exact_tv
    where_seg_dilate_focal_raw = float(seg_dilate_weight) * float(focal_weight) * dil_focal
    where_seg_dilate_tversky_raw = float(seg_dilate_weight) * float(tversky_weight) * dil_tv
    where_seg_dilate_raw = where_seg_dilate_focal_raw + where_seg_dilate_tversky_raw

    where_raw = (
        where_exact_bce_raw
        + where_focal_raw
        + where_tversky_raw
        + where_seg_dilate_raw
    )

    soft_count_bt = _soft_active_count_from_logits(
        logits_new,
        threshold=float(mask_threshold),
        tau=float(threshold_count_tau),
        mode=str(count_soft_mode),
        power=float(count_soft_power),
    ).sum(dim=(2, 3))

    prob_mass_bt = probs_new.sum(dim=(2, 3))
    pred_mass_on_gt_bt = (probs_new * gt_new_exact).sum(dim=(2, 3))

    mtu = _expand_per_t(mass_tol_under, T, cast=float, name="mass_tol_under")
    mto = _expand_per_t(mass_tol_over, T, cast=float, name="mass_tol_over")
    muw = _expand_per_t(mass_under_weight, T, cast=float, name="mass_under_weight")
    mow = _expand_per_t(mass_over_weight, T, cast=float, name="mass_over_weight")

    count_base = _count_band_loss_per_step(
        soft_count_bt, gt_count_bt, time_w,
        tol_under_list=mtu, tol_over_list=mto,
        under_weight_list=muw, over_weight_list=mow, eps=eps
    )

    probmass_over_base = _prob_mass_over_cap_loss_per_step(
        prob_mass_bt, gt_count_bt, time_w,
        over_ratio=float(prob_mass_over_ratio),
        over_power=float(prob_mass_over_power),
        eps=eps
    )

    mass_count_raw = float(mass_loss_weight) * count_base
    prob_mass_over_raw = float(prob_mass_over_weight) * probmass_over_base
    count_raw = mass_count_raw + prob_mass_over_raw

    growth_floor_base = _growth_floor_loss_per_step(
        soft_count_bt, gt_count_bt, time_w,
        growth_floor_ratio=float(growth_floor_ratio),
        growth_cap_ratio=float(growth_cap_ratio), eps=eps
    )

    presence_base = _presence_loss_per_step(
        soft_count_bt, gt_count_bt, time_w,
        presence_min_count=float(presence_min_count), eps=eps
    )

    gt_pos_mass_base = _gt_pos_mass_floor_loss_per_step(
        pred_mass_on_gt_bt, gt_count_bt, time_w,
        ratio=float(gt_pos_mass_ratio), eps=eps
    )

    anti_zero_raw = (
        float(growth_floor_weight) * growth_floor_base
        + float(presence_loss_weight) * presence_base
        + float(gt_pos_mass_weight) * gt_pos_mass_base
    )

    far_raw = logits_new.new_tensor(0.0)
    fw_list = _expand_per_t(far_weight, T, cast=float, name="far_weight")
    if any(w > 0.0 for w in fw_list):
        prev_acc_gt = _prev_acc_from_seed_and_targets(targets_mask, seed_mask)
        far_raw = _far_fp_only_penalty_per_step(
            probs_new=probs_new,
            prev_acc_gt=prev_acc_gt,
            gt_new_exact=gt_new_exact,
            time_w=time_w,
            far_weight_list=fw_list,
            radius_list=_expand_per_t(far_radius, T, cast=int, name="far_radius"),
            power_list=_expand_per_t(far_power, T, cast=float, name="far_power"),
            fp_ramp_ratio_thr_list=_expand_per_t(fp_ramp_ratio_thr, T, cast=float, name="fp_ramp_ratio_thr"),
            fp_ramp_k_list=_expand_per_t(fp_ramp_k, T, cast=float, name="fp_ramp_k"),
            eps=eps,
        )

    fn_push_base = _fn_threshold_push_loss_per_step(
        probs_new=probs_new,
        gt_new_exact=gt_new_exact,
        time_w=time_w,
        target_level=float(mask_threshold) + float(fn_push_margin),
        power=float(fn_push_power),
        eps=eps,
    )
    fn_push_raw = float(fn_push_weight) * fn_push_base

    total_raw = where_raw + count_raw + anti_zero_raw + far_raw + fn_push_raw

    return {
        "total_raw": total_raw,
        "where_raw": where_raw,
        "where_exact_bce_raw": where_exact_bce_raw,
        "where_focal_raw": where_focal_raw,
        "where_tversky_raw": where_tversky_raw,
        "where_seg_dilate_raw": where_seg_dilate_raw,
        "where_seg_dilate_focal_raw": where_seg_dilate_focal_raw,
        "where_seg_dilate_tversky_raw": where_seg_dilate_tversky_raw,
        "where_exact_bce_base": exact_bce,
        "where_focal_base": exact_focal,
        "where_tversky_base": exact_tv,
        "where_seg_dilate_focal_base": dil_focal,
        "where_seg_dilate_tversky_base": dil_tv,
        "count_raw": count_raw,
        "mass_count_raw": mass_count_raw,
        "prob_mass_over_raw": prob_mass_over_raw,
        "anti_zero_raw": anti_zero_raw,
        "far_raw": far_raw,
        "fn_push_base": fn_push_base,
        "fn_push_raw": fn_push_raw,
        "count_base": count_base,
        "probmass_over_base": probmass_over_base,
        "growth_floor_base": growth_floor_base,
        "presence_base": presence_base,
        "gt_pos_mass_base": gt_pos_mass_base,
    }


# =========================================================
# REFERENCE LOSSES
# =========================================================

def make_reference_increment_logits(targets_mask: torch.Tensor, seed_mask: torch.Tensor, *, mode: str, pos_logit: float = 8.0, neg_logit: float = -8.0) -> torch.Tensor:
    gt_new_exact = build_gt_new(targets_mask, seed_mask)
    mode = str(mode).lower().strip()
    if mode == "zero":
        return torch.full_like(gt_new_exact, float(neg_logit))
    if mode == "full":
        return torch.full_like(gt_new_exact, float(pos_logit))
    if mode == "perfect":
        pos = torch.full_like(gt_new_exact, float(pos_logit))
        neg = torch.full_like(gt_new_exact, float(neg_logit))
        return torch.where(gt_new_exact > 0.5, pos, neg)
    raise ValueError(f"Unknown reference mode '{mode}'")

def compute_reference_loss_dicts(targets_mask: torch.Tensor, seed_mask: torch.Tensor, *, pos_logit: float = 8.0, neg_logit: float = -8.0, **loss_kwargs):
    out = {}
    for mode in ("zero", "full", "perfect"):
        ref_logits = make_reference_increment_logits(targets_mask, seed_mask, mode=mode, pos_logit=pos_logit, neg_logit=neg_logit)
        out[mode] = compute_increment_and_aux_losses(ref_logits, targets_mask, seed_mask, **loss_kwargs)
    return out


# =========================================================
# METRICS
# =========================================================

__all__ = [
    "_bce_posweight_time_raw",
    "_focal_bce_with_logits_time_raw",
    "_tversky_loss_time_nonempty_per_step",
    "_probs_for_tversky",
    "_soft_active_count_from_logits",
    "_count_band_loss_per_step",
    "_prob_mass_over_cap_loss_per_step",
    "_growth_floor_loss_per_step",
    "_presence_loss_per_step",
    "_gt_pos_mass_floor_loss_per_step",
    "_far_fp_only_penalty_per_step",
    "_fn_threshold_push_loss_per_step",
    "compute_increment_and_aux_losses",
    "make_reference_increment_logits",
    "compute_reference_loss_dicts",
]
