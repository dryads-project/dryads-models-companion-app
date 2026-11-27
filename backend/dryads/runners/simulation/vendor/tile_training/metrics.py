from __future__ import annotations

from .constants import *
from .io_utils import *
from .masks import *
from .targets import *
from .losses import _soft_active_count_from_logits

def _confusion_bt(pred_bt_hw: torch.Tensor, gt_bt_hw: torch.Tensor):
    pred = pred_bt_hw.float()
    gt = gt_bt_hw.float()
    tp = (pred * gt).sum(dim=(2, 3))
    fp = (pred * (1.0 - gt)).sum(dim=(2, 3))
    fn = ((1.0 - pred) * gt).sum(dim=(2, 3))
    tn = ((1.0 - pred) * (1.0 - gt)).sum(dim=(2, 3))
    return tp, fp, fn, tn

def _prec_rec_iou(tp: torch.Tensor, fp: torch.Tensor, fn: torch.Tensor, eps: float = 1e-8):
    prec = tp / (tp + fp + eps)
    rec = tp / (tp + fn + eps)
    iou = tp / (tp + fp + fn + eps)
    return prec, rec, iou

def _accumulated_mask_probs_from_logits(logits_new: torch.Tensor, seed_mask: torch.Tensor, accum_mode: str = "max") -> torch.Tensor:
    prev = seed_mask.float().clamp(0.0, 1.0)
    outs = []
    for t in range(int(logits_new.size(1))):
        prev = _accumulate(prev, torch.sigmoid(logits_new[:, t]), mode=accum_mode).clamp(0.0, 1.0)
        outs.append(prev)
    return torch.stack(outs, dim=1)

@torch.no_grad()
def compute_step_metrics(
    logits_new: torch.Tensor,
    target_mask: torch.Tensor,
    seed_hw: torch.Tensor,
    *,
    thr: float = 0.5,
    accum_mode: str = "max",
    threshold_count_tau: float = DEFAULT_THRESHOLD_COUNT_TAU,
    count_soft_mode: str = DEFAULT_COUNT_SOFT_MODE,
    count_soft_power: float = DEFAULT_COUNT_SOFT_POWER,
) -> Dict[str, float]:
    gt_acc = target_mask >= float(thr)
    gt_new = build_gt_new(target_mask, seed_hw)

    pred_new_prob = torch.sigmoid(logits_new).clamp(0.0, 1.0)
    pred_acc_prob = _accumulated_mask_probs_from_logits(logits_new, seed_hw, accum_mode=str(accum_mode))
    pred_acc = pred_acc_prob >= float(thr)

    pred_prev = torch.empty_like(pred_acc)
    pred_prev[:, 0] = seed_hw >= float(thr)
    if pred_acc.size(1) > 1:
        pred_prev[:, 1:] = pred_acc[:, :-1]
    pred_new = (pred_acc & ~pred_prev).float()

    tpN, fpN, fnN, tnN = _confusion_bt(pred_new, gt_new)
    pN, rN, iouN = _prec_rec_iou(tpN, fpN, fnN)

    tpA, fpA, fnA, tnA = _confusion_bt(pred_acc.float(), gt_acc.float())
    pA, rA, iouA = _prec_rec_iou(tpA, fpA, fnA)

    out = {
        "inc_tp": tpN.mean().item(),
        "inc_fp": fpN.mean().item(),
        "inc_fn": fnN.mean().item(),
        "inc_tn": tnN.mean().item(),
        "inc_prec": pN.mean().item(),
        "inc_rec": rN.mean().item(),
        "inc_iou": iouN.mean().item(),
        "acc_tp": tpA.mean().item(),
        "acc_fp": fpA.mean().item(),
        "acc_fn": fnA.mean().item(),
        "acc_tn": tnA.mean().item(),
        "acc_prec": pA.mean().item(),
        "acc_rec": rA.mean().item(),
        "acc_iou": iouA.mean().item(),
        "pred_acc_prob_min": pred_acc_prob.min().item(),
        "pred_acc_prob_mean": pred_acc_prob.mean().item(),
        "pred_acc_prob_max": pred_acc_prob.max().item(),
        "pred_new_prob_min": pred_new_prob.min().item(),
        "pred_new_prob_mean": pred_new_prob.mean().item(),
        "pred_new_prob_max": pred_new_prob.max().item(),
    }

    gt_cnt_bt = gt_new.sum(dim=(2, 3))
    pr_cnt_bt = pred_new.sum(dim=(2, 3))
    soft_pr_cnt_bt = _soft_active_count_from_logits(
        logits_new,
        threshold=float(thr),
        tau=float(threshold_count_tau),
        mode=str(count_soft_mode),
        power=float(count_soft_power),
    ).sum(dim=(2, 3))

    T = int(gt_new.size(1))
    for t in range(T):
        out[f"inc_fp_t{t}"] = fpN[:, t].mean().item()
        out[f"inc_fn_t{t}"] = fnN[:, t].mean().item()
        out[f"inc_prec_t{t}"] = pN[:, t].mean().item()
        out[f"inc_rec_t{t}"] = rN[:, t].mean().item()
        out[f"inc_iou_t{t}"] = iouN[:, t].mean().item()
        out[f"acc_fp_t{t}"] = fpA[:, t].mean().item()
        out[f"acc_fn_t{t}"] = fnA[:, t].mean().item()

        gt_mean = gt_cnt_bt[:, t].mean().item()
        pr_mean = pr_cnt_bt[:, t].mean().item()
        soft_mean = soft_pr_cnt_bt[:, t].mean().item()

        out[f"gt_new_count_t{t}"] = gt_mean
        out[f"pred_new_count_t{t}"] = pr_mean
        out[f"soft_pred_new_count_t{t}"] = soft_mean
        out[f"pred_over_gt_new_t{t}"] = pr_mean / max(gt_mean, 1e-8)
        out[f"soft_pred_over_gt_new_t{t}"] = soft_mean / max(gt_mean, 1e-8)
        out[f"count_logratio_t{t}"] = abs(np.log((soft_mean + 1.0) / (gt_mean + 1.0)))

    gt_pos = gt_cnt_bt > 0
    pr_zero = pr_cnt_bt == 0
    out["miss_rate_pred_zero_given_gt_pos"] = pr_zero[gt_pos].float().mean().item() if torch.any(gt_pos) else 0.0

    if T >= 2:
        out["new_fp_acc_1_minus_0"] = (fpA[:, 1] - fpA[:, 0]).clamp_min(0.0).mean().item()

    return out


CONFIDENCE_THRESHOLDS = (0.10, 0.20, 0.30, 0.40, 0.50, 0.70, 0.90)
CONFIDENCE_QUANTILES = (("p50", 0.50), ("p90", 0.90), ("p95", 0.95), ("p99", 0.99))


def _confidence_threshold_key(thr: float) -> str:
    return f"prob_frac_ge_{int(round(float(thr) * 100)):03d}"


@torch.no_grad()
def collect_confidence_diagnostics_batch(
    logits_new: torch.Tensor,
    target_mask: torch.Tensor,
    seed_hw: torch.Tensor,
    *,
    thr: float = 0.5,
    accum_mode: str = "max",
) -> Dict[str, Any]:
    probs = torch.sigmoid(logits_new.detach()).float().clamp(0.0, 1.0).cpu()

    pred_acc_prob = _accumulated_mask_probs_from_logits(logits_new.detach(), seed_hw.detach(), accum_mode=str(accum_mode))
    pred_acc = pred_acc_prob >= float(thr)
    pred_prev = torch.empty_like(pred_acc)
    pred_prev[:, 0] = seed_hw.detach() >= float(thr)
    if pred_acc.size(1) > 1:
        pred_prev[:, 1:] = pred_acc[:, :-1]
    pred_new = (pred_acc & ~pred_prev).float()

    gt_new = build_gt_new(target_mask.detach(), seed_hw.detach())
    gt_cnt_bt = gt_new.sum(dim=(2, 3))
    pr_cnt_bt = pred_new.sum(dim=(2, 3))
    keep = gt_cnt_bt > 0
    ratios = (pr_cnt_bt / gt_cnt_bt.clamp_min(1e-8))[keep].float().cpu()

    step_probs: Dict[int, torch.Tensor] = {}
    for t in range(min(2, int(probs.size(1)))):
        step_probs[int(t)] = probs[:, t].reshape(-1)

    return {
        "probs": probs.reshape(-1),
        "step_probs": step_probs,
        "active_ratios": ratios.reshape(-1),
    }


def _cat_or_empty(chunks: List[torch.Tensor]) -> torch.Tensor:
    if not chunks:
        return torch.empty((0,), dtype=torch.float32)
    return torch.cat([c.reshape(-1).float().cpu() for c in chunks], dim=0)


def _quantile(xs: torch.Tensor, q: float) -> float:
    if int(xs.numel()) == 0:
        return 0.0
    return float(torch.quantile(xs.float(), float(q)).item())


def _fraction_ge(xs: torch.Tensor, threshold: float) -> float:
    if int(xs.numel()) == 0:
        return 0.0
    return float((xs >= float(threshold)).float().mean().item())


def finalize_confidence_diagnostics(
    prob_chunks: List[torch.Tensor],
    step_prob_chunks: Dict[int, List[torch.Tensor]],
    active_ratio_chunks: List[torch.Tensor],
) -> Dict[str, float]:
    probs = _cat_or_empty(prob_chunks)
    out: Dict[str, float] = {
        "prob_num_cells": float(probs.numel()),
        "prob_min": float(probs.min().item()) if int(probs.numel()) > 0 else 0.0,
        "prob_mean": float(probs.mean().item()) if int(probs.numel()) > 0 else 0.0,
        "prob_max": float(probs.max().item()) if int(probs.numel()) > 0 else 0.0,
    }
    for name, q in CONFIDENCE_QUANTILES:
        out[f"prob_{name}"] = _quantile(probs, q)
    for thr in CONFIDENCE_THRESHOLDS:
        out[_confidence_threshold_key(thr)] = _fraction_ge(probs, thr)

    for t in range(2):
        step = _cat_or_empty(step_prob_chunks.get(t, []))
        out[f"prob_mean_t{t}"] = float(step.mean().item()) if int(step.numel()) > 0 else 0.0
        out[f"prob_max_t{t}"] = float(step.max().item()) if int(step.numel()) > 0 else 0.0
        out[f"prob_p95_t{t}"] = _quantile(step, 0.95)
        out[f"prob_p99_t{t}"] = _quantile(step, 0.99)
        out[f"frac_ge_040_t{t}"] = _fraction_ge(step, 0.40)
        out[f"frac_ge_050_t{t}"] = _fraction_ge(step, 0.50)

    ratios = _cat_or_empty(active_ratio_chunks)
    out["active_ratio_num_steps"] = float(ratios.numel())
    out["over20"] = _fraction_ge(ratios, 20.0)
    out["over35"] = _fraction_ge(ratios, 35.0)
    out["over50"] = _fraction_ge(ratios, 50.0)
    return out


def _accum_metrics_dict(acc: Dict[str, float], cur: Dict[str, float], w: float):
    for k, v in cur.items():
        acc[k] = acc.get(k, 0.0) + float(v) * float(w)

def _finalize_metrics_dict(acc: Dict[str, float], wsum: float) -> Dict[str, float]:
    wsum = float(max(1e-12, wsum))
    return {k: float(v) / wsum for k, v in acc.items()}


LOSS_DICT_KEYS = [
    "total_raw",
    "where_raw",
    "where_exact_bce_raw",
    "where_focal_raw",
    "where_tversky_raw",
    "where_seg_dilate_raw",
    "where_seg_dilate_focal_raw",
    "where_seg_dilate_tversky_raw",
    "where_exact_bce_base",
    "where_focal_base",
    "where_tversky_base",
    "where_seg_dilate_focal_base",
    "where_seg_dilate_tversky_base",
    "count_raw",
    "mass_count_raw",
    "prob_mass_over_raw",
    "anti_zero_raw",
    "far_raw",
    "fn_push_raw",
    "fn_push_base",
    "count_base",
    "probmass_over_base",
    "growth_floor_base",
    "presence_base",
    "gt_pos_mass_base",
]

def _accum_loss_dict(acc: Dict[str, float], cur: Dict[str, torch.Tensor], w: float = 1.0):
    for k in LOSS_DICT_KEYS:
        if k in cur:
            acc[k] = acc.get(k, 0.0) + float(cur[k].detach().item()) * float(w)

def _finalize_loss_dict(acc: Dict[str, float], wsum: float, prefix: str = "loss_") -> Dict[str, float]:
    wsum = float(max(1e-12, wsum))
    return {f"{prefix}{k}": float(v) / wsum for k, v in acc.items()}


# =========================================================
# MODEL MEMORY / DECODER
# =========================================================

__all__ = [
    "_confusion_bt",
    "_prec_rec_iou",
    "_accumulated_mask_probs_from_logits",
    "compute_step_metrics",
    "collect_confidence_diagnostics_batch",
    "finalize_confidence_diagnostics",
    "_accum_metrics_dict",
    "_finalize_metrics_dict",
    "_accum_loss_dict",
    "_finalize_loss_dict",
]
