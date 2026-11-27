from __future__ import annotations

from .constants import *
from .io_utils import *
from .masks import *
from .ablation import *
from .targets import *
from .losses import *
from .metrics import *
from .rollout import *
from .data import *

def _build_loss_kwargs(
    *,
    focal_weight,
    tversky_weight,
    focal_gamma,
    alpha_pos,
    alpha_neg,
    tversky_alpha,
    tversky_beta,
    tversky_prob_mode,
    tversky_threshold_tau,
    exact_bce_weight,
    exact_bce_pos_weight,
    use_time_weighted_loss,
    max_time_weight,
    time_weight_power,
    seg_dilate_weight,
    mass_loss_weight,
    mass_tol_under,
    mass_tol_over,
    mass_under_weight,
    mass_over_weight,
    growth_floor_weight,
    growth_floor_ratio,
    growth_cap_ratio,
    threshold_count_tau,
    presence_loss_weight,
    presence_min_count,
    gt_pos_mass_weight,
    gt_pos_mass_ratio,
    far_weight,
    far_radius,
    far_power,
    inc_dilate_radius,
    fp_ramp_ratio_thr,
    fp_ramp_k,
    mask_threshold,
    count_soft_mode,
    count_soft_power,
    prob_mass_over_weight,
    prob_mass_over_ratio,
    prob_mass_over_power,
    fn_push_weight,
    fn_push_margin,
    fn_push_power,
):
    return dict(
        focal_weight=focal_weight,
        tversky_weight=tversky_weight,
        focal_gamma=focal_gamma,
        alpha_pos=alpha_pos,
        alpha_neg=alpha_neg,
        tversky_alpha=tversky_alpha,
        tversky_beta=tversky_beta,
        tversky_prob_mode=tversky_prob_mode,
        tversky_threshold_tau=tversky_threshold_tau,
        exact_bce_weight=exact_bce_weight,
        exact_bce_pos_weight=exact_bce_pos_weight,
        use_time_weighted_loss=use_time_weighted_loss,
        max_time_weight=max_time_weight,
        time_weight_power=time_weight_power,
        seg_dilate_weight=seg_dilate_weight,
        mass_loss_weight=mass_loss_weight,
        mass_tol_under=mass_tol_under,
        mass_tol_over=mass_tol_over,
        mass_under_weight=mass_under_weight,
        mass_over_weight=mass_over_weight,
        growth_floor_weight=growth_floor_weight,
        growth_floor_ratio=growth_floor_ratio,
        growth_cap_ratio=growth_cap_ratio,
        threshold_count_tau=threshold_count_tau,
        presence_loss_weight=presence_loss_weight,
        presence_min_count=presence_min_count,
        gt_pos_mass_weight=gt_pos_mass_weight,
        gt_pos_mass_ratio=gt_pos_mass_ratio,
        far_weight=far_weight,
        far_radius=far_radius,
        far_power=far_power,
        inc_dilate_radius=inc_dilate_radius,
        fp_ramp_ratio_thr=fp_ramp_ratio_thr,
        fp_ramp_k=fp_ramp_k,
        mask_threshold=mask_threshold,
        count_soft_mode=count_soft_mode,
        count_soft_power=count_soft_power,
        prob_mass_over_weight=prob_mass_over_weight,
        prob_mass_over_ratio=prob_mass_over_ratio,
        prob_mass_over_power=prob_mass_over_power,
        fn_push_weight=fn_push_weight,
        fn_push_margin=fn_push_margin,
        fn_push_power=fn_push_power,
    )

def _run_loop(
    *,
    model,
    dataloader,
    device,
    is_train: bool,
    optimizer=None,
    scaler: Optional[GradScaler] = None,
    use_amp: bool = True,
    grad_clip_norm: float = 1.0,
    grad_accum_steps: int = 1,
    teacher_forcing_ratio: _TFR = 1.0,
    open_loop_prob: float = 0.0,
    rollout_mode: str,
    encoder_fire_channel_idx: Optional[int] = None,
    decoder_fire_slot: Optional[int] = None,
    feedback_ch: int = 0,
    accum_mode: str = "max",
    out_mask_mode: str = "prob",
    mask_threshold: float = 0.5,
    feedback_detach: bool = False,
    feedback_temp: float = 1.0,
    feedback_low_cutoff: float = 0.0,
    feedback_power: float = DEFAULT_FEEDBACK_POWER,
    decoder_zero_channels: Optional[Union[List[int], Tuple[int, ...], np.ndarray, torch.Tensor]] = None,
    use_frontier_channel: bool = DEFAULT_USE_FRONTIER_CHANNEL,
    frontier_radius: int = DEFAULT_FRONTIER_RADIUS,
    use_prev_increment_channel: bool = DEFAULT_USE_PREV_INCREMENT_CHANNEL,
    prev_increment_channel_mode: str = DEFAULT_PREV_INCREMENT_CHANNEL_MODE,
    previnc_candidate_ring1_weight: float = DEFAULT_PREVINC_CANDIDATE_RING1_WEIGHT,
    previnc_candidate_ring2_weight: float = DEFAULT_PREVINC_CANDIDATE_RING2_WEIGHT,
    previnc_candidate_ring3_weight: float = DEFAULT_PREVINC_CANDIDATE_RING3_WEIGHT,
    previnc_candidate_radius: int = DEFAULT_PREVINC_CANDIDATE_RADIUS,
    previnc_candidate_fire_threshold: float = DEFAULT_PREVINC_CANDIDATE_FIRE_THRESHOLD,
    block_fire_on_water: bool = DEFAULT_BLOCK_FIRE_ON_WATER,
    water_channel_idx: Optional[int] = None,
    water_class_id: int = DEFAULT_WATER_CLASS_ID,
    water_mask_threshold: float = DEFAULT_WATER_MASK_THRESHOLD,
    water_fill_logit: float = DEFAULT_WATER_FILL_LOGIT,
    return_metrics: bool = False,
    return_baselines: bool = False,
    baseline_pos_logit: float = 8.0,
    baseline_neg_logit: float = -8.0,
    debug_rollout_batches: int = 0,
    ablation_cfg: Optional[FeatureAblationConfig] = None,
    ablation_metadata: Optional[Dict[str, Any]] = None,
    encoder_memory_ablation_cfg: Optional[EncoderMemoryAblationConfig] = None,
    loss_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    rollout_mode = _normalize_rollout_mode(rollout_mode)
    loss_kwargs = dict(loss_kwargs or {})

    if encoder_fire_channel_idx is None:
        encoder_fire_channel_idx = _get_dataset_attr_from_loader(dataloader, "encoder_fire_channel_idx", None)
    if decoder_fire_slot is None:
        decoder_fire_slot = _get_dataset_attr_from_loader(dataloader, "decoder_fire_slot", None)

    if encoder_fire_channel_idx is None and int(feedback_ch) == FEEDBACK_CH_AUTO:
        raise ValueError("No fixed encoder_fire_channel_idx available and feedback_ch=AUTO.")
    if decoder_fire_slot is None and int(feedback_ch) == FEEDBACK_CH_AUTO:
        raise ValueError("No fixed decoder_fire_slot available and feedback_ch=AUTO.")

    resolved_water_channel_idx = None
    if bool(block_fire_on_water):
        if water_channel_idx is not None:
            resolved_water_channel_idx = int(water_channel_idx)
        else:
            encoder_feature_names = _get_dataset_attr_from_loader(dataloader, "encoder_feature_names", None)
            resolved_water_channel_idx = infer_water_channel_from_feature_names(
                encoder_feature_names,
                water_class_id=int(water_class_id),
            )
        if resolved_water_channel_idx is None:
            raise ValueError(
                "block_fire_on_water=True but no water landcover one-hot channel could be found. "
                "Pass water_channel_idx explicitly or ensure encoder_feature_names contains landcover_6."
            )

    if is_train:
        model.train()
        grad_accum_steps = max(1, int(grad_accum_steps))
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        else:
            model.zero_grad(set_to_none=True)
    else:
        model.eval()

    use_cuda_amp = bool(use_amp) and (device.type == "cuda")
    amp_ctx = autocast(device_type="cuda", dtype=torch.float16) if use_cuda_amp else nullcontext()
    grad_ctx = nullcontext() if is_train else torch.no_grad()

    loss_acc: Dict[str, float] = {}
    met_acc: Dict[str, float] = {}
    base_zero_acc: Dict[str, float] = {}
    base_full_acc: Dict[str, float] = {}
    base_perf_acc: Dict[str, float] = {}
    n_batches = 0
    met_wsum = 0.0
    base_wsum = 0.0
    conf_prob_chunks: List[torch.Tensor] = []
    conf_step_prob_chunks: Dict[int, List[torch.Tensor]] = {0: [], 1: []}
    conf_active_ratio_chunks: List[torch.Tensor] = []

    with grad_ctx:
        for i, batch in enumerate(dataloader):
            fire_seq, rel_enc, lengths, dec_in, target_mask, rel_dec = batch
            fire_seq = fire_seq.to(device, non_blocking=True)
            rel_enc = rel_enc.to(device, non_blocking=True)
            lengths = lengths.to(device, non_blocking=True)
            dec_in = dec_in.to(device, non_blocking=True)
            target_mask = target_mask.to(device, non_blocking=True)
            rel_dec = rel_dec.to(device, non_blocking=True)

            water_mask_hw = None
            if bool(block_fire_on_water):
                water_mask_hw = water_mask_from_encoder_onehot(
                    fire_seq=fire_seq,
                    lengths=lengths,
                    water_channel_idx=int(resolved_water_channel_idx),
                    thr=float(water_mask_threshold),
                )

            if rollout_mode == "teacher_forced":
                tfr_batch = 1.0
            elif rollout_mode == "free_run":
                tfr_batch = 0.0
            else:
                tfr_batch = teacher_forcing_ratio
                if is_train and float(open_loop_prob) > 0.0 and torch.rand((), device=device) < float(open_loop_prob):
                    tfr_batch = 0.0

            if int(debug_rollout_batches) > 0 and i < int(debug_rollout_batches):
                if rollout_mode == "free_run":
                    ar_fraction = 1.0
                elif rollout_mode == "teacher_forced":
                    ar_fraction = 0.0
                else:
                    try:
                        ar_fraction = 1.0 - float(tfr_batch)
                    except Exception:
                        ar_fraction = 1.0 - float(_tfr_at_step(tfr_batch, 0))
                print(
                    f"[debug-rollout] batch={i} is_train={int(bool(is_train))} "
                    f"rollout_mode={rollout_mode} "
                    f"teacher_forcing_ratio_arg={teacher_forcing_ratio} "
                    f"tfr_batch={tfr_batch} "
                    f"approx_pred_feedback_fraction={ar_fraction:.3f}"
                )

            with amp_ctx:
                logits_new, fb = rollout_autoregressive_increment(
                    model=model,
                    fire_seq=fire_seq,
                    rel_enc=rel_enc,
                    lengths=lengths,
                    dec_in_gt=dec_in,
                    rel_dec=rel_dec,
                    teacher_forcing_ratio=tfr_batch,
                    rollout_mode=rollout_mode,
                    encoder_fire_channel_idx=encoder_fire_channel_idx,
                    decoder_fire_slot=decoder_fire_slot,
                    feedback_ch=int(feedback_ch),
                    out_mask_mode=str(out_mask_mode),
                    mask_threshold=float(mask_threshold),
                    accum_mode=str(accum_mode),
                    feedback_detach=bool(feedback_detach),
                    feedback_temp=float(feedback_temp),
                    feedback_low_cutoff=float(feedback_low_cutoff),
                    feedback_power=float(feedback_power),
                    target_mask=target_mask,
                    decoder_zero_channels=decoder_zero_channels,
                    use_frontier_channel=bool(use_frontier_channel),
                    frontier_radius=int(frontier_radius),
                    use_prev_increment_channel=bool(use_prev_increment_channel),
                    prev_increment_channel_mode=str(prev_increment_channel_mode),
                    previnc_candidate_ring1_weight=float(previnc_candidate_ring1_weight),
                    previnc_candidate_ring2_weight=float(previnc_candidate_ring2_weight),
                    previnc_candidate_ring3_weight=float(previnc_candidate_ring3_weight),
                    previnc_candidate_radius=int(previnc_candidate_radius),
                    previnc_candidate_fire_threshold=float(previnc_candidate_fire_threshold),
                    forbidden_mask_hw=water_mask_hw,
                    forbidden_fill_logit=float(water_fill_logit),
                    ablation_cfg=ablation_cfg,
                    ablation_metadata=ablation_metadata,
                    encoder_memory_ablation_cfg=encoder_memory_ablation_cfg,
                )

                b_idx = torch.arange(int(fire_seq.size(0)), device=fire_seq.device)
                t_idx = (lengths.clamp_min(1) - 1).long()
                seed_hw = fire_seq[b_idx, t_idx, fb].clamp(0.0, 1.0)

                seed_hw_eff = _mask_state_on_forbidden(seed_hw, water_mask_hw)
                target_mask_eff = _mask_state_on_forbidden(target_mask, water_mask_hw)

                loss_dict = compute_increment_and_aux_losses(
                    logits_new=logits_new,
                    targets_mask=target_mask_eff,
                    seed_mask=seed_hw_eff,
                    **loss_kwargs,
                )

                if return_baselines:
                    ref = compute_reference_loss_dicts(
                        targets_mask=target_mask_eff,
                        seed_mask=seed_hw_eff,
                        pos_logit=float(baseline_pos_logit),
                        neg_logit=float(baseline_neg_logit),
                        **loss_kwargs,
                    )

            if is_train:
                loss_to_backprop = loss_dict["total_raw"] / float(grad_accum_steps)
                if use_cuda_amp and (scaler is not None):
                    scaler.scale(loss_to_backprop).backward()
                else:
                    loss_to_backprop.backward()

                do_step = ((i + 1) % grad_accum_steps == 0) or ((i + 1) == len(dataloader))
                if do_step and optimizer is not None:
                    if use_cuda_amp and (scaler is not None):
                        scaler.unscale_(optimizer)
                    if grad_clip_norm is not None and float(grad_clip_norm) > 0:
                        nn_utils.clip_grad_norm_(model.parameters(), max_norm=float(grad_clip_norm))
                    if use_cuda_amp and (scaler is not None):
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

            _accum_loss_dict(loss_acc, loss_dict, w=1.0)
            n_batches += 1

            if return_metrics:
                m = compute_step_metrics(
                    logits_new=logits_new.detach(),
                    target_mask=target_mask_eff.detach(),
                    seed_hw=seed_hw_eff.detach(),
                    thr=float(mask_threshold),
                    accum_mode=str(accum_mode),
                    threshold_count_tau=float(loss_kwargs.get("threshold_count_tau", DEFAULT_THRESHOLD_COUNT_TAU)),
                    count_soft_mode=str(loss_kwargs.get("count_soft_mode", DEFAULT_COUNT_SOFT_MODE)),
                    count_soft_power=float(loss_kwargs.get("count_soft_power", DEFAULT_COUNT_SOFT_POWER)),
                )
                _accum_metrics_dict(met_acc, m, w=1.0)
                met_wsum += 1.0
                if not is_train:
                    c = collect_confidence_diagnostics_batch(
                        logits_new=logits_new.detach(),
                        target_mask=target_mask_eff.detach(),
                        seed_hw=seed_hw_eff.detach(),
                        thr=float(mask_threshold),
                        accum_mode=str(accum_mode),
                    )
                    conf_prob_chunks.append(c["probs"])
                    for t, vals in c["step_probs"].items():
                        conf_step_prob_chunks.setdefault(int(t), []).append(vals)
                    conf_active_ratio_chunks.append(c["active_ratios"])

            if return_baselines:
                _accum_loss_dict(base_zero_acc, ref["zero"], w=1.0)
                _accum_loss_dict(base_full_acc, ref["full"], w=1.0)
                _accum_loss_dict(base_perf_acc, ref["perfect"], w=1.0)
                base_wsum += 1.0

    out = _finalize_loss_dict(loss_acc, n_batches)
    if return_metrics:
        metrics = _finalize_metrics_dict(met_acc, met_wsum)
        if not is_train:
            metrics.update(
                finalize_confidence_diagnostics(
                    conf_prob_chunks,
                    conf_step_prob_chunks,
                    conf_active_ratio_chunks,
                )
            )
        out["metrics"] = metrics
    if return_baselines:
        out["baselines"] = {
            "zero": _finalize_loss_dict(base_zero_acc, base_wsum),
            "full": _finalize_loss_dict(base_full_acc, base_wsum),
            "perfect": _finalize_loss_dict(base_perf_acc, base_wsum),
        }
    return out

# =========================================================
# PUBLIC TRAIN / EVAL API
# =========================================================

def train_one_epoch(
    model,
    dataloader,
    optimizer,
    device,
    teacher_forcing_ratio: _TFR = 1.0,
    *,
    stage_mode: str = DEFAULT_STAGE_MODE,
    rollout_mode: Optional[str] = None,
    open_loop_prob: float = 0.0,
    encoder_fire_channel_idx: Optional[int] = None,
    decoder_fire_slot: Optional[int] = None,
    feedback_ch: int = 0,
    accum_mode: str = "max",
    out_mask_mode: str = "prob",
    mask_threshold: float = 0.5,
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
    count_soft_mode: str = DEFAULT_COUNT_SOFT_MODE,
    count_soft_power: float = DEFAULT_COUNT_SOFT_POWER,
    prob_mass_over_weight: float = DEFAULT_PROB_MASS_OVER_WEIGHT,
    prob_mass_over_ratio: float = DEFAULT_PROB_MASS_OVER_RATIO,
    prob_mass_over_power: float = DEFAULT_PROB_MASS_OVER_POWER,
    fn_push_weight: float = DEFAULT_FN_PUSH_WEIGHT,
    fn_push_margin: float = DEFAULT_FN_PUSH_MARGIN,
    fn_push_power: float = DEFAULT_FN_PUSH_POWER,
    scaler: Optional[GradScaler] = None,
    use_amp: bool = True,
    grad_clip_norm: float = 1.0,
    grad_accum_steps: int = 1,
    feedback_detach: bool = False,
    feedback_temp: float = 1.0,
    feedback_low_cutoff: float = 0.0,
    feedback_power: float = DEFAULT_FEEDBACK_POWER,
    decoder_zero_channels: Optional[Union[List[int], Tuple[int, ...], np.ndarray, torch.Tensor]] = None,
    use_frontier_channel: bool = DEFAULT_USE_FRONTIER_CHANNEL,
    frontier_radius: int = DEFAULT_FRONTIER_RADIUS,
    use_prev_increment_channel: bool = DEFAULT_USE_PREV_INCREMENT_CHANNEL,
    prev_increment_channel_mode: str = DEFAULT_PREV_INCREMENT_CHANNEL_MODE,
    previnc_candidate_ring1_weight: float = DEFAULT_PREVINC_CANDIDATE_RING1_WEIGHT,
    previnc_candidate_ring2_weight: float = DEFAULT_PREVINC_CANDIDATE_RING2_WEIGHT,
    previnc_candidate_ring3_weight: float = DEFAULT_PREVINC_CANDIDATE_RING3_WEIGHT,
    previnc_candidate_radius: int = DEFAULT_PREVINC_CANDIDATE_RADIUS,
    previnc_candidate_fire_threshold: float = DEFAULT_PREVINC_CANDIDATE_FIRE_THRESHOLD,
    block_fire_on_water: bool = DEFAULT_BLOCK_FIRE_ON_WATER,
    water_channel_idx: Optional[int] = None,
    water_class_id: int = DEFAULT_WATER_CLASS_ID,
    water_mask_threshold: float = DEFAULT_WATER_MASK_THRESHOLD,
    water_fill_logit: float = DEFAULT_WATER_FILL_LOGIT,
    return_metrics: bool = False,
    debug_rollout_batches: int = 0,
    ablation_cfg: Optional[FeatureAblationConfig] = None,
    ablation_metadata: Optional[Dict[str, Any]] = None,
    encoder_memory_ablation_cfg: Optional[EncoderMemoryAblationConfig] = None,
) -> Dict[str, Any]:
    rollout_mode = _resolve_train_rollout_mode(stage_mode, rollout_mode)
    loss_kwargs = _build_loss_kwargs(
        focal_weight=focal_weight,
        tversky_weight=tversky_weight,
        focal_gamma=focal_gamma,
        alpha_pos=alpha_pos,
        alpha_neg=alpha_neg,
        tversky_alpha=tversky_alpha,
        tversky_beta=tversky_beta,
        tversky_prob_mode=tversky_prob_mode,
        tversky_threshold_tau=tversky_threshold_tau,
        exact_bce_weight=exact_bce_weight,
        exact_bce_pos_weight=exact_bce_pos_weight,
        use_time_weighted_loss=use_time_weighted_loss,
        max_time_weight=max_time_weight,
        time_weight_power=time_weight_power,
        seg_dilate_weight=seg_dilate_weight,
        mass_loss_weight=mass_loss_weight,
        mass_tol_under=mass_tol_under,
        mass_tol_over=mass_tol_over,
        mass_under_weight=mass_under_weight,
        mass_over_weight=mass_over_weight,
        growth_floor_weight=growth_floor_weight,
        growth_floor_ratio=growth_floor_ratio,
        growth_cap_ratio=growth_cap_ratio,
        threshold_count_tau=threshold_count_tau,
        presence_loss_weight=presence_loss_weight,
        presence_min_count=presence_min_count,
        gt_pos_mass_weight=gt_pos_mass_weight,
        gt_pos_mass_ratio=gt_pos_mass_ratio,
        far_weight=far_weight,
        far_radius=far_radius,
        far_power=far_power,
        inc_dilate_radius=inc_dilate_radius,
        fp_ramp_ratio_thr=fp_ramp_ratio_thr,
        fp_ramp_k=fp_ramp_k,
        mask_threshold=mask_threshold,
        count_soft_mode=count_soft_mode,
        count_soft_power=count_soft_power,
        prob_mass_over_weight=prob_mass_over_weight,
        prob_mass_over_ratio=prob_mass_over_ratio,
        prob_mass_over_power=prob_mass_over_power,
        fn_push_weight=fn_push_weight,
        fn_push_margin=fn_push_margin,
        fn_push_power=fn_push_power,
    )
    return _run_loop(
        model=model,
        dataloader=dataloader,
        device=device,
        is_train=True,
        optimizer=optimizer,
        scaler=scaler,
        use_amp=use_amp,
        grad_clip_norm=grad_clip_norm,
        grad_accum_steps=grad_accum_steps,
        teacher_forcing_ratio=teacher_forcing_ratio,
        open_loop_prob=open_loop_prob,
        rollout_mode=rollout_mode,
        encoder_fire_channel_idx=encoder_fire_channel_idx,
        decoder_fire_slot=decoder_fire_slot,
        feedback_ch=feedback_ch,
        accum_mode=accum_mode,
        out_mask_mode=out_mask_mode,
        mask_threshold=mask_threshold,
        feedback_detach=feedback_detach,
        feedback_temp=feedback_temp,
        feedback_low_cutoff=feedback_low_cutoff,
        feedback_power=feedback_power,
        decoder_zero_channels=decoder_zero_channels,
        use_frontier_channel=use_frontier_channel,
        frontier_radius=frontier_radius,
        use_prev_increment_channel=use_prev_increment_channel,
        prev_increment_channel_mode=prev_increment_channel_mode,
        previnc_candidate_ring1_weight=previnc_candidate_ring1_weight,
        previnc_candidate_ring2_weight=previnc_candidate_ring2_weight,
        previnc_candidate_ring3_weight=previnc_candidate_ring3_weight,
        previnc_candidate_radius=previnc_candidate_radius,
        previnc_candidate_fire_threshold=previnc_candidate_fire_threshold,
        block_fire_on_water=block_fire_on_water,
        water_channel_idx=water_channel_idx,
        water_class_id=water_class_id,
        water_mask_threshold=water_mask_threshold,
        water_fill_logit=water_fill_logit,
        return_metrics=return_metrics,
        return_baselines=False,
        debug_rollout_batches=int(debug_rollout_batches),
        ablation_cfg=ablation_cfg,
        ablation_metadata=ablation_metadata,
        encoder_memory_ablation_cfg=encoder_memory_ablation_cfg,
        loss_kwargs=loss_kwargs,
    )

@torch.no_grad()
def evaluate(
    model,
    dataloader,
    device,
    *,
    stage_mode: str = DEFAULT_STAGE_MODE,
    eval_rollout_mode: Optional[str] = None,
    rollout_mode: Optional[str] = None,
    encoder_fire_channel_idx: Optional[int] = None,
    decoder_fire_slot: Optional[int] = None,
    feedback_ch: int = 0,
    accum_mode: str = "max",
    out_mask_mode: str = "prob",
    mask_threshold: float = 0.5,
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
    count_soft_mode: str = DEFAULT_COUNT_SOFT_MODE,
    count_soft_power: float = DEFAULT_COUNT_SOFT_POWER,
    prob_mass_over_weight: float = DEFAULT_PROB_MASS_OVER_WEIGHT,
    prob_mass_over_ratio: float = DEFAULT_PROB_MASS_OVER_RATIO,
    prob_mass_over_power: float = DEFAULT_PROB_MASS_OVER_POWER,
    fn_push_weight: float = DEFAULT_FN_PUSH_WEIGHT,
    fn_push_margin: float = DEFAULT_FN_PUSH_MARGIN,
    fn_push_power: float = DEFAULT_FN_PUSH_POWER,
    use_amp: bool = True,
    feedback_detach: bool = False,
    feedback_temp: float = 1.0,
    feedback_low_cutoff: float = 0.0,
    feedback_power: float = DEFAULT_FEEDBACK_POWER,
    decoder_zero_channels: Optional[Union[List[int], Tuple[int, ...], np.ndarray, torch.Tensor]] = None,
    use_frontier_channel: bool = DEFAULT_USE_FRONTIER_CHANNEL,
    frontier_radius: int = DEFAULT_FRONTIER_RADIUS,
    use_prev_increment_channel: bool = DEFAULT_USE_PREV_INCREMENT_CHANNEL,
    prev_increment_channel_mode: str = DEFAULT_PREV_INCREMENT_CHANNEL_MODE,
    previnc_candidate_ring1_weight: float = DEFAULT_PREVINC_CANDIDATE_RING1_WEIGHT,
    previnc_candidate_ring2_weight: float = DEFAULT_PREVINC_CANDIDATE_RING2_WEIGHT,
    previnc_candidate_ring3_weight: float = DEFAULT_PREVINC_CANDIDATE_RING3_WEIGHT,
    previnc_candidate_radius: int = DEFAULT_PREVINC_CANDIDATE_RADIUS,
    previnc_candidate_fire_threshold: float = DEFAULT_PREVINC_CANDIDATE_FIRE_THRESHOLD,
    block_fire_on_water: bool = DEFAULT_BLOCK_FIRE_ON_WATER,
    water_channel_idx: Optional[int] = None,
    water_class_id: int = DEFAULT_WATER_CLASS_ID,
    water_mask_threshold: float = DEFAULT_WATER_MASK_THRESHOLD,
    water_fill_logit: float = DEFAULT_WATER_FILL_LOGIT,
    return_metrics: bool = False,
    return_baselines: bool = False,
    baseline_pos_logit: float = 8.0,
    baseline_neg_logit: float = -8.0,
    ablation_cfg: Optional[FeatureAblationConfig] = None,
    ablation_metadata: Optional[Dict[str, Any]] = None,
    encoder_memory_ablation_cfg: Optional[EncoderMemoryAblationConfig] = None,
) -> Dict[str, Any]:
    eval_rollout_mode = _resolve_eval_rollout_mode(stage_mode, eval_rollout_mode, rollout_mode)
    loss_kwargs = _build_loss_kwargs(
        focal_weight=focal_weight,
        tversky_weight=tversky_weight,
        focal_gamma=focal_gamma,
        alpha_pos=alpha_pos,
        alpha_neg=alpha_neg,
        tversky_alpha=tversky_alpha,
        tversky_beta=tversky_beta,
        tversky_prob_mode=tversky_prob_mode,
        tversky_threshold_tau=tversky_threshold_tau,
        exact_bce_weight=exact_bce_weight,
        exact_bce_pos_weight=exact_bce_pos_weight,
        use_time_weighted_loss=use_time_weighted_loss,
        max_time_weight=max_time_weight,
        time_weight_power=time_weight_power,
        seg_dilate_weight=seg_dilate_weight,
        mass_loss_weight=mass_loss_weight,
        mass_tol_under=mass_tol_under,
        mass_tol_over=mass_tol_over,
        mass_under_weight=mass_under_weight,
        mass_over_weight=mass_over_weight,
        growth_floor_weight=growth_floor_weight,
        growth_floor_ratio=growth_floor_ratio,
        growth_cap_ratio=growth_cap_ratio,
        threshold_count_tau=threshold_count_tau,
        presence_loss_weight=presence_loss_weight,
        presence_min_count=presence_min_count,
        gt_pos_mass_weight=gt_pos_mass_weight,
        gt_pos_mass_ratio=gt_pos_mass_ratio,
        far_weight=far_weight,
        far_radius=far_radius,
        far_power=far_power,
        inc_dilate_radius=inc_dilate_radius,
        fp_ramp_ratio_thr=fp_ramp_ratio_thr,
        fp_ramp_k=fp_ramp_k,
        mask_threshold=mask_threshold,
        count_soft_mode=count_soft_mode,
        count_soft_power=count_soft_power,
        prob_mass_over_weight=prob_mass_over_weight,
        prob_mass_over_ratio=prob_mass_over_ratio,
        prob_mass_over_power=prob_mass_over_power,
        fn_push_weight=fn_push_weight,
        fn_push_margin=fn_push_margin,
        fn_push_power=fn_push_power,
    )
    return _run_loop(
        model=model,
        dataloader=dataloader,
        device=device,
        is_train=False,
        optimizer=None,
        scaler=None,
        use_amp=use_amp,
        grad_clip_norm=0.0,
        grad_accum_steps=1,
        teacher_forcing_ratio=0.0,
        open_loop_prob=0.0,
        rollout_mode=eval_rollout_mode,
        encoder_fire_channel_idx=encoder_fire_channel_idx,
        decoder_fire_slot=decoder_fire_slot,
        feedback_ch=feedback_ch,
        accum_mode=accum_mode,
        out_mask_mode=out_mask_mode,
        mask_threshold=mask_threshold,
        feedback_detach=feedback_detach,
        feedback_temp=feedback_temp,
        feedback_low_cutoff=feedback_low_cutoff,
        feedback_power=feedback_power,
        decoder_zero_channels=decoder_zero_channels,
        use_frontier_channel=use_frontier_channel,
        frontier_radius=frontier_radius,
        use_prev_increment_channel=use_prev_increment_channel,
        prev_increment_channel_mode=prev_increment_channel_mode,
        previnc_candidate_ring1_weight=previnc_candidate_ring1_weight,
        previnc_candidate_ring2_weight=previnc_candidate_ring2_weight,
        previnc_candidate_ring3_weight=previnc_candidate_ring3_weight,
        previnc_candidate_radius=previnc_candidate_radius,
        previnc_candidate_fire_threshold=previnc_candidate_fire_threshold,
        block_fire_on_water=block_fire_on_water,
        water_channel_idx=water_channel_idx,
        water_class_id=water_class_id,
        water_mask_threshold=water_mask_threshold,
        water_fill_logit=water_fill_logit,
        return_metrics=return_metrics,
        return_baselines=return_baselines,
        baseline_pos_logit=baseline_pos_logit,
        baseline_neg_logit=baseline_neg_logit,
        ablation_cfg=ablation_cfg,
        ablation_metadata=ablation_metadata,
        encoder_memory_ablation_cfg=encoder_memory_ablation_cfg,
        loss_kwargs=loss_kwargs,
    )

__all__ = [
    "_build_loss_kwargs",
    "_run_loop",
    "train_one_epoch",
    "evaluate",
]
