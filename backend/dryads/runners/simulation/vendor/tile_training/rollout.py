from __future__ import annotations

from .constants import *
from .io_utils import *
from .masks import *
from .ablation import *
from .targets import *
from .losses import *
from .metrics import *

def encode_memory_and_padmask(model, fire_seq: torch.Tensor, rel_enc: torch.Tensor, lengths: torch.Tensor):
    m = unwrap_model(model)
    tokens_sp = m.encode_spatial(fire_seq)
    z_tmp = m.encode_temporal(tokens_sp, rel_enc, lengths)
    mem = m._flatten_memory(z_tmp)

    mem_kpm = None
    if lengths is not None:
        B, T, N, _ = z_tmp.shape
        lengths = lengths.to(device=fire_seq.device, dtype=torch.long).clamp_min(1).clamp_max(T)
        t_idx = torch.arange(T, device=lengths.device).view(1, T).expand(B, T)
        pad_t = t_idx >= lengths.view(B, 1)
        mem_kpm = pad_t.unsqueeze(-1).expand(B, T, N).reshape(B, T * N).contiguous()
        all_masked = mem_kpm.all(dim=1)
        if torch.any(all_masked):
            mem_kpm[all_masked, 0] = False

    return mem, mem_kpm

def decoder_forward_with_optional_memmask(model, dec_in_cur: torch.Tensor, mem: torch.Tensor, rel_dec_cur: torch.Tensor, mem_kpm):
    m = unwrap_model(model)
    dec = getattr(m, "decoder", None)
    if dec is None:
        raise AttributeError("Model has no .decoder")

    if mem_kpm is not None:
        try:
            out = dec(
                decoder_inputs=dec_in_cur,
                memory=mem,
                rel_times=rel_dec_cur,
                memory_key_padding_mask=mem_kpm,
            )
        except TypeError:
            out = dec(decoder_inputs=dec_in_cur, memory=mem, rel_times=rel_dec_cur)
    else:
        out = dec(decoder_inputs=dec_in_cur, memory=mem, rel_times=rel_dec_cur)

    if isinstance(out, dict):
        out = out.get("logits_new", out.get("logits", None))
    if isinstance(out, (tuple, list)):
        out = out[0]
    if out.dim() == 5 and out.size(2) == 1:
        out = out.squeeze(2)
    if out.dim() != 4:
        raise RuntimeError(f"Decoder output must be [B,T,H,W], got {tuple(out.shape)}")
    return out


# =========================================================
# UNIFIED ROLLOUT
# =========================================================

def rollout_autoregressive_increment(
    model,
    fire_seq: torch.Tensor,
    rel_enc: torch.Tensor,
    lengths: torch.Tensor,
    dec_in_gt: torch.Tensor,
    rel_dec: torch.Tensor,
    teacher_forcing_ratio: _TFR,
    *,
    rollout_mode: str = "scheduled_sampling",
    encoder_fire_channel_idx: Optional[int] = None,
    decoder_fire_slot: Optional[int] = None,
    feedback_ch: int = 0,
    out_mask_mode: str = "prob",
    mask_threshold: float = 0.5,
    accum_mode: str = "max",
    feedback_detach: bool = False,
    feedback_temp: float = 1.0,
    feedback_low_cutoff: float = 0.0,
    feedback_power: float = DEFAULT_FEEDBACK_POWER,
    target_mask: Optional[torch.Tensor] = None,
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
    forbidden_mask_hw: Optional[torch.Tensor] = None,
    forbidden_fill_logit: float = DEFAULT_WATER_FILL_LOGIT,
    ablation_cfg: Optional[FeatureAblationConfig] = None,
    ablation_metadata: Optional[Dict[str, Any]] = None,
    encoder_memory_ablation_cfg: Optional[EncoderMemoryAblationConfig] = None,
    feedback_acc_override: Optional[torch.Tensor] = None,
    feedback_inc_override: Optional[torch.Tensor] = None,
    feedback_override_valid: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, int]:
    """
    Decoder feedback semantics:

    - decoder fire slot: previous accumulated state (t-1)
    - optional frontier slot: frontier derived from PREVIOUS INCREMENT
    - optional previous-increment slot:
        * raw mode: previous increment
        * candidate mode: weighted unburned candidate-next rings built from
          previous increment and previous accumulated state

    Water/forbidden constraint:
    - fire cannot ignite on forbidden cells
    - logits on forbidden cells are clamped to a large negative value
    - feedback states are zeroed on forbidden cells

    Encoder inputs are the dataset-provided historical feature channels.
    """
    rollout_mode = _normalize_rollout_mode(rollout_mode)

    if dec_in_gt.dim() != 5:
        raise ValueError(f"dec_in_gt must be [B,T_out,C_dec,H,W], got {tuple(dec_in_gt.shape)}")
    if rel_dec.dim() != 3 or rel_dec.size(-1) != 1:
        raise ValueError(f"rel_dec must be [B,T_out,1], got {tuple(rel_dec.shape)}")
    if target_mask is None:
        raise ValueError("target_mask is required")
    if target_mask.dim() != 4:
        raise ValueError(f"target_mask must be [B,T_out,H,W], got {tuple(target_mask.shape)}")

    B, T_out, C_dec_raw, H, W = dec_in_gt.shape
    C_in = int(fire_seq.size(2))
    zero_ch = _resolve_channel_list(decoder_zero_channels, C_dec_raw)

    fb = (
        _resolve_feedback_ch_fixed(int(encoder_fire_channel_idx), C_in)
        if encoder_fire_channel_idx is not None
        else _resolve_feedback_ch_fixed(int(feedback_ch), C_in)
    )
    dec_fb = (
        _resolve_feedback_ch_fixed(int(decoder_fire_slot), C_dec_raw)
        if decoder_fire_slot is not None
        else _resolve_feedback_ch_fixed(int(feedback_ch), C_dec_raw)
    )

    b_idx = torch.arange(B, device=fire_seq.device)
    t_idx = (lengths.to(device=fire_seq.device).clamp_min(1) - 1).long()

    seed_hw = fire_seq[b_idx, t_idx, fb].clamp(0.0, 1.0)
    seed_hw = _mask_state_on_forbidden(seed_hw, forbidden_mask_hw)

    target_mask_eff = _mask_state_on_forbidden(target_mask, forbidden_mask_hw)
    if target_mask_eff.shape != (B, T_out, H, W):
        raise ValueError(
            f"target_mask must be [B,T_out,H,W]={B,T_out,H,W}, got {tuple(target_mask_eff.shape)}"
        )

    feedback_acc_override_eff = None
    feedback_inc_override_eff = None
    feedback_override_valid_eff = None

    if feedback_acc_override is not None:
        if tuple(feedback_acc_override.shape) != (B, T_out, H, W):
            raise ValueError(
                "feedback_acc_override must be "
                f"[B,T_out,H,W]={B,T_out,H,W}, got {tuple(feedback_acc_override.shape)}"
            )
        feedback_acc_override_eff = feedback_acc_override.to(
            device=fire_seq.device,
            dtype=fire_seq.dtype,
        ).clamp(0.0, 1.0)
        feedback_acc_override_eff = _mask_state_on_forbidden(
            feedback_acc_override_eff,
            forbidden_mask_hw,
        )

        if feedback_override_valid is None:
            feedback_override_valid_eff = torch.ones(
                (B, T_out),
                device=fire_seq.device,
                dtype=torch.bool,
            )
        else:
            valid = feedback_override_valid.to(device=fire_seq.device)
            if valid.dim() == 1:
                valid = valid.view(1, T_out).expand(B, T_out)
            elif valid.dim() == 2:
                if tuple(valid.shape) != (B, T_out):
                    raise ValueError(
                        "feedback_override_valid must be "
                        f"[B,T_out]={B,T_out}, got {tuple(valid.shape)}"
                    )
            else:
                raise ValueError(
                    "feedback_override_valid must be [T_out] or [B,T_out], "
                    f"got {tuple(valid.shape)}"
                )
            feedback_override_valid_eff = valid.bool()

    if feedback_inc_override is not None:
        if feedback_acc_override_eff is None:
            raise ValueError("feedback_inc_override requires feedback_acc_override")
        if tuple(feedback_inc_override.shape) != (B, T_out, H, W):
            raise ValueError(
                "feedback_inc_override must be "
                f"[B,T_out,H,W]={B,T_out,H,W}, got {tuple(feedback_inc_override.shape)}"
            )
        feedback_inc_override_eff = feedback_inc_override.to(
            device=fire_seq.device,
            dtype=fire_seq.dtype,
        ).clamp(0.0, 1.0)
        feedback_inc_override_eff = _mask_state_on_forbidden(
            feedback_inc_override_eff,
            forbidden_mask_hw,
        )

    gt_prev_acc = torch.empty_like(target_mask_eff)
    gt_prev_acc[:, 0] = seed_hw
    if T_out > 1:
        gt_prev_acc[:, 1:] = target_mask_eff[:, :-1]

    gt_new_exact = build_gt_new(target_mask_eff, seed_hw)

    last_enc_inc = last_encoder_increment_from_history(
        fire_seq=fire_seq,
        lengths=lengths,
        fire_channel_idx=fb,
        thr=float(mask_threshold),
    )
    last_enc_inc = _mask_state_on_forbidden(last_enc_inc, forbidden_mask_hw)

    fire_seq_for_encoder = fire_seq
    fire_seq_for_encoder, _ = apply_feature_ablation(
        enc_x=fire_seq_for_encoder,
        dec_x=None,
        ablation_cfg=ablation_cfg,
        metadata=ablation_metadata,
    )

    mem, mem_kpm = encode_memory_and_padmask(model, fire_seq_for_encoder, rel_enc, lengths)
    mem, mem_kpm = apply_encoder_memory_ablation(mem, mem_kpm, encoder_memory_ablation_cfg)

    next_extra_slot = C_dec_raw
    frontier_slot = None
    prev_inc_slot = None

    if bool(use_frontier_channel):
        frontier_slot = next_extra_slot
        next_extra_slot += 1

    if bool(use_prev_increment_channel):
        prev_inc_slot = next_extra_slot
        next_extra_slot += 1

    # ---------------------------------------------------------
    # TEACHER-FORCED
    # ---------------------------------------------------------
    if rollout_mode == "teacher_forced":
        dec_tf = _zero_decoder_channels(dec_in_gt, zero_ch)

        if frontier_slot is not None:
            dec_tf = _append_zero_decoder_channel(dec_tf)
        if prev_inc_slot is not None:
            dec_tf = _append_zero_decoder_channel(dec_tf)

        # t = 0
        dec_tf[:, 0, dec_fb] = seed_hw

        if frontier_slot is not None:
            dec_tf[:, 0, frontier_slot] = masked_frontier_from_prev_increment(
                last_enc_inc,
                radius=int(frontier_radius),
                thr=float(mask_threshold),
                forbidden_mask_hw=forbidden_mask_hw,
            )

        if prev_inc_slot is not None:
            dec_tf[:, 0, prev_inc_slot] = prev_increment_decoder_channel(
                prev_increment=last_enc_inc,
                prev_accum=seed_hw,
                mode=str(prev_increment_channel_mode),
                fire_threshold=float(previnc_candidate_fire_threshold),
                candidate_radius=int(previnc_candidate_radius),
                ring1_weight=float(previnc_candidate_ring1_weight),
                ring2_weight=float(previnc_candidate_ring2_weight),
                ring3_weight=float(previnc_candidate_ring3_weight),
                forbidden_mask_hw=forbidden_mask_hw,
            )

        # t >= 1
        for t in range(1, int(T_out)):
            prev_acc_hw = gt_prev_acc[:, t]
            prev_inc_hw = gt_new_exact[:, t - 1]

            dec_tf[:, t, dec_fb] = prev_acc_hw

            if frontier_slot is not None:
                dec_tf[:, t, frontier_slot] = masked_frontier_from_prev_increment(
                    prev_inc_hw,
                    radius=int(frontier_radius),
                    thr=float(mask_threshold),
                    forbidden_mask_hw=forbidden_mask_hw,
                )

            if prev_inc_slot is not None:
                dec_tf[:, t, prev_inc_slot] = prev_increment_decoder_channel(
                    prev_increment=prev_inc_hw,
                    prev_accum=prev_acc_hw,
                    mode=str(prev_increment_channel_mode),
                    fire_threshold=float(previnc_candidate_fire_threshold),
                    candidate_radius=int(previnc_candidate_radius),
                    ring1_weight=float(previnc_candidate_ring1_weight),
                    ring2_weight=float(previnc_candidate_ring2_weight),
                    ring3_weight=float(previnc_candidate_ring3_weight),
                    forbidden_mask_hw=forbidden_mask_hw,
                )

        _, dec_tf = apply_feature_ablation(
            enc_x=None,
            dec_x=dec_tf,
            ablation_cfg=ablation_cfg,
            metadata=ablation_metadata,
        )
        logits = decoder_forward_with_optional_memmask(model, dec_tf, mem, rel_dec, mem_kpm)
        logits = _mask_logits_on_forbidden(
            logits,
            forbidden_mask_hw,
            fill_logit=float(forbidden_fill_logit),
        )
        return logits, fb

    # ---------------------------------------------------------
    # SCHEDULED / FREE-RUN
    # ---------------------------------------------------------
    dec0 = _zero_decoder_channels(dec_in_gt[:, 0], zero_ch)

    if frontier_slot is not None:
        dec0 = _append_zero_decoder_channel(dec0)
    if prev_inc_slot is not None:
        dec0 = _append_zero_decoder_channel(dec0)

    dec0[:, dec_fb] = seed_hw

    if frontier_slot is not None:
        dec0[:, frontier_slot] = masked_frontier_from_prev_increment(
            last_enc_inc,
            radius=int(frontier_radius),
            thr=float(mask_threshold),
            forbidden_mask_hw=forbidden_mask_hw,
        )

    if prev_inc_slot is not None:
        dec0[:, prev_inc_slot] = prev_increment_decoder_channel(
            prev_increment=last_enc_inc,
            prev_accum=seed_hw,
            mode=str(prev_increment_channel_mode),
            fire_threshold=float(previnc_candidate_fire_threshold),
            candidate_radius=int(previnc_candidate_radius),
            ring1_weight=float(previnc_candidate_ring1_weight),
            ring2_weight=float(previnc_candidate_ring2_weight),
            ring3_weight=float(previnc_candidate_ring3_weight),
            forbidden_mask_hw=forbidden_mask_hw,
        )

    _, dec0 = apply_feature_ablation(
        enc_x=None,
        dec_x=dec0,
        ablation_cfg=ablation_cfg,
        metadata=ablation_metadata,
    )
    dec_frames = [dec0]
    prev_mask_prob = seed_hw
    logits_steps = []

    for t in range(int(T_out)):
        dec_in_cur = torch.stack(dec_frames, dim=1)
        rel_dec_cur = rel_dec[:, : t + 1]

        logits_cur = decoder_forward_with_optional_memmask(
            model, dec_in_cur, mem, rel_dec_cur, mem_kpm
        )
        last_logits = logits_cur[:, -1]

        last_logits = _mask_logits_on_forbidden(
            last_logits,
            forbidden_mask_hw,
            fill_logit=float(forbidden_fill_logit),
        )
        logits_steps.append(last_logits)

        new_prob = torch.sigmoid(last_logits)
        new_prob = _mask_state_on_forbidden(new_prob, forbidden_mask_hw)

        pred_acc_prob = _accumulate(prev_mask_prob, new_prob, mode=str(accum_mode)).clamp(0.0, 1.0)
        pred_acc_prob = _mask_state_on_forbidden(pred_acc_prob, forbidden_mask_hw)

        pred_acc_prob_fb = _maybe_apply_feedback_transform(
            pred_acc_prob,
            out_mask_mode=str(out_mask_mode),
            feedback_temp=float(feedback_temp),
            feedback_low_cutoff=float(feedback_low_cutoff),
            feedback_power=float(feedback_power),
        )
        pred_acc_prob_fb = _mask_state_on_forbidden(pred_acc_prob_fb, forbidden_mask_hw)

        pred_new_prob_fb = _maybe_apply_feedback_transform(
            new_prob,
            out_mask_mode=str(out_mask_mode),
            feedback_temp=float(feedback_temp),
            feedback_low_cutoff=float(feedback_low_cutoff),
            feedback_power=float(feedback_power),
        )
        pred_new_prob_fb = _mask_state_on_forbidden(pred_new_prob_fb, forbidden_mask_hw)

        if t < int(T_out) - 1:
            next_full = _zero_decoder_channels(dec_in_gt[:, t + 1], zero_ch)

            if frontier_slot is not None:
                next_full = _append_zero_decoder_channel(next_full)
            if prev_inc_slot is not None:
                next_full = _append_zero_decoder_channel(next_full)

            pred_acc_frame = _prob_to_mask_frame(
                pred_acc_prob_fb,
                mode=str(out_mask_mode),
                threshold=float(mask_threshold),
            )
            pred_inc_frame = _prob_to_mask_frame(
                pred_new_prob_fb,
                mode=str(out_mask_mode),
                threshold=float(mask_threshold),
            )

            if feedback_detach:
                pred_acc_frame = pred_acc_frame.detach()
                pred_inc_frame = pred_inc_frame.detach()

            if rollout_mode == "free_run":
                next_acc = pred_acc_frame
                next_inc = pred_inc_frame
            else:
                gt_acc_frame = gt_prev_acc[:, t + 1].unsqueeze(1)
                gt_inc_frame = gt_new_exact[:, t].unsqueeze(1)

                use_gt = _sample_teacher_forcing_selector(
                    int(B),
                    fire_seq.device,
                    _tfr_at_step(teacher_forcing_ratio, t),
                )
                next_acc = _mix_with_teacher_forcing_selector(gt_acc_frame, pred_acc_frame, use_gt)
                next_inc = _mix_with_teacher_forcing_selector(gt_inc_frame, pred_inc_frame, use_gt)

            next_acc_hw = _mask_state_on_forbidden(next_acc[:, 0], forbidden_mask_hw)
            next_inc_hw = _mask_state_on_forbidden(next_inc[:, 0], forbidden_mask_hw)

            if (
                feedback_acc_override_eff is not None
                and feedback_override_valid_eff is not None
                and bool(torch.any(feedback_override_valid_eff[:, t + 1]).item())
            ):
                valid_hw = feedback_override_valid_eff[:, t + 1].view(B, 1, 1)
                override_acc_hw = feedback_acc_override_eff[:, t + 1].clamp(0.0, 1.0)

                if feedback_inc_override_eff is not None:
                    override_inc_hw = feedback_inc_override_eff[:, t + 1].clamp(0.0, 1.0)
                else:
                    prev_acc_for_inc = prev_mask_prob.clamp(0.0, 1.0)
                    override_inc_hw = (
                        (override_acc_hw >= float(mask_threshold))
                        & (prev_acc_for_inc < float(mask_threshold))
                    ).to(dtype=fire_seq.dtype)

                override_acc_hw = _mask_state_on_forbidden(override_acc_hw, forbidden_mask_hw)
                override_inc_hw = _mask_state_on_forbidden(override_inc_hw, forbidden_mask_hw)

                next_acc_hw = torch.where(valid_hw, override_acc_hw, next_acc_hw)
                next_inc_hw = torch.where(valid_hw, override_inc_hw, next_inc_hw)

            next_full[:, dec_fb] = next_acc_hw

            if frontier_slot is not None:
                next_full[:, frontier_slot] = masked_frontier_from_prev_increment(
                    next_inc_hw,
                    radius=int(frontier_radius),
                    thr=float(mask_threshold),
                    forbidden_mask_hw=forbidden_mask_hw,
                )

            if prev_inc_slot is not None:
                next_full[:, prev_inc_slot] = prev_increment_decoder_channel(
                    prev_increment=next_inc_hw,
                    prev_accum=next_acc_hw,
                    mode=str(prev_increment_channel_mode),
                    fire_threshold=float(previnc_candidate_fire_threshold),
                    candidate_radius=int(previnc_candidate_radius),
                    ring1_weight=float(previnc_candidate_ring1_weight),
                    ring2_weight=float(previnc_candidate_ring2_weight),
                    ring3_weight=float(previnc_candidate_ring3_weight),
                    forbidden_mask_hw=forbidden_mask_hw,
                )

            _, next_full = apply_feature_ablation(
                enc_x=None,
                dec_x=next_full,
                ablation_cfg=ablation_cfg,
                metadata=ablation_metadata,
            )
            dec_frames.append(next_full)

            prev_mask_prob = (
                next_acc_hw.clamp(0.0, 1.0)
                if str(out_mask_mode).lower().strip() == "prob"
                else (next_acc_hw >= 0.5).float()
            )
            prev_mask_prob = _mask_state_on_forbidden(prev_mask_prob, forbidden_mask_hw)

    return torch.stack(logits_steps, dim=1), fb

def _debug_tensor_stats(x: torch.Tensor) -> Dict[str, Any]:
    xd = x.detach().float()
    return {
        "shape": "x".join(str(int(v)) for v in xd.shape),
        "min": float(xd.min().item()) if xd.numel() else 0.0,
        "max": float(xd.max().item()) if xd.numel() else 0.0,
        "mean": float(xd.mean().item()) if xd.numel() else 0.0,
        "sum": float(xd.sum().item()) if xd.numel() else 0.0,
        "abs_sum": float(xd.abs().sum().item()) if xd.numel() else 0.0,
        "l2": float(xd.pow(2).sum().sqrt().item()) if xd.numel() else 0.0,
    }

@torch.no_grad()
def debug_encoder_memory_ablation_tensors(
    model,
    batch,
    device,
    *,
    encoder_fire_channel_idx: Optional[int],
    decoder_fire_slot: Optional[int],
    feedback_ch: int = 0,
    mask_threshold: float = 0.5,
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
    water_mask_threshold: float = DEFAULT_WATER_MASK_THRESHOLD,
    water_fill_logit: float = DEFAULT_WATER_FILL_LOGIT,
    encoder_memory_ablation_mode: str = "zero",
) -> Dict[str, Any]:
    """
    One-batch diagnostic for teacher-forced Stage A style rollout.

    It builds the decoder query/input tensor twice and applies encoder-memory
    ablation only after spatial+temporal encoding. Decoder tensors should match
    exactly between baseline and memory-ablated runs.
    """
    model.eval()

    fire_seq, rel_enc, lengths, dec_in, target_mask, rel_dec = batch
    fire_seq = fire_seq.to(device, non_blocking=True)
    rel_enc = rel_enc.to(device, non_blocking=True)
    lengths = lengths.to(device, non_blocking=True)
    dec_in = dec_in.to(device, non_blocking=True)
    target_mask = target_mask.to(device, non_blocking=True)

    if dec_in.dim() != 5:
        raise ValueError(f"dec_in must be [B,T,C,H,W], got {tuple(dec_in.shape)}")

    B, T_out, C_dec_raw, H, W = dec_in.shape
    C_in = int(fire_seq.size(2))
    zero_ch = _resolve_channel_list(decoder_zero_channels, C_dec_raw)

    fb = (
        _resolve_feedback_ch_fixed(int(encoder_fire_channel_idx), C_in)
        if encoder_fire_channel_idx is not None
        else _resolve_feedback_ch_fixed(int(feedback_ch), C_in)
    )
    dec_fb = (
        _resolve_feedback_ch_fixed(int(decoder_fire_slot), C_dec_raw)
        if decoder_fire_slot is not None
        else _resolve_feedback_ch_fixed(int(feedback_ch), C_dec_raw)
    )

    water_mask_hw = None
    if bool(block_fire_on_water):
        if water_channel_idx is None:
            raise ValueError("debug_encoder_memory_ablation_tensors needs water_channel_idx when block_fire_on_water=True")
        water_mask_hw = water_mask_from_encoder_onehot(
            fire_seq=fire_seq,
            lengths=lengths,
            water_channel_idx=int(water_channel_idx),
            thr=float(water_mask_threshold),
        )

    b_idx = torch.arange(B, device=fire_seq.device)
    t_idx = (lengths.to(device=fire_seq.device).clamp_min(1) - 1).long()
    seed_hw = fire_seq[b_idx, t_idx, fb].clamp(0.0, 1.0)
    seed_hw = _mask_state_on_forbidden(seed_hw, water_mask_hw)

    target_mask_eff = _mask_state_on_forbidden(target_mask, water_mask_hw)
    gt_prev_acc = torch.empty_like(target_mask_eff)
    gt_prev_acc[:, 0] = seed_hw
    if T_out > 1:
        gt_prev_acc[:, 1:] = target_mask_eff[:, :-1]
    gt_new_exact = build_gt_new(target_mask_eff, seed_hw)

    last_enc_inc = last_encoder_increment_from_history(
        fire_seq=fire_seq,
        lengths=lengths,
        fire_channel_idx=fb,
        thr=float(mask_threshold),
    )
    last_enc_inc = _mask_state_on_forbidden(last_enc_inc, water_mask_hw)

    next_extra_slot = C_dec_raw
    frontier_slot = None
    prev_inc_slot = None
    if bool(use_frontier_channel):
        frontier_slot = next_extra_slot
        next_extra_slot += 1
    if bool(use_prev_increment_channel):
        prev_inc_slot = next_extra_slot
        next_extra_slot += 1

    def build_encoder_memory(mode: str) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor]]:
        fire_seq_for_encoder = fire_seq
        mem_before, mem_kpm_before = encode_memory_and_padmask(model, fire_seq_for_encoder, rel_enc, lengths)
        mem_after, mem_kpm_after = apply_encoder_memory_ablation(
            mem_before,
            mem_kpm_before,
            EncoderMemoryAblationConfig(mode=str(mode), seed=123),
        )
        return mem_before, mem_kpm_before, mem_after, mem_kpm_after

    def build_teacher_forced_decoder_input() -> torch.Tensor:
        dec_tf = _zero_decoder_channels(dec_in, zero_ch)
        if frontier_slot is not None:
            dec_tf = _append_zero_decoder_channel(dec_tf)
        if prev_inc_slot is not None:
            dec_tf = _append_zero_decoder_channel(dec_tf)

        dec_tf[:, 0, dec_fb] = seed_hw
        if frontier_slot is not None:
            dec_tf[:, 0, frontier_slot] = masked_frontier_from_prev_increment(
                last_enc_inc,
                radius=int(frontier_radius),
                thr=float(mask_threshold),
                forbidden_mask_hw=water_mask_hw,
            )
        if prev_inc_slot is not None:
            dec_tf[:, 0, prev_inc_slot] = prev_increment_decoder_channel(
                prev_increment=last_enc_inc,
                prev_accum=seed_hw,
                mode=str(prev_increment_channel_mode),
                fire_threshold=float(previnc_candidate_fire_threshold),
                candidate_radius=int(previnc_candidate_radius),
                ring1_weight=float(previnc_candidate_ring1_weight),
                ring2_weight=float(previnc_candidate_ring2_weight),
                ring3_weight=float(previnc_candidate_ring3_weight),
                forbidden_mask_hw=water_mask_hw,
            )

        for t in range(1, int(T_out)):
            prev_acc_hw = gt_prev_acc[:, t]
            prev_inc_hw = gt_new_exact[:, t - 1]
            dec_tf[:, t, dec_fb] = prev_acc_hw
            if frontier_slot is not None:
                dec_tf[:, t, frontier_slot] = masked_frontier_from_prev_increment(
                    prev_inc_hw,
                    radius=int(frontier_radius),
                    thr=float(mask_threshold),
                    forbidden_mask_hw=water_mask_hw,
                )
            if prev_inc_slot is not None:
                dec_tf[:, t, prev_inc_slot] = prev_increment_decoder_channel(
                    prev_increment=prev_inc_hw,
                    prev_accum=prev_acc_hw,
                    mode=str(prev_increment_channel_mode),
                    fire_threshold=float(previnc_candidate_fire_threshold),
                    candidate_radius=int(previnc_candidate_radius),
                    ring1_weight=float(previnc_candidate_ring1_weight),
                    ring2_weight=float(previnc_candidate_ring2_weight),
                    ring3_weight=float(previnc_candidate_ring3_weight),
                    forbidden_mask_hw=water_mask_hw,
                )
        return dec_tf.contiguous()

    mem_before_base, _, mem_after_base, _ = build_encoder_memory("none")
    dec_base = build_teacher_forced_decoder_input()
    mem_before_zero, _, mem_after_zero, _ = build_encoder_memory(str(encoder_memory_ablation_mode))
    dec_zero = build_teacher_forced_decoder_input()

    def maxdiff(a: torch.Tensor, b: torch.Tensor) -> float:
        return float((a.detach().float() - b.detach().float()).abs().max().item()) if a.numel() else 0.0

    rows: Dict[str, Any] = {
        "rollout_assumption": "teacher_forced_decoder_input_reconstruction",
        "encoder_memory_ablation_mode": str(encoder_memory_ablation_mode),
        "decoder_input_shape": "x".join(str(int(v)) for v in dec_base.shape),
        "memory_shape": "x".join(str(int(v)) for v in mem_before_base.shape),
        "decoder_fire_slot": int(dec_fb),
        "decoder_frontier_slot": "" if frontier_slot is None else int(frontier_slot),
        "decoder_previnc_slot": "" if prev_inc_slot is None else int(prev_inc_slot),
        "encoder_fire_channel_idx": int(fb),
        "max_abs_diff_decoder_input": maxdiff(dec_base, dec_zero),
        "max_abs_diff_dec_fire": maxdiff(dec_base[:, :, dec_fb], dec_zero[:, :, dec_fb]),
        "max_abs_diff_dec_t0_fire": maxdiff(dec_base[:, 0, dec_fb], dec_zero[:, 0, dec_fb]),
        "max_abs_diff_dec_t1_fire": (
            maxdiff(dec_base[:, 1, dec_fb], dec_zero[:, 1, dec_fb]) if T_out > 1 else 0.0
        ),
        "max_abs_diff_dec_weather": maxdiff(dec_base[:, :, 0:min(5, dec_base.size(2))], dec_zero[:, :, 0:min(5, dec_zero.size(2))]),
        "max_abs_diff_dec_frontier": (
            0.0 if frontier_slot is None else maxdiff(dec_base[:, :, frontier_slot], dec_zero[:, :, frontier_slot])
        ),
        "max_abs_diff_dec_previnc": (
            0.0 if prev_inc_slot is None else maxdiff(dec_base[:, :, prev_inc_slot], dec_zero[:, :, prev_inc_slot])
        ),
        "max_abs_diff_memory_before_baseline_vs_zero_run": maxdiff(mem_before_base, mem_before_zero),
        "max_abs_diff_memory_after_baseline_vs_zero_run": maxdiff(mem_after_base, mem_after_zero),
        "memory_before_abs_max": float(mem_before_base.detach().float().abs().max().item()),
        "memory_after_baseline_abs_max": float(mem_after_base.detach().float().abs().max().item()),
        "memory_after_zero_abs_max": float(mem_after_zero.detach().float().abs().max().item()),
        "t0_decoder_fire_equals_seed_maxdiff": maxdiff(dec_base[:, 0, dec_fb], seed_hw),
        "t1_decoder_fire_equals_gt_t0_acc_maxdiff": (
            maxdiff(dec_base[:, 1, dec_fb], target_mask_eff[:, 0]) if T_out > 1 else 0.0
        ),
    }

    for prefix, tensor in [
        ("decoder_input_baseline", dec_base),
        ("decoder_input_memory_zero", dec_zero),
        ("decoder_fire_baseline", dec_base[:, :, dec_fb]),
        ("decoder_weather_baseline", dec_base[:, :, 0:min(5, dec_base.size(2))]),
        ("memory_before_baseline", mem_before_base),
        ("memory_after_baseline", mem_after_base),
        ("memory_after_zero", mem_after_zero),
    ]:
        for k, v in _debug_tensor_stats(tensor).items():
            rows[f"{prefix}_{k}"] = v

    if frontier_slot is not None:
        for k, v in _debug_tensor_stats(dec_base[:, :, frontier_slot]).items():
            rows[f"decoder_frontier_baseline_{k}"] = v
    if prev_inc_slot is not None:
        for k, v in _debug_tensor_stats(dec_base[:, :, prev_inc_slot]).items():
            rows[f"decoder_previnc_baseline_{k}"] = v

    return rows


# =========================================================
# DATASET / COLLATE
# =========================================================

__all__ = [
    "encode_memory_and_padmask",
    "decoder_forward_with_optional_memmask",
    "rollout_autoregressive_increment",
    "_debug_tensor_stats",
    "debug_encoder_memory_ablation_tensors",
]
