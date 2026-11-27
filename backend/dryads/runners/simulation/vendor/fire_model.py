#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fire_model.py  (GENERIC MULTI-HORIZON ENCODER + DECODER)

Matches:
- SpatialEncoder
- TemporalTokenEncoder with compressed-grid local mixer
- FireTransformerDecoder (generic multi-step, no two_head)

Notes:
- This module only defines the encoder/decoder forward path.
- AR rollout / scheduled sampling semantics are handled in train_utils_tiles.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from spatial_encoder import SpatialEncoder
from temporal_encoder_tokens import TemporalTokenEncoder
from transformer_decoder import FireTransformerDecoder


@dataclass
class FireModelConfig:
    grid_size: int = 30
    in_channels: int = 7
    future_steps: int = 2
    dec_in_channels: int = 1
    require_decoder_inputs: bool = True
    return_aux: bool = False


class FireSpatioTemporalModel(nn.Module):
    """
    Spatio-temporal encoder + generic multi-horizon transformer decoder.

    Encoder:
      x_enc -> SpatialEncoder -> TemporalTokenEncoder -> memory tokens [B, K, D]

    Decoder:
      decoder_inputs + rel_times_dec + memory -> logits_new [B, T_out, H, W]
    """
    def __init__(
        self,
        cfg: FireModelConfig,
        spatial_kwargs: Optional[Dict[str, Any]] = None,
        temporal_kwargs: Optional[Dict[str, Any]] = None,
        decoder_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg

        spatial_kwargs = dict(spatial_kwargs or {})
        temporal_kwargs = dict(temporal_kwargs or {})
        decoder_kwargs = dict(decoder_kwargs or {})

        if int(cfg.future_steps) <= 0:
            raise ValueError(f"cfg.future_steps must be > 0, got {cfg.future_steps}")

        # -------------------------
        # Spatial encoder
        # -------------------------
        spatial_kwargs.pop("in_channels", None)
        spatial_kwargs.pop("grid_size", None)

        if "nhead" in spatial_kwargs and ("nhead_local" not in spatial_kwargs) and ("nhead_pool" not in spatial_kwargs):
            n = int(spatial_kwargs.pop("nhead"))
            spatial_kwargs["nhead_local"] = n
            spatial_kwargs["nhead_pool"] = n

        self.spatial = SpatialEncoder(
            in_channels=int(cfg.in_channels),
            grid_size=int(cfg.grid_size),
            **spatial_kwargs,
        )

        self.spatial_dim = int(self.spatial.embed_dim)
        self.N = int(self.spatial.num_tokens)

        # -------------------------
        # Temporal token encoder
        # -------------------------
        temporal_kwargs.setdefault("token_grid_shape", self.spatial.token_grid_shape)
        temporal_kwargs.setdefault("use_spatial_mixer", True)

        self.temporal = TemporalTokenEncoder(
            d_in=self.spatial_dim,
            **temporal_kwargs,
        )
        self.temporal_dim = int(self.temporal.d_out)

        # -------------------------
        # Decoder
        # -------------------------
        decoder_kwargs.pop("embed_dim", None)
        decoder_kwargs.pop("mem_dim", None)
        decoder_kwargs.pop("grid_size", None)

        decoder_kwargs.setdefault("dec_in_channels", int(cfg.dec_in_channels))
        decoder_kwargs.setdefault("max_steps", int(cfg.future_steps))
        decoder_kwargs.setdefault("use_step_pos", True)

        self.decoder = FireTransformerDecoder(
            embed_dim=self.temporal_dim,
            mem_dim=self.temporal_dim,
            grid_size=int(cfg.grid_size),
            **decoder_kwargs,
        )

        max_steps = int(getattr(self.decoder, "max_steps", cfg.future_steps))
        if max_steps < int(cfg.future_steps):
            raise ValueError(f"decoder max_steps={max_steps} must be >= cfg.future_steps={cfg.future_steps}")

    @staticmethod
    def _ensure_time_3d(t: torch.Tensor, name: str) -> torch.Tensor:
        if t is None:
            raise ValueError(f"{name} is required.")
        if t.dim() == 2:
            return t.unsqueeze(-1)
        if t.dim() == 3 and t.size(-1) == 1:
            return t
        raise ValueError(f"{name} must be [B,T] or [B,T,1], got {tuple(t.shape)}")

    def _ensure_dec_in_5d(self, x: torch.Tensor, name: str = "x_dec_in") -> torch.Tensor:
        if x is None:
            raise ValueError(f"{name} is required.")

        C_dec = int(self.cfg.dec_in_channels)

        if x.dim() == 5:
            if x.size(2) == C_dec:
                return x.contiguous()
            if x.size(-1) == C_dec:
                return x.permute(0, 1, 4, 2, 3).contiguous()
            raise ValueError(f"{name} must have C_dec={C_dec} at dim=2 or dim=-1, got {tuple(x.shape)}")

        if x.dim() == 4:
            if C_dec != 1:
                raise ValueError(f"{name} provided as [B,T,H,W] but cfg.dec_in_channels={C_dec} != 1")
            return x.unsqueeze(2).contiguous()

        raise ValueError(f"{name} must be [B,T,C,H,W], [B,T,H,W,C], or [B,T,H,W], got {tuple(x.shape)}")

    @staticmethod
    def _flatten_memory(mem: torch.Tensor) -> torch.Tensor:
        if mem.dim() != 4:
            raise ValueError(f"mem must be [B,T,N,D], got {tuple(mem.shape)}")
        B, T, N, D = mem.shape
        return mem.reshape(B, T * N, D).contiguous()

    def _build_memory_key_padding_mask(
        self,
        lengths: Optional[torch.Tensor],
        T_enc: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        if lengths is None:
            return None
        if lengths.dim() != 1:
            raise ValueError(f"lengths must be [B], got {tuple(lengths.shape)}")

        lengths = lengths.to(device=device, dtype=torch.long)

        if torch.any(lengths > T_enc):
            raise ValueError(f"lengths has values > T_enc (max={int(lengths.max())}, T_enc={T_enc})")

        B = lengths.size(0)
        t_idx = torch.arange(T_enc, device=device).view(1, T_enc).expand(B, T_enc)
        pad_t = t_idx >= lengths.view(B, 1)

        pad_mem = pad_t.unsqueeze(-1).expand(B, T_enc, self.N).reshape(B, T_enc * self.N)
        return pad_mem.to(dtype=torch.bool)

    def encode_spatial(self, x_enc: torch.Tensor) -> torch.Tensor:
        if x_enc.dim() != 5:
            raise ValueError(f"x_enc must be [B,T,C,H,W], got {tuple(x_enc.shape)}")
        B, T, C, H, W = x_enc.shape
        if H != self.cfg.grid_size or W != self.cfg.grid_size:
            raise ValueError(f"Expected {self.cfg.grid_size}x{self.cfg.grid_size}, got {H}x{W}")
        if C != self.cfg.in_channels:
            raise ValueError(f"Expected encoder C={self.cfg.in_channels}, got {C}")
        tokens = self.spatial(x_enc)
        if tokens.shape[:3] != (B, T, self.N):
            raise RuntimeError(f"SpatialEncoder returned {tuple(tokens.shape)}; expected [B,T,N,D] with N={self.N}")
        return tokens

    def encode_temporal(
        self,
        tokens: torch.Tensor,
        rel_times_enc: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        rel3 = self._ensure_time_3d(rel_times_enc, "rel_times_enc")
        if lengths is not None:
            if lengths.dim() != 1 or lengths.size(0) != tokens.size(0):
                raise ValueError(f"lengths must be [B], got {tuple(lengths.shape)}")
            lengths = lengths.to(device=tokens.device, dtype=torch.long)
        return self.temporal(tokens, rel3, lengths=lengths)

    def forward(
        self,
        x_enc: torch.Tensor,
        rel_times_enc: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
        x_dec_in: Optional[torch.Tensor] = None,
        rel_times_dec: Optional[torch.Tensor] = None,
        return_aux: Optional[bool] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        if return_aux is None:
            return_aux = bool(self.cfg.return_aux)

        z_sp = self.encode_spatial(x_enc)
        z_tmp = self.encode_temporal(z_sp, rel_times_enc, lengths)
        B, T_enc, _, _ = z_tmp.shape

        mem = self._flatten_memory(z_tmp)
        mem_kpm = self._build_memory_key_padding_mask(lengths, T_enc=T_enc, device=mem.device)

        if self.cfg.require_decoder_inputs:
            if x_dec_in is None or rel_times_dec is None:
                raise ValueError("Provide x_dec_in and rel_times_dec (decoder inputs required).")
        else:
            raise NotImplementedError("This model requires decoder inputs.")

        x_dec_in_5d = self._ensure_dec_in_5d(x_dec_in, "x_dec_in")
        rel_dec_3d = self._ensure_time_3d(rel_times_dec, "rel_times_dec")

        if x_dec_in_5d.size(0) != B or rel_dec_3d.size(0) != B:
            raise ValueError("Batch size mismatch among encoder/decoder tensors.")
        if x_dec_in_5d.size(1) != rel_dec_3d.size(1):
            raise ValueError("T_out mismatch between x_dec_in and rel_times_dec.")
        if int(x_dec_in_5d.size(1)) != int(self.cfg.future_steps):
            raise ValueError(f"Expected T_out={self.cfg.future_steps}, got {x_dec_in_5d.size(1)}")
        if x_dec_in_5d.size(-2) != self.cfg.grid_size or x_dec_in_5d.size(-1) != self.cfg.grid_size:
            raise ValueError("Decoder grid size mismatch.")
        if x_dec_in_5d.size(2) != int(self.cfg.dec_in_channels):
            raise ValueError("Decoder channel mismatch vs cfg.dec_in_channels.")

        logits_new = self.decoder(
            decoder_inputs=x_dec_in_5d,
            memory=mem,
            rel_times=rel_dec_3d,
            memory_key_padding_mask=mem_kpm,
        )

        if logits_new.dim() != 4 or logits_new.size(1) != int(self.cfg.future_steps):
            raise RuntimeError(f"Decoder must return [B,{self.cfg.future_steps},H,W], got {tuple(logits_new.shape)}")

        if not return_aux:
            return logits_new

        aux = {
            "tokens_spatial": z_sp,
            "tokens_temporal": z_tmp,
            "memory": mem,
            "memory_key_padding_mask": mem_kpm,
        }
        return logits_new, aux

    @staticmethod
    def bce_with_logits(
        logits: torch.Tensor,
        target: torch.Tensor,
        pos_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if logits.shape != target.shape:
            raise ValueError(f"logits shape {tuple(logits.shape)} != target shape {tuple(target.shape)}")
        target = target.float()
        if pos_weight is not None:
            return F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)
        return F.binary_cross_entropy_with_logits(logits, target)