#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
transformer_decoder.py

Multi-horizon decoder that can run:
- NON-CAUSAL self-attention over all decoder steps (direct multi-horizon prediction),
  OR causal (classic AR-style mask).

Key additions:
- Explicit step-id embedding (step_pos) with max_steps to avoid horizon collapse (t0 == t1).
- Extra time conditioning at output head (out_time_proj) so +60 and +120 can differ even if
  decoder_inputs are similar.
- Supports memory_key_padding_mask for padded encoder tokens.
- Uses reshape() where contiguity is not guaranteed.
- Causal mask built in float32 with -inf (safe under fp16/bf16).
"""

from __future__ import annotations
from typing import Optional

import torch
import torch.nn as nn


def build_spatiotemporal_causal_mask(T: int, S: int, device=None) -> torch.Tensor:
    """
    Build (T*S, T*S) additive causal mask for decoder self-attention.

    Policy:
      - Temporal causal: step t cannot attend to steps > t.
      - Spatial free within each step.

    Returns float32 mask:
      0.0   = allowed
      -inf  = blocked
    """
    if T <= 0 or S <= 0:
        raise ValueError(f"T and S must be > 0. Got T={T}, S={S}")

    base = torch.zeros((T, T), device=device, dtype=torch.float32)
    upper = torch.triu(torch.ones((T, T), device=device, dtype=torch.bool), diagonal=1)
    base = base.masked_fill(upper, float("-inf"))
    # Expand temporal mask over spatial tokens: (T,T,S,S) -> (T*S, T*S)
    mask = base.unsqueeze(-1).unsqueeze(-1).expand(T, T, S, S).reshape(T * S, T * S)
    return mask


class DecoderEmbedding(nn.Module):
    """
    Embed decoder query tokens at full HxW resolution.

    Accepts channel-last grids:
        grids:     [B, T, H, W, C_dec]
        rel_times: [B, T, 1]
    Returns:
        tgt_tokens: [B, T, S, D] where S = H*W
    """
    def __init__(
        self,
        *,
        embed_dim: int = 256,
        grid_size: int = 20,
        in_dec_channels: int = 1,
        dropout: float = 0.1,
        max_steps: int = 8,
        use_step_pos: bool = True,
    ):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.grid_size = int(grid_size)
        self.in_dec_channels = int(in_dec_channels)

        self.max_steps = int(max_steps)
        self.use_step_pos = bool(use_step_pos)

        if self.in_dec_channels <= 0:
            raise ValueError(f"in_dec_channels must be > 0, got {self.in_dec_channels}")
        if self.max_steps <= 0:
            raise ValueError(f"max_steps must be > 0, got {self.max_steps}")

        self.input_proj = nn.Linear(self.in_dec_channels, self.embed_dim, bias=True)
        self.time_proj = nn.Linear(1, self.embed_dim, bias=True)

        # Spatial positional embedding for S = H*W
        self.spatial_pos = nn.Parameter(
            torch.randn(self.grid_size * self.grid_size, self.embed_dim) * 0.02
        )

        # Explicit per-step embedding (horizon id), to avoid t0==t1 collapse
        if self.use_step_pos:
            self.step_pos = nn.Parameter(torch.randn(self.max_steps, self.embed_dim) * 0.02)
        else:
            self.register_parameter("step_pos", None)

        self.norm = nn.LayerNorm(self.embed_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, grids: torch.Tensor, rel_times: torch.Tensor) -> torch.Tensor:
        if grids.dim() != 5:
            raise ValueError(f"decoder grids must be [B,T,H,W,C], got {tuple(grids.shape)}")

        B, T, H, W, C = grids.shape
        if C != self.in_dec_channels:
            raise ValueError(f"decoder grids last dim must be C={self.in_dec_channels}, got {C}")
        if H != self.grid_size or W != self.grid_size:
            raise ValueError(f"Expected {self.grid_size}x{self.grid_size}, got {H}x{W}")
        if self.use_step_pos and T > self.max_steps:
            raise ValueError(f"T_out={T} exceeds max_steps={self.max_steps}. Increase max_steps.")

        if rel_times.dim() == 2:
            rel_times = rel_times.unsqueeze(-1)
        if rel_times.shape != (B, T, 1):
            raise ValueError(f"rel_times must be [B,T,1], got {tuple(rel_times.shape)}")

        rel_times = rel_times.to(dtype=grids.dtype)

        S = H * W
        x = self.input_proj(grids).reshape(B, T, S, self.embed_dim)      # [B,T,S,D]
        t = self.time_proj(rel_times).unsqueeze(2)                       # [B,T,1,D]
        p = self.spatial_pos.view(1, 1, S, self.embed_dim)               # [1,1,S,D]

        z = x + t + p

        if self.use_step_pos:
            sp = self.step_pos[:T].view(1, T, 1, self.embed_dim)         # [1,T,1,D]
            z = z + sp

        z = self.norm(z)
        return self.drop(z)


class FireTransformerDecoder(nn.Module):
    """
    Transformer decoder with full-res query tokens and compressed memory.

    Inputs:
        decoder_inputs: [B, T_out, C_dec, H, W]  OR  [B, T_out, H, W, C_dec]
        memory:         [B, K_mem, D_mem]        OR  [B, Hm, Wm, D_mem]
        rel_times:      [B, T_out, 1]
        memory_key_padding_mask (optional): [B, K_mem] bool
    Output:
        logits_new:     [B, T_out, H, W]  (NEW increment logits per step)
    """
    def __init__(
        self,
        *,
        embed_dim: int = 256,
        num_layers: int = 2,
        nhead: int = 4,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        grid_size: int = 20,
        mem_dim: Optional[int] = None,
        dec_in_channels: int = 1,
        # multi-horizon controls
        max_steps: int = 8,
        use_step_pos: bool = True,
        use_causal_mask: bool = True,   # default: NON-CAUSAL => direct multi-horizon
    ):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.grid_size = int(grid_size)
        self.mem_dim = int(mem_dim if mem_dim is not None else embed_dim)
        self.dec_in_channels = int(dec_in_channels)

        self.max_steps = int(max_steps)
        self.use_step_pos = bool(use_step_pos)
        self.use_causal_mask = bool(use_causal_mask)

        if self.dec_in_channels <= 0:
            raise ValueError(f"dec_in_channels must be > 0, got {self.dec_in_channels}")
        if self.max_steps <= 0:
            raise ValueError(f"max_steps must be > 0, got {self.max_steps}")

        self.decoder_embedding = DecoderEmbedding(
            embed_dim=self.embed_dim,
            grid_size=self.grid_size,
            in_dec_channels=self.dec_in_channels,
            dropout=dropout,
            max_steps=self.max_steps,
            use_step_pos=self.use_step_pos,
        )

        layer = nn.TransformerDecoderLayer(
            d_model=self.embed_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=num_layers)

        self.mem_proj = (
            nn.Identity()
            if self.mem_dim == self.embed_dim
            else nn.Linear(self.mem_dim, self.embed_dim, bias=True)
        )

        # extra time conditioning at output head (distinct from embedding time_proj)
        self.out_time_proj = nn.Linear(1, self.embed_dim, bias=True)

        self.out_drop = nn.Dropout(dropout)
        self.out_proj = nn.Linear(self.embed_dim, 1, bias=True)

    def _ensure_decoder_last(self, x: torch.Tensor) -> torch.Tensor:
        """
        Accept:
          - [B,T,C,H,W] (channel-first)
          - [B,T,H,W,C] (channel-last)
        Return:
          - [B,T,H,W,C]
        """
        if x.dim() != 5:
            raise ValueError(f"decoder_inputs must be 5D, got {tuple(x.shape)}")

        # channel-last
        if x.size(-1) == self.dec_in_channels:
            B, T, H, W, C = x.shape
            if H != self.grid_size or W != self.grid_size:
                raise ValueError(
                    f"decoder_inputs grid mismatch: got {H}x{W}, expected {self.grid_size}x{self.grid_size}"
                )
            return x.contiguous()

        # channel-first
        if x.size(2) == self.dec_in_channels:
            B, T, C, H, W = x.shape
            if H != self.grid_size or W != self.grid_size:
                raise ValueError(
                    f"decoder_inputs grid mismatch: got {H}x{W}, expected {self.grid_size}x{self.grid_size}"
                )
            return x.permute(0, 1, 3, 4, 2).contiguous()

        raise ValueError(
            f"decoder_inputs must be [B,T,C,H,W] or [B,T,H,W,C] with C={self.dec_in_channels}, got {tuple(x.shape)}"
        )

    def forward(
        self,
        decoder_inputs: torch.Tensor,
        memory: torch.Tensor,
        rel_times: torch.Tensor,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        decoder_inputs = self._ensure_decoder_last(decoder_inputs)  # [B,T,H,W,C]
        B, T_out, H, W, C = decoder_inputs.shape

        if T_out > self.max_steps:
            raise ValueError(f"T_out={T_out} exceeds max_steps={self.max_steps}. Increase max_steps.")

        if rel_times.dim() == 2:
            rel_times = rel_times.unsqueeze(-1)
        if rel_times.shape != (B, T_out, 1):
            raise ValueError(f"rel_times must be [B,T_out,1], got {tuple(rel_times.shape)}")
        rel_times = rel_times.to(dtype=decoder_inputs.dtype)

        S = H * W

        # tgt: [B, T_out*S, D]
        tgt = self.decoder_embedding(decoder_inputs, rel_times).reshape(B, T_out * S, self.embed_dim)

        # memory -> [B,K,D]
        if memory.dim() == 4:
            Bm, Hm, Wm, Dm = memory.shape
            if Bm != B:
                raise ValueError("memory batch mismatch")
            if Dm != self.mem_dim:
                raise ValueError(f"memory D={Dm} must equal mem_dim={self.mem_dim}")
            memory_tokens = memory.reshape(B, Hm * Wm, self.mem_dim)
        elif memory.dim() == 3:
            if memory.size(0) != B or memory.size(2) != self.mem_dim:
                raise ValueError(f"memory must be [B,K,D={self.mem_dim}], got {tuple(memory.shape)}")
            memory_tokens = memory
        else:
            raise ValueError(f"memory must be 3D or 4D, got {memory.dim()}D")

        mem = self.mem_proj(memory_tokens)

        if memory_key_padding_mask is not None:
            if memory_key_padding_mask.dim() != 2 or memory_key_padding_mask.size(0) != B:
                raise ValueError(f"memory_key_padding_mask must be [B,K], got {tuple(memory_key_padding_mask.shape)}")
            if memory_key_padding_mask.size(1) != mem.size(1):
                raise ValueError(
                    f"memory_key_padding_mask K={memory_key_padding_mask.size(1)} != memory K={mem.size(1)}"
                )
            memory_key_padding_mask = memory_key_padding_mask.to(device=mem.device, dtype=torch.bool)

        # causal vs non-causal self-attention across decoder steps
        tgt_mask = None
        if self.use_causal_mask:
            tgt_mask = build_spatiotemporal_causal_mask(T=T_out, S=S, device=tgt.device)  # float32 additive

        dec = self.decoder(
            tgt=tgt,
            memory=mem,
            tgt_mask=tgt_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        )  # [B, T_out*S, D]

        # reshape to [B,T,S,D], add extra time conditioning at head
        dec_ts = dec.reshape(B, T_out, S, self.embed_dim)                      # [B,T,S,D]
        head_t = self.out_time_proj(rel_times).unsqueeze(2)                    # [B,T,1,D]
        dec_ts = dec_ts + head_t

        logits_new = self.out_proj(self.out_drop(dec_ts)).reshape(B, T_out, H, W)
        return logits_new


if __name__ == "__main__":
    torch.manual_seed(0)

    B, T_out, H, W = 2, 2, 20, 20
    mem_dim = 256
    C_dec = 3

    dec_in = torch.randn(B, T_out, C_dec, H, W)
    rel = torch.tensor([1.0, 2.0]).view(1, T_out, 1).repeat(B, 1, 1)  # e.g., +60min, +120min

    K = 7 * 25
    mem = torch.randn(B, K, mem_dim)

    mem_kpm = torch.zeros(B, K, dtype=torch.bool)
    mem_kpm[1, -10:] = True

    dec = FireTransformerDecoder(
        embed_dim=256,
        num_layers=2,
        nhead=4,
        dim_feedforward=1024,
        dropout=0.1,
        grid_size=20,
        mem_dim=mem_dim,
        dec_in_channels=C_dec,
        max_steps=8,
        use_step_pos=True,
        use_causal_mask=False,   # direct multi-horizon
    )

    out = dec(decoder_inputs=dec_in, memory=mem, rel_times=rel, memory_key_padding_mask=mem_kpm)
    print("out:", tuple(out.shape))