#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
spatial_encoder.py
------------------
Spatial encoder for fixed-size 20x20 tiles with:
  - per-cell channel mixing (1x1 conv stem)
  - local self-attention on full 20x20 tokens using an additive Chebyshev mask
  - learned compression via latent cross-attention pooling to an (Gh,Gw) token grid

Key update (for your Optuna / architecture):
  - Separate attention heads:
      nhead_local for neighborhood self-attention blocks
      nhead_pool  for latent pooling cross-attention
  - Separate pool MLP/dropout knobs:
      pool_mlp_ratio, pool_dropout (can differ from local blocks)

Returns compressed tokens of shape:
  - if input is [B,T,C,H,W] -> [B,T,N,D]
  - if input is [B*T,C,H,W] -> [B*T,N,D]

Fire-model compatibility:
  - exposes .embed_dim
  - exposes .token_grid_shape = (Gh, Gw)
  - exposes .num_tokens
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import torch
import torch.nn as nn


# -----------------------------
# Shape helpers
# -----------------------------
def _as_btchw(x: torch.Tensor) -> Tuple[torch.Tensor, int, int, int, int]:
    """
    Normalize input to (B*T, C, H, W).
    Accepts:
      - (B, T, C, H, W)
      - (B*T, C, H, W)
    Returns:
      x_bt: (B*T, C, H, W), B, T, H, W

    Notes:
      - In 4D mode we return B=BT, T=1. Caller must treat it as "no time dimension".
    """
    if x.dim() == 5:
        B, T, C, H, W = x.shape
        return x.reshape(B * T, C, H, W), B, T, H, W
    if x.dim() == 4:
        BT, C, H, W = x.shape
        return x, BT, 1, H, W
    raise ValueError(f"Expected x dim 4 or 5, got {x.dim()} with shape {tuple(x.shape)}")


# -----------------------------
# Local attention mask (Chebyshev)
# -----------------------------
def build_chebyshev_local_attn_mask(H: int, W: int, radius: int, device=None, dtype=None) -> torch.Tensor:
    """
    Additive attention mask of shape (S,S), S=H*W, for nn.MultiheadAttention(attn_mask=...):
      - 0.0   => allowed
      - -inf  => blocked

    Chebyshev neighborhood: allow if max(|dy|,|dx|) <= radius.
    """
    if radius < 0:
        raise ValueError(f"radius must be >= 0, got {radius}")
    if H <= 0 or W <= 0:
        raise ValueError(f"H,W must be > 0, got {H},{W}")

    ys = torch.arange(H, device=device)
    xs = torch.arange(W, device=device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")  # (H,W)
    coords = torch.stack([gy.reshape(-1), gx.reshape(-1)], dim=1)  # (S,2)

    dy = coords[:, 0].unsqueeze(1) - coords[:, 0].unsqueeze(0)  # (S,S)
    dx = coords[:, 1].unsqueeze(1) - coords[:, 1].unsqueeze(0)  # (S,S)
    d = torch.maximum(dy.abs(), dx.abs())                        # (S,S)

    allowed = d <= radius
    mask = torch.full((H * W, H * W), float("-inf"), device=device, dtype=dtype)
    mask = mask.masked_fill(allowed, 0.0)
    return mask


def build_chebyshev_dist_buckets(H: int, W: int, num_buckets: int = 5, device=None) -> torch.Tensor:
    """
    Chebyshev distance buckets (S,S) int64 in [0..num_buckets-1].
    Kept as a stable primitive for future pairwise bias if you ever add it.
    """
    if num_buckets <= 0:
        raise ValueError(f"num_buckets must be > 0, got {num_buckets}")
    if H <= 0 or W <= 0:
        raise ValueError(f"H,W must be > 0, got {H},{W}")

    ys = torch.arange(H, device=device)
    xs = torch.arange(W, device=device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    coords = torch.stack([gy.reshape(-1), gx.reshape(-1)], dim=1)  # (S,2)

    dy = coords[:, 0].unsqueeze(1) - coords[:, 0].unsqueeze(0)
    dx = coords[:, 1].unsqueeze(1) - coords[:, 1].unsqueeze(0)
    d = torch.maximum(dy.abs(), dx.abs())

    buckets = torch.clamp(d, 0, num_buckets - 1).to(torch.long)
    return buckets


# -----------------------------
# Blocks
# -----------------------------
class SelfAttnBlock(nn.Module):
    """
    Transformer block over spatial tokens per frame: (BT, S, D) -> (BT, S, D)
    with optional additive attention mask (S,S).
    """
    def __init__(self, dim: int, nhead: int, mlp_ratio: float, dropout: float):
        super().__init__()
        if dim % nhead != 0:
            raise ValueError(f"embed dim must be divisible by nhead. Got dim={dim}, nhead={nhead}")

        self.attn = nn.MultiheadAttention(dim, nhead, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

        hidden = max(1, int(dim * float(mlp_ratio)))
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.norm1(x)
        a, _ = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        x = x + a
        h = self.norm2(x)
        x = x + self.ffn(h)
        return x


class LatentGridPool(nn.Module):
    """
    Learned pooling via cross-attention:
      queries: learnable latent tokens arranged as out_grid (Gh*Gw)
      keys/values: full spatial tokens (S=H*W)

    Input:  (BT, S, D)
    Output: (BT, N, D) where N=Gh*Gw
    """
    def __init__(
        self,
        dim: int,
        out_grid: Tuple[int, int],
        nhead: int,
        dropout: float,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()
        Gh, Gw = out_grid
        if Gh <= 0 or Gw <= 0:
            raise ValueError(f"out_grid must be positive, got {out_grid}")
        if dim % nhead != 0:
            raise ValueError(f"embed dim must be divisible by nhead. Got dim={dim}, nhead={nhead}")

        self.out_grid = (int(Gh), int(Gw))
        self.N = self.out_grid[0] * self.out_grid[1]

        self.latent = nn.Parameter(torch.randn(self.N, dim) * 0.02)
        self.latent_pos = nn.Parameter(torch.randn(self.N, dim) * 0.02)

        self.q_norm = nn.LayerNorm(dim)
        self.kv_norm = nn.LayerNorm(dim)
        self.cross = nn.MultiheadAttention(dim, nhead, dropout=dropout, batch_first=True)

        self.ffn_norm = nn.LayerNorm(dim)
        hidden = max(1, int(dim * float(mlp_ratio)))
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        BT, S, D = tokens.shape
        kv = self.kv_norm(tokens)

        q = (self.latent + self.latent_pos).unsqueeze(0).expand(BT, -1, -1)  # (BT, N, D)
        qn = self.q_norm(q)

        out, _ = self.cross(qn, kv, kv, need_weights=False)  # (BT, N, D)
        z = q + out
        z = z + self.ffn(self.ffn_norm(z))
        return z


# -----------------------------
# Spatial Encoder
# -----------------------------
class SpatialEncoder(nn.Module):
    """
    Spatial encoder for fixed grid_size x grid_size tiles (default 20x20).

    Input:
      x: [B,T,C,H,W] or [B*T,C,H,W]
    Output:
      tokens: [B,T,N,D]  (if input had T)
      or      [B*T,N,D]  (if input was 4D)

    N = out_grid[0] * out_grid[1]
    D = embed_dim
    """
    def __init__(
        self,
        in_channels: int,
        embed_dim: int = 128,
        out_grid: Tuple[int, int] = (5, 5),
        grid_size: int = 20,
        local_radius: int = 2,
        spatial_layers: int = 1,
        nhead_local: int = 4,
        nhead_pool: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        # NEW: pool-specific knobs (match Optuna)
        pool_mlp_ratio: Optional[float] = None,
        pool_dropout: Optional[float] = None,
        dist_num_buckets: int = 5,
        stem_norm: bool = True,
    ):
        super().__init__()

        if in_channels <= 0:
            raise ValueError(f"in_channels must be > 0, got {in_channels}")
        if embed_dim <= 0:
            raise ValueError(f"embed_dim must be > 0, got {embed_dim}")
        if grid_size <= 0:
            raise ValueError(f"grid_size must be > 0, got {grid_size}")
        if spatial_layers < 0:
            raise ValueError(f"spatial_layers must be >= 0, got {spatial_layers}")
        if local_radius < 0:
            raise ValueError(f"local_radius must be >= 0, got {local_radius}")
        if nhead_local <= 0 or nhead_pool <= 0:
            raise ValueError(f"nhead_local and nhead_pool must be > 0, got {nhead_local}, {nhead_pool}")
        if embed_dim % nhead_local != 0:
            raise ValueError(
                f"embed_dim must be divisible by nhead_local. Got embed_dim={embed_dim}, nhead_local={nhead_local}"
            )
        if embed_dim % nhead_pool != 0:
            raise ValueError(
                f"embed_dim must be divisible by nhead_pool. Got embed_dim={embed_dim}, nhead_pool={nhead_pool}"
            )

        self.in_channels = int(in_channels)
        self.embed_dim = int(embed_dim)
        self.out_grid = (int(out_grid[0]), int(out_grid[1]))
        self.grid_size = int(grid_size)
        self.local_radius = int(local_radius)
        self.dist_num_buckets = int(dist_num_buckets)

        self.nhead_local = int(nhead_local)
        self.nhead_pool = int(nhead_pool)

        self.mlp_ratio = float(mlp_ratio)
        self.dropout = float(dropout)
        self.pool_mlp_ratio = float(self.mlp_ratio if pool_mlp_ratio is None else pool_mlp_ratio)
        self.pool_dropout = float(self.dropout if pool_dropout is None else pool_dropout)

        # Per-cell embedding (channel mixing only)
        stem = [
            nn.Conv2d(self.in_channels, self.embed_dim, kernel_size=1, bias=True),
            nn.GELU(),
        ]
        if stem_norm:
            stem.append(nn.GroupNorm(num_groups=1, num_channels=self.embed_dim))  # LN-like over channels
        self.stem = nn.Sequential(*stem)

        # Absolute positional embedding for full-grid tokens (S=H*W)
        S = self.grid_size * self.grid_size
        self.pos_in = nn.Parameter(torch.randn(S, self.embed_dim) * 0.02)

        self.drop = nn.Dropout(self.dropout)

        # Neighborhood self-attention blocks (use nhead_local)
        self.blocks = nn.ModuleList(
            [SelfAttnBlock(self.embed_dim, self.nhead_local, self.mlp_ratio, self.dropout) for _ in range(spatial_layers)]
        )

        # Latent pooling (use nhead_pool + pool-specific MLP/dropout)
        self.pool = LatentGridPool(
            dim=self.embed_dim,
            out_grid=self.out_grid,
            nhead=self.nhead_pool,
            dropout=self.pool_dropout,
            mlp_ratio=self.pool_mlp_ratio,
        )

        # Static local attention mask (additive float mask)
        attn_mask = build_chebyshev_local_attn_mask(
            H=self.grid_size, W=self.grid_size, radius=self.local_radius, device="cpu", dtype=torch.float32
        )
        self.register_buffer("local_attn_mask", attn_mask, persistent=False)

        # Static distance buckets table (not used directly yet)
        dist_buckets = build_chebyshev_dist_buckets(
            H=self.grid_size, W=self.grid_size, num_buckets=self.dist_num_buckets, device="cpu"
        )
        self.register_buffer("dist_buckets", dist_buckets, persistent=False)

    @property
    def token_grid_shape(self) -> Tuple[int, int]:
        return self.out_grid

    @property
    def num_tokens(self) -> int:
        Gh, Gw = self.out_grid
        return int(Gh * Gw)

    def _check_hw(self, H: int, W: int) -> None:
        if H != self.grid_size or W != self.grid_size:
            raise ValueError(f"Expected {self.grid_size}x{self.grid_size}, got {H}x{W}")

    def forward(
        self,
        x: torch.Tensor,
        return_grid: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        x: [B,T,C,H,W] or [B*T,C,H,W]

        returns:
          tokens:      [B,T,N,D] or [B*T,N,D]
          tokens_grid: [B,T,Gh,Gw,D] if return_grid=True (only if input is 5D)
        """
        x_bt, B, T, H, W = _as_btchw(x)
        self._check_hw(H, W)

        if x_bt.size(1) != self.in_channels:
            raise ValueError(f"Expected C={self.in_channels}, got {x_bt.size(1)}")

        # (BT,C,H,W) -> (BT,D,H,W)
        z = self.stem(x_bt)

        # (BT,D,H,W) -> (BT,S,D)
        z = z.flatten(2).transpose(1, 2).contiguous()

        # Cast pos embedding to runtime dtype/device (important under AMP)
        z = z + self.pos_in.to(device=z.device, dtype=z.dtype).unsqueeze(0)
        z = self.drop(z)

        # Local attention mask on same device/dtype as z
        attn_mask = self.local_attn_mask.to(device=z.device, dtype=z.dtype)

        for blk in self.blocks:
            z = blk(z, attn_mask=attn_mask)  # (BT,S,D)

        # Compress to (BT,N,D)
        pooled = self.pool(z)  # (BT,N,D)

        # If original input was 4D, return (BT,N,D)
        if x.dim() == 4:
            if return_grid:
                raise ValueError("return_grid=True requires 5D input [B,T,C,H,W].")
            return pooled

        # Otherwise reshape back to (B,T,N,D)
        pooled = pooled.view(B, T, self.num_tokens, self.embed_dim).contiguous()

        if not return_grid:
            return pooled

        Gh, Gw = self.out_grid
        pooled_grid = pooled.view(B, T, Gh, Gw, self.embed_dim).contiguous()
        return pooled, pooled_grid


# -----------------------------
# Minimal sanity test
# -----------------------------
if __name__ == "__main__":
    torch.manual_seed(0)

    B, T, C, H, W = 2, 6, 7, 20, 20
    x = torch.randn(B, T, C, H, W)

    enc = SpatialEncoder(
        in_channels=C,
        embed_dim=128,
        out_grid=(10, 10),
        grid_size=20,
        local_radius=2,
        spatial_layers=2,
        nhead_local=4,
        nhead_pool=2,
        mlp_ratio=4.0,
        dropout=0.1,
        pool_mlp_ratio=6.0,
        pool_dropout=0.05,
        dist_num_buckets=5,
        stem_norm=True,
    )

    tokens, tokens_grid = enc(x, return_grid=True)
    print("x:", tuple(x.shape))
    print("tokens:", tuple(tokens.shape))             # (B,T,N,128)
    print("tokens_grid:", tuple(tokens_grid.shape))   # (B,T,Gh,Gw,128)

    # 4D mode
    x4 = x.reshape(B * T, C, H, W)
    t4 = enc(x4)
    print("x4:", tuple(x4.shape))
    print("t4:", tuple(t4.shape))  # (B*T,N,128)
