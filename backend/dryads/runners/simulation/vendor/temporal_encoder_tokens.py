# temporal_encoder_tokens.py
from __future__ import annotations

from typing import Optional, Literal, Tuple

import torch
import torch.nn as nn

from spatial_encoder import build_chebyshev_local_attn_mask


class _TemporalSelfAttnBlock(nn.Module):
    """
    Temporal attention block over time for each compressed token position.
    Input:  [B*N, T, D]
    Output: [B*N, T, D]
    """
    def __init__(
        self,
        dim: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float,
        norm_first: bool = True,
    ):
        super().__init__()
        if dim % nhead != 0:
            raise ValueError(f"dim={dim} must be divisible by nhead={nhead}")

        self.norm_first = bool(norm_first)

        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

        self.ffn = nn.Sequential(
            nn.Linear(dim, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,                          # [B*N, T, D]
        key_padding_mask: Optional[torch.Tensor] = None,  # [B*N, T] bool
    ) -> torch.Tensor:
        if self.norm_first:
            h = self.norm1(x)
            a, _ = self.attn(
                h, h, h,
                key_padding_mask=key_padding_mask,
                need_weights=False,
            )
            x = x + a
            h = self.norm2(x)
            x = x + self.ffn(h)
            return x

        a, _ = self.attn(
            x, x, x,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = self.norm1(x + a)
        x = self.norm2(x + self.ffn(x))
        return x


class _CompressedGridLocalBlock(nn.Module):
    """
    Local spatial attention block over compressed tokens for each time step.
    Input:  [B*T, N, D]
    Output: [B*T, N, D]
    """
    def __init__(
        self,
        dim: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float,
        norm_first: bool = True,
    ):
        super().__init__()
        if dim % nhead != 0:
            raise ValueError(f"dim={dim} must be divisible by nhead={nhead}")

        self.norm_first = bool(norm_first)

        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

        self.ffn = nn.Sequential(
            nn.Linear(dim, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,                  # [B*T, N, D]
        attn_mask: Optional[torch.Tensor] = None,  # [N, N] additive float mask
    ) -> torch.Tensor:
        if self.norm_first:
            h = self.norm1(x)
            a, _ = self.attn(
                h, h, h,
                attn_mask=attn_mask,
                need_weights=False,
            )
            x = x + a
            h = self.norm2(x)
            x = x + self.ffn(h)
            return x

        a, _ = self.attn(
            x, x, x,
            attn_mask=attn_mask,
            need_weights=False,
        )
        x = self.norm1(x + a)
        x = self.norm2(x + self.ffn(x))
        return x


class TemporalTokenEncoder(nn.Module):
    """
    Spatio-temporal encoder over COMPRESSED spatial tokens.

    Input:
        tokens:    [B, T, N, D_in]
        rel_times: [B, T, 1] or [B, T]
        lengths:   [B] optional

    Output:
        out:       [B, T, N, D_out]

    New behavior:
    - Temporal attention over time for each token position.
    - Local compressed-grid attention across neighboring token regions at each time step.
    - Interleaved per layer.

    This keeps the external contract identical to the previous encoder, so the
    rest of the pipeline can continue to flatten [B,T,N,D] -> [B,T*N,D].
    """

    def __init__(
        self,
        d_in: int,
        d_out: int = 256,
        nhead: int = 4,
        num_layers: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        time_embed: Literal["linear", "mlp", "fourier"] = "mlp",
        fourier_k: int = 16,
        norm_first: bool = True,
        # NEW
        token_grid_shape: Optional[Tuple[int, int]] = None,
        use_spatial_mixer: bool = True,
        spatial_nhead: Optional[int] = None,
        spatial_dim_feedforward: Optional[int] = None,
        spatial_dropout: Optional[float] = None,
        spatial_local_radius: int = 1,
    ):
        super().__init__()

        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.time_embed_type = str(time_embed)
        self.fourier_k = int(fourier_k)
        self.num_layers = int(num_layers)

        self.use_spatial_mixer = bool(use_spatial_mixer)
        self.norm_first = bool(norm_first)

        spatial_nhead = int(nhead if spatial_nhead is None else spatial_nhead)
        spatial_dim_feedforward = int(
            dim_feedforward if spatial_dim_feedforward is None else spatial_dim_feedforward
        )
        spatial_dropout = float(dropout if spatial_dropout is None else spatial_dropout)

        if self.d_out % int(nhead) != 0:
            raise ValueError(f"d_out={self.d_out} must be divisible by temporal nhead={nhead}")
        if self.d_out % spatial_nhead != 0:
            raise ValueError(f"d_out={self.d_out} must be divisible by spatial_nhead={spatial_nhead}")

        self.in_proj = (
            nn.Identity()
            if self.d_in == self.d_out
            else nn.Linear(self.d_in, self.d_out, bias=True)
        )

        # scalar time -> d_out
        if self.time_embed_type == "linear":
            self.time_embed = nn.Linear(1, self.d_out, bias=True)
            self.time_proj = None
        elif self.time_embed_type == "mlp":
            self.time_embed = nn.Sequential(
                nn.Linear(1, self.d_out, bias=True),
                nn.GELU(),
                nn.Linear(self.d_out, self.d_out, bias=True),
            )
            self.time_proj = None
        elif self.time_embed_type == "fourier":
            if self.fourier_k <= 0:
                raise ValueError(f"fourier_k must be > 0, got {self.fourier_k}")
            self.time_embed = None
            self.time_proj = nn.Linear(2 * self.fourier_k, self.d_out, bias=True)
        else:
            raise ValueError("time_embed must be one of: ['linear', 'mlp', 'fourier']")

        self.ln = nn.LayerNorm(self.d_out)
        self.drop = nn.Dropout(dropout)

        self.temporal_blocks = nn.ModuleList([
            _TemporalSelfAttnBlock(
                dim=self.d_out,
                nhead=int(nhead),
                dim_feedforward=int(dim_feedforward),
                dropout=float(dropout),
                norm_first=self.norm_first,
            )
            for _ in range(self.num_layers)
        ])

        if self.use_spatial_mixer:
            if token_grid_shape is None:
                raise ValueError("token_grid_shape is required when use_spatial_mixer=True")
            Gh, Gw = int(token_grid_shape[0]), int(token_grid_shape[1])
            if Gh <= 0 or Gw <= 0:
                raise ValueError(f"token_grid_shape must be positive, got {token_grid_shape}")

            self.token_grid_shape = (Gh, Gw)
            self.num_tokens_expected = Gh * Gw
            self.spatial_local_radius = int(spatial_local_radius)

            attn_mask = build_chebyshev_local_attn_mask(
                H=Gh,
                W=Gw,
                radius=self.spatial_local_radius,
                device="cpu",
                dtype=torch.float32,
            )
            self.register_buffer("spatial_local_attn_mask", attn_mask, persistent=False)

            self.spatial_blocks = nn.ModuleList([
                _CompressedGridLocalBlock(
                    dim=self.d_out,
                    nhead=spatial_nhead,
                    dim_feedforward=spatial_dim_feedforward,
                    dropout=spatial_dropout,
                    norm_first=self.norm_first,
                )
                for _ in range(self.num_layers)
            ])
        else:
            self.token_grid_shape = None
            self.num_tokens_expected = None
            self.spatial_local_radius = 0
            self.register_buffer("spatial_local_attn_mask", torch.empty(0), persistent=False)
            self.spatial_blocks = nn.ModuleList()

    def _fourier_features(self, rel_times: torch.Tensor) -> torch.Tensor:
        """
        rel_times: [B, T, 1] hours
        returns:   [B, T, 2K]
        """
        t = rel_times.squeeze(-1)  # [B,T]
        k = torch.arange(self.fourier_k, device=t.device, dtype=t.dtype)
        freqs = (2.0 ** k) * torch.pi
        angles = t.unsqueeze(-1) * freqs.view(1, 1, -1)
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)

    def forward(
        self,
        tokens: torch.Tensor,                 # [B, T, N, D_in]
        rel_times: torch.Tensor,              # [B, T, 1] or [B, T]
        lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if tokens.dim() != 4:
            raise ValueError(f"tokens must be [B,T,N,D], got {tuple(tokens.shape)}")

        if rel_times.dim() == 2:
            rel_times = rel_times.unsqueeze(-1)
        if rel_times.dim() != 3 or rel_times.size(-1) != 1:
            raise ValueError(f"rel_times must be [B,T,1] or [B,T], got {tuple(rel_times.shape)}")

        B, T, N, Din = tokens.shape
        if Din != self.d_in:
            raise ValueError(f"Expected D_in={self.d_in}, got {Din}")
        if rel_times.size(0) != B or rel_times.size(1) != T:
            raise ValueError(
                f"rel_times must match tokens B,T. tokens={(B,T)}, rel_times={tuple(rel_times.shape)}"
            )

        if self.use_spatial_mixer and N != int(self.num_tokens_expected):
            raise ValueError(
                f"Compressed token count mismatch: got N={N}, expected {self.num_tokens_expected} "
                f"from token_grid_shape={self.token_grid_shape}"
            )

        if lengths is not None:
            if lengths.dim() != 1 or lengths.size(0) != B:
                raise ValueError(f"lengths must be [B], got {tuple(lengths.shape)}")
            lengths = lengths.to(device=tokens.device, dtype=torch.long).clamp_min(1).clamp_max(T)

        # 1) project features
        x = self.in_proj(tokens)  # [B,T,N,D_out]

        # 2) add time embedding
        if self.time_embed_type in ("linear", "mlp"):
            t_emb = self.time_embed(rel_times)  # [B,T,D_out]
        else:
            feats = self._fourier_features(rel_times)  # [B,T,2K]
            t_emb = self.time_proj(feats)              # [B,T,D_out]

        x = x + t_emb.unsqueeze(2)
        x = self.ln(x)
        x = self.drop(x)

        # padding mask over time
        valid_bt = None
        pad_mask_bn = None
        if lengths is not None:
            t_idx = torch.arange(T, device=tokens.device).view(1, T).expand(B, T)
            pad_bt = t_idx >= lengths.view(B, 1)               # [B,T] True = padded
            valid_bt = (~pad_bt).to(dtype=x.dtype)             # [B,T]
            x = x * valid_bt.view(B, T, 1, 1)

            # temporal attention runs on [B*N, T, D]
            pad_mask_bn = pad_bt.repeat_interleave(N, dim=0)   # [B*N, T]

        # 3) interleaved temporal + compressed-grid local mixing
        for i in range(self.num_layers):
            # temporal mixing per token position
            xt = x.permute(0, 2, 1, 3).contiguous().view(B * N, T, self.d_out)
            xt = self.temporal_blocks[i](xt, key_padding_mask=pad_mask_bn)
            x = xt.view(B, N, T, self.d_out).permute(0, 2, 1, 3).contiguous()

            if valid_bt is not None:
                x = x * valid_bt.view(B, T, 1, 1)

            # local region mixing on compressed grid
            if self.use_spatial_mixer:
                xs = x.view(B * T, N, self.d_out)

                # keep padded frames inert
                if valid_bt is not None:
                    xs = xs * valid_bt.view(B * T, 1, 1)

                xs = self.spatial_blocks[i](
                    xs,
                    attn_mask=self.spatial_local_attn_mask.to(device=x.device, dtype=x.dtype),
                )

                if valid_bt is not None:
                    xs = xs * valid_bt.view(B * T, 1, 1)

                x = xs.view(B, T, N, self.d_out)

        return x


if __name__ == "__main__":
    torch.manual_seed(0)

    B, T, N, D_in = 2, 7, 225, 128
    tokens = torch.randn(B, T, N, D_in)

    rel_times = torch.tensor(
        [[-6.0, -5.0, -4.2, -3.0, -2.0, -1.0, 0.0],
         [-7.0, -5.5, -4.0, -3.1, -2.0, -0.9, 0.0]],
        dtype=torch.float32
    )

    lengths = torch.tensor([7, 5], dtype=torch.long)

    enc = TemporalTokenEncoder(
        d_in=D_in,
        d_out=256,
        nhead=4,
        num_layers=2,
        dim_feedforward=512,
        dropout=0.1,
        time_embed="mlp",
        norm_first=True,
        token_grid_shape=(15, 15),
        use_spatial_mixer=True,
        spatial_nhead=4,
        spatial_dim_feedforward=512,
        spatial_dropout=0.1,
        spatial_local_radius=1,
    )

    out = enc(tokens, rel_times, lengths=lengths)
    print("tokens:", tuple(tokens.shape))
    print("out:   ", tuple(out.shape))