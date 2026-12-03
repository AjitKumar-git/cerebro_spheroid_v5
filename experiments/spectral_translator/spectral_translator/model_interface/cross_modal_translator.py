"""
Sequence-Preserving Cross-Attention Translator & Physical Decoder (Milestone 5)
==============================================================================

Retains full frame sequences H_src in R^{B x L_src x 640} (no mean pooling),
uses 2-layer cross-attention from learned target frame queries to H_src, and
decodes directly to physical waveforms via differentiable orthonormal IDCT-II.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn

from ..transforms.dct import build_dct_matrix


def _sinusoidal_frame_pos(num_frames: int, dim: int, device: torch.device) -> torch.Tensor:
    pos = torch.arange(num_frames, dtype=torch.float32, device=device).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32, device=device) * (-math.log(10000.0) / dim))
    pe = torch.zeros(num_frames, dim, dtype=torch.float32, device=device)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.unsqueeze(0)  # [1, L, D]


class CrossModalSpectralTranslator(nn.Module):
    """
    2-layer cross-attention translator mapping [B, L_src, 640] -> [B, L_tgt, 640]
    while preserving frame-level positional and structural correspondence.
    """

    def __init__(
        self,
        surface_dim: int = 640,
        num_heads: int = 8,
        num_layers: int = 2,
        max_tgt_frames: int = 16,
    ) -> None:
        super().__init__()
        self.surface_dim = surface_dim
        self.tgt_queries = nn.Parameter(torch.randn(1, max_tgt_frames, surface_dim) * 0.02)

        self.cross_layers = nn.ModuleList([
            nn.MultiheadAttention(embed_dim=surface_dim, num_heads=num_heads, batch_first=True)
            for _ in range(num_layers)
        ])
        self.norms1 = nn.ModuleList([nn.LayerNorm(surface_dim) for _ in range(num_layers)])
        self.ffns = nn.ModuleList([
            nn.Sequential(
                nn.Linear(surface_dim, surface_dim * 2),
                nn.GELU(),
                nn.Linear(surface_dim * 2, surface_dim),
            )
            for _ in range(num_layers)
        ])
        self.norms2 = nn.ModuleList([nn.LayerNorm(surface_dim) for _ in range(num_layers)])

    def forward(self, h_src: torch.Tensor, tgt_frames: int = 1) -> torch.Tensor:
        """
        Args:
            h_src: Source latent sequence [B, L_src, 640].
            tgt_frames: Target sequence length L_tgt.
        Returns:
            z_tgt: Translated latent sequence [B, L_tgt, 640].
        """
        b, l_src, d = h_src.shape
        src_pe = _sinusoidal_frame_pos(l_src, d, h_src.device)
        kv = h_src + src_pe
        q = self.tgt_queries[:, :tgt_frames, :].expand(b, -1, -1)

        for attn, n1, ffn, n2 in zip(self.cross_layers, self.norms1, self.ffns, self.norms2):
            attn_out, _ = attn(q, kv, kv, need_weights=False)
            q = n1(q + attn_out)
            q = n2(q + ffn(q))
        return q


class PhysicalSpectralDecoder(nn.Module):
    """
    Decodes latent states [B, L_tgt, 640] directly to continuous DCT-II coefficients
    X_hat [B, L_tgt, 640] and physical waveform x_hat [B, L_tgt, 640] via
    differentiable orthonormal IDCT-II.
    """

    def __init__(self, surface_dim: int = 640, spectral_dim: int = 640) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(surface_dim, surface_dim),
            nn.GELU(),
            nn.Linear(surface_dim, spectral_dim),
        )
        dct_basis = torch.from_numpy(build_dct_matrix(spectral_dim)).to(torch.float32)
        self.register_buffer("dct_basis", dct_basis, persistent=False)

    def forward(
        self,
        z_tgt: torch.Tensor,
        norm_mean: torch.Tensor | None = None,
        norm_scale: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            spec_hat: [B, L_tgt, 640] predicted orthonormal DCT-II coefficients
            phys_hat: [B, L_tgt, 640] predicted physical waveform (in original units if mean/scale given)
        """
        spec_hat = self.net(z_tgt)
        normed_phys = spec_hat @ self.dct_basis  # Orthonormal IDCT-II: X @ C
        if norm_mean is not None and norm_scale is not None:
            phys_hat = normed_phys * norm_scale + norm_mean
        else:
            phys_hat = normed_phys
        return spec_hat, phys_hat
