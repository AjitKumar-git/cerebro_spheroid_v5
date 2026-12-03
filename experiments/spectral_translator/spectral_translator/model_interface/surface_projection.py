"""
Sign-Aware Multi-Component Shared Scalar-Code Surface Projection (~390K params)
=============================================================================

Implements:
    e_i = E_sign_mag(q_i) + P(i) + [B(b_i)] + [T(t_i)] + [M(m_i)]
where:
    E_sign_mag(q_i): deterministic sign + low-byte (|q|%256) + high-bucket (|q|//256)
                     + log1p(|q|) continuous scale, covering [-65535, +65535] without
                     silent clipping on wide integer lifting coefficients.
    P(i):            coefficient position embedding
    B(b_i):          optional structural frequency-band embedding (DC/Low/Mid/High)
    T(t_i):          optional transform-family descriptor embedding
    M(m_i):          optional modality_hint embedding (off by default to prevent leakage)
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..quantization.band_allocator import BandSpec, default_structural_bands


class SharedScalarSpectralProjection(nn.Module):
    """
    Lightweight sign-aware multi-component scalar embedding + factorized mixer.
    """

    def __init__(
        self,
        spectral_dim: int = 640,
        surface_dim: int = 640,
        embed_dim: int = 64,
        mixer_rank: int = 128,
        num_transforms: int = 4,
        num_modalities: int = 8,
        bands: BandSpec | None = None,
    ) -> None:
        super().__init__()
        self.spectral_dim = spectral_dim
        self.surface_dim = surface_dim
        self.embed_dim = embed_dim
        self.bands = bands or default_structural_bands(spectral_dim)

        # Sign-aware multi-component scalar encoding (covers |q| up to 65535+)
        self.sign_embed = nn.Embedding(3, embed_dim)       # 0: neg, 1: zero, 2: pos
        self.low_mag_embed = nn.Embedding(256, embed_dim)  # |q| % 256
        self.high_mag_embed = nn.Embedding(256, embed_dim) # min(|q| // 256, 255)
        self.log_mag_proj = nn.Linear(1, embed_dim, bias=False)

        self.pos_embed = nn.Parameter(torch.randn(spectral_dim, embed_dim) * 0.02)
        self.band_embed = nn.Embedding(4, embed_dim)
        self.transform_embed = nn.Embedding(num_transforms, embed_dim)
        self.modality_embed = nn.Embedding(num_modalities, embed_dim)

        band_ids = torch.zeros(spectral_dim, dtype=torch.long)
        for idx, name in enumerate(("dc", "low", "mid", "high")):
            sl = self.bands.slices()[name]
            band_ids[sl] = idx
        self.register_buffer("band_ids", band_ids, persistent=False)

        self.coeff_reduce = nn.Linear(embed_dim, 1)
        self.mixer = nn.Sequential(
            nn.Linear(spectral_dim, mixer_rank),
            nn.GELU(),
            nn.Linear(mixer_rank, surface_dim),
        )
        self.dim_adapter: nn.Module = (
            nn.Identity() if spectral_dim == surface_dim else nn.Linear(spectral_dim, surface_dim)
        )
        self.norm = nn.LayerNorm(surface_dim)

    def encode_scalar(self, codes: torch.Tensor) -> torch.Tensor:
        """Sign-aware multi-component encoding of arbitrary signed integer tensor [B, T, S]."""
        c_long = codes.long()
        sign_idx = torch.sign(c_long) + 1  # -1->0, 0->1, +1->2
        abs_c = torch.abs(c_long)
        low_idx = abs_c % 256
        high_idx = torch.clamp(abs_c // 256, max=255)
        log_mag = torch.log1p(abs_c.to(torch.float32)).unsqueeze(-1)
        return (
            self.sign_embed(sign_idx)
            + self.low_mag_embed(low_idx)
            + self.high_mag_embed(high_idx)
            + self.log_mag_proj(log_mag)
        )

    def forward(
        self,
        codes: torch.Tensor,
        transform_id: int = 0,
        use_band_embed: bool = True,
        use_transform_embed: bool = True,
        modality_hint_id: int | None = None,
    ) -> torch.Tensor:
        if codes.shape[-1] != self.spectral_dim:
            raise ValueError(
                f"Expected last dim {self.spectral_dim}, got {codes.shape[-1]}"
            )
        e = self.encode_scalar(codes) + self.pos_embed.unsqueeze(0).unsqueeze(0)

        if use_band_embed:
            e = e + self.band_embed(self.band_ids).unsqueeze(0).unsqueeze(0)
        if use_transform_embed:
            t_idx = torch.tensor(transform_id, dtype=torch.long, device=codes.device)
            e = e + self.transform_embed(t_idx).view(1, 1, 1, self.embed_dim)
        if modality_hint_id is not None:
            m_idx = torch.tensor(modality_hint_id, dtype=torch.long, device=codes.device)
            e = e + self.modality_embed(m_idx).view(1, 1, 1, self.embed_dim)

        coeff_scalars = self.coeff_reduce(e).squeeze(-1)  # [B, T, S]
        mixed = self.dim_adapter(coeff_scalars) + self.mixer(coeff_scalars)
        return self.norm(mixed)
