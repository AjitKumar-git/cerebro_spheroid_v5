"""SpectralModelDecoder: Lightweight factorized projection from surface_dim=640 -> spectral codes."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ..packet import SpectralPacket
from ..quantization import BandSpec, FSQConfig, quantize_fsq


class SpectralModelDecoder(nn.Module):
    """Projects [B, T, surface_dim] back to discrete spectral codes [B, T, spectral_dim] (~165K params)."""

    def __init__(self, surface_dim: int = 640, spectral_dim: int = 640, rank: int = 128) -> None:
        super().__init__()
        self.surface_dim = surface_dim
        self.spectral_dim = spectral_dim
        self.skip_proj: nn.Module = (
            nn.Identity() if surface_dim == spectral_dim else nn.Linear(surface_dim, spectral_dim)
        )
        self.skip_scale = nn.Parameter(torch.ones(spectral_dim) * 10.0)
        self.skip_bias = nn.Parameter(torch.zeros(spectral_dim))
        self.head = nn.Sequential(
            nn.Linear(surface_dim, rank),
            nn.GELU(),
            nn.Linear(rank, spectral_dim),
        )

    def forward(self, surface_states: torch.Tensor) -> torch.Tensor:
        """Returns continuous predicted spectral coefficients [B, T, spectral_dim]."""
        return self.skip_proj(surface_states) * self.skip_scale + self.skip_bias + self.head(surface_states)

    def to_packet(
        self,
        surface_states: torch.Tensor,
        template_packet: SpectralPacket,
    ) -> SpectralPacket:
        """Converts model surface states [1, T, surface_dim] into a SpectralPacket."""
        preds = self.forward(surface_states).squeeze(0).detach().cpu().numpy().astype(np.float64)
        if template_packet.encoding_mode == "bounded_loss_spectral":
            bands = BandSpec.from_dict(template_packet.frequency_bands)
            fsq_cfg = FSQConfig.from_dict(
                template_packet.quantization_levels,
                template_packet.quantization_scales,
            )
            codes, _ = quantize_fsq(preds, bands, fsq_cfg)
        else:
            codes = np.rint(preds).astype(np.int32)

        return SpectralPacket(
            version=template_packet.version,
            modality=template_packet.modality,
            original_shape=template_packet.original_shape,
            original_dtype=template_packet.original_dtype,
            original_length=template_packet.original_length,
            byte_order=template_packet.byte_order,
            transform=template_packet.transform,
            transform_shape=codes.shape,
            frequency_bands=template_packet.frequency_bands,
            codes=codes,
            quantization_levels=template_packet.quantization_levels,
            quantization_scales=template_packet.quantization_scales,
            normalization_mean=template_packet.normalization_mean,
            normalization_scale=template_packet.normalization_scale,
            padding=template_packet.padding,
            encoding_mode=template_packet.encoding_mode,
            checksum=None,
        )
