"""SpectralModelEncoder: Projects SpectralPacket -> surface_dim=640 tensor."""

from __future__ import annotations

import torch
import torch.nn as nn

from ..packet import SpectralPacket
from .surface_projection import SharedScalarSpectralProjection


class SpectralModelEncoder(nn.Module):
    """Encodes a SpectralPacket's discrete codes + transform_id into [1, num_frames, surface_dim]."""

    def __init__(self, spectral_dim: int = 640, surface_dim: int = 640) -> None:
        super().__init__()
        self.projection = SharedScalarSpectralProjection(
            spectral_dim=spectral_dim,
            surface_dim=surface_dim,
        )

    def forward(
        self,
        packet: SpectralPacket,
        device: torch.device | str = "cpu",
        use_band_embed: bool = True,
        use_transform_embed: bool = True,
        modality_hint_id: int | None = None,
    ) -> torch.Tensor:
        codes = torch.from_numpy(packet.codes).to(device=device, dtype=torch.long).unsqueeze(0)
        return self.projection(
            codes,
            transform_id=packet.transform_family_id,
            use_band_embed=use_band_embed,
            use_transform_embed=use_transform_embed,
            modality_hint_id=modality_hint_id,
        )
