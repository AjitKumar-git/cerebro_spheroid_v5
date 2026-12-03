"""Model-in-the-middle surface_dim=640 interface (zero BPE dependencies)."""

from .cross_modal_translator import CrossModalSpectralTranslator, PhysicalSpectralDecoder
from .decoder import SpectralModelDecoder
from .encoder import SpectralModelEncoder
from .surface_projection import SharedScalarSpectralProjection

__all__ = [
    "CrossModalSpectralTranslator",
    "PhysicalSpectralDecoder",
    "SharedScalarSpectralProjection",
    "SpectralModelDecoder",
    "SpectralModelEncoder",
]
