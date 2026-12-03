"""Band allocator, physical normalization, and deterministic FSQ quantization."""

from .band_allocator import BandSpec, default_structural_bands
from .fsq import FSQConfig, FSQStats, dequantize_fsq, quantize_fsq
from .normalization import denormalize_frames, normalize_frames

__all__ = [
    "BandSpec",
    "FSQConfig",
    "FSQStats",
    "default_structural_bands",
    "denormalize_frames",
    "dequantize_fsq",
    "normalize_frames",
    "quantize_fsq",
]
