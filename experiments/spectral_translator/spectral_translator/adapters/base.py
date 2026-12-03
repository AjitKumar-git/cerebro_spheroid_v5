"""Base adapter and shared Mode A (lossless symbolic) / Mode B (bounded-loss spectral) helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional, Tuple

import numpy as np

from ..packet import SpectralPacket, compute_sha256
from ..quantization import (
    BandSpec,
    FSQConfig,
    default_structural_bands,
    denormalize_frames,
    dequantize_fsq,
    normalize_frames,
    quantize_fsq,
)
from ..transforms import (
    PaddingMetadata,
    forward_dct,
    forward_integer_lifting,
    frame_1d,
    inverse_dct,
    inverse_integer_lifting,
    unframe_1d,
)

SCHEMA_VERSION = "1.0.0"


class BaseAdapter(ABC):
    """Thin interface around the shared spectral engine."""

    modality: str

    def __init__(
        self,
        frame_dim: int = 640,
        fsq_config: Optional[FSQConfig] = None,
        bands: Optional[BandSpec] = None,
        lifting_levels: int = 3,
    ) -> None:
        if frame_dim <= 0:
            raise ValueError(f"frame_dim must be positive, got {frame_dim}")
        if lifting_levels < 0:
            raise ValueError(f"lifting_levels must be nonnegative, got {lifting_levels}")
        if lifting_levels > 0 and frame_dim % (2 ** lifting_levels) != 0:
            raise ValueError(
                f"frame_dim ({frame_dim}) must be divisible by 2**lifting_levels ({2 ** lifting_levels})"
            )
        self.frame_dim = frame_dim
        self.bands = bands or default_structural_bands(frame_dim)
        self.fsq_config = fsq_config or FSQConfig.default()
        self.lifting_levels = lifting_levels

    @abstractmethod
    def encode(self, data: Any) -> SpectralPacket:
        """Converts physical data into a self-describing SpectralPacket."""

    @abstractmethod
    def decode(self, packet: SpectralPacket, strict: bool = True) -> Any:
        """Reconstructs physical data from a SpectralPacket."""

    def _encode_symbolic_bytes(
        self,
        raw: bytes,
        modality: str,
        original_shape: Tuple[int, ...],
        original_dtype: str,
        byte_order: str | None = None,
    ) -> SpectralPacket:
        """Mode A: Reversible integer-lifting transform over uint8 bytes (100% exact)."""
        arr = np.frombuffer(raw, dtype=np.uint8).astype(np.int32)
        frames, pad_meta = frame_1d(arr, frame_dim=self.frame_dim, pad_value=0)
        coeffs = forward_integer_lifting(frames, levels=self.lifting_levels)
        n_frames = coeffs.shape[0]
        return SpectralPacket(
            version=SCHEMA_VERSION,
            modality=modality,
            original_shape=original_shape,
            original_dtype=original_dtype,
            original_length=len(raw),
            byte_order=byte_order or SpectralPacket.system_byte_order(),
            transform=f"integer_lifting_haar_L{self.lifting_levels}",
            transform_shape=coeffs.shape,
            frequency_bands=self.bands.as_dict(),
            codes=coeffs,
            quantization_levels={},
            quantization_scales={},
            normalization_mean=np.zeros((n_frames, 1), dtype=np.float64),
            normalization_scale=np.ones((n_frames, 1), dtype=np.float64),
            padding=pad_meta.to_dict(),
            encoding_mode="lossless_symbolic",
            checksum=compute_sha256(raw),
        )

    def _decode_symbolic_bytes(self, packet: SpectralPacket, strict: bool = True) -> bytes:
        """Inverts Mode A integer-lifting packet back to exact bytes and verifies SHA-256."""
        if packet.encoding_mode != "lossless_symbolic":
            raise ValueError(f"Expected lossless_symbolic mode, got {packet.encoding_mode!r}")
        levels = self.lifting_levels
        if "_L" in packet.transform:
            levels = int(packet.transform.split("_L")[-1])
        frames = inverse_integer_lifting(packet.codes, levels=levels)
        pad_meta = PaddingMetadata.from_dict(packet.padding)
        vec = unframe_1d(frames, pad_meta)
        if strict and vec.size > 0 and (int(np.min(vec)) < 0 or int(np.max(vec)) > 255):
            raise ValueError(
                f"Malformed symbolic packet: decoded byte values [{int(np.min(vec))}, {int(np.max(vec))}] out of [0, 255]"
            )
        raw = np.clip(vec, 0, 255).astype(np.uint8).tobytes()
        if strict and packet.checksum is not None and compute_sha256(raw) != packet.checksum:
            raise ValueError("Checksum mismatch during lossless symbolic decoding")
        return raw

    def _encode_continuous_1d(
        self,
        vec: np.ndarray,
        modality: str,
        original_shape: Tuple[int, ...],
        original_dtype: str,
        byte_order: str | None = None,
    ) -> SpectralPacket:
        """Mode B: Orthonormal DCT-II + float64 normalization + deterministic band-aware FSQ."""
        flat = np.asarray(vec, dtype=np.float64).reshape(-1)
        frames, pad_meta = frame_1d(flat, frame_dim=self.frame_dim, pad_value=0.0)
        normed, mean, scale = normalize_frames(frames)
        spectrum = forward_dct(normed, axis=-1)
        codes, _ = quantize_fsq(spectrum, self.bands, self.fsq_config)
        return SpectralPacket(
            version=SCHEMA_VERSION,
            modality=modality,
            original_shape=original_shape,
            original_dtype=original_dtype,
            original_length=int(flat.size),
            byte_order=byte_order or SpectralPacket.system_byte_order(),
            transform="dct2_ortho",
            transform_shape=codes.shape,
            frequency_bands=self.bands.as_dict(),
            codes=codes,
            quantization_levels=self.fsq_config.levels,
            quantization_scales=self.fsq_config.scales,
            normalization_mean=mean,
            normalization_scale=scale,
            padding=pad_meta.to_dict(),
            encoding_mode="bounded_loss_spectral",
            checksum=None,
        )

    def _decode_continuous_1d(self, packet: SpectralPacket) -> np.ndarray:
        """Inverts Mode B DCT-II + FSQ packet back to a 1D float64 array."""
        if packet.encoding_mode != "bounded_loss_spectral":
            raise ValueError(f"Expected bounded_loss_spectral mode, got {packet.encoding_mode!r}")
        bands = BandSpec.from_dict(packet.frequency_bands)
        fsq_cfg = FSQConfig.from_dict(packet.quantization_levels, packet.quantization_scales)
        spectrum_hat = dequantize_fsq(packet.codes, bands, fsq_cfg)
        normed_hat = inverse_dct(spectrum_hat, axis=-1)
        frames_hat = denormalize_frames(normed_hat, packet.normalization_mean, packet.normalization_scale)
        pad_meta = PaddingMetadata.from_dict(packet.padding)
        return unframe_1d(frames_hat, pad_meta)
