"""
SpectralPacket Schema
=====================

Self-describing, model-independent discrete spectral representation contract.
Stores transform convention, structural band boundaries, FSQ configuration,
float64 physical normalization metadata, exact padding metadata, explicit-width
int32 discrete codes, encoding mode, byte order, and optional SHA-256 checksum.
"""

from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass
from typing import Any, Dict, Literal, Optional, Tuple

import numpy as np

EncodingMode = Literal["lossless_symbolic", "bounded_loss_spectral"]


@dataclass(frozen=True)
class SpectralDescriptor:
    """
    Explicit representation descriptor allowing the model to distinguish how a
    coefficient was generated without modality-specific token vocabularies.
    """

    transform_id: str
    encoding_mode: str
    coefficient_domain: str
    frequency_band: int
    coefficient_position: int
    quantization_id: str
    modality_hint: str


def compute_sha256(raw: bytes) -> str:
    """Returns hex SHA-256 digest over exact physical payload bytes."""
    return hashlib.sha256(raw).hexdigest()


@dataclass
class SpectralPacket:
    """Self-describing Discrete Spectral Representation (DSR) packet."""

    version: str
    modality: str
    original_shape: Tuple[int, ...]
    original_dtype: str
    original_length: int
    byte_order: str
    transform: str
    transform_shape: Tuple[int, ...]
    frequency_bands: Dict[str, Tuple[int, int]]
    codes: np.ndarray
    quantization_levels: Dict[str, int]
    quantization_scales: Dict[str, float]
    normalization_mean: np.ndarray
    normalization_scale: np.ndarray
    padding: Dict[str, Any]
    encoding_mode: EncodingMode
    checksum: Optional[str] = None

    def __post_init__(self) -> None:
        self.codes = np.asarray(self.codes, dtype=np.int32)
        self.normalization_mean = np.asarray(self.normalization_mean, dtype=np.float64)
        self.normalization_scale = np.asarray(self.normalization_scale, dtype=np.float64)
        self.original_shape = tuple(int(x) for x in self.original_shape)
        self.transform_shape = tuple(int(x) for x in self.transform_shape)

        if self.encoding_mode not in ("lossless_symbolic", "bounded_loss_spectral"):
            raise ValueError(f"Invalid encoding_mode: {self.encoding_mode!r}")
        if self.codes.dtype != np.int32:
            raise TypeError(f"codes must be int32, got {self.codes.dtype}")
        if self.codes.shape != self.transform_shape:
            raise ValueError(
                f"codes shape {self.codes.shape} does not match transform_shape {self.transform_shape}"
            )

    @property
    def num_frames(self) -> int:
        return int(self.codes.shape[0])

    @property
    def frame_dim(self) -> int:
        return int(self.codes.shape[-1])

    @staticmethod
    def system_byte_order() -> str:
        return "<" if sys.byteorder == "little" else ">"

    @property
    def transform_family_id(self) -> int:
        """Maps transform convention to integer ID for T(t_i) embedding."""
        if self.transform.startswith("dct2d"):
            return 1
        if self.transform.startswith("dct2"):
            return 0
        if self.transform.startswith("integer_lifting"):
            return 2
        return 3

    def coefficient_descriptor(self, position: int) -> SpectralDescriptor:
        """Returns a SpectralDescriptor for coefficient index `position`."""
        band_idx = 3
        for idx, name in enumerate(("dc", "low", "mid", "high")):
            start, end = self.frequency_bands[name]
            if start <= position < end:
                band_idx = idx
                break
        return SpectralDescriptor(
            transform_id=self.transform,
            encoding_mode=self.encoding_mode,
            coefficient_domain="integer_lifting" if self.encoding_mode == "lossless_symbolic" else "dct_fsq",
            frequency_band=band_idx,
            coefficient_position=position,
            quantization_id="exact_int32" if self.encoding_mode == "lossless_symbolic" else "fsq_v1",
            modality_hint=self.modality,
        )
