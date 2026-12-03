"""
Deterministic Band-Aware Finite Scalar Quantization (FSQ)
=======================================================

For normalized spectral coefficient z_i:
    q_i = clip(round(z_i * s_i), -L_i, L_i) + L_i
Inverse approximation:
    z_hat_i = (q_i - L_i) / s_i

Discrete codes q_i are non-negative integers in [0, 2 * L_i] stored as int32.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from .band_allocator import BandSpec


@dataclass(frozen=True)
class FSQConfig:
    """Band-specific FSQ half-ranges L_i and quantization scales s_i."""

    levels: Dict[str, int]
    scales: Dict[str, float]

    @classmethod
    def default(cls) -> "FSQConfig":
        # For 640-coeff orthonormal DCT-II of a unit-variance frame, a single harmonic
        # can reach magnitude sqrt(640) ~= 25.3. L/s = 255/8 = 31.875 prevents clipping.
        return cls(
            levels={"dc": 255, "low": 255, "mid": 127, "high": 63},
            scales={"dc": 8.0, "low": 8.0, "mid": 8.0, "high": 8.0},
        )

    def to_dict(self) -> Dict[str, Dict[str, float | int]]:
        return {
            "levels": {k: int(v) for k, v in self.levels.items()},
            "scales": {k: float(v) for k, v in self.scales.items()},
        }

    @classmethod
    def from_dict(cls, levels: Dict[str, int], scales: Dict[str, float]) -> "FSQConfig":
        return cls(
            levels={k: int(v) for k, v in levels.items()},
            scales={k: float(v) for k, v in scales.items()},
        )


@dataclass(frozen=True)
class FSQStats:
    """Quantization saturation and code-utilization diagnostics."""

    saturation_rate: float
    band_saturation_rates: Dict[str, float]
    band_code_utilization: Dict[str, float]


def quantize_fsq(
    coeffs: np.ndarray,
    bands: BandSpec,
    config: FSQConfig,
) -> Tuple[np.ndarray, FSQStats]:
    """
    Quantizes continuous spectral coefficients [..., D] into non-negative int32 codes
    q_i in [0, 2*L_i] and returns (codes, FSQStats).
    """
    arr = np.asarray(coeffs, dtype=np.float64)
    codes = np.empty(arr.shape, dtype=np.int32)

    total_elems = arr.size
    total_saturated = 0
    band_sat: Dict[str, float] = {}
    band_util: Dict[str, float] = {}

    for name, sl in bands.slices().items():
        L = int(config.levels[name])
        s = float(config.scales[name])
        sub = arr[..., sl]
        rounded = np.rint(sub * s).astype(np.int32)
        sat_mask = (rounded < -L) | (rounded > L)
        sat_count = int(np.sum(sat_mask))
        total_saturated += sat_count
        band_sat[name] = sat_count / max(sub.size, 1)

        clipped = np.clip(rounded, -L, L)
        q = clipped + L
        codes[..., sl] = q

        unique_codes = int(np.unique(q).size)
        band_util[name] = unique_codes / float(2 * L + 1)

    stats = FSQStats(
        saturation_rate=total_saturated / max(total_elems, 1),
        band_saturation_rates=band_sat,
        band_code_utilization=band_util,
    )
    return codes, stats


def dequantize_fsq(
    codes: np.ndarray,
    bands: BandSpec,
    config: FSQConfig,
) -> np.ndarray:
    """Inverts FSQ codes q_i -> z_hat_i = (q_i - L_i) / s_i in float64."""
    q_arr = np.asarray(codes, dtype=np.int32)
    out = np.empty(q_arr.shape, dtype=np.float64)
    for name, sl in bands.slices().items():
        L = int(config.levels[name])
        s = float(config.scales[name])
        out[..., sl] = (q_arr[..., sl].astype(np.float64) - float(L)) / s
    return out
