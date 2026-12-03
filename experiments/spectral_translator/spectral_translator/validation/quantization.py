"""Quantization saturation, code utilization, and bits-per-element metrics."""

from __future__ import annotations

from typing import Dict

import numpy as np

from ..quantization import BandSpec, FSQConfig, quantize_fsq


def measure_fsq_metrics(coeffs: np.ndarray, bands: BandSpec, config: FSQConfig) -> Dict[str, object]:
    codes, stats = quantize_fsq(coeffs, bands, config)
    bits_per_coeff = {
        name: float(np.log2(2 * config.levels[name] + 1))
        for name in ("dc", "low", "mid", "high")
    }
    return {
        "saturation_rate": stats.saturation_rate,
        "band_saturation_rates": stats.band_saturation_rates,
        "band_code_utilization": stats.band_code_utilization,
        "bits_per_coeff": bits_per_coeff,
        "num_frames": int(codes.shape[0]),
    }
