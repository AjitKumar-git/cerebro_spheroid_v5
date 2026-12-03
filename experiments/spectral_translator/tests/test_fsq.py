"""Tests for deterministic band-aware FSQ quantization."""

import numpy as np

from spectral_translator.quantization import (
    FSQConfig,
    default_structural_bands,
    dequantize_fsq,
    quantize_fsq,
)
from spectral_translator.validation import measure_fsq_metrics


def test_fsq_determinism_and_range() -> None:
    bands = default_structural_bands(640)
    cfg = FSQConfig.default()
    rng = np.random.default_rng(20)
    coeffs = rng.normal(loc=0.0, scale=1.0, size=(4, 640))

    codes1, stats1 = quantize_fsq(coeffs, bands, cfg)
    codes2, stats2 = quantize_fsq(coeffs, bands, cfg)
    assert np.array_equal(codes1, codes2)
    assert codes1.dtype == np.int32
    assert stats1.saturation_rate == stats2.saturation_rate

    for name, sl in bands.slices().items():
        L = cfg.levels[name]
        assert int(codes1[:, sl].min()) >= 0
        assert int(codes1[:, sl].max()) <= 2 * L


def test_fsq_saturation_and_dequantize() -> None:
    bands = default_structural_bands(640)
    cfg = FSQConfig.default()
    # Extreme values to verify saturation measurement
    coeffs = np.full((2, 640), 100.0, dtype=np.float64)
    metrics = measure_fsq_metrics(coeffs, bands, cfg)
    assert metrics["saturation_rate"] == 1.0

    # Zeroes should map exactly back to 0.0
    zeros = np.zeros((2, 640), dtype=np.float64)
    z_codes, z_stats = quantize_fsq(zeros, bands, cfg)
    assert z_stats.saturation_rate == 0.0
    z_hat = dequantize_fsq(z_codes, bands, cfg)
    assert np.allclose(z_hat, 0.0, atol=1e-12)
