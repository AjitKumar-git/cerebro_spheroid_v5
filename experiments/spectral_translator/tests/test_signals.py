"""Tests for Mode B bounded-loss Signal1DAdapter."""

import numpy as np

from spectral_translator import Signal1DAdapter
from spectral_translator.validation import measure_roundtrip


def test_signal_1d_bounded_error() -> None:
    adapter = Signal1DAdapter(frame_dim=640)
    t = np.linspace(0.0, 8.0 * np.pi, 1500, dtype=np.float32)
    signal = (np.sin(t) + 0.3 * np.cos(3.0 * t)).astype(np.float32)
    metrics = measure_roundtrip(adapter, signal)
    assert metrics["encoding_mode"] == "bounded_loss_spectral"
    assert metrics["num_frames"] == 3
    assert metrics["rmse"] < 0.05
    assert metrics["psnr_db"] > 25.0


def test_signal_1d_near_constant_and_hdr() -> None:
    adapter = Signal1DAdapter(frame_dim=640)
    near_const = np.full(640, 5.0, dtype=np.float32) + 1e-5 * np.sin(np.arange(640, dtype=np.float32))
    m_nc = measure_roundtrip(adapter, near_const)
    assert m_nc["rmse"] < 1e-4

    hdr = np.logspace(-3, 3, 640, dtype=np.float32)
    m_hdr = measure_roundtrip(adapter, hdr)
    assert m_hdr["psnr_db"] > 30.0
