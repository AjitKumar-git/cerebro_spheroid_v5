"""Tests for Mode B separable 2D DCT Patch2DAdapter."""

import numpy as np

from spectral_translator import Patch2DAdapter
from spectral_translator.validation import measure_roundtrip


def test_patch_2d_separable_dct_psnr() -> None:
    adapter = Patch2DAdapter(frame_dim=640)
    x = np.linspace(-1.0, 1.0, 32, dtype=np.float32)
    xx, yy = np.meshgrid(x, x)
    img = np.exp(-(xx ** 2 + yy ** 2)).astype(np.float32)

    packet = adapter.encode(img)
    assert packet.transform == "dct2d_separable_ortho"
    metrics = measure_roundtrip(adapter, img)
    assert metrics["psnr_db"] > 25.0
    recon = adapter.decode(packet)
    assert recon.shape == (32, 32)
    assert recon.dtype == np.float32


def test_patch_2d_near_constant_and_hdr() -> None:
    adapter = Patch2DAdapter(frame_dim=640)
    # Near-constant patch
    near_const = (np.ones((16, 16), dtype=np.float32) * 100.0) + 1e-4 * np.eye(16, dtype=np.float32)
    m_nc = measure_roundtrip(adapter, near_const)
    assert m_nc["rmse"] < 1e-3

    # High-dynamic-range patch spanning [1e-4, 1e4]
    hdr = np.logspace(-4, 4, 16 * 16, dtype=np.float32).reshape(16, 16)
    m_hdr = measure_roundtrip(adapter, hdr)
    assert m_hdr["psnr_db"] > 30.0
