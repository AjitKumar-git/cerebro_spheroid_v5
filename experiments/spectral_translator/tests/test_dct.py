"""Tests for orthonormal 1D DCT-II, separable 2D DCT, and integer lifting."""

import numpy as np

from spectral_translator.transforms import (
    forward_dct,
    forward_dct2d,
    forward_integer_lifting,
    inverse_dct,
    inverse_dct2d,
    inverse_integer_lifting,
)
from spectral_translator.validation import check_dct_orthogonality


def test_dct_orthogonality_640() -> None:
    res = check_dct_orthogonality(n=640, tol=1e-10)
    assert res["passed"] is True
    assert res["max_rel_error"] <= 1e-10


def test_dct1d_inverse_float64() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4, 640))
    coeffs = forward_dct(x, axis=-1)
    recon = inverse_dct(coeffs, axis=-1)
    assert np.allclose(x, recon, atol=1e-11, rtol=1e-11)


def test_dct2d_separable_inverse_float64() -> None:
    rng = np.random.default_rng(1)
    img = rng.normal(size=(32, 32))
    coeffs = forward_dct2d(img)
    recon = inverse_dct2d(coeffs)
    assert np.allclose(img, recon, atol=1e-11, rtol=1e-11)


def test_integer_lifting_bit_exact() -> None:
    rng = np.random.default_rng(2)
    frames = rng.integers(0, 256, size=(3, 640), dtype=np.int32)
    coeffs = forward_integer_lifting(frames, levels=3)
    assert coeffs.dtype == np.int32
    recon = inverse_integer_lifting(coeffs, levels=3)
    assert np.array_equal(frames, recon)
