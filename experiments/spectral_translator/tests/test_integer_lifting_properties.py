"""Property-based & boundary tests for reversible integer Haar lifting."""

import numpy as np
import pytest

from spectral_translator.transforms import (
    forward_integer_lifting,
    frame_1d,
    inverse_integer_lifting,
    unframe_1d,
)
from spectral_translator.transforms.integer_lifting import INT32_MAX, INT32_MIN


def test_negative_odd_differences() -> None:
    arr = np.array([[-7, -4, 3, -2, -1, 0, -255, 255]], dtype=np.int32)
    coeffs = forward_integer_lifting(arr, levels=3)
    recon = inverse_integer_lifting(coeffs, levels=3)
    assert np.array_equal(arr, recon)


def test_int32_boundaries_and_overflow_guard() -> None:
    # Safe near-boundary values where b - a fits in int32
    safe = np.array([[INT32_MAX, INT32_MAX - 1, INT32_MIN, INT32_MIN + 1, 0, 0, 0, 0]], dtype=np.int32)
    coeffs = forward_integer_lifting(safe, levels=1)
    assert np.array_equal(safe, inverse_integer_lifting(coeffs, levels=1))

    # Overflowing difference: INT32_MAX - INT32_MIN > INT32_MAX
    overflow_arr = np.array([[INT32_MIN, INT32_MAX, 0, 0, 0, 0, 0, 0]], dtype=np.int64)
    with pytest.raises(OverflowError):
        forward_integer_lifting(overflow_arr, levels=1)


def test_odd_length_and_single_element_frames() -> None:
    # Odd-length input framed to 640
    odd_vec = np.array([10, 255, 0, 127, 42], dtype=np.int32)
    frames, meta = frame_1d(odd_vec, frame_dim=640, pad_value=0)
    coeffs = forward_integer_lifting(frames, levels=3)
    recon = unframe_1d(inverse_integer_lifting(coeffs, levels=3), meta)
    assert np.array_equal(odd_vec, recon)

    # Single-element frame with levels=0
    single = np.array([[99]], dtype=np.int32)
    c0 = forward_integer_lifting(single, levels=0)
    assert np.array_equal(single, inverse_integer_lifting(c0, levels=0))


def test_repeated_multilevel_and_10000_randomized_cases() -> None:
    rng = np.random.default_rng(12345)
    # 10,000 randomized frames of width 32 across levels 1, 2, 3, 4
    frames = rng.integers(-100000, 100000, size=(10000, 32), dtype=np.int32)
    for levels in (1, 2, 3, 4):
        coeffs = forward_integer_lifting(frames, levels=levels)
        recon = inverse_integer_lifting(coeffs, levels=levels)
        assert np.array_equal(frames, recon)
