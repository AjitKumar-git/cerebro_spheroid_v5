"""
Reversible Integer-to-Integer Lifting Transform (Mode A: Lossless Symbolic)
=============================================================================

Implements a multi-level S-transform (integer Haar lifting) over integer frames.
Maps int32 -> int32 with 100% bit-exact reversibility and explicit int32 overflow
guards (raising OverflowError rather than silently wrapping).
"""

from __future__ import annotations

import numpy as np

INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1


def _check_int32_bounds(arr: np.ndarray, context: str) -> None:
    if arr.size == 0:
        return
    min_val = int(np.min(arr))
    max_val = int(np.max(arr))
    if min_val < INT32_MIN or max_val > INT32_MAX:
        raise OverflowError(
            f"Integer overflow in {context}: values [{min_val}, {max_val}] "
            f"exceed int32 bounds [{INT32_MIN}, {INT32_MAX}]"
        )


def _validate_lifting_params(n: int, levels: int) -> None:
    if levels < 0:
        raise ValueError(f"levels must be nonnegative, got {levels}")
    if n <= 0:
        raise ValueError(f"Frame width must be positive, got {n}")
    if levels > 0 and n % (1 << levels) != 0:
        raise ValueError(
            f"Frame width {n} must be divisible by 2**levels={1 << levels} for {levels}-level lifting"
        )


def _lifting_step_forward(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Single-level integer S-transform on last axis (must be even length)."""
    a = x[..., 0::2].astype(np.int64)
    b = x[..., 1::2].astype(np.int64)
    d = b - a
    s = a + (d >> 1)
    _check_int32_bounds(d, "forward_lifting_detail")
    _check_int32_bounds(s, "forward_lifting_smooth")
    return s, d


def _lifting_step_inverse(s: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Exact inverse of single-level integer S-transform."""
    s64 = s.astype(np.int64)
    d64 = d.astype(np.int64)
    a = s64 - (d64 >> 1)
    b = d64 + a
    _check_int32_bounds(a, "inverse_lifting_even")
    _check_int32_bounds(b, "inverse_lifting_odd")
    out = np.empty(s.shape[:-1] + (s.shape[-1] * 2,), dtype=np.int64)
    out[..., 0::2] = a
    out[..., 1::2] = b
    return out


def forward_integer_lifting(frames: np.ndarray, levels: int = 3) -> np.ndarray:
    """
    Applies `levels` stages of reversible integer S-transform lifting along the last axis.
    Output layout: [low_pass_summary | detail_level_L | ... | detail_level_1].
    """
    arr = np.asarray(frames, dtype=np.int64).copy()
    _check_int32_bounds(arr, "forward_integer_lifting_input")
    n = arr.shape[-1]
    _validate_lifting_params(n, levels)
    if levels == 0:
        return arr.astype(np.int32)

    cur_len = n
    for _ in range(levels):
        s, d = _lifting_step_forward(arr[..., :cur_len])
        half = cur_len // 2
        arr[..., :half] = s
        arr[..., half:cur_len] = d
        cur_len = half
    return arr.astype(np.int32)


def inverse_integer_lifting(coeffs: np.ndarray, levels: int = 3) -> np.ndarray:
    """Bit-exact inverse of `forward_integer_lifting`."""
    arr = np.asarray(coeffs, dtype=np.int64).copy()
    _check_int32_bounds(arr, "inverse_integer_lifting_input")
    n = arr.shape[-1]
    _validate_lifting_params(n, levels)
    if levels == 0:
        return arr.astype(np.int32)

    cur_len = n >> (levels - 1)
    for _ in range(levels):
        half = cur_len // 2
        s = arr[..., :half]
        d = arr[..., half:cur_len]
        arr[..., :cur_len] = _lifting_step_inverse(s, d)
        cur_len *= 2
    return arr.astype(np.int32)
