"""Orthonormal 1D DCT-II and inverse DCT-II in float64."""

from __future__ import annotations

from functools import lru_cache
import numpy as np
from scipy.fft import dct as scipy_dct, idct as scipy_idct


@lru_cache(maxsize=32)
def build_dct_matrix(n: int) -> np.ndarray:
    """
    Constructs the orthonormal N x N DCT-II matrix C in float64:
        C[k, i] = alpha_k * cos(pi * (i + 0.5) * k / N)
    satisfying C^T C = C C^T = I.
    """
    if n <= 0:
        raise ValueError(f"DCT size n must be positive, got {n}")
    k = np.arange(n, dtype=np.float64)[:, None]
    i = np.arange(n, dtype=np.float64)[None, :]
    basis = np.cos(np.pi * (i + 0.5) * k / n)
    basis[0, :] *= np.sqrt(1.0 / n)
    if n > 1:
        basis[1:, :] *= np.sqrt(2.0 / n)
    return basis


def forward_dct(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Orthonormal DCT-II along `axis` in float64."""
    arr = np.asarray(x, dtype=np.float64)
    return np.asarray(scipy_dct(arr, type=2, norm="ortho", axis=axis), dtype=np.float64)


def inverse_dct(coeffs: np.ndarray, axis: int = -1) -> np.ndarray:
    """Orthonormal inverse DCT-II (DCT-III) along `axis` in float64."""
    arr = np.asarray(coeffs, dtype=np.float64)
    return np.asarray(scipy_idct(arr, type=2, norm="ortho", axis=axis), dtype=np.float64)
