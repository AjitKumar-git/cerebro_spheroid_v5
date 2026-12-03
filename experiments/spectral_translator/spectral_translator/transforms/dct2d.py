"""Separable 2D orthonormal DCT-II: X = C_H x C_W^T."""

from __future__ import annotations

import numpy as np
from scipy.fft import dctn, idctn


def forward_dct2d(patch: np.ndarray) -> np.ndarray:
    """
    Computes the separable 2D orthonormal DCT-II over the last two axes (..., H, W)
    in float64, preserving total energy (Parseval's theorem).
    """
    arr = np.asarray(patch, dtype=np.float64)
    if arr.ndim < 2:
        raise ValueError(f"forward_dct2d requires at least 2D array, got shape {arr.shape}")
    return np.asarray(dctn(arr, type=2, norm="ortho", axes=(-2, -1)), dtype=np.float64)


def inverse_dct2d(coeffs: np.ndarray) -> np.ndarray:
    """Inverts the separable 2D orthonormal DCT-II over the last two axes (..., H, W)."""
    arr = np.asarray(coeffs, dtype=np.float64)
    if arr.ndim < 2:
        raise ValueError(f"inverse_dct2d requires at least 2D array, got shape {arr.shape}")
    return np.asarray(idctn(arr, type=2, norm="ortho", axes=(-2, -1)), dtype=np.float64)
