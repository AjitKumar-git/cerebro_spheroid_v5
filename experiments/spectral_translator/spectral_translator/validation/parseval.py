"""Parseval energy conservation validation (relative error <= 1e-10 in float64)."""

from __future__ import annotations

import numpy as np

from ..transforms.dct import forward_dct
from ..transforms.dct2d import forward_dct2d


def check_parseval_1d(x: np.ndarray, tol: float = 1e-10) -> dict[str, float | bool]:
    arr = np.asarray(x, dtype=np.float64)
    coeffs = forward_dct(arr, axis=-1)
    e_spatial = float(np.sum(arr ** 2))
    e_spectral = float(np.sum(coeffs ** 2))
    rel_err = abs(e_spatial - e_spectral) / max(e_spatial, 1e-12)
    return {
        "spatial_energy": e_spatial,
        "spectral_energy": e_spectral,
        "rel_error": rel_err,
        "passed": rel_err <= tol,
    }


def check_parseval_2d(x: np.ndarray, tol: float = 1e-10) -> dict[str, float | bool]:
    arr = np.asarray(x, dtype=np.float64)
    coeffs = forward_dct2d(arr)
    e_spatial = float(np.sum(arr ** 2))
    e_spectral = float(np.sum(coeffs ** 2))
    rel_err = abs(e_spatial - e_spectral) / max(e_spatial, 1e-12)
    return {
        "spatial_energy": e_spatial,
        "spectral_energy": e_spectral,
        "rel_error": rel_err,
        "passed": rel_err <= tol,
    }
