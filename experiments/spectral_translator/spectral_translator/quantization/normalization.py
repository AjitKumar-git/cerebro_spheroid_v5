"""Physical normalization cleanly separated from quantization scaling (float64)."""

from __future__ import annotations

from typing import Tuple

import numpy as np


def normalize_frames(frames: np.ndarray, eps: float = 1e-8) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Normalizes frames [N, D] per-frame to zero mean and unit standard deviation in float64.
    Returns (normalized_frames, normalization_mean [N, 1], normalization_scale [N, 1]).
    """
    arr = np.asarray(frames, dtype=np.float64)
    mean = np.mean(arr, axis=-1, keepdims=True)
    centered = arr - mean
    scale = np.std(centered, axis=-1, keepdims=True)
    scale = np.where(scale < eps, 1.0, scale)
    normed = centered / scale
    return normed, mean, scale


def denormalize_frames(
    normed: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    """Inverts `normalize_frames` in float64."""
    return np.asarray(normed, dtype=np.float64) * np.asarray(scale, dtype=np.float64) + np.asarray(
        mean, dtype=np.float64
    )
