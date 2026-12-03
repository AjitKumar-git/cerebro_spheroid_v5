"""Deterministic framing and padding with explicit metadata preservation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np


@dataclass(frozen=True)
class PaddingMetadata:
    """Exact framing and padding contract so padding never leaks into reconstructed data."""

    original_length: int
    padded_length: int
    pad_right: int
    frame_dim: int
    num_frames: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "original_length": self.original_length,
            "padded_length": self.padded_length,
            "pad_right": self.pad_right,
            "frame_dim": self.frame_dim,
            "num_frames": self.num_frames,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PaddingMetadata":
        return cls(
            original_length=int(data["original_length"]),
            padded_length=int(data["padded_length"]),
            pad_right=int(data["pad_right"]),
            frame_dim=int(data["frame_dim"]),
            num_frames=int(data["num_frames"]),
        )


def frame_1d(vec: np.ndarray, frame_dim: int = 640, pad_value: float = 0.0) -> Tuple[np.ndarray, PaddingMetadata]:
    """
    Deterministically frames a 1D array into [num_frames, frame_dim],
    recording exact padding metadata.
    """
    arr = np.asarray(vec).reshape(-1)
    orig_len = int(arr.shape[0])
    if orig_len == 0:
        pad_right = frame_dim
        padded = np.full((1, frame_dim), pad_value, dtype=arr.dtype)
        meta = PaddingMetadata(
            original_length=0,
            padded_length=frame_dim,
            pad_right=pad_right,
            frame_dim=frame_dim,
            num_frames=1,
        )
        return padded, meta

    rem = orig_len % frame_dim
    pad_right = (frame_dim - rem) if rem != 0 else 0
    if pad_right > 0:
        arr = np.pad(arr, (0, pad_right), mode="constant", constant_values=pad_value)
    padded_len = int(arr.shape[0])
    num_frames = padded_len // frame_dim
    meta = PaddingMetadata(
        original_length=orig_len,
        padded_length=padded_len,
        pad_right=pad_right,
        frame_dim=frame_dim,
        num_frames=num_frames,
    )
    return arr.reshape(num_frames, frame_dim), meta


def unframe_1d(frames: np.ndarray, meta: PaddingMetadata) -> np.ndarray:
    """Strips padding deterministically using `meta.original_length`."""
    flat = np.asarray(frames).reshape(-1)
    if flat.shape[0] < meta.original_length:
        raise ValueError(
            f"Cannot unframe {flat.shape[0]} elements to original_length={meta.original_length}"
        )
    return flat[: meta.original_length]
