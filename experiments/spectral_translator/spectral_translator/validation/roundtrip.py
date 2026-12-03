"""Round-trip reconstruction & bits-per-element metrics."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from ..adapters.base import BaseAdapter


def measure_roundtrip(adapter: BaseAdapter, data: Any) -> Dict[str, Any]:
    packet = adapter.encode(data)
    recon = adapter.decode(packet)

    result: Dict[str, Any] = {
        "modality": packet.modality,
        "encoding_mode": packet.encoding_mode,
        "num_frames": packet.num_frames,
        "original_length": packet.original_length,
    }

    if packet.encoding_mode == "lossless_symbolic":
        result["exact_match"] = (recon == data) if not isinstance(data, np.ndarray) else bool(
            np.array_equal(recon, data)
        )
        return result

    orig_arr = np.asarray(data, dtype=np.float64)
    rec_arr = np.asarray(recon, dtype=np.float64)
    mse = float(np.mean((orig_arr - rec_arr) ** 2))
    rmse = float(np.sqrt(mse))
    max_err = float(np.max(np.abs(orig_arr - rec_arr))) if orig_arr.size > 0 else 0.0
    peak = float(np.max(np.abs(orig_arr))) if orig_arr.size > 0 else 1.0
    psnr_db = 20.0 * np.log10(max(peak, 1e-12) / max(rmse, 1e-12))

    result.update({
        "mse": mse,
        "rmse": rmse,
        "max_error": max_err,
        "psnr_db": psnr_db,
    })
    return result
