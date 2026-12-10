"""
CerebroSpheroid V5: Symmetric Per-Row INT8 Weight Quantization (JAX / Safetensors)
================================================================================

Quantizes 2D+ floating-point weight tensors (`size >= 1024`) to symmetric `int8`
with `bfloat16` per-row scales (`<key>.__scale`), cutting disk/RAM weight footprint
roughly in half while keeping 1D norms, shell gains, and gates in full `bfloat16`.
"""

from __future__ import annotations

import json
import os
import zipfile
from typing import Any, Dict, Tuple

try:
    import ml_dtypes
    _BF16_DTYPE = ml_dtypes.bfloat16
except Exception:
    ml_dtypes = None
    _BF16_DTYPE = None
import numpy as np


SCALE_SUFFIX = ".__scale"


def quantize_state_int8(
    state: Dict[str, np.ndarray],
    min_elements: int = 1024,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Quantizes 2D+ floating-point weight arrays in `state` to symmetric per-row `int8`."""
    q_state: Dict[str, np.ndarray] = {}
    q_count = 0
    raw_bytes = 0
    q_bytes = 0
    scale_dtype = _BF16_DTYPE if _BF16_DTYPE is not None else np.float16

    for k, arr in state.items():
        if k.endswith(SCALE_SUFFIX):
            continue
        np_arr = np.asarray(arr)
        raw_bytes += np_arr.nbytes
        is_float = np.issubdtype(np_arr.dtype, np.floating) or (_BF16_DTYPE is not None and np_arr.dtype == _BF16_DTYPE)
        if is_float and np_arr.ndim >= 2 and np_arr.size >= min_elements:
            f32 = np_arr.astype(np.float32)
            # Per-row scale across last axis (for 2D [out, in] or 3D [K, out, in])
            max_abs = np.max(np.abs(f32), axis=-1, keepdims=True)
            scale = np.maximum(max_abs / 127.0, 1e-8).astype(np.float32)
            q_arr = np.clip(np.rint(f32 / scale), -127, 127).astype(np.int8)
            scale_bf16 = scale.astype(scale_dtype)
            q_state[k] = q_arr
            q_state[f"{k}{SCALE_SUFFIX}"] = scale_bf16
            q_bytes += q_arr.nbytes + scale_bf16.nbytes
            q_count += 1
        else:
            q_state[k] = np_arr
            q_bytes += np_arr.nbytes

    stats = {
        "quantized_tensors": q_count,
        "total_tensors": len(state),
        "raw_bytes": raw_bytes,
        "quantized_bytes": q_bytes,
        "compression_ratio": raw_bytes / max(1, q_bytes),
    }
    return q_state, stats


def has_int8_scales(state: Dict[str, Any]) -> bool:
    """Returns True if `state` contains INT8 per-row scale tensors."""
    return isinstance(state, dict) and any(k.endswith(SCALE_SUFFIX) for k in state.keys())


def dequantize_state_int8(
    state: Dict[str, Any],
    target_dtype: Any = None,
) -> Dict[str, Any]:
    """Dequantizes any `int8` + `.__scale` pairs in `state` back to `target_dtype`."""
    if not has_int8_scales(state):
        return state
    eff_dtype = target_dtype if target_dtype is not None else (_BF16_DTYPE if _BF16_DTYPE is not None else np.float32)
    out: Dict[str, Any] = {}
    for k, arr in state.items():
        if k.endswith(SCALE_SUFFIX):
            continue
        scale_key = f"{k}{SCALE_SUFFIX}"
        if scale_key in state:
            q_f32 = np.asarray(arr, dtype=np.float32)
            s_f32 = np.asarray(state[scale_key], dtype=np.float32)
            out[k] = (q_f32 * s_f32).astype(eff_dtype)
        else:
            out[k] = arr
    return out


def save_int8_checkpoint(
    src_ckpt_path: str,
    out_ckpt_path: str,
    compresslevel: int = 6,
) -> Dict[str, Any]:
    """Loads any V5 checkpoint, quantizes 2D+ weights to INT8, and writes a `.safetensors.zip` bundle."""
    from safetensors.numpy import save as st_save
    from src.jax.checkpoint import _serialize_meta_dict, load_raw_checkpoint_dict

    ckpt = load_raw_checkpoint_dict(src_ckpt_path)
    state = ckpt.get("model_state") or ckpt.get("params") or ckpt.get("state_dict") or ckpt
    q_state, stats = quantize_state_int8(state)

    meta = {k: v for k, v in ckpt.items() if k not in ("model_state", "params", "state_dict", "_checkpoint_format")}
    meta["quantization"] = "int8_per_row"
    st_bytes = st_save(q_state, metadata=_serialize_meta_dict(meta))

    manifest = {
        "format": "cerebro_v5_int8_bundle",
        "version": 1,
        "entry": "model.safetensors",
        "quantization": "int8_per_row",
        "step": ckpt.get("step"),
        "loss": ckpt.get("loss"),
        "eval_loss": ckpt.get("eval_loss"),
    }

    os.makedirs(os.path.dirname(os.path.abspath(out_ckpt_path)), exist_ok=True)
    tmp_path = f"{out_ckpt_path}.tmp.{os.getpid()}"
    with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=compresslevel) as zf:
        zf.writestr("manifest.json", json.dumps(manifest))
        zf.writestr("model.safetensors", st_bytes)
    os.replace(tmp_path, out_ckpt_path)

    stats["disk_bytes"] = os.path.getsize(out_ckpt_path)
    return stats
