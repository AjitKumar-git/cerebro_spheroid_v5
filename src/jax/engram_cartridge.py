"""
CerebroSpheroid V5: Modular Cross-Lineup Engram Memory Cartridge
================================================================

Decouples the universal N-gram conditional memory table (`engram.table.weight`,
e.g. ~246.4M params / ~493 MB BF16 for `compact`) from model-specific adapters
(`engram.proj.weight`, `engram.norm.weight`, `engram.gate`) so ONE trained
Engram cartridge can be plugged into EVERY model in the V5 lineup without
re-training the sparse memory table:

  - v5_micro   (surface_dim=384)  -> adapter: [384, 1024]  (0.39M params)
  - v5_small   (surface_dim=1024) -> adapter: [1024, 1024] (1.05M params)
  - v5_compact (surface_dim=2048) -> adapter: [2048, 1024] (2.10M params)
  - v5_base    (surface_dim=3072) -> adapter: [3072, 1024] (3.15M params)
  - v5_large   (surface_dim=4096) -> adapter: [4096, 1024] (4.19M params)

Why this works cleanly across all model sizes:
  1. Every V5 model shares the exact same 32K tokenizer and deterministic
     SplitMix64 + Murmur3 fmix32 hash table (`seed=0xC3E8B505`, 16 strict-prime
     heads x 64 dims = 1024-d universal N-gram representation).
  2. Each host model only needs a tiny linear basis-rotation adapter
     (`engram.proj.weight`, `engram.norm.weight`, `engram.gate`) to project the
     universal 1024-d Engram residual into its own `surface_dim` embedding space.
  3. Supports BOTH:
     - **Frozen Cartridge Mode (`--freeze_engram_table`)**: Keep the shared 246M
       table 100% immutable across the entire lineup; train only the tiny model
       adapter (+ backbone). One shared 493 MB cartridge serves every model.
     - **Warm-Start Refinement Mode**: Load the `v5_micro`-trained cartridge into
       `v5_small` / `v5_compact` to jump-start training from Step 0 and let wider
       backbones enrich the remaining 1024-d subspace.
"""

from __future__ import annotations

import json
import math
import os
import struct
import time
from typing import Any, Dict, Optional, Tuple, Union

try:
    import numpy as np
    HAS_NUMPY = True
except Exception:
    np = None
    HAS_NUMPY = False

from src.v5_config import (
    ENGRAM_PRESETS_V5,
    normalize_engram_preset_name,
    resolve_engram_layout,
)
from .checkpoint import (
    _deserialize_meta_dict,
    _serialize_meta_dict,
    encode_safetensors_bytes,
    load_raw_checkpoint_dict,
)

CARTRIDGE_FORMAT = "cerebro_v5_engram_cartridge"
CARTRIDGE_VERSION = 1
DEFAULT_ENGRAM_HASH_SEED = 0xC3E8B505


def _array_shape(arr: Any) -> Tuple[int, ...]:
    if hasattr(arr, "shape"):
        return tuple(int(d) for d in arr.shape)
    dims = []
    cur = arr
    while isinstance(cur, (list, tuple)):
        dims.append(len(cur))
        cur = cur[0] if len(cur) > 0 else None
    return tuple(dims)


def _infer_preset_from_table_shape(rows: int, head_dim: int) -> str:
    """Matches `(rows, head_dim)` against known strict-prime Engram presets."""
    for p_name in tuple(ENGRAM_PRESETS_V5.keys()):
        lay = resolve_engram_layout(preset=p_name, head_dim=head_dim)
        if int(rows) in (int(lay["padded_rows"]), int(lay["total_prime_rows"])):
            return p_name
    return "custom"


def _decode_cartridge_pure_py(path: str) -> Tuple[Any, Dict[str, Any]]:
    """Pure-Python RFC Safetensors reader fallback when NumPy is not installed."""
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < 8:
        raise ValueError(f"Corrupt safetensors cartridge: {path}")
    header_len = struct.unpack("<Q", data[:8])[0]
    header = json.loads(data[8 : 8 + header_len].decode("utf-8"))
    raw_meta = header.pop("__metadata__", {}) or {}
    meta = _deserialize_meta_dict(raw_meta)
    if "engram.table.weight" not in header:
        raise ValueError(f"No 'engram.table.weight' tensor found in '{path}'.")
    info = header["engram.table.weight"]
    rows, cols = int(info["shape"][0]), int(info["shape"][1])
    start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
    payload = data[8 + header_len + start : 8 + header_len + end]
    st_dtype = info["dtype"]
    if st_dtype == "F32":
        flat = struct.unpack(f"<{rows * cols}f", payload)
    elif st_dtype == "BF16":
        u16s = struct.unpack(f"<{rows * cols}H", payload)
        flat = tuple(struct.unpack("<f", struct.pack("<I", u << 16))[0] for u in u16s)
    else:
        raise ValueError(f"Unsupported pure-Python safetensors dtype '{st_dtype}' (install numpy).")
    table = [list(flat[r * cols : (r + 1) * cols]) for r in range(rows)]
    return table, meta


def _encode_cartridge_pure_py(table_arr: Any, metadata: Dict[str, str], force_bf16: bool = False) -> bytes:
    """Pure-Python RFC Safetensors writer fallback when NumPy is not installed."""
    rows, cols = _array_shape(table_arr)
    flat = [float(table_arr[r][c]) for r in range(rows) for c in range(cols)]
    if force_bf16:
        u16s = [(struct.unpack("<I", struct.pack("<f", v))[0] >> 16) & 0xFFFF for v in flat]
        raw = struct.pack(f"<{len(u16s)}H", *u16s)
        st_dtype = "BF16"
    else:
        raw = struct.pack(f"<{len(flat)}f", *flat)
        st_dtype = "F32"
    header = {
        "__metadata__": {str(k): (v if isinstance(v, str) else json.dumps(v, default=str)) for k, v in metadata.items()},
        "engram.table.weight": {"dtype": st_dtype, "shape": [rows, cols], "data_offsets": [0, len(raw)]},
    }
    hb = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad = (8 - (len(hb) % 8)) % 8
    if pad:
        hb += b" " * pad
    return struct.pack("<Q", len(hb)) + hb + raw


def _extract_table_and_meta(
    source: Union[str, Dict[str, Any]],
) -> Tuple[Any, Dict[str, Any]]:
    """Extracts `engram.table.weight` and metadata from a checkpoint path or dict."""
    if isinstance(source, str):
        if not HAS_NUMPY and source.endswith(".safetensors"):
            return _decode_cartridge_pure_py(source)
        raw = load_raw_checkpoint_dict(source)
        state = raw.get("model_state") or raw.get("model_state_dict") or raw.get("state_dict") or raw
        if not isinstance(state, dict) or "engram.table.weight" not in state:
            raise ValueError(f"No 'engram.table.weight' tensor found in '{source}'.")
        meta = {k: v for k, v in raw.items() if k not in ("model_state", "model_state_dict", "state_dict")}
        return state["engram.table.weight"], meta

    if isinstance(source, dict):
        state = source.get("model_state") or source.get("model_state_dict") or source.get("state_dict") or source
        if not isinstance(state, dict) or "engram.table.weight" not in state:
            raise ValueError("No 'engram.table.weight' tensor found in provided parameter dictionary.")
        meta = {k: v for k, v in source.items() if k not in ("model_state", "model_state_dict", "state_dict", "engram.table.weight")}
        return state["engram.table.weight"], meta

    raise TypeError(f"Unsupported cartridge source type: {type(source).__name__}")


def export_engram_cartridge(
    source: Union[str, Dict[str, Any]],
    out_path: str,
    meta: Optional[Dict[str, Any]] = None,
    force_bf16: bool = True,
) -> Dict[str, Any]:
    """Exports ONLY `engram.table.weight` + layout metadata into a portable `.safetensors` cartridge.

    Args:
        source: Path to any V5 checkpoint (`.safetensors`, `.safetensors.zip`, `.pt`) OR a `params` dict.
        out_path: Destination `.safetensors` file path (e.g., `engram_compact_246m.safetensors`).
        meta: Optional extra metadata (e.g., `source_model`, `step`, `cumulative_tokens`, `vocab_size`).
        force_bf16: Store table in BF16 (~493 MB for `compact` 246M) for compact cross-model sharing.

    Returns:
        Summary metadata dict describing the exported cartridge.
    """
    table_arr, src_meta = _extract_table_and_meta(source)

    # Convert JAX sharded/device array safely to host before serialization
    try:
        import jax
        if hasattr(table_arr, "addressable_shards"):
            table_arr = jax.device_get(table_arr)
    except Exception:
        pass

    tbl_shape = _array_shape(table_arr)
    if len(tbl_shape) != 2:
        raise ValueError(f"Expected 2D engram.table.weight [rows, head_dim], got shape {tbl_shape}")

    rows, head_dim = int(tbl_shape[0]), int(tbl_shape[1])
    merged_meta: Dict[str, Any] = {}
    if isinstance(src_meta, dict):
        merged_meta.update(src_meta)
    if isinstance(meta, dict):
        merged_meta.update(meta)

    saved_cfg = merged_meta.get("config")
    cfg_dict = saved_cfg if isinstance(saved_cfg, dict) else (
        saved_cfg.__dict__ if hasattr(saved_cfg, "__dict__") else {}
    )

    preset_raw = merged_meta.get("engram_preset") or cfg_dict.get("engram_preset")
    inferred_preset = _infer_preset_from_table_shape(rows, head_dim)
    if inferred_preset != "custom":
        engram_preset = inferred_preset
    elif preset_raw:
        engram_preset = normalize_engram_preset_name(str(preset_raw))
    else:
        engram_preset = "custom"

    layout = resolve_engram_layout(preset=engram_preset, head_dim=head_dim) if engram_preset in ENGRAM_PRESETS_V5 else None
    vocab_size = int(merged_meta.get("vocab_size") or cfg_dict.get("vocab_size") or 32000)

    cartridge_meta: Dict[str, Any] = {
        "format": CARTRIDGE_FORMAT,
        "version": CARTRIDGE_VERSION,
        "engram_preset": engram_preset,
        "engram_head_dim": head_dim,
        "padded_rows": rows,
        "num_heads": int(layout["num_heads"]) if layout else 16,
        "out_dim": int(layout["out_dim"]) if layout else (16 * head_dim),
        "orders": list(layout["orders"]) if layout else [],
        "primes": list(layout["primes"]) if layout else [],
        "hash_seed": int(merged_meta.get("hash_seed", DEFAULT_ENGRAM_HASH_SEED)),
        "vocab_size": vocab_size,
        "total_params": rows * head_dim,
        "source_model": str(merged_meta.get("source_model") or merged_meta.get("sync_model") or merged_meta.get("preset") or "unknown"),
        "step": int(merged_meta.get("step", 0) or 0),
        "cumulative_tokens": int(merged_meta.get("cumulative_tokens", 0) or 0),
        "timestamp": time.time(),
    }

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    st_meta = _serialize_meta_dict(cartridge_meta)
    if HAS_NUMPY:
        raw_bytes = encode_safetensors_bytes(
            {"engram.table.weight": table_arr},
            metadata=st_meta,
            force_bf16=bool(force_bf16),
            compact_int=False,
            byte_shuffle_bf16=False,
        )
    else:
        raw_bytes = _encode_cartridge_pure_py(table_arr, metadata=st_meta, force_bf16=bool(force_bf16))
    tmp_path = f"{out_path}.tmp.{os.getpid()}.{time.time_ns()}"
    with open(tmp_path, "wb") as f:
        f.write(raw_bytes)
    os.replace(tmp_path, out_path)

    cartridge_meta["path"] = out_path
    cartridge_meta["file_size_bytes"] = os.path.getsize(out_path)
    return cartridge_meta


def load_engram_cartridge(
    cartridge_path: str,
    expected_vocab_size: Optional[int] = None,
    expected_hash_seed: int = DEFAULT_ENGRAM_HASH_SEED,
) -> Tuple[Any, Dict[str, Any]]:
    """Loads a portable Engram cartridge (or extracts the table from any V5 Engram checkpoint).

    Validates table dimensionality, tokenizer `vocab_size`, and hash seed before returning
    `(table_array, cartridge_meta)`.
    """
    if not os.path.exists(cartridge_path):
        raise FileNotFoundError(f"Engram cartridge not found at: {cartridge_path}")

    table_arr, raw_meta = _extract_table_and_meta(cartridge_path)
    tbl_shape = _array_shape(table_arr)
    if len(tbl_shape) != 2:
        raise ValueError(
            f"Invalid Engram cartridge '{cartridge_path}': expected 2D table, got {tbl_shape}"
        )

    rows, head_dim = int(tbl_shape[0]), int(tbl_shape[1])
    inferred_preset = _infer_preset_from_table_shape(rows, head_dim)
    preset = inferred_preset if inferred_preset != "custom" else str(raw_meta.get("engram_preset", "custom"))

    saved_cfg = raw_meta.get("config") if isinstance(raw_meta.get("config"), dict) else {}
    cart_vocab = int(raw_meta.get("vocab_size") or saved_cfg.get("vocab_size") or 32000)
    cart_seed = int(raw_meta.get("hash_seed", DEFAULT_ENGRAM_HASH_SEED))

    if expected_vocab_size is not None and int(expected_vocab_size) != cart_vocab:
        raise ValueError(
            f"Engram cartridge vocab_size mismatch: cartridge has {cart_vocab}, host model expects {expected_vocab_size}. "
            f"All models sharing an Engram cartridge must use the same tokenizer."
        )
    if cart_seed != int(expected_hash_seed):
        raise ValueError(
            f"Engram cartridge hash_seed mismatch: cartridge has 0x{cart_seed:X}, expected 0x{expected_hash_seed:X}."
        )

    layout = resolve_engram_layout(preset=preset, head_dim=head_dim) if preset in ENGRAM_PRESETS_V5 else None
    meta: Dict[str, Any] = {
        "format": str(raw_meta.get("format", CARTRIDGE_FORMAT)),
        "version": int(raw_meta.get("version", CARTRIDGE_VERSION)),
        "engram_preset": preset,
        "engram_head_dim": head_dim,
        "padded_rows": rows,
        "num_heads": int(raw_meta.get("num_heads") or (layout["num_heads"] if layout else 16)),
        "out_dim": int(raw_meta.get("out_dim") or (layout["out_dim"] if layout else 16 * head_dim)),
        "vocab_size": cart_vocab,
        "hash_seed": cart_seed,
        "total_params": rows * head_dim,
        "source_model": str(raw_meta.get("source_model") or raw_meta.get("sync_model") or raw_meta.get("preset") or "unknown"),
        "step": int(raw_meta.get("step", 0) or 0),
        "cumulative_tokens": int(raw_meta.get("cumulative_tokens", 0) or 0),
        "path": cartridge_path,
    }
    return table_arr, meta


def inspect_engram_cartridge(cartridge_path: str) -> Dict[str, Any]:
    """Reads and returns cartridge metadata and parameter summary without requiring JAX."""
    table_arr, meta = load_engram_cartridge(cartridge_path)
    meta["shape"] = _array_shape(table_arr)
    meta["dtype"] = str(getattr(table_arr, "dtype", "float32"))
    meta["file_size_bytes"] = os.path.getsize(cartridge_path)
    return meta


def attach_engram_cartridge_to_params(
    params: Dict[str, Any],
    cartridge_path: str,
    config: Any,
    target_dtype: Optional[Any] = None,
    seed: int = 42,
    ensure_adapter_proj: bool = True,
    reset_adapter_if_missing_only: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Attaches a shared Engram cartridge table to ANY V5 model parameter dict (`v5_micro`..`v5_large`).

    - Loads and validates `engram.table.weight` from `cartridge_path`.
    - Updates `config` in-place (`use_engram=True`, `engram_preset`, `engram_head_dim`, `engram_always_project`).
    - Ensures lightweight per-model adapter tensors exist with exact host `surface_dim`:
      - `engram.proj.weight`: `[surface_dim, out_dim]` (created even when `surface_dim == out_dim`
        so a cartridge trained on `v5_micro` rotates cleanly into `v5_small`'s 1024-d basis!)
      - `engram.norm.weight`: `[surface_dim]`
      - `engram.gate`: `[surface_dim]` (initialized to `config.engram_gate_init`, default `-4.0`)

    Returns:
        `(updated_params, cartridge_meta)`
    """
    host_vocab = int(getattr(config, "vocab_size", 32000))
    table_np, meta = load_engram_cartridge(cartridge_path, expected_vocab_size=host_vocab)

    s_dim = int(getattr(config, "surface_dim", 1024))
    out_dim = int(meta["out_dim"])
    gate_init = float(getattr(config, "engram_gate_init", -4.0))

    # Sync host config to the attached cartridge geometry
    if hasattr(config, "use_engram"):
        config.use_engram = True
    if hasattr(config, "engram_preset") and meta["engram_preset"] != "custom":
        config.engram_preset = meta["engram_preset"]
    if hasattr(config, "engram_head_dim"):
        config.engram_head_dim = int(meta["engram_head_dim"])
    if hasattr(config, "engram_always_project") and ensure_adapter_proj:
        config.engram_always_project = True

    updated = dict(params)
    try:
        import jax
        import jax.numpy as jnp
        has_jax = True
    except Exception:
        jax = None
        jnp = None
        has_jax = False

    if has_jax:
        eff_dt = target_dtype if target_dtype is not None else jnp.bfloat16
        existing_sample = next(iter(updated.values()), None)
        on_host_cpu = True
        try:
            if existing_sample is not None and hasattr(existing_sample, "devices"):
                devs = list(existing_sample.devices())
                if devs and getattr(devs[0], "platform", "cpu").lower() != "cpu":
                    on_host_cpu = False
        except Exception:
            on_host_cpu = True

        ctx_mgr = None
        if on_host_cpu:
            try:
                cpu_devs = jax.devices("cpu")
                if cpu_devs:
                    ctx_mgr = jax.default_device(cpu_devs[0])
            except Exception:
                ctx_mgr = None

        def _place():
            updated["engram.table.weight"] = jnp.asarray(table_np, dtype=eff_dt)
            need_proj = ensure_adapter_proj or (out_dim != s_dim)
            if need_proj:
                cur_proj = updated.get("engram.proj.weight")
                if (not reset_adapter_if_missing_only) or cur_proj is None or tuple(cur_proj.shape) != (s_dim, out_dim):
                    k_proj = jax.random.PRNGKey(int(seed) ^ 0x5EED1234)
                    updated["engram.proj.weight"] = (
                        jax.random.normal(k_proj, (s_dim, out_dim), dtype=jnp.float32) * (1.0 / math.sqrt(out_dim))
                    ).astype(eff_dt if target_dtype is not None else jnp.float32)

            cur_norm = updated.get("engram.norm.weight")
            if (not reset_adapter_if_missing_only) or cur_norm is None or tuple(cur_norm.shape) != (s_dim,):
                updated["engram.norm.weight"] = jnp.ones((s_dim,), dtype=jnp.float32)

            cur_gate = updated.get("engram.gate")
            if (not reset_adapter_if_missing_only) or cur_gate is None or tuple(cur_gate.shape) != (s_dim,):
                updated["engram.gate"] = jnp.full((s_dim,), gate_init, dtype=jnp.float32)

        if ctx_mgr is not None:
            with ctx_mgr:
                _place()
        else:
            _place()
    elif HAS_NUMPY and np is not None:
        rng = np.random.default_rng(int(seed))
        updated["engram.table.weight"] = np.asarray(table_np)
        if ensure_adapter_proj or (out_dim != s_dim):
            cur_proj = updated.get("engram.proj.weight")
            if (not reset_adapter_if_missing_only) or cur_proj is None or _array_shape(cur_proj) != (s_dim, out_dim):
                updated["engram.proj.weight"] = (
                    rng.standard_normal((s_dim, out_dim)).astype(np.float32) * (1.0 / math.sqrt(out_dim))
                )
        cur_norm = updated.get("engram.norm.weight")
        if (not reset_adapter_if_missing_only) or cur_norm is None or _array_shape(cur_norm) != (s_dim,):
            updated["engram.norm.weight"] = np.ones((s_dim,), dtype=np.float32)
        cur_gate = updated.get("engram.gate")
        if (not reset_adapter_if_missing_only) or cur_gate is None or _array_shape(cur_gate) != (s_dim,):
            updated["engram.gate"] = np.full((s_dim,), gate_init, dtype=np.float32)
    else:
        import random
        rng_py = random.Random(int(seed))
        scale = 1.0 / math.sqrt(out_dim)
        updated["engram.table.weight"] = table_np
        if ensure_adapter_proj or (out_dim != s_dim):
            cur_proj = updated.get("engram.proj.weight")
            if (not reset_adapter_if_missing_only) or cur_proj is None or _array_shape(cur_proj) != (s_dim, out_dim):
                updated["engram.proj.weight"] = [[rng_py.gauss(0.0, scale) for _ in range(out_dim)] for _ in range(s_dim)]
        cur_norm = updated.get("engram.norm.weight")
        if (not reset_adapter_if_missing_only) or cur_norm is None or _array_shape(cur_norm) != (s_dim,):
            updated["engram.norm.weight"] = [1.0] * s_dim
        cur_gate = updated.get("engram.gate")
        if (not reset_adapter_if_missing_only) or cur_gate is None or _array_shape(cur_gate) != (s_dim,):
            updated["engram.gate"] = [gate_init] * s_dim

    return updated, meta
