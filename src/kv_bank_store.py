#!/usr/bin/env python3
"""
CerebroSpheroid V5: Persistent Composable Master KV Bank Database & Sync Engine
================================================================================
Stores, indexes, composes, and synchronizes persistent Pillar 2 sensory KV banks
(`system_prompt`, `skill`, `domain_kb`, `context`) across PyTorch and JAX runtimes.

Key Properties:
  - Persistent Binary Shards: Content-addressed RFC-compliant `.safetensors` files
    (`shards/<sha256>.safetensors`) readable with zero `pickle` and optional `mmap`.
  - Wire Compression: Supports lossless `bf16` (default) or symmetric per-head/token
    `int8` wire quantization (~50% smaller HTTP payloads, dequantized to `bf16`/`f32`
    on load).
  - Safe Composable RoPE Stacking: Enforces `pre_rotate=False` when concatenating
    multiple banks (`[system_kv | skill_kv | domain_kv]`), strips per-bank padding
    before concatenation so RoPE positions stay contiguous, and pads to a static
    bucket once on the combined stack.
  - Checkpoint Coupling & Auto-Repack: Tracks `checkpoint_id` and `content_hash`
    alongside `raw_text` in SQLite so checkpoint upgrades can re-pack stale banks
    offline from the stored source of truth.
  - Incremental Internet Sync: Exports & syncs lightweight `manifest.json` +
    content-addressed `.safetensors` shards over HTTPS, verifying SHA-256 integrity
    and downloading only missing or changed banks.
"""

from __future__ import annotations

import array
import base64
import collections
import hashlib
import ipaddress
import json
import math
import os
import re
import socket
import sqlite3
import struct
import tempfile
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

try:
    import numpy as np
    HAS_NUMPY = True
except Exception:
    np = None  # type: ignore
    HAS_NUMPY = False

VALID_BANK_KINDS = ("skill", "domain_kb", "context", "system_prompt")
VALID_WIRE_DTYPES = ("bf16", "f32", "int8")
DEFAULT_MEMORY_BUCKETS: Tuple[int, ...] = (64, 128, 256, 512, 1024)
MAX_MANIFEST_BYTES = 16 * 1024 * 1024   # 16 MiB cap for remote manifest.json
MAX_SHARD_BYTES = 64 * 1024 * 1024      # 64 MiB cap per remote .safetensors bank
_HEX_HASH_RE = re.compile(r"^[0-9a-f]{16,64}$")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.:/@-]{1,160}$")


# ==============================================================================
# 1. PURE-PYTHON / NUMPY SAFETENSORS + BF16 & INT8 WIRE CODEC
# ==============================================================================

def _f32_bytes_to_bf16_bytes(f32_bytes: bytes) -> bytes:
    """Converts little-endian float32 bytes to little-endian bfloat16 bytes (round-to-nearest-even)."""
    n = len(f32_bytes) // 4
    if n == 0:
        return b""
    if HAS_NUMPY:
        u32 = np.frombuffer(f32_bytes, dtype=np.uint32)
        lsb = (u32 >> 16) & np.uint32(1)
        rounding_bias = np.uint32(0x7FFF) + lsb
        u16 = ((u32 + rounding_bias) >> 16).astype(np.uint16)
        return u16.tobytes()
    u32_arr = array.array("I")
    u32_arr.frombytes(f32_bytes)
    out = array.array("H", (0,) * n)
    for i, val in enumerate(u32_arr):
        lsb = (val >> 16) & 1
        out[i] = ((val + 0x7FFF + lsb) >> 16) & 0xFFFF
    return out.tobytes()


def _bf16_bytes_to_f32_bytes(bf16_bytes: bytes) -> bytes:
    """Expands little-endian bfloat16 bytes to little-endian float32 bytes."""
    n = len(bf16_bytes) // 2
    if n == 0:
        return b""
    if HAS_NUMPY:
        u16 = np.frombuffer(bf16_bytes, dtype=np.uint16)
        u32 = u16.astype(np.uint32) << np.uint32(16)
        return u32.tobytes()
    u16_arr = array.array("H")
    u16_arr.frombytes(bf16_bytes)
    u32_arr = array.array("I", ((v << 16) for v in u16_arr))
    return u32_arr.tobytes()


def _shape_numel(shape: Sequence[int]) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


def _flatten_to_f32_bytes(data: Any) -> Tuple[bytes, Tuple[int, ...]]:
    """Normalizes a NumPy array, Torch/JAX tensor, or nested Python list into (f32_bytes, shape)."""
    if HAS_NUMPY and isinstance(data, np.ndarray):
        arr = np.ascontiguousarray(data, dtype=np.float32)
        return arr.tobytes(), tuple(int(d) for d in arr.shape)
    if hasattr(data, "detach") and hasattr(data, "cpu"):
        arr = data.detach().float().cpu().numpy()
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        return arr.tobytes(), tuple(int(d) for d in arr.shape)
    if HAS_NUMPY:
        arr = np.ascontiguousarray(np.asarray(data, dtype=np.float32))
        return arr.tobytes(), tuple(int(d) for d in arr.shape)

    # Pure-Python nested list fallback
    shape: List[int] = []
    cur = data
    while isinstance(cur, (list, tuple)):
        shape.append(len(cur))
        cur = cur[0] if cur else 0.0
    flat: List[float] = []

    def _walk(x: Any) -> None:
        if isinstance(x, (list, tuple)):
            for item in x:
                _walk(item)
        else:
            flat.append(float(x))

    _walk(data)
    arr_f = array.array("f", flat)
    return arr_f.tobytes(), tuple(shape)


def _flatten_to_bool_bytes(data: Any) -> Tuple[bytes, Tuple[int, ...]]:
    """Normalizes a boolean mask array/tensor/list into (bool_bytes, shape)."""
    if HAS_NUMPY and isinstance(data, np.ndarray):
        arr = np.ascontiguousarray(data.astype(np.bool_))
        return arr.tobytes(), tuple(int(d) for d in arr.shape)
    if hasattr(data, "detach") and hasattr(data, "cpu"):
        arr = np.ascontiguousarray(data.detach().bool().cpu().numpy())
        return arr.tobytes(), tuple(int(d) for d in arr.shape)
    if HAS_NUMPY:
        arr = np.ascontiguousarray(np.asarray(data, dtype=np.bool_))
        return arr.tobytes(), tuple(int(d) for d in arr.shape)

    shape: List[int] = []
    cur = data
    while isinstance(cur, (list, tuple)):
        shape.append(len(cur))
        cur = cur[0] if cur else False
    flat: List[int] = []

    def _walk(x: Any) -> None:
        if isinstance(x, (list, tuple)):
            for item in x:
                _walk(item)
        else:
            flat.append(1 if bool(x) else 0)

    _walk(data)
    return bytes(flat), tuple(shape)


def _bytes_to_nested(raw: bytes, fmt: str, shape: Tuple[int, ...]) -> Any:
    """Unpacks contiguous little-endian bytes into NumPy ndarray (or nested Python lists if no NumPy)."""
    if HAS_NUMPY:
        dtype_map = {"f": np.float32, "b": np.int8, "?": np.bool_}
        arr = np.frombuffer(raw, dtype=dtype_map[fmt]).copy()
        return arr.reshape(shape)

    if fmt == "?":
        vals: List[Any] = [bool(b) for b in raw]
    elif fmt == "b":
        vals = list(struct.unpack(f"<{len(raw)}b", raw)) if raw else []
    else:
        n = len(raw) // 4
        vals = list(struct.unpack(f"<{n}f", raw)) if n else []

    if not shape:
        return vals[0] if vals else 0.0

    def _reshape(seq: List[Any], dims: Tuple[int, ...]) -> Any:
        if len(dims) == 1:
            return seq
        stride = _shape_numel(dims[1:])
        return [_reshape(seq[i * stride : (i + 1) * stride], dims[1:]) for i in range(dims[0])]

    return _reshape(vals, shape)


def encode_safetensors_bytes(
    tensors: Dict[str, Tuple[str, Tuple[int, ...], bytes]],
    metadata: Optional[Dict[str, str]] = None,
) -> bytes:
    """
    Encodes named tensors `(dtype_tag, shape, raw_bytes)` into an RFC-compliant
    Hugging Face `.safetensors` byte payload (zero pickle, zero third-party deps).
    """
    header: Dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    body_chunks: List[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        dtype_tag, shape, raw = tensors[name]
        end = offset + len(raw)
        header[name] = {
            "dtype": dtype_tag,
            "shape": [int(d) for d in shape],
            "data_offsets": [offset, end],
        }
        body_chunks.append(raw)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    # Pad header JSON to 8-byte alignment for zero-copy mmap compatibility
    pad_len = (8 - (len(header_bytes) % 8)) % 8
    if pad_len:
        header_bytes += b" " * pad_len
    return struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(body_chunks)


def decode_safetensors_bytes(
    payload: bytes,
) -> Tuple[Dict[str, Tuple[str, Tuple[int, ...], bytes]], Dict[str, str]]:
    """Decodes an RFC-compliant `.safetensors` byte buffer with strict bounds validation."""
    if len(payload) < 8:
        raise ValueError("Invalid safetensors payload: shorter than 8-byte header length.")
    header_len = struct.unpack("<Q", payload[:8])[0]
    if header_len > len(payload) - 8 or header_len > 32 * 1024 * 1024:
        raise ValueError(f"Invalid safetensors header length: {header_len}")
    header_raw = payload[8 : 8 + header_len]
    header = json.loads(header_raw.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("Safetensors header must be a JSON object.")

    metadata: Dict[str, str] = {}
    if "__metadata__" in header and isinstance(header["__metadata__"], dict):
        metadata = {str(k): str(v) for k, v in header["__metadata__"].items()}

    data_start = 8 + header_len
    data_len = len(payload) - data_start
    tensors: Dict[str, Tuple[str, Tuple[int, ...], bytes]] = {}

    dtype_itemsize = {"BF16": 2, "F32": 4, "F16": 2, "I8": 1, "U8": 1, "BOOL": 1, "I32": 4, "I64": 8}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(info, dict):
            raise ValueError(f"Malformed tensor header entry for {name!r}")
        dtype_tag = str(info["dtype"])
        shape = tuple(int(d) for d in info["shape"])
        start_off, end_off = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        if start_off < 0 or end_off < start_off or end_off > data_len:
            raise ValueError(f"Out-of-bounds tensor offsets for {name!r}: [{start_off}, {end_off}] vs {data_len}")
        if dtype_tag in dtype_itemsize:
            expected_bytes = _shape_numel(shape) * dtype_itemsize[dtype_tag]
            if (end_off - start_off) != expected_bytes:
                raise ValueError(
                    f"Byte size mismatch for tensor {name!r}: got {end_off - start_off}, expected {expected_bytes}"
                )
        raw = payload[data_start + start_off : data_start + end_off]
        tensors[name] = (dtype_tag, shape, raw)

    return tensors, metadata


def quantize_kv_int8(f32_bytes: bytes, shape: Tuple[int, ...]) -> Tuple[bytes, bytes, Tuple[int, ...]]:
    """
    Symmetric per-token-head int8 quantization over the last axis (`head_dim`).
    For shape `[B, H, L, D]`, produces:
      - `q_i8_bytes` (`I8`, shape `[B, H, L, D]`)
      - `scale_f32_bytes` (`F32`, shape `[B, H, L, 1]`)
    Cuts KV wire payload by ~47-50% vs BF16 with < 0.5% relative L2 error.
    """
    if len(shape) != 4:
        raise ValueError(f"Expected 4D KV tensor [B, H, L, D], got shape {shape}")
    B, H, L, D = shape
    scale_shape = (B, H, L, 1)
    if HAS_NUMPY:
        arr = np.frombuffer(f32_bytes, dtype=np.float32).reshape(shape)
        max_abs = np.max(np.abs(arr), axis=-1, keepdims=True)
        scales = np.where(max_abs > 1e-12, max_abs / 127.0, np.float32(1.0)).astype(np.float32)
        q = np.clip(np.round(arr / scales), -127, 127).astype(np.int8)
        return q.tobytes(), scales.tobytes(), scale_shape

    vals = struct.unpack(f"<{B * H * L * D}f", f32_bytes) if (B * H * L * D) else ()
    q_list: List[int] = []
    scales_list: List[float] = []
    n_rows = B * H * L
    for r in range(n_rows):
        row = vals[r * D : (r + 1) * D]
        m = max((abs(v) for v in row), default=0.0)
        sc = (m / 127.0) if m > 1e-12 else 1.0
        scales_list.append(sc)
        inv = 1.0 / sc
        for v in row:
            qv = int(round(v * inv))
            q_list.append(max(-127, min(127, qv)))
    q_bytes = struct.pack(f"<{len(q_list)}b", *q_list) if q_list else b""
    s_bytes = struct.pack(f"<{len(scales_list)}f", *scales_list) if scales_list else b""
    return q_bytes, s_bytes, scale_shape


def dequantize_kv_int8(q_i8_bytes: bytes, scale_f32_bytes: bytes, shape: Tuple[int, ...]) -> bytes:
    """Dequantizes symmetric per-token-head `int8` KV bytes back to little-endian `float32` bytes."""
    B, H, L, D = shape
    if HAS_NUMPY:
        q = np.frombuffer(q_i8_bytes, dtype=np.int8).reshape(shape).astype(np.float32)
        s = np.frombuffer(scale_f32_bytes, dtype=np.float32).reshape((B, H, L, 1))
        return np.ascontiguousarray(q * s, dtype=np.float32).tobytes()

    q_vals = struct.unpack(f"<{B * H * L * D}b", q_i8_bytes) if (B * H * L * D) else ()
    s_vals = struct.unpack(f"<{B * H * L}f", scale_f32_bytes) if (B * H * L) else ()
    out = array.array("f", (0.0,) * (B * H * L * D))
    n_rows = B * H * L
    for r in range(n_rows):
        sc = s_vals[r]
        base = r * D
        for d in range(D):
            out[base + d] = q_vals[base + d] * sc
    return out.tobytes()


# ==============================================================================
# 2. DATA STRUCTURES & COMPOSABLE KV STACKER
# ==============================================================================

@dataclass
class KVBankRecord:
    bank_id: str
    kind: str
    domain: str
    content_hash: str
    checkpoint_id: str
    raw_text: str
    shard_relpath: str
    shard_sha256: str
    wire_dtype: str
    pre_rotated: bool
    num_tokens: int
    num_heads: int
    head_dim: int
    byte_size: int
    query_dim: int = 0
    updated_at: float = 0.0
    similarity: Optional[float] = None


@dataclass
class LoadedKVBank:
    record: KVBankRecord
    k_mem: Any          # [B, H, L, head_dim]
    v_mem: Any          # [B, H, L, head_dim]
    valid_mask: Any     # [B, L] bool (canonical internal representation)
    pre_rotated: bool


def _select_static_bucket(length: int, buckets: Optional[Sequence[int]]) -> int:
    if not buckets:
        return int(length)
    for b in sorted(int(x) for x in buckets):
        if b >= int(length):
            return b
    return int(length)


def _strip_bank_padding_np(
    k_arr: Any,
    v_arr: Any,
    mask_arr: Any,
) -> Tuple[Any, Any, Any]:
    """Strips trailing False positions from a single bank so stacked RoPE positions stay contiguous."""
    if HAS_NUMPY:
        k_np = np.asarray(k_arr, dtype=np.float32)
        v_np = np.asarray(v_arr, dtype=np.float32)
        m_np = np.asarray(mask_arr, dtype=np.bool_)
        if m_np.ndim == 4:
            m_np = m_np[:, 0, 0, :]
        elif m_np.ndim == 1:
            m_np = m_np[None, :]
        valid_cols = np.any(m_np, axis=0)
        if not np.any(valid_cols):
            return k_np[:, :, :0, :], v_np[:, :, :0, :], m_np[:, :0]
        last_valid = int(np.max(np.nonzero(valid_cols)[0])) + 1
        return k_np[:, :, :last_valid, :], v_np[:, :, :last_valid, :], m_np[:, :last_valid]

    # Pure-Python nested list fallback: k_arr is [B][H][L][D], mask_arr is [B][L]
    m_2d = mask_arr if (mask_arr and isinstance(mask_arr[0], list)) else [mask_arr]
    L = len(m_2d[0]) if m_2d else 0
    last_valid = 0
    for pos in range(L):
        if any(bool(row[pos]) for row in m_2d):
            last_valid = pos + 1
    k_trimmed = [[head[:last_valid] for head in batch] for batch in k_arr]
    v_trimmed = [[head[:last_valid] for head in batch] for batch in v_arr]
    m_trimmed = [row[:last_valid] for row in m_2d]
    return k_trimmed, v_trimmed, m_trimmed


def _to_runtime_tensors(
    k_arr: Any,
    v_arr: Any,
    mask_2d: Any,
    backend: str = "numpy",
    dtype: str = "bfloat16",
    device: Optional[Any] = None,
) -> Tuple[Tuple[Any, Any], Any]:
    """Converts canonical arrays into NumPy, PyTorch, or JAX runtime KV tensors + mask."""
    backend_l = (backend or "numpy").lower()
    if backend_l == "torch":
        import torch

        t_dtype = torch.bfloat16 if dtype in ("bf16", "bfloat16") else torch.float32
        k_t = torch.as_tensor(k_arr, dtype=t_dtype, device=device)
        v_t = torch.as_tensor(v_arr, dtype=t_dtype, device=device)
        m_t = torch.as_tensor(mask_2d, dtype=torch.bool, device=device)
        return (k_t, v_t), m_t
    if backend_l == "jax":
        import jax.numpy as jnp

        j_dtype = jnp.bfloat16 if dtype in ("bf16", "bfloat16") else jnp.float32
        k_j = jnp.asarray(k_arr, dtype=j_dtype)
        v_j = jnp.asarray(v_arr, dtype=j_dtype)
        m_j = jnp.asarray(mask_2d, dtype=jnp.bool_)[:, None, None, :]
        return (k_j, v_j), m_j
    return (k_arr, v_arr), mask_2d


def compose_kv_banks(
    banks: Sequence[LoadedKVBank],
    backend: str = "numpy",
    dtype: str = "bfloat16",
    memory_buckets: Optional[Sequence[int]] = None,
    device: Optional[Any] = None,
    strip_padding: bool = True,
) -> Tuple[Tuple[Any, Any], Any, bool]:
    """
    Composes one or more loaded KV banks (`[system_kv | skill_kv | domain_kv]`) along
    the sequence axis (`dim=2` / `axis=2`).

    Returns:
      `((k_mem, v_mem), memory_valid_mask, memory_keys_pre_rotated)`

    Safety invariants:
      - Single bank: preserves its `pre_rotated` flag (`True` -> zero rotation cost at inference).
      - Multiple banks: strictly requires every bank to have `pre_rotated=False` so
        contiguous RoPE (`0 .. L_total - 1`) is applied once across the full stack;
        returns `memory_keys_pre_rotated=False`.
      - Strips trailing per-bank padding before concatenation (when `strip_padding=True`)
        and applies optional static `memory_buckets` right-padding once on the combined stack.
    """
    if not banks:
        raise ValueError("compose_kv_banks requires at least one LoadedKVBank.")

    if len(banks) == 1:
        b0 = banks[0]
        k_c, v_c, m_c = (
            _strip_bank_padding_np(b0.k_mem, b0.v_mem, b0.valid_mask)
            if (strip_padding and not b0.pre_rotated)
            else (b0.k_mem, b0.v_mem, b0.valid_mask)
        )
        out_pre_rot = bool(b0.pre_rotated)
    else:
        for b in banks:
            if b.pre_rotated:
                raise ValueError(
                    f"Cannot stack pre-rotated bank {b.record.bank_id!r} with other banks. "
                    "Pack composable banks with pre_rotate=False so contiguous RoPE is applied once."
                )
        # Validate compatible batch/head/head_dim shapes
        trimmed = [
            _strip_bank_padding_np(b.k_mem, b.v_mem, b.valid_mask) if strip_padding else (b.k_mem, b.v_mem, b.valid_mask)
            for b in banks
        ]
        if HAS_NUMPY:
            ref_b, ref_h, _, ref_d = trimmed[0][0].shape
            for idx, (kt, vt, _) in enumerate(trimmed[1:], start=1):
                if (kt.shape[0], kt.shape[1], kt.shape[3]) != (ref_b, ref_h, ref_d):
                    raise ValueError(
                        f"Incompatible KV bank shape at index {idx}: {kt.shape} vs expected (B={ref_b}, H={ref_h}, *, D={ref_d})"
                    )
            k_c = np.concatenate([t[0] for t in trimmed], axis=2)
            v_c = np.concatenate([t[1] for t in trimmed], axis=2)
            m_c = np.concatenate([t[2] for t in trimmed], axis=1)
        else:
            ref_b = len(trimmed[0][0])
            ref_h = len(trimmed[0][0][0])
            ref_d = len(trimmed[0][0][0][0][0]) if trimmed[0][0][0][0] else banks[0].record.head_dim
            for idx, (kt, _, _) in enumerate(trimmed[1:], start=1):
                d_cur = len(kt[0][0][0]) if kt[0][0] else banks[idx].record.head_dim
                if (len(kt), len(kt[0]), d_cur) != (ref_b, ref_h, ref_d):
                    raise ValueError(f"Incompatible KV bank shape at index {idx}")
            k_c = [
                [sum((t[0][b_i][h_i] for t in trimmed), []) for h_i in range(ref_h)]
                for b_i in range(ref_b)
            ]
            v_c = [
                [sum((t[1][b_i][h_i] for t in trimmed), []) for h_i in range(ref_h)]
                for b_i in range(ref_b)
            ]
            m_c = [sum((t[2][b_i] for t in trimmed), []) for b_i in range(ref_b)]
        out_pre_rot = False

    # Optional single static-bucket right-padding on the combined stack
    if memory_buckets:
        if HAS_NUMPY:
            cur_len = int(k_c.shape[2])
            bucket_len = _select_static_bucket(cur_len, memory_buckets)
            if bucket_len > cur_len:
                pad_n = bucket_len - cur_len
                B, H, _, D = k_c.shape
                k_c = np.concatenate([k_c, np.zeros((B, H, pad_n, D), dtype=np.float32)], axis=2)
                v_c = np.concatenate([v_c, np.zeros((B, H, pad_n, D), dtype=np.float32)], axis=2)
                m_c = np.concatenate([m_c, np.zeros((B, pad_n), dtype=np.bool_)], axis=1)
        else:
            cur_len = len(m_c[0]) if m_c else 0
            bucket_len = _select_static_bucket(cur_len, memory_buckets)
            if bucket_len > cur_len:
                pad_n = bucket_len - cur_len
                head_dim = len(k_c[0][0][0]) if (k_c and k_c[0] and k_c[0][0]) else banks[0].record.head_dim
                zero_tok = [0.0] * head_dim
                for b_i in range(len(k_c)):
                    for h_i in range(len(k_c[b_i])):
                        k_c[b_i][h_i] = k_c[b_i][h_i] + [list(zero_tok) for _ in range(pad_n)]
                        v_c[b_i][h_i] = v_c[b_i][h_i] + [list(zero_tok) for _ in range(pad_n)]
                    m_c[b_i] = m_c[b_i] + [False] * pad_n

    (k_out, v_out), mask_out = _to_runtime_tensors(k_c, v_c, m_c, backend=backend, dtype=dtype, device=device)
    return (k_out, v_out), mask_out, out_pre_rot


# ==============================================================================
# 3. URL & PATH SAFETY HELPERS FOR INTERNET SYNC
# ==============================================================================

def _validate_safe_remote_url(
    url: str,
    allowed_hosts: Optional[Sequence[str]] = None,
    allow_insecure_http: bool = False,
) -> str:
    """Validates remote manifest/shard URLs against unsafe schemes and private/loopback networks."""
    parsed = urllib.parse.urlparse(url.strip())
    allowed_schemes = ("https", "http") if allow_insecure_http else ("https",)
    if parsed.scheme.lower() not in allowed_schemes:
        raise ValueError(f"Unsupported URL scheme {parsed.scheme!r}; allowed: {allowed_schemes}")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("Remote URL must include a valid hostname.")

    if allowed_hosts is not None:
        norm_allowed = {h.strip().lower() for h in allowed_hosts if h.strip()}
        if host not in norm_allowed:
            raise ValueError(f"Host {host!r} is not in allowed_hosts.")
        return url.strip()

    if host in ("localhost", "localhost.localdomain") or host.endswith(".local"):
        raise ValueError(f"Refusing to fetch from local hostname: {host!r}")

    # Direct IP literal check
    try:
        ip_obj = ipaddress.ip_address(host)
        if not ip_obj.is_global:
            raise ValueError(f"Refusing to fetch from non-global IP address: {host!r}")
        return url.strip()
    except ValueError as exc:
        if "Refusing" in str(exc):
            raise

    # DNS resolution check (guards against hostnames pointing at loopback/private/metadata IPs)
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
        for info in infos:
            ip_str = info[4][0]
            ip_obj = ipaddress.ip_address(ip_str)
            if not ip_obj.is_global:
                raise ValueError(f"Refusing to fetch from hostname {host!r} resolving to non-global IP {ip_str!r}")
    except socket.gaierror:
        # Let urllib raise the standard network error if DNS is unavailable
        pass

    return url.strip()


def _download_bounded_bytes(
    url: str,
    max_bytes: int,
    timeout: float = 30.0,
    auth_token: Optional[str] = None,
    allowed_hosts: Optional[Sequence[str]] = None,
    allow_insecure_http: bool = False,
) -> bytes:
    """Downloads a remote resource with scheme/network/redirect validation and strict byte-size enforcement."""
    safe_url = _validate_safe_remote_url(
        url,
        allowed_hosts=allowed_hosts,
        allow_insecure_http=allow_insecure_http,
    )

    class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            validated = _validate_safe_remote_url(
                newurl,
                allowed_hosts=allowed_hosts,
                allow_insecure_http=allow_insecure_http,
            )
            return super().redirect_request(req, fp, code, msg, headers, validated)

    opener = urllib.request.build_opener(_SafeRedirectHandler())
    headers = {"User-Agent": "CerebroSpheroid-V5-KVBankSync/1.0"}
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"
    req = urllib.request.Request(safe_url, headers=headers, method="GET")
    with opener.open(req, timeout=timeout) as resp:
        chunks: List[bytes] = []
        total = 0
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"Remote payload exceeded maximum allowed size ({max_bytes} bytes)")
            chunks.append(chunk)
        return b"".join(chunks)


def _content_hash_text(raw_text: str) -> str:
    return hashlib.sha256((raw_text or "").strip().encode("utf-8")).hexdigest()[:32]


def _encode_query_vec_bytes(vec: Optional[Any]) -> Tuple[Optional[bytes], int]:
    if vec is None:
        return None, 0
    raw, shape = _flatten_to_f32_bytes(vec)
    dim = _shape_numel(shape)
    if dim == 0:
        return None, 0
    # L2-normalize to unit length
    if HAS_NUMPY:
        arr = np.frombuffer(raw, dtype=np.float32).copy()
        norm = float(np.linalg.norm(arr))
        if norm > 1e-8:
            arr = arr / norm
        return arr.astype(np.float32).tobytes(), dim
    vals = list(struct.unpack(f"<{dim}f", raw))
    norm = math.sqrt(sum(v * v for v in vals))
    if norm > 1e-8:
        vals = [v / norm for v in vals]
    return struct.pack(f"<{dim}f", *vals), dim


def _cosine_dot(vec_a_bytes: bytes, vec_b_bytes: bytes, dim: int) -> float:
    if dim <= 0 or len(vec_a_bytes) != dim * 4 or len(vec_b_bytes) != dim * 4:
        return 0.0
    if HAS_NUMPY:
        a = np.frombuffer(vec_a_bytes, dtype=np.float32)
        b = np.frombuffer(vec_b_bytes, dtype=np.float32)
        return float(np.dot(a, b))
    a = struct.unpack(f"<{dim}f", vec_a_bytes)
    b = struct.unpack(f"<{dim}f", vec_b_bytes)
    return float(sum(x * y for x, y in zip(a, b)))


# ==============================================================================
# 4. MASTER KV BANK DATABASE (SQLite + CONTENT-ADDRESSED SAFETENSORS + SYNC)
# ==============================================================================

class MasterKVBankStore:
    """
    Persistent Master KV Bank store combining:
      - SQLite metadata & vector index (`banks.db`)
      - Content-addressed `.safetensors` shard storage (`shards/<sha256>.safetensors`)
      - LRU in-memory host cache for hot banks
      - Manifest export & incremental content-addressed HTTPS sync
    """

    def __init__(self, root_dir: Union[str, Path], cache_capacity: int = 128):
        self.root_dir = Path(root_dir).resolve()
        self.shards_dir = (self.root_dir / "shards").resolve()
        self.db_path = (self.root_dir / "banks.db").resolve()
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.shards_dir.mkdir(parents=True, exist_ok=True)

        self._cache_capacity = max(0, int(cache_capacity))
        self._hot_cache: "collections.OrderedDict[str, LoadedKVBank]" = collections.OrderedDict()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def close(self) -> None:
        self._hot_cache.clear()
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> "MasterKVBankStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _init_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS kv_banks (
                bank_id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                domain TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                checkpoint_id TEXT NOT NULL,
                raw_text TEXT NOT NULL,
                query_vec BLOB,
                query_dim INTEGER NOT NULL DEFAULT 0,
                shard_relpath TEXT NOT NULL,
                shard_sha256 TEXT NOT NULL,
                wire_dtype TEXT NOT NULL,
                pre_rotated INTEGER NOT NULL DEFAULT 0,
                num_tokens INTEGER NOT NULL,
                num_heads INTEGER NOT NULL,
                head_dim INTEGER NOT NULL,
                byte_size INTEGER NOT NULL,
                updated_at REAL NOT NULL
            )
            """
        )
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_kv_banks_kind ON kv_banks(kind)")
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_kv_banks_domain ON kv_banks(domain)")
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_kv_banks_ckpt ON kv_banks(checkpoint_id)")
        self._conn.commit()

    def _safe_shard_path(self, shard_sha256: str) -> Tuple[Path, str]:
        """Resolves a content-addressed shard path strictly confined inside `self.shards_dir`."""
        digest = str(shard_sha256 or "").strip().lower()
        if not _HEX_HASH_RE.match(digest):
            raise ValueError(f"Invalid shard SHA-256 digest: {shard_sha256!r}")
        filename = f"{digest}.safetensors"
        resolved = (self.shards_dir / filename).resolve()
        if not str(resolved).startswith(str(self.shards_dir) + os.sep):
            raise ValueError(f"Shard path escapes shards directory: {resolved}")
        return resolved, f"shards/{filename}"

    @staticmethod
    def _validate_bank_id(bank_id: str) -> str:
        bid = str(bank_id or "").strip()
        if not _SAFE_ID_RE.match(bid):
            raise ValueError(f"Invalid bank_id {bank_id!r}; expected 1..160 chars matching [A-Za-z0-9_.:/@-].")
        return bid

    @staticmethod
    def _row_to_record(row: sqlite3.Row, similarity: Optional[float] = None) -> KVBankRecord:
        return KVBankRecord(
            bank_id=str(row["bank_id"]),
            kind=str(row["kind"]),
            domain=str(row["domain"]),
            content_hash=str(row["content_hash"]),
            checkpoint_id=str(row["checkpoint_id"]),
            raw_text=str(row["raw_text"]),
            shard_relpath=str(row["shard_relpath"]),
            shard_sha256=str(row["shard_sha256"]),
            wire_dtype=str(row["wire_dtype"]),
            pre_rotated=bool(row["pre_rotated"]),
            num_tokens=int(row["num_tokens"]),
            num_heads=int(row["num_heads"]),
            head_dim=int(row["head_dim"]),
            byte_size=int(row["byte_size"]),
            query_dim=int(row["query_dim"]),
            updated_at=float(row["updated_at"]),
            similarity=similarity,
        )

    def _atomic_write_shard(self, shard_path: Path, payload: bytes) -> None:
        if shard_path.exists():
            return
        fd, tmp_path = tempfile.mkstemp(prefix=".tmp_kv_", suffix=".safetensors", dir=str(self.shards_dir))
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(payload)
            os.replace(tmp_path, str(shard_path))
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    def put_bank(
        self,
        bank_id: str,
        k_mem: Any,
        v_mem: Any,
        valid_mask: Any,
        *,
        kind: str = "domain_kb",
        domain: str = "general",
        raw_text: str = "",
        checkpoint_id: str = "unknown",
        query_vec: Optional[Any] = None,
        wire_dtype: str = "bf16",
        pre_rotated: bool = False,
    ) -> KVBankRecord:
        """Serializes a KV bank to a content-addressed `.safetensors` shard and upserts SQLite metadata."""
        bid = self._validate_bank_id(bank_id)
        if kind not in VALID_BANK_KINDS:
            raise ValueError(f"Unsupported bank kind {kind!r}; expected one of {VALID_BANK_KINDS}")
        w_dtype = str(wire_dtype or "bf16").lower()
        if w_dtype not in VALID_WIRE_DTYPES:
            raise ValueError(f"Unsupported wire_dtype {wire_dtype!r}; expected one of {VALID_WIRE_DTYPES}")

        k_f32, k_shape = _flatten_to_f32_bytes(k_mem)
        v_f32, v_shape = _flatten_to_f32_bytes(v_mem)
        m_bool, m_shape = _flatten_to_bool_bytes(valid_mask)

        if len(k_shape) != 4 or k_shape != v_shape:
            raise ValueError(f"k_mem and v_mem must share 4D shape [B, H, L, D]; got {k_shape} and {v_shape}")
        B, H, L, D = k_shape
        if len(m_shape) == 4 and m_shape == (B, 1, 1, L):
            m_shape = (B, L)
        elif len(m_shape) == 1 and m_shape[0] == L and B == 1:
            m_shape = (1, L)
        if m_shape != (B, L):
            raise ValueError(f"valid_mask shape {m_shape} incompatible with KV shape {k_shape}")

        content_hash = _content_hash_text(raw_text) if raw_text else hashlib.sha256(k_f32[:1024] + v_f32[:1024]).hexdigest()[:32]
        q_bytes, q_dim = _encode_query_vec_bytes(query_vec)

        meta = {
            "format": "cerebro_spheroid_v5_kv_bank",
            "bank_id": bid,
            "kind": kind,
            "domain": str(domain or "general"),
            "content_hash": content_hash,
            "checkpoint_id": str(checkpoint_id or "unknown"),
            "wire_dtype": w_dtype,
            "pre_rotated": "true" if pre_rotated else "false",
            "num_tokens": str(L),
            "num_heads": str(H),
            "head_dim": str(D),
        }

        tensors: Dict[str, Tuple[str, Tuple[int, ...], bytes]] = {
            "memory_valid_mask": ("BOOL", m_shape, m_bool),
        }
        if w_dtype == "bf16":
            tensors["k_mem"] = ("BF16", k_shape, _f32_bytes_to_bf16_bytes(k_f32))
            tensors["v_mem"] = ("BF16", v_shape, _f32_bytes_to_bf16_bytes(v_f32))
        elif w_dtype == "f32":
            tensors["k_mem"] = ("F32", k_shape, k_f32)
            tensors["v_mem"] = ("F32", v_shape, v_f32)
        else:  # int8
            kq, ks, ks_shape = quantize_kv_int8(k_f32, k_shape)
            vq, vs, vs_shape = quantize_kv_int8(v_f32, v_shape)
            tensors["k_mem"] = ("I8", k_shape, kq)
            tensors["k_scale"] = ("F32", ks_shape, ks)
            tensors["v_mem"] = ("I8", v_shape, vq)
            tensors["v_scale"] = ("F32", vs_shape, vs)

        payload = encode_safetensors_bytes(tensors, metadata=meta)
        shard_sha256 = hashlib.sha256(payload).hexdigest()
        shard_path, shard_relpath = self._safe_shard_path(shard_sha256)
        self._atomic_write_shard(shard_path, payload)

        now = time.time()
        self._conn.execute(
            """
            INSERT INTO kv_banks (
                bank_id, kind, domain, content_hash, checkpoint_id, raw_text,
                query_vec, query_dim, shard_relpath, shard_sha256, wire_dtype,
                pre_rotated, num_tokens, num_heads, head_dim, byte_size, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(bank_id) DO UPDATE SET
                kind=excluded.kind,
                domain=excluded.domain,
                content_hash=excluded.content_hash,
                checkpoint_id=excluded.checkpoint_id,
                raw_text=excluded.raw_text,
                query_vec=excluded.query_vec,
                query_dim=excluded.query_dim,
                shard_relpath=excluded.shard_relpath,
                shard_sha256=excluded.shard_sha256,
                wire_dtype=excluded.wire_dtype,
                pre_rotated=excluded.pre_rotated,
                num_tokens=excluded.num_tokens,
                num_heads=excluded.num_heads,
                head_dim=excluded.head_dim,
                byte_size=excluded.byte_size,
                updated_at=excluded.updated_at
            """,
            (
                bid,
                kind,
                str(domain or "general"),
                content_hash,
                str(checkpoint_id or "unknown"),
                str(raw_text or ""),
                sqlite3.Binary(q_bytes) if q_bytes is not None else None,
                q_dim,
                shard_relpath,
                shard_sha256,
                w_dtype,
                1 if pre_rotated else 0,
                L,
                H,
                D,
                len(payload),
                now,
            ),
        )
        self._conn.commit()
        self._hot_cache.pop(bid, None)
        return self.get_bank_meta(bid)  # type: ignore[return-value]

    def pack_and_store_text(
        self,
        bank_id: str,
        raw_text: str,
        *,
        kind: str,
        domain: str,
        tokenizer: Any,
        encoder: Any,
        torch_model: Optional[Any] = None,
        jax_params: Optional[Dict[str, Any]] = None,
        config: Optional[Any] = None,
        pad_id: int = 0,
        max_tokens: int = 256,
        wire_dtype: str = "bf16",
        pre_rotate: bool = False,
        memory_buckets: Optional[Tuple[int, ...]] = None,
    ) -> KVBankRecord:
        """
        Packs raw text (a skill, system prompt, workspace context, or domain KB chunk)
        into a persistent KV bank using either PyTorch `pack_sensory_memory_kv` or
        JAX `pack_sensory_memory_kv_jax`.

        Defaults to `pre_rotate=False` and `memory_buckets=None` so banks are tightly
        packed and freely composable into `[system_kv | skill_kv | domain_kv]` stacks.
        """
        from src.sensory_memory_retriever import _encode_text_ids

        tok_ids = _encode_text_ids(tokenizer, str(raw_text or "").strip())
        if not tok_ids:
            raise ValueError(f"Bank {bank_id!r} produced zero tokens from raw_text.")
        if max_tokens > 0 and len(tok_ids) > max_tokens:
            tok_ids = tok_ids[:max_tokens]

        ckpt_sig = encoder.checkpoint_signature() if encoder is not None else "unknown"
        q_vec = encoder.encode_token_batches([tok_ids], batch_size=1)[0] if encoder is not None else None

        if torch_model is not None:
            import torch

            dev = next(torch_model.parameters()).device
            m_ids = torch.tensor([tok_ids], dtype=torch.long, device=dev)
            (k_mem, v_mem), m_valid = torch_model.pack_sensory_memory_kv(
                m_ids,
                pad_id=pad_id,
                memory_buckets=memory_buckets,
                pre_rotate=pre_rotate,
            )
        elif jax_params is not None:
            import jax.numpy as jnp
            from src.jax.v5_model import pack_sensory_memory_kv_jax

            m_ids = jnp.asarray([tok_ids], dtype=jnp.int32)
            (k_mem, v_mem), m_valid = pack_sensory_memory_kv_jax(
                jax_params,
                m_ids,
                config=config,
                pad_id=pad_id,
                memory_buckets=memory_buckets,
                pre_rotate=pre_rotate,
            )
        else:
            raise ValueError("pack_and_store_text requires either `torch_model` or `jax_params`.")

        return self.put_bank(
            bank_id=bank_id,
            k_mem=k_mem,
            v_mem=v_mem,
            valid_mask=m_valid,
            kind=kind,
            domain=domain,
            raw_text=raw_text,
            checkpoint_id=ckpt_sig,
            query_vec=q_vec,
            wire_dtype=wire_dtype,
            pre_rotated=pre_rotate,
        )

    def get_bank_meta(self, bank_id: str) -> Optional[KVBankRecord]:
        row = self._conn.execute("SELECT * FROM kv_banks WHERE bank_id = ?", (bank_id,)).fetchone()
        return self._row_to_record(row) if row is not None else None

    def list_banks(
        self,
        *,
        kind: Optional[str] = None,
        domain: Optional[str] = None,
        checkpoint_id: Optional[str] = None,
    ) -> List[KVBankRecord]:
        clauses: List[str] = []
        params: List[Any] = []
        if kind is not None:
            clauses.append("kind = ?")
            params.append(kind)
        if domain is not None:
            clauses.append("domain = ?")
            params.append(domain)
        if checkpoint_id is not None:
            clauses.append("checkpoint_id = ?")
            params.append(checkpoint_id)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(f"SELECT * FROM kv_banks{where} ORDER BY bank_id ASC", tuple(params)).fetchall()
        return [self._row_to_record(r) for r in rows]

    def delete_bank(self, bank_id: str, gc_unreferenced_shard: bool = True) -> bool:
        rec = self.get_bank_meta(bank_id)
        if rec is None:
            return False
        self._conn.execute("DELETE FROM kv_banks WHERE bank_id = ?", (bank_id,))
        self._conn.commit()
        self._hot_cache.pop(bank_id, None)
        if gc_unreferenced_shard:
            cnt = self._conn.execute(
                "SELECT COUNT(*) FROM kv_banks WHERE shard_sha256 = ?",
                (rec.shard_sha256,),
            ).fetchone()[0]
            if cnt == 0:
                shard_path, _ = self._safe_shard_path(rec.shard_sha256)
                shard_path.unlink(missing_ok=True)
        return True

    def load_bank(
        self,
        bank_id: str,
        *,
        verify_hash: bool = True,
    ) -> LoadedKVBank:
        """Loads a persisted KV bank into host memory (with LRU cache & SHA-256 verification)."""
        if bank_id in self._hot_cache:
            self._hot_cache.move_to_end(bank_id)
            return self._hot_cache[bank_id]

        rec = self.get_bank_meta(bank_id)
        if rec is None:
            raise KeyError(f"KV bank not found: {bank_id!r}")

        shard_path, _ = self._safe_shard_path(rec.shard_sha256)
        payload = shard_path.read_bytes()
        if verify_hash:
            actual_sha = hashlib.sha256(payload).hexdigest()
            if actual_sha != rec.shard_sha256:
                raise ValueError(
                    f"Shard integrity check failed for {bank_id!r}: expected {rec.shard_sha256}, got {actual_sha}"
                )

        tensors, meta = decode_safetensors_bytes(payload)
        k_dtype, k_shape, k_raw = tensors["k_mem"]
        v_dtype, v_shape, v_raw = tensors["v_mem"]
        _, m_shape, m_raw = tensors["memory_valid_mask"]

        if k_dtype == "BF16" and v_dtype == "BF16":
            k_f32 = _bf16_bytes_to_f32_bytes(k_raw)
            v_f32 = _bf16_bytes_to_f32_bytes(v_raw)
        elif k_dtype == "F32" and v_dtype == "F32":
            k_f32 = k_raw
            v_f32 = v_raw
        elif k_dtype == "I8" and v_dtype == "I8":
            _, _, ks_raw = tensors["k_scale"]
            _, _, vs_raw = tensors["v_scale"]
            k_f32 = dequantize_kv_int8(k_raw, ks_raw, k_shape)
            v_f32 = dequantize_kv_int8(v_raw, vs_raw, v_shape)
        else:
            raise ValueError(f"Unsupported KV tensor dtypes in shard: k={k_dtype}, v={v_dtype}")

        k_arr = _bytes_to_nested(k_f32, "f", k_shape)
        v_arr = _bytes_to_nested(v_f32, "f", v_shape)
        m_arr = _bytes_to_nested(m_raw, "?", m_shape)
        pre_rot = meta.get("pre_rotated", "false").lower() == "true" or rec.pre_rotated

        loaded = LoadedKVBank(
            record=rec,
            k_mem=k_arr,
            v_mem=v_arr,
            valid_mask=m_arr,
            pre_rotated=pre_rot,
        )
        if self._cache_capacity > 0:
            self._hot_cache[bank_id] = loaded
            self._hot_cache.move_to_end(bank_id)
            while len(self._hot_cache) > self._cache_capacity:
                self._hot_cache.popitem(last=False)
        return loaded

    def search_banks(
        self,
        query_vec: Any,
        *,
        top_k: int = 4,
        kinds: Optional[Sequence[str]] = None,
        domain: Optional[str] = None,
        checkpoint_id: Optional[str] = None,
        min_similarity: float = 0.0,
    ) -> List[KVBankRecord]:
        """Ranks persisted KV banks by cosine similarity against `query_vec`."""
        q_bytes, q_dim = _encode_query_vec_bytes(query_vec)
        if q_bytes is None or q_dim == 0:
            return []

        clauses: List[str] = ["query_vec IS NOT NULL", "query_dim = ?"]
        params: List[Any] = [q_dim]
        if kinds:
            placeholders = ",".join("?" for _ in kinds)
            clauses.append(f"kind IN ({placeholders})")
            params.extend(list(kinds))
        if domain is not None:
            clauses.append("domain = ?")
            params.append(domain)
        if checkpoint_id is not None:
            clauses.append("checkpoint_id = ?")
            params.append(checkpoint_id)

        rows = self._conn.execute(
            f"SELECT * FROM kv_banks WHERE {' AND '.join(clauses)}",
            tuple(params),
        ).fetchall()

        scored: List[Tuple[float, KVBankRecord]] = []
        for row in rows:
            blob = bytes(row["query_vec"])
            sim = _cosine_dot(q_bytes, blob, q_dim)
            if sim >= float(min_similarity):
                scored.append((sim, self._row_to_record(row, similarity=sim)))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [rec for _, rec in scored[: max(1, int(top_k))]]

    def compose_banks(
        self,
        bank_ids: Sequence[str],
        *,
        backend: str = "numpy",
        dtype: str = "bfloat16",
        memory_buckets: Optional[Sequence[int]] = None,
        device: Optional[Any] = None,
        strip_padding: bool = True,
    ) -> Tuple[Tuple[Any, Any], Any, bool]:
        """Loads and stacks `bank_ids` in order into `((k_mem, v_mem), valid_mask, memory_keys_pre_rotated)`."""
        loaded = [self.load_bank(bid) for bid in bank_ids]
        return compose_kv_banks(
            loaded,
            backend=backend,
            dtype=dtype,
            memory_buckets=memory_buckets,
            device=device,
            strip_padding=strip_padding,
        )

    def find_stale_banks(self, current_checkpoint_id: str) -> List[KVBankRecord]:
        """Lists banks whose `checkpoint_id` differs from `current_checkpoint_id`."""
        rows = self._conn.execute(
            "SELECT * FROM kv_banks WHERE checkpoint_id != ? ORDER BY bank_id ASC",
            (str(current_checkpoint_id),),
        ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def repack_for_checkpoint(
        self,
        *,
        tokenizer: Any,
        encoder: Any,
        torch_model: Optional[Any] = None,
        jax_params: Optional[Dict[str, Any]] = None,
        config: Optional[Any] = None,
        pad_id: int = 0,
        max_tokens: int = 256,
        force: bool = False,
    ) -> Dict[str, int]:
        """Re-packs stale banks from stored `raw_text` after upgrading to a new checkpoint."""
        target_sig = encoder.checkpoint_signature()
        candidates = self.list_banks() if force else self.find_stale_banks(target_sig)
        repacked = 0
        skipped = 0
        for rec in candidates:
            if not rec.raw_text.strip():
                skipped += 1
                continue
            self.pack_and_store_text(
                bank_id=rec.bank_id,
                raw_text=rec.raw_text,
                kind=rec.kind,
                domain=rec.domain,
                tokenizer=tokenizer,
                encoder=encoder,
                torch_model=torch_model,
                jax_params=jax_params,
                config=config,
                pad_id=pad_id,
                max_tokens=max_tokens,
                wire_dtype=rec.wire_dtype,
                pre_rotate=rec.pre_rotated,
                memory_buckets=None,
            )
            repacked += 1
        return {"checked": len(candidates), "repacked": repacked, "skipped": skipped}

    # --------------------------------------------------------------------------
    # Manifest Export & Content-Addressed Internet Sync
    # --------------------------------------------------------------------------

    def export_manifest(
        self,
        *,
        base_url: str = "",
        include_raw_text: bool = False,
        include_query_vec: bool = True,
        checkpoint_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Builds a portable `manifest.json` describing all content-addressed KV bank shards."""
        rows = (
            self._conn.execute("SELECT * FROM kv_banks WHERE checkpoint_id = ? ORDER BY bank_id ASC", (checkpoint_id,)).fetchall()
            if checkpoint_id is not None
            else self._conn.execute("SELECT * FROM kv_banks ORDER BY bank_id ASC").fetchall()
        )
        base = base_url.rstrip("/")
        banks_out: List[Dict[str, Any]] = []
        ckpts = set()
        for row in rows:
            ckpts.add(str(row["checkpoint_id"]))
            rel = str(row["shard_relpath"])
            entry: Dict[str, Any] = {
                "bank_id": str(row["bank_id"]),
                "kind": str(row["kind"]),
                "domain": str(row["domain"]),
                "content_hash": str(row["content_hash"]),
                "checkpoint_id": str(row["checkpoint_id"]),
                "shard_relpath": rel,
                "shard_sha256": str(row["shard_sha256"]),
                "wire_dtype": str(row["wire_dtype"]),
                "pre_rotated": bool(row["pre_rotated"]),
                "num_tokens": int(row["num_tokens"]),
                "num_heads": int(row["num_heads"]),
                "head_dim": int(row["head_dim"]),
                "byte_size": int(row["byte_size"]),
                "query_dim": int(row["query_dim"]),
                "updated_at": float(row["updated_at"]),
            }
            if base:
                entry["shard_url"] = f"{base}/{rel}"
            if include_raw_text:
                entry["raw_text"] = str(row["raw_text"])
            if include_query_vec and row["query_vec"] is not None:
                entry["query_vec_b64"] = base64.b64encode(bytes(row["query_vec"])).decode("ascii")
            banks_out.append(entry)

        return {
            "schema_version": 1,
            "generated_at": time.time(),
            "checkpoint_ids": sorted(ckpts),
            "base_url": base,
            "banks": banks_out,
        }

    def write_manifest(
        self,
        manifest_path: Optional[Union[str, Path]] = None,
        *,
        base_url: str = "",
        include_raw_text: bool = False,
        include_query_vec: bool = True,
        checkpoint_id: Optional[str] = None,
    ) -> Path:
        target = Path(manifest_path).resolve() if manifest_path is not None else (self.root_dir / "manifest.json")
        manifest = self.export_manifest(
            base_url=base_url,
            include_raw_text=include_raw_text,
            include_query_vec=include_query_vec,
            checkpoint_id=checkpoint_id,
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        return target

    def sync_from_manifest(
        self,
        manifest_source: Union[str, Dict[str, Any]],
        *,
        base_url: Optional[str] = None,
        kinds: Optional[Sequence[str]] = None,
        domains: Optional[Sequence[str]] = None,
        checkpoint_id: Optional[str] = None,
        auth_token: Optional[str] = None,
        allowed_hosts: Optional[Sequence[str]] = None,
        allow_insecure_http: bool = False,
        timeout: float = 30.0,
    ) -> Dict[str, int]:
        """
        Incrementally synchronizes KV banks from a remote `manifest.json` URL (or parsed dict).
        Only downloads banks whose `shard_sha256` is missing or changed locally, verifying
        SHA-256 and Safetensors structure before committing each shard.
        """
        if isinstance(manifest_source, str):
            raw_manifest = _download_bounded_bytes(
                manifest_source,
                max_bytes=MAX_MANIFEST_BYTES,
                timeout=timeout,
                auth_token=auth_token,
                allowed_hosts=allowed_hosts,
                allow_insecure_http=allow_insecure_http,
            )
            manifest = json.loads(raw_manifest.decode("utf-8"))
            inferred_base = manifest_source.rsplit("/", 1)[0]
        else:
            manifest = manifest_source
            inferred_base = str(manifest.get("base_url") or "")

        eff_base = (base_url if base_url is not None else (manifest.get("base_url") or inferred_base)).rstrip("/")
        kind_set = set(kinds) if kinds else None
        domain_set = set(domains) if domains else None

        downloaded = 0
        up_to_date = 0
        skipped = 0

        for entry in manifest.get("banks", []):
            bid = self._validate_bank_id(entry["bank_id"])
            kind = str(entry.get("kind", "domain_kb"))
            domain = str(entry.get("domain", "general"))
            ckpt = str(entry.get("checkpoint_id", "unknown"))

            if kind not in VALID_BANK_KINDS:
                skipped += 1
                continue
            if kind_set is not None and kind not in kind_set:
                skipped += 1
                continue
            if domain_set is not None and domain not in domain_set:
                skipped += 1
                continue
            if checkpoint_id is not None and ckpt != checkpoint_id:
                skipped += 1
                continue

            expected_sha = str(entry["shard_sha256"]).strip().lower()
            shard_path, shard_relpath = self._safe_shard_path(expected_sha)
            existing = self.get_bank_meta(bid)
            if existing is not None and existing.shard_sha256 == expected_sha and shard_path.exists():
                up_to_date += 1
                continue

            if not shard_path.exists():
                shard_url = str(entry.get("shard_url") or "")
                if not shard_url:
                    if not eff_base:
                        raise ValueError(f"Cannot resolve shard URL for {bid!r}: no shard_url or base_url provided.")
                    shard_url = f"{eff_base}/{shard_relpath}"
                payload = _download_bounded_bytes(
                    shard_url,
                    max_bytes=MAX_SHARD_BYTES,
                    timeout=timeout,
                    auth_token=auth_token,
                    allowed_hosts=allowed_hosts,
                    allow_insecure_http=allow_insecure_http,
                )
                actual_sha = hashlib.sha256(payload).hexdigest()
                if actual_sha != expected_sha:
                    raise ValueError(
                        f"Downloaded shard integrity mismatch for {bid!r}: expected {expected_sha}, got {actual_sha}"
                    )
                # Structural safetensors validation before saving
                decode_safetensors_bytes(payload)
                self._atomic_write_shard(shard_path, payload)
                byte_size = len(payload)
            else:
                byte_size = shard_path.stat().st_size

            q_bytes = None
            q_dim = int(entry.get("query_dim", 0))
            if entry.get("query_vec_b64"):
                q_bytes = base64.b64decode(entry["query_vec_b64"])
                if q_dim <= 0:
                    q_dim = len(q_bytes) // 4

            self._conn.execute(
                """
                INSERT INTO kv_banks (
                    bank_id, kind, domain, content_hash, checkpoint_id, raw_text,
                    query_vec, query_dim, shard_relpath, shard_sha256, wire_dtype,
                    pre_rotated, num_tokens, num_heads, head_dim, byte_size, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(bank_id) DO UPDATE SET
                    kind=excluded.kind,
                    domain=excluded.domain,
                    content_hash=excluded.content_hash,
                    checkpoint_id=excluded.checkpoint_id,
                    raw_text=excluded.raw_text,
                    query_vec=excluded.query_vec,
                    query_dim=excluded.query_dim,
                    shard_relpath=excluded.shard_relpath,
                    shard_sha256=excluded.shard_sha256,
                    wire_dtype=excluded.wire_dtype,
                    pre_rotated=excluded.pre_rotated,
                    num_tokens=excluded.num_tokens,
                    num_heads=excluded.num_heads,
                    head_dim=excluded.head_dim,
                    byte_size=excluded.byte_size,
                    updated_at=excluded.updated_at
                """,
                (
                    bid,
                    kind,
                    domain,
                    str(entry.get("content_hash", expected_sha[:32])),
                    ckpt,
                    str(entry.get("raw_text", "")),
                    sqlite3.Binary(q_bytes) if q_bytes is not None else None,
                    q_dim,
                    shard_relpath,
                    expected_sha,
                    str(entry.get("wire_dtype", "bf16")),
                    1 if entry.get("pre_rotated", False) else 0,
                    int(entry.get("num_tokens", 0)),
                    int(entry.get("num_heads", 0)),
                    int(entry.get("head_dim", 0)),
                    int(byte_size),
                    float(entry.get("updated_at", time.time())),
                ),
            )
            self._hot_cache.pop(bid, None)
            downloaded += 1

        self._conn.commit()
        return {"downloaded": downloaded, "up_to_date": up_to_date, "skipped": skipped}
