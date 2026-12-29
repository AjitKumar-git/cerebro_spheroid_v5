"""
CerebroSpheroid V5: JAX-Native Safetensors Checkpointing & Compressed Cloud Sync Suite.

Features:
1. Pure JAX-Native Safetensors Format (.safetensors):
   - Atomic single-file weight + buffer checkpoints with embedded JSON `__metadata__`.
   - Separate companion `.opt.safetensors` for float32 SCMER/Spheroid optimizer state so
     weight checkpoints stay compact and immediately usable for inference & HF export.
   - Built-in RFC-compliant pure-NumPy/Python Safetensors codec (works even without the
     `safetensors` wheel installed, while remaining 100% bit-identical to HF safetensors).
2. Minimal-Size Cloud Sync Bundles (.safetensors.zip):
   - Bare BF16 weights + compact int16 tract indices + lossless BF16 byte-plane shuffle
     (high exponent bytes grouped separately from low mantissa bytes) + ZIP_DEFLATED.
   - Cuts cloud upload sizes by ~30-35% vs raw BF16 (~85% vs full checkpoints),
     passes strict ZIP_CHECKCONS validation on bioflo.in.
3. Asynchronous Background Checkpoint Manager (AsyncCheckpointManager):
   - Zero-stall CPU thread pool for disk serialization and compressed cloud uploads.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import gc
import glob
import io
import json
import math
import os
import re
import shutil
import struct
import threading
import time
import zipfile
from typing import Any, Dict, List, Optional, Tuple, Union

try:
    import numpy as np
    HAS_NUMPY = True
except Exception:
    np = None
    HAS_NUMPY = False

try:
    import ml_dtypes as _ml_dtypes
    _NP_BF16 = _ml_dtypes.bfloat16
except Exception:
    _ml_dtypes = None
    _NP_BF16 = None

try:
    import jax
    import jax.numpy as jnp
    HAS_JAX = True
except Exception:
    jax = None
    jnp = None
    HAS_JAX = False

try:
    from src.cortical_expansion import apply_net2net_cortical_init, generate_expanded_tract_wiring
except Exception:
    apply_net2net_cortical_init = None
    generate_expanded_tract_wiring = None
from src.v5_config import ModelConfigV5, PRESETS_V5

if HAS_JAX:
    from .v5_model import init_params_v5, generate_small_world_indices
else:
    init_params_v5 = None
    generate_small_world_indices = None


# ==============================================================================
# 1. PURE-PYTHON / NUMPY SAFETENSORS + BF16 BYTE-PLANE SHUFFLE CODEC
# ==============================================================================

_SAFETENSORS_DTYPE_TO_NP = {
    "F32": "float32",
    "F64": "float64",
    "F16": "float16",
    "I64": "int64",
    "I32": "int32",
    "I16": "int16",
    "I8": "int8",
    "U64": "uint64",
    "U32": "uint32",
    "U16": "uint16",
    "U8": "uint8",
    "BOOL": "bool",
}

_NP_NAME_TO_SAFETENSORS = {
    "bfloat16": "BF16",
    "float32": "F32",
    "float64": "F64",
    "float16": "F16",
    "int64": "I64",
    "int32": "I32",
    "int16": "I16",
    "int8": "I8",
    "uint64": "U64",
    "uint32": "U32",
    "uint16": "U16",
    "uint8": "U8",
    "bool": "BOOL",
}


def get_current_rss_gb() -> float:
    """Returns current process Resident Set Size (RSS) in gigabytes."""
    try:
        with open("/proc/self/statm", "r") as f:
            pages = int(f.read().split()[1])
            return (pages * os.sysconf("SC_PAGE_SIZE")) / (1024.0 ** 3)
    except Exception:
        try:
            import resource
            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
        except Exception:
            return 0.0


_LIBC_MALLOC_TRIM = None
_LIBC_MALLOC_TRIM_CHECKED = False


def _trim_libc_heap() -> None:
    """Cached glibc malloc_trim(0) to return freed heap arenas without reloading libc each save."""
    global _LIBC_MALLOC_TRIM, _LIBC_MALLOC_TRIM_CHECKED
    if not _LIBC_MALLOC_TRIM_CHECKED:
        _LIBC_MALLOC_TRIM_CHECKED = True
        try:
            import ctypes as _ctypes_ckpt
            fn = getattr(_ctypes_ckpt.CDLL("libc.so.6"), "malloc_trim", None)
            if fn is not None:
                fn.argtypes = [_ctypes_ckpt.c_size_t]
                fn.restype = _ctypes_ckpt.c_int
                _LIBC_MALLOC_TRIM = fn
        except Exception:
            _LIBC_MALLOC_TRIM = None
    if _LIBC_MALLOC_TRIM is not None:
        try:
            _LIBC_MALLOC_TRIM(0)
        except Exception:
            pass


def _strip_ckpt_ext(path: str) -> str:
    for ext in (".safetensors.zip", ".opt.safetensors", ".safetensors", ".pt"):
        if path.endswith(ext):
            return path[: -len(ext)]
    return path


def _sidecar_json_path(ckpt_path: str) -> str:
    """Safely derives the sidecar .json path for .safetensors, .safetensors.zip, or .pt checkpoints."""
    base = _strip_ckpt_ext(ckpt_path)
    return base + ".json"


def _opt_safetensors_path(ckpt_path: str) -> str:
    """Derives the companion optimizer state .opt.safetensors path."""
    return _strip_ckpt_ext(ckpt_path) + ".opt.safetensors"


def _float32_to_bf16_uint16(arr_f32) -> "np.ndarray":
    """Exact IEEE-754 round-to-nearest-even float32 -> bfloat16 uint16 bit representation."""
    f32 = np.ascontiguousarray(arr_f32, dtype=np.float32)
    u32 = f32.view(np.uint32)
    # Round-to-nearest-even bias on lower 16 bits, preserving NaNs
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    bf16_u16 = (rounded >> np.uint32(16)).astype(np.uint16)
    if np.any(is_nan):
        bf16_u16 = np.where(is_nan, ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16), bf16_u16)
    return np.ascontiguousarray(bf16_u16, dtype="<u2")


def _bf16_uint16_to_float32(u16_arr) -> "np.ndarray":
    """Exact lossless conversion of bfloat16 uint16 bit pattern -> float32."""
    u32 = np.ascontiguousarray(u16_arr, dtype="<u2").astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def _byte_shuffle_bf16(raw_bytes: bytes) -> bytes:
    """Lossless 2-byte plane transpose: [lo0, hi0, lo1, hi1, ...] -> [hi0, hi1, ...] || [lo0, lo1, ...].
    Grouping exponent high-bytes dramatically increases DEFLATE compression ratio (~30-35% smaller uploads).
    """
    n = len(raw_bytes)
    if n < 2 or (n & 1) != 0:
        return raw_bytes
    if HAS_NUMPY:
        u8 = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(-1, 2)
        hi = np.ascontiguousarray(u8[:, 1])
        lo = np.ascontiguousarray(u8[:, 0])
        return hi.tobytes() + lo.tobytes()
    mv = memoryview(raw_bytes)
    return bytes(mv[1::2]) + bytes(mv[0::2])


def _byte_unshuffle_bf16(shuffled: bytes) -> bytes:
    """Exact inverse of `_byte_shuffle_bf16`: restores interleaved little-endian BF16 bytes."""
    n = len(shuffled)
    if n < 2 or (n & 1) != 0:
        return shuffled
    half = n // 2
    if HAS_NUMPY:
        hi = np.frombuffer(shuffled, dtype=np.uint8, count=half, offset=0)
        lo = np.frombuffer(shuffled, dtype=np.uint8, count=half, offset=half)
        out = np.empty((half, 2), dtype=np.uint8)
        out[:, 0] = lo
        out[:, 1] = hi
        return out.tobytes()
    out_ba = bytearray(n)
    out_ba[1::2] = shuffled[:half]
    out_ba[0::2] = shuffled[half:]
    return bytes(out_ba)


def _tensor_to_safetensors_bytes(
    arr: Any,
    force_bf16: bool = False,
    compact_int: bool = False,
) -> Tuple[str, List[int], bytes]:
    """Converts a JAX/NumPy array to (safetensors_dtype, shape, raw_le_bytes)."""
    if HAS_JAX and hasattr(arr, "addressable_shards"):
        arr = jax.device_get(arr)

    dtype_name = str(getattr(arr, "dtype", ""))
    if dtype_name == "bfloat16":
        if HAS_NUMPY:
            raw_np = np.asarray(arr)
            u16 = raw_np.view(np.uint16)
            return "BF16", list(raw_np.shape), np.ascontiguousarray(u16, dtype="<u2").tobytes()
        raise RuntimeError("NumPy is required to serialize bfloat16 arrays")

    np_arr = np.asarray(arr)
    shape = list(np_arr.shape)
    if force_bf16 and np.issubdtype(np_arr.dtype, np.floating):
        u16 = _float32_to_bf16_uint16(np_arr.astype(np.float32))
        return "BF16", shape, u16.tobytes()

    if compact_int and np.issubdtype(np_arr.dtype, np.integer) and np_arr.size > 0:
        mn, mx = int(np_arr.min()), int(np_arr.max())
        if -32768 <= mn and mx <= 32767:
            np_arr = np_arr.astype("<i2")
            return "I16", shape, np.ascontiguousarray(np_arr).tobytes()
        if -2147483648 <= mn and mx <= 2147483647:
            np_arr = np_arr.astype("<i4")
            return "I32", shape, np.ascontiguousarray(np_arr).tobytes()

    st_dtype = _NP_NAME_TO_SAFETENSORS.get(np_arr.dtype.name)
    if st_dtype is None:
        np_arr = np_arr.astype(np.float32)
        st_dtype = "F32"

    # Enforce little-endian byte order per safetensors specification
    if np_arr.dtype.byteorder == ">":
        np_arr = np_arr.astype(np_arr.dtype.newbyteorder("<"))
    return st_dtype, shape, np.ascontiguousarray(np_arr).tobytes()


def encode_safetensors_bytes(
    tensors: Dict[str, Any],
    metadata: Optional[Dict[str, str]] = None,
    force_bf16: bool = False,
    compact_int: bool = False,
    byte_shuffle_bf16: bool = False,
) -> bytes:
    """Encodes a dict of tensors into RFC-compliant Hugging Face Safetensors bytes.

    When `byte_shuffle_bf16=True`, BF16 payloads are byte-plane transposed (exponent bytes
    grouped contiguously) and marked with `__metadata__["cerebro_bf16_shuffle"] = "1"` for
    high-ratio lossless DEFLATE compression inside cloud sync `.safetensors.zip` bundles.
    """
    header: Dict[str, Any] = {}
    meta_str: Dict[str, str] = {}
    if metadata:
        for mk, mv in metadata.items():
            meta_str[str(mk)] = mv if isinstance(mv, str) else json.dumps(mv, default=str)
    if byte_shuffle_bf16:
        meta_str["cerebro_bf16_shuffle"] = "1"
    if meta_str:
        header["__metadata__"] = meta_str

    chunks: List[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        st_dtype, shape, raw = _tensor_to_safetensors_bytes(
            tensors[name], force_bf16=force_bf16, compact_int=compact_int
        )
        if byte_shuffle_bf16 and st_dtype == "BF16":
            raw = _byte_shuffle_bf16(raw)
        end = offset + len(raw)
        header[name] = {
            "dtype": st_dtype,
            "shape": shape,
            "data_offsets": [offset, end],
        }
        chunks.append(raw)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    # Pad header with trailing spaces to 8-byte alignment per safetensors best practices
    pad_len = (8 - (len(header_bytes) % 8)) % 8
    if pad_len:
        header_bytes += b" " * pad_len

    return struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(chunks)


def _safetensors_header_entry(
    arr: Any,
    force_bf16: bool = False,
    compact_int: bool = False,
) -> Tuple[str, List[int], int, Optional[bytes]]:
    """Computes (st_dtype, shape, byte_len, optional_precomputed_bytes) without copying float weights."""
    if not HAS_NUMPY or not hasattr(arr, "dtype") or not hasattr(arr, "shape"):
        st_dtype, shape, raw = _tensor_to_safetensors_bytes(
            arr, force_bf16=force_bf16, compact_int=compact_int
        )
        return st_dtype, shape, len(raw), raw

    shape = [int(s) for s in arr.shape]
    n_elems = 1
    for dim in shape:
        n_elems *= dim

    dtype_name = str(getattr(arr, "dtype", ""))
    if dtype_name == "bfloat16":
        return "BF16", shape, n_elems * 2, None

    try:
        np_dt = np.dtype(arr.dtype)
    except Exception:
        st_dtype, shape, raw = _tensor_to_safetensors_bytes(
            arr, force_bf16=force_bf16, compact_int=compact_int
        )
        return st_dtype, shape, len(raw), raw

    if force_bf16 and np.issubdtype(np_dt, np.floating):
        return "BF16", shape, n_elems * 2, None

    if compact_int and np.issubdtype(np_dt, np.integer) and n_elems > 0:
        # Integer index buffers are tiny; materialize once to determine tight I16/I32/I64 dtype.
        st_dtype, shape, raw = _tensor_to_safetensors_bytes(
            arr, force_bf16=force_bf16, compact_int=compact_int
        )
        return st_dtype, shape, len(raw), raw

    st_dtype = _NP_NAME_TO_SAFETENSORS.get(np_dt.name)
    if st_dtype is None:
        return "F32", shape, n_elems * 4, None
    return st_dtype, shape, n_elems * int(np_dt.itemsize), None


def _write_safetensors_stream(
    writer: Any,
    tensors: Dict[str, Any],
    metadata: Optional[Dict[str, str]] = None,
    force_bf16: bool = False,
    compact_int: bool = False,
    byte_shuffle_bf16: bool = False,
) -> int:
    """Streams RFC-compliant Safetensors directly to `writer` (file or ZipExtFile) with O(1 tensor) RAM."""
    header: Dict[str, Any] = {}
    meta_str: Dict[str, str] = {}
    if metadata:
        for mk, mv in metadata.items():
            meta_str[str(mk)] = mv if isinstance(mv, str) else json.dumps(mv, default=str)
    if byte_shuffle_bf16:
        meta_str["cerebro_bf16_shuffle"] = "1"
    if meta_str:
        header["__metadata__"] = meta_str

    sorted_names = sorted(tensors.keys())
    plan: List[Tuple[str, str, int, Optional[bytes]]] = []
    offset = 0
    for name in sorted_names:
        st_dtype, shape, nbytes, pre_raw = _safetensors_header_entry(
            tensors[name], force_bf16=force_bf16, compact_int=compact_int
        )
        end = offset + nbytes
        header[name] = {
            "dtype": st_dtype,
            "shape": shape,
            "data_offsets": [offset, end],
        }
        plan.append((name, st_dtype, nbytes, pre_raw))
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad_len = (8 - (len(header_bytes) % 8)) % 8
    if pad_len:
        header_bytes += b" " * pad_len

    len_prefix = struct.pack("<Q", len(header_bytes))
    writer.write(len_prefix)
    writer.write(header_bytes)

    for idx, (name, st_dtype, expected_nbytes, pre_raw) in enumerate(plan):
        if pre_raw is not None:
            raw = pre_raw
            plan[idx] = (name, st_dtype, expected_nbytes, None)
        else:
            _, _, raw = _tensor_to_safetensors_bytes(
                tensors[name], force_bf16=force_bf16, compact_int=compact_int
            )
        if byte_shuffle_bf16 and st_dtype == "BF16":
            raw = _byte_shuffle_bf16(raw)
        if len(raw) != expected_nbytes:
            raise RuntimeError(
                f"Safetensors stream size mismatch for '{name}': expected {expected_nbytes} bytes, got {len(raw)}."
            )
        writer.write(raw)
        del raw

    return 8 + len(header_bytes) + offset


def decode_safetensors_bytes(
    data: bytes,
    as_jax: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Decodes RFC-compliant Safetensors bytes (including optional lossless BF16 byte-shuffle)."""
    if len(data) < 8:
        raise ValueError("Invalid safetensors payload: shorter than 8-byte header length.")
    header_len = struct.unpack("<Q", data[:8])[0]
    if header_len == 0 or 8 + header_len > len(data):
        raise ValueError(f"Invalid safetensors header length: {header_len} (payload size {len(data)}).")

    header = json.loads(data[8 : 8 + header_len].decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("Invalid safetensors header: expected JSON object.")

    raw_meta = header.pop("__metadata__", {})
    meta = {str(k): str(v) for k, v in raw_meta.items()} if isinstance(raw_meta, dict) else {}
    is_shuffled = meta.get("cerebro_bf16_shuffle") == "1"
    payload_base = 8 + header_len

    tensors: Dict[str, Any] = {}
    for name, info in header.items():
        st_dtype = info["dtype"]
        shape = tuple(int(s) for s in info["shape"])
        start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        raw_slice = data[payload_base + start : payload_base + end]

        if st_dtype == "BF16":
            if is_shuffled:
                raw_slice = _byte_unshuffle_bf16(raw_slice)
            if HAS_NUMPY:
                u16 = np.frombuffer(raw_slice, dtype="<u2").reshape(shape)
                if _NP_BF16 is not None:
                    arr = u16.view(_NP_BF16).copy()
                else:
                    arr = _bf16_uint16_to_float32(u16)
            else:
                raise RuntimeError("NumPy is required to decode safetensors tensors.")
        else:
            np_dtype_name = _SAFETENSORS_DTYPE_TO_NP.get(st_dtype)
            if np_dtype_name is None:
                raise ValueError(f"Unsupported safetensors dtype '{st_dtype}' for tensor '{name}'.")
            if HAS_NUMPY:
                np_dt = np.dtype(np_dtype_name)
                if np_dt.itemsize > 1:
                    np_dt = np_dt.newbyteorder("<")
                arr = np.frombuffer(raw_slice, dtype=np_dt).reshape(shape).copy()
            else:
                raise RuntimeError("NumPy is required to decode safetensors tensors.")

        if as_jax and HAS_JAX:
            if st_dtype == "BF16" and _NP_BF16 is None:
                arr = jnp.asarray(arr, dtype=jnp.bfloat16)
            else:
                arr = jnp.asarray(arr)
        tensors[name] = arr

    return tensors, meta


def is_safetensors_file(file_path: str) -> bool:
    """Fast magic-byte inspection to verify whether a file is a native Safetensors file."""
    if not file_path or not os.path.exists(file_path):
        return False
    try:
        sz = os.path.getsize(file_path)
        if sz < 10:
            return False
        with open(file_path, "rb") as f:
            head = f.read(10)
        if head[:4] == b"PK\x03\x04":
            return False
        hdr_len = struct.unpack("<Q", head[:8])[0]
        if hdr_len < 2 or 8 + hdr_len > sz:
            return False
        return head[8:9] == b"{"
    except Exception:
        return False


def is_safetensors_zip_bundle(file_path: str) -> bool:
    """Returns True if `file_path` is a compressed Safetensors ZIP cloud bundle."""
    if not file_path or not os.path.exists(file_path) or not zipfile.is_zipfile(file_path):
        return False
    try:
        with zipfile.ZipFile(file_path, "r") as zf:
            names = set(zf.namelist())
            return ("model.safetensors" in names) or ("model.safetensors.bshuf" in names)
    except Exception:
        return False


def _serialize_meta_dict(meta: Optional[dict]) -> Dict[str, str]:
    """Serializes arbitrary checkpoint metadata dict into Safetensors string __metadata__."""
    if not meta:
        return {}

    def _json_default(obj):
        if dataclasses.is_dataclass(obj):
            return dataclasses.asdict(obj)
        return str(obj)

    out: Dict[str, str] = {"format": "cerebro_v5_safetensors"}
    for scalar_k in ("step", "loss", "eval_loss", "ema_loss", "best_eval_loss", "preset", "sync_model", "model"):
        if scalar_k in meta and meta[scalar_k] is not None:
            out[scalar_k] = str(meta[scalar_k])
    out["cerebro_meta_json"] = json.dumps(meta, default=_json_default, separators=(",", ":"))
    return out


def _deserialize_meta_dict(st_meta: Dict[str, str]) -> Dict[str, Any]:
    """Recovers rich Python metadata dictionary from Safetensors `__metadata__`."""
    meta: Dict[str, Any] = {}
    if not st_meta:
        return meta
    if "cerebro_meta_json" in st_meta:
        try:
            parsed = json.loads(st_meta["cerebro_meta_json"])
            if isinstance(parsed, dict):
                meta.update(parsed)
        except Exception:
            pass
    for k, v in st_meta.items():
        if k in ("cerebro_meta_json", "cerebro_bf16_shuffle"):
            continue
        if k not in meta:
            if k == "step":
                try:
                    meta[k] = int(float(v))
                except Exception:
                    meta[k] = 0
            elif k in ("loss", "eval_loss", "ema_loss", "best_eval_loss"):
                try:
                    meta[k] = float(v)
                except Exception:
                    meta[k] = v
            else:
                meta[k] = v
    return meta


# ==============================================================================
# 2. NATIVE SAFETENSORS + MINIMAL-SIZE CLOUD BUNDLE SAVE / LOAD
# ==============================================================================

def save_jax_safetensors(
    params: Dict[str, Any],
    buffers: Tuple[Any, Any],
    save_path: str,
    meta: Optional[dict] = None,
    opt_state: Optional[Dict[str, Any]] = None,
    bare_bf16: bool = False,
) -> str:
    """Saves JAX parameters and tract buffers to native `.safetensors` (ZERO PyTorch dependency).

    - Weights + `core.src_indices` / `core.dst_indices` + JSON metadata are written atomically
      to `save_path`.
    - When `not bare_bf16` and `opt_state` is provided, float32 optimizer moments (`m`, `v`,
      `master_p`, `power_v`) are written atomically to `<stem>.opt.safetensors` so the main
      weight file stays clean, compact, and directly usable for inference.
    """
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    tensors: Dict[str, Any] = {}
    cfg_meta = meta.get("config") if isinstance(meta, dict) else None
    is_tied_emb = (
        getattr(cfg_meta, "use_tied_embeddings", True)
        if (cfg_meta is not None and not isinstance(cfg_meta, dict))
        else (cfg_meta.get("use_tied_embeddings", True) if isinstance(cfg_meta, dict) else True)
    )
    for k, v in params.items():
        # Only skip motor.head.weight when embeddings are tied
        if k == "motor.head.weight" and is_tied_emb and "sensory.embedding.weight" in params:
            continue
        tensors[k] = v
    tensors["core.src_indices"] = buffers[0]
    tensors["core.dst_indices"] = buffers[1]

    meta_payload = dict(meta) if meta else {}
    meta_payload.setdefault("timestamp", time.time())
    st_meta = _serialize_meta_dict(meta_payload)

    tmp_path = f"{save_path}.tmp.{os.getpid()}.{time.time_ns()}"
    with open(tmp_path, "wb") as f:
        _write_safetensors_stream(
            f,
            tensors,
            metadata=st_meta,
            force_bf16=bare_bf16,
            compact_int=bare_bf16,
            byte_shuffle_bf16=False,
        )
    os.replace(tmp_path, save_path)

    # Companion optimizer state safetensors (local disk resume only; never uploaded to cloud)
    if not bare_bf16 and opt_state is not None and isinstance(opt_state, dict):
        try:
            opt_tensors: Dict[str, Any] = {}
            opt_meta: Dict[str, str] = {}
            if "step" in opt_state:
                step_val = opt_state["step"]
                if HAS_JAX and hasattr(step_val, "addressable_shards"):
                    step_val = jax.device_get(step_val)
                opt_meta["step"] = str(int(np.asarray(step_val).item()) if hasattr(step_val, "item") else int(step_val))
            for sub_name in ("m", "v", "master_p", "master_low16", "power_v"):
                if sub_name in opt_state and isinstance(opt_state[sub_name], dict):
                    for pk, pv in opt_state[sub_name].items():
                        opt_tensors[f"{sub_name}.{pk}"] = pv
            if opt_tensors:
                opt_path = _opt_safetensors_path(save_path)
                tmp_opt = f"{opt_path}.tmp.{os.getpid()}.{time.time_ns()}"
                with open(tmp_opt, "wb") as f_opt:
                    _write_safetensors_stream(f_opt, opt_tensors, metadata=opt_meta, force_bf16=False)
                opt_tensors.clear()
                del opt_tensors
                os.replace(tmp_opt, opt_path)
        except Exception as e_opt:
            print(f"⚠️ [save_jax_safetensors] Could not serialize optimizer state: {e_opt}")

    # Sidecar JSON for instant discovery without reading binary checkpoint
    if meta and not bare_bf16:
        meta_path = _sidecar_json_path(save_path)
        def _json_default(obj):
            if dataclasses.is_dataclass(obj):
                return dataclasses.asdict(obj)
            return str(obj)
        tmp_meta = f"{meta_path}.tmp.{os.getpid()}.{time.time_ns()}"
        with open(tmp_meta, "w", encoding="utf-8") as f:
            json.dump(meta_payload, f, indent=2, default=_json_default)
        os.replace(tmp_meta, meta_path)

    return save_path


def save_jax_cloud_bundle(
    params: Dict[str, Any],
    buffers: Tuple[Any, Any],
    save_path: str,
    meta: Optional[dict] = None,
    byte_shuffle: bool = True,
    compresslevel: int = 6,
) -> Tuple[str, int, int]:
    """Builds a minimal-size, lossless bare-BF16 cloud sync archive (.safetensors.zip).

    Optimizations minimizing upload bandwidth & storage:
    1. Strictly bare BF16 weights (zero optimizer states, zero master fp32 weights).
    2. Compact int16 small-world tract indices (75% smaller than int64).
    3. Lossless BF16 byte-plane shuffle (groups high exponent bytes separately from low
       mantissa bytes) + standard RFC 1951 ZIP_DEFLATED compression -> ~30-35% smaller
       than raw BF16 .pt uploads while remaining 100% bit-exact lossless.
    4. Strict RFC ZIP layout passing live bioflo.in `ZipArchive::CHECKCONS` with zero PyTorch.

    Returns:
        (save_path, uncompressed_bytes, compressed_bytes)
    """
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    tensors: Dict[str, Any] = {}
    cfg_meta = meta.get("config") if isinstance(meta, dict) else None
    is_tied_emb = (
        getattr(cfg_meta, "use_tied_embeddings", True)
        if (cfg_meta is not None and not isinstance(cfg_meta, dict))
        else (cfg_meta.get("use_tied_embeddings", True) if isinstance(cfg_meta, dict) else True)
    )
    for k, v in params.items():
        if k == "motor.head.weight" and is_tied_emb and "sensory.embedding.weight" in params:
            continue
        tensors[k] = v
    tensors["core.src_indices"] = buffers[0]
    tensors["core.dst_indices"] = buffers[1]

    bare_meta: Dict[str, Any] = {
        "step": meta.get("step", 0) if meta else 0,
        "loss": meta.get("loss", 0.0) if meta else 0.0,
        "eval_loss": meta.get("eval_loss", 0.0) if meta else 0.0,
        "timestamp": time.time(),
    }
    if meta:
        for mk in (
            "model", "sync_model", "preset", "stage", "config", "best_eval_loss", "ema_loss",
            "use_rope", "rope_theta", "max_seq_len", "sensory_position_steps", "max_phase_steps", "num_sensory_layers", "prompt_len",
            "thinking_cycles", "min_thinking_cycles", "max_thinking_cycles", "thinking_bptt_cycles",
            "thinking_halt_threshold", "thinking_cost_weight",
            "use_confidence_thinking", "thinking_confidence_loss_weight",
            "thinking_confidence_target_ce", "thinking_target_avg_cycles",
            "num_mtp_heads", "use_tied_embeddings",
            "use_centralized_readout", "use_shell_tap", "use_bidirectional_tracts",
            "use_sparse_mot", "top_k_tracts", "use_dynamic_mot", "mot_token_top_k", "mot_block_top_k", "mot_balance_loss_weight", "shortcut_rank", "shortcut_max_span", "shortcut_logit_softcap", "shortcut_mix_max", "shortcut_gate_min", "shortcut_gate_max", "shortcut_flux_cap", "use_convex_inward_cascade", "use_balanced_shell_readout", "use_shortcut_fast_exit", "shortcut_fast_exit_threshold", "shortcut_fast_exit_ce_pivot", "shortcut_fast_exit_loss_weight", "shortcut_fast_exit_max_rate", "use_outward_only_tracts", "use_laminar_transport",
            "use_spectral_core_readout", "use_deliberation_probe", "use_adaptive_thinking",
            "use_per_token_efference", "use_swiglu",
            "use_sensory_core_coupling", "use_parallel_plan_scan", "use_sequential_cascade",
            "use_sync_inward_cascade", "preserve_shell_norm_clamp", "use_core_halting",
            "top_k_resonance", "cumulative_tokens", "cumulative_prompt_tokens",
            "cumulative_loss_tokens", "cumulative_padded_tokens", "lifetime_tokens",
            "tokens_by_dataset",
            "use_engram", "engram_preset", "engram_head_dim", "engram_gate_init", "engram_row_align", "engram_always_project",
        ):
            if mk in meta:
                bare_meta[mk] = meta[mk]

    st_meta = _serialize_meta_dict(bare_meta)
    entry_name = "model.safetensors.bshuf" if byte_shuffle else "model.safetensors"
    manifest = {
        "format": "cerebro_v5_safetensors_bundle",
        "version": 1,
        "entry": entry_name,
        "dtype": "bfloat16",
        "byte_shuffle": bool(byte_shuffle),
        "step": bare_meta["step"],
        "loss": bare_meta["loss"],
        "eval_loss": bare_meta["eval_loss"],
    }
    manifest_bytes = json.dumps(manifest, separators=(",", ":")).encode("utf-8")

    tmp_path = f"{save_path}.tmp.{os.getpid()}.{time.time_ns()}"
    with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=compresslevel, allowZip64=True) as zf:
        z_manifest = zipfile.ZipInfo("manifest.json", date_time=(1980, 1, 1, 0, 0, 0))
        z_manifest.compress_type = zipfile.ZIP_DEFLATED
        zf.writestr(z_manifest, manifest_bytes)

        z_model = zipfile.ZipInfo(entry_name, date_time=(1980, 1, 1, 0, 0, 0))
        z_model.compress_type = zipfile.ZIP_DEFLATED
        with zf.open(z_model, "w", force_zip64=True) as z_out:
            raw_payload_len = _write_safetensors_stream(
                z_out,
                tensors,
                metadata=st_meta,
                force_bf16=True,
                compact_int=True,
                byte_shuffle_bf16=byte_shuffle,
            )

    os.replace(tmp_path, save_path)
    compressed_size = os.path.getsize(save_path)
    return save_path, raw_payload_len, compressed_size


def load_raw_checkpoint_dict(ckpt_path: str) -> Dict[str, Any]:
    """Loads ANY CerebroSpheroid V5 checkpoint format into a unified dictionary:
      - Native `.safetensors` (zero PyTorch)
      - Compressed cloud `.safetensors.zip` bundle (even if saved under `.pt` filename; zero PyTorch)
      - Legacy PyTorch `.pt` checkpoint (fallback when `torch` is installed)

    Returns a dict with `"model_state"` (mapping key -> NumPy array / tensor) plus metadata keys.
    """
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found at: {ckpt_path}")

    # 1. Native raw .safetensors file
    if is_safetensors_file(ckpt_path):
        with open(ckpt_path, "rb") as f:
            raw_bytes = f.read()
        tensors, st_meta = decode_safetensors_bytes(raw_bytes, as_jax=False)
        from src.jax.quantize import dequantize_state_int8
        tensors = dequantize_state_int8(tensors)
        ckpt: Dict[str, Any] = _deserialize_meta_dict(st_meta)
        ckpt["model_state"] = tensors
        ckpt["_checkpoint_format"] = "safetensors"
        json_path = _sidecar_json_path(ckpt_path)
        if os.path.exists(json_path):
            try:
                with open(json_path, "r", encoding="utf-8") as jf:
                    side = json.load(jf)
                    if isinstance(side, dict):
                        for sk, sv in side.items():
                            ckpt.setdefault(sk, sv)
            except Exception:
                pass
        return ckpt

    # 2. Compressed Safetensors ZIP cloud bundle (works regardless of .pt or .safetensors.zip filename!)
    if is_safetensors_zip_bundle(ckpt_path):
        with zipfile.ZipFile(ckpt_path, "r") as zf:
            names = set(zf.namelist())
            entry = "model.safetensors.bshuf" if "model.safetensors.bshuf" in names else "model.safetensors"
            payload = zf.read(entry)
            tensors, st_meta = decode_safetensors_bytes(payload, as_jax=False)
            from src.jax.quantize import dequantize_state_int8
            tensors = dequantize_state_int8(tensors)
            ckpt = _deserialize_meta_dict(st_meta)
            if "manifest.json" in names:
                try:
                    man = json.loads(zf.read("manifest.json").decode("utf-8"))
                    if isinstance(man, dict):
                        for mk in ("step", "loss", "eval_loss"):
                            if mk in man and mk not in ckpt:
                                ckpt[mk] = man[mk]
                except Exception:
                    pass
        ckpt["model_state"] = tensors
        ckpt["_checkpoint_format"] = "safetensors_zip"
        json_path = _sidecar_json_path(ckpt_path)
        if os.path.exists(json_path):
            try:
                with open(json_path, "r", encoding="utf-8") as jf:
                    side = json.load(jf)
                    if isinstance(side, dict):
                        for sk, sv in side.items():
                            ckpt.setdefault(sk, sv)
            except Exception:
                pass
        return ckpt

    raise ValueError(
        f"Unsupported checkpoint format at {ckpt_path!r}. "
        "Expected native `.safetensors` or compressed `.safetensors.zip` archive."
    )


def infer_v5_config_from_checkpoint(
    ckpt_or_path: Union[str, Dict[str, Any]],
    default_preset: str = "v5_small",
    *,
    max_seq_len: Optional[int] = None,
    sensory_position_steps: Optional[int] = None,
    max_phase_steps: Optional[int] = None,
    rope_theta: Optional[float] = None,
    config_overrides: Optional[Dict[str, Any]] = None,
) -> ModelConfigV5:
    """Pure-Python/NumPy inference of `ModelConfigV5` directly from `.safetensors`, `.safetensors.zip`, or `.pt`.
    Requires ZERO PyTorch dependency.
    """
    ckpt = load_raw_checkpoint_dict(ckpt_or_path) if isinstance(ckpt_or_path, str) else ckpt_or_path
    state = ckpt.get("model_state") or ckpt.get("params") or ckpt.get("state_dict") or ckpt

    # Start from explicit preset or embedded config dict if available
    preset_name = ckpt.get("preset") or default_preset
    if preset_name in ("tpu_v5e_1", "tpu_v6e_1", "tpu_v6e"):
        preset_name = "v5_small"
    base_kwargs = dict(PRESETS_V5.get(preset_name, PRESETS_V5.get("v5_small", {})))

    cfg_d = ckpt.get("config")
    valid_fields = set(ModelConfigV5.__dataclass_fields__.keys())
    if isinstance(cfg_d, ModelConfigV5):
        base_kwargs.update(dataclasses.asdict(cfg_d))
    elif isinstance(cfg_d, dict):
        for k, v in cfg_d.items():
            if k in valid_fields:
                base_kwargs[k] = v

    for meta_k in (
        "use_rope", "rope_theta", "max_seq_len", "max_phase_steps", "num_sensory_layers",
        "thinking_cycles", "min_thinking_cycles", "max_thinking_cycles", "thinking_bptt_cycles",
        "thinking_halt_threshold", "thinking_cost_weight",
        "use_confidence_thinking", "thinking_confidence_loss_weight",
        "thinking_confidence_target_ce", "thinking_target_avg_cycles",
        "num_mtp_heads", "use_tied_embeddings",
        "use_centralized_readout", "use_shell_tap", "use_bidirectional_tracts",
        "use_sparse_mot", "top_k_tracts", "use_dynamic_mot", "mot_token_top_k", "mot_block_top_k", "mot_balance_loss_weight", "shortcut_rank", "shortcut_max_span", "shortcut_logit_softcap", "shortcut_mix_max", "shortcut_gate_min", "shortcut_gate_max", "shortcut_flux_cap", "use_convex_inward_cascade", "use_balanced_shell_readout", "use_shortcut_fast_exit", "shortcut_fast_exit_threshold", "shortcut_fast_exit_ce_pivot", "shortcut_fast_exit_loss_weight", "shortcut_fast_exit_max_rate", "use_outward_only_tracts", "use_laminar_transport",
        "use_spectral_core_readout", "use_deliberation_probe", "use_adaptive_thinking",
        "use_per_token_efference", "use_swiglu", "use_sensory_core_coupling",
        "use_parallel_plan_scan", "use_sequential_cascade", "use_sync_inward_cascade",
        "preserve_shell_norm_clamp", "use_core_halting", "top_k_resonance",
        "use_engram", "engram_preset", "engram_head_dim", "engram_gate_init", "engram_row_align", "engram_always_project",
    ):
        if meta_k in ckpt and ckpt[meta_k] is not None:
            base_kwargs[meta_k] = ckpt[meta_k]

    if isinstance(state, dict):
        # Infer vocab_size & surface_dim from embedding
        for emb_k in ("sensory.embedding.weight", "sensory_dnn.embedding.weight"):
            if emb_k in state and hasattr(state[emb_k], "shape") and len(state[emb_k].shape) == 2:
                base_kwargs["vocab_size"] = int(state[emb_k].shape[0])
                base_kwargs["surface_dim"] = int(state[emb_k].shape[1])
                break

        # Infer Engram N-gram table configuration if present
        if "engram.table.weight" in state and hasattr(state["engram.table.weight"], "shape") and len(state["engram.table.weight"].shape) == 2:
            eg_rows, eg_hd = int(state["engram.table.weight"].shape[0]), int(state["engram.table.weight"].shape[1])
            base_kwargs["use_engram"] = True
            base_kwargs["engram_head_dim"] = eg_hd
            if "engram_preset" not in base_kwargs:
                from src.v5_config import ENGRAM_PRESETS_V5, resolve_engram_layout
                for p_name in tuple(ENGRAM_PRESETS_V5.keys()):
                    lay = resolve_engram_layout(preset=p_name, head_dim=eg_hd)
                    if eg_rows in (lay["padded_rows"], lay["total_prime_rows"]):
                        base_kwargs["engram_preset"] = p_name
                        break
        if "engram.proj.weight" in state:
            base_kwargs["engram_always_project"] = True

        # Infer radial_dim from radial_in_proj
        for rad_k in ("core.radial_in_proj.weight", "volumetric_core.radial_in_proj.weight"):
            if rad_k in state and hasattr(state[rad_k], "shape") and len(state[rad_k].shape) == 2:
                base_kwargs["radial_dim"] = int(state[rad_k].shape[0])
                break

        # Infer num_shells
        for sh_k in ("core.shell_gains", "volumetric_core.shell_gains", "core.intra_norms.weight", "motor.shell_score", "motor_decoder.shell_score"):
            if sh_k in state and hasattr(state[sh_k], "shape"):
                base_kwargs["num_shells"] = int(state[sh_k].shape[0])
                break

        # Infer num_shortcut_tracts & low-rank shortcut_rank
        for tr_k in ("core.shortcut_weight", "volumetric_core.shortcut_weight", "core.shortcut_down", "volumetric_core.shortcut_down", "core.shortcut_gate", "volumetric_core.shortcut_gate"):
            if tr_k in state and hasattr(state[tr_k], "shape"):
                base_kwargs["num_shortcut_tracts"] = int(state[tr_k].shape[0])
                break
        if "core.shortcut_down" in state and hasattr(state["core.shortcut_down"], "shape") and len(state["core.shortcut_down"].shape) == 3:
            base_kwargs["shortcut_rank"] = int(state["core.shortcut_down"].shape[2])
        elif "core.shortcut_weight" in state or "volumetric_core.shortcut_weight" in state:
            base_kwargs["shortcut_rank"] = 0
        if "core.shortcut_router.weight" in state:
            base_kwargs["use_dynamic_mot"] = True
        elif "use_dynamic_mot" not in ckpt:
            _saved_cfg_dm = ckpt.get("config") if isinstance(ckpt.get("config"), dict) else {}
            if "use_dynamic_mot" in _saved_cfg_dm:
                base_kwargs["use_dynamic_mot"] = bool(_saved_cfg_dm["use_dynamic_mot"])
            else:
                base_kwargs["use_dynamic_mot"] = False
        if "core.shortcut_fast_gate.weight" in state:
            base_kwargs["use_shortcut_fast_exit"] = True
        if "use_outward_only_tracts" not in ckpt:
            _saved_cfg_o = ckpt.get("config") if isinstance(ckpt.get("config"), dict) else {}
            if "use_outward_only_tracts" in _saved_cfg_o:
                base_kwargs["use_outward_only_tracts"] = bool(_saved_cfg_o["use_outward_only_tracts"])
            elif "core.src_indices" in state and "core.dst_indices" in state:
                _s_inf = _to_numpy(state["core.src_indices"])
                _d_inf = _to_numpy(state["core.dst_indices"])
                if _s_inf.size > 0 and _s_inf.shape == _d_inf.shape and bool(np.all(_s_inf < _d_inf)):
                    base_kwargs["use_outward_only_tracts"] = True
                else:
                    base_kwargs["use_outward_only_tracts"] = False
            else:
                # Legacy checkpoints saved before outward-only corticofugal tracts keep bit-exact original wiring
                base_kwargs["use_outward_only_tracts"] = False
        if base_kwargs.get("use_outward_only_tracts", False):
            base_kwargs["use_bidirectional_tracts"] = False

        # Infer sensory_position_steps & max_phase_steps
        for pos_k in ("sensory.pos_embed.weight", "sensory_dnn.pos_embed.weight"):
            if pos_k in state and hasattr(state[pos_k], "shape"):
                base_kwargs["sensory_position_steps"] = int(state[pos_k].shape[0])
                break
        for ph_k in ("motor.phase_embed.weight", "motor_decoder.phase_embed.weight"):
            if ph_k in state and hasattr(state[ph_k], "shape"):
                base_kwargs["max_phase_steps"] = int(state[ph_k].shape[0])
                break

        # Infer extra sensory layers count & MTP heads count
        # Note: init_params_v5 indexes extra sensory layers 0..num_sensory_layers-2 (so max+2),
        # while MTP auxiliary heads are 1-indexed motor.mtp.1..num_mtp_heads-1 (so max+1).
        extra_indices = set()
        mtp_indices = set()
        for k in state.keys():
            m = re.match(r"^(?:sensory|sensory_dnn)\.extra_layers\.(\d+)\.", k)
            if m:
                extra_indices.add(int(m.group(1)))
            m_mtp = re.match(r"^(?:motor|motor_decoder)\.mtp\.(\d+)\.", k)
            if m_mtp:
                mtp_indices.add(int(m_mtp.group(1)))
        if extra_indices:
            base_kwargs["num_sensory_layers"] = max(extra_indices) + 2
        if mtp_indices:
            base_kwargs["num_mtp_heads"] = max(mtp_indices) + 1

        has_model_tensors = any(
            k.startswith(("sensory.", "sensory_dnn.", "core.", "volumetric_core.", "motor.", "motor_decoder."))
            for k in state.keys()
        )
        if has_model_tensors:
            # Infer optional architectural flags from actual JAX (and legacy) parameter keys.
            # Note: `use_sparse_mot` and `use_bidirectional_tracts` do not allocate separate JAX
            # parameter tensors (JAX uses `core.shortcut_gate` + `top_k_tracts` and symmetric
            # small-world indices), so we preserve preset/config/meta values rather than forcing False.
            base_kwargs["use_sync_inward_cascade"] = any("sync_inward_phi" in k for k in state.keys())
            if any("shortcut_rev_gate" in k for k in state.keys()):
                base_kwargs["use_bidirectional_tracts"] = True
            if any("tract_router.weight" in k for k in state.keys()):
                base_kwargs["use_sparse_mot"] = True
            base_kwargs["use_per_token_efference"] = any("efference_gate.weight" in k for k in state.keys())
            base_kwargs["use_laminar_transport"] = any(
                ("laminar_in_gate" in k or "laminar_out_gate" in k or "laminar_gain" in k)
                for k in state.keys()
            )
            base_kwargs["use_spectral_core_readout"] = any(
                ("spectral_band_gains" in k or "spectral_residual_gate" in k or "spectral_norm.weight" in k or "spectral_proj.weight" in k)
                for k in state.keys()
            )
            base_kwargs["use_adaptive_thinking"] = any("halting_gate.weight" in k for k in state.keys())
            base_kwargs["use_deliberation_probe"] = any(
                ("deliberation_probe" in k or "delib_probe" in k) for k in state.keys()
            )
            if any(k in state for k in ("sensory.embedding.weight", "sensory_dnn.embedding.weight")):
                has_untied_head = any(
                    k in state for k in ("motor.head.weight", "motor_decoder.head.weight")
                )
                if has_untied_head:
                    base_kwargs["use_tied_embeddings"] = False
                elif "use_tied_embeddings" not in base_kwargs:
                    base_kwargs["use_tied_embeddings"] = True

        # Infer num_heads matching known presets if surface_dim changed
        s_dim = int(base_kwargs.get("surface_dim", 640))
        if s_dim == 384:
            base_kwargs["num_heads"] = 6
        elif s_dim == 640:
            base_kwargs["num_heads"] = 8
        elif s_dim == 768:
            base_kwargs["num_heads"] = 8
        elif s_dim == 1024:
            base_kwargs["num_heads"] = 8
        elif s_dim == 2048:
            base_kwargs["num_heads"] = 16
        elif s_dim == 3072:
            base_kwargs["num_heads"] = 24
        elif s_dim == 4096:
            base_kwargs["num_heads"] = 32
        elif s_dim % int(base_kwargs.get("num_heads", 8)) != 0:
            for cand in (32, 24, 16, 12, 8, 6, 4, 2, 1):
                if s_dim % cand == 0:
                    base_kwargs["num_heads"] = cand
                    break

        # Preserve V5.1 full-mantle & parallel scan defaults when 4+ sensory layers or sync cascade detected
        if base_kwargs.get("use_sync_inward_cascade") or int(base_kwargs.get("num_sensory_layers", 1)) >= 4:
            base_kwargs.setdefault("use_sensory_core_coupling", True)
            base_kwargs.setdefault("use_parallel_plan_scan", True)
            base_kwargs.setdefault("use_sequential_cascade", True)
            base_kwargs.setdefault("preserve_shell_norm_clamp", True)
            base_kwargs.setdefault("use_core_halting", True)
            base_kwargs.setdefault("top_k_resonance", 0)
            base_kwargs.setdefault("use_centralized_readout", False)

    # Apply explicit long-context / SFT config overrides after tensor-shape inference
    if isinstance(config_overrides, dict):
        for k, v in config_overrides.items():
            if k in valid_fields and v is not None:
                base_kwargs[k] = v

    from src.v5_config import MAX_CONTEXT_LENGTH, resolve_long_context_rope_theta

    context_override_applied = False
    if sensory_position_steps is not None:
        base_kwargs["sensory_position_steps"] = max(1, min(int(sensory_position_steps), MAX_CONTEXT_LENGTH))
        context_override_applied = True
    if max_phase_steps is not None:
        base_kwargs["max_phase_steps"] = max(1, min(int(max_phase_steps), MAX_CONTEXT_LENGTH))
        context_override_applied = True
    if max_seq_len is not None:
        req_seq = max(1, min(int(max_seq_len), MAX_CONTEXT_LENGTH))
        base_kwargs["max_seq_len"] = req_seq
        if rope_theta is None and req_seq > 32768:
            base_kwargs["rope_theta"] = max(
                float(base_kwargs.get("rope_theta", 500000.0)),
                resolve_long_context_rope_theta(req_seq),
            )
        context_override_applied = True
    if rope_theta is not None:
        base_kwargs["rope_theta"] = float(rope_theta)
    if context_override_applied:
        base_kwargs["max_seq_len"] = max(
            int(base_kwargs.get("max_seq_len", 2048)),
            int(base_kwargs.get("sensory_position_steps", 2048)),
            int(base_kwargs.get("max_phase_steps", 2048)),
        )

    clean_kwargs = {k: v for k, v in base_kwargs.items() if k in valid_fields}
    return ModelConfigV5(**clean_kwargs)


def load_jax_checkpoint(
    ckpt_path: str,
    config: Optional[ModelConfigV5] = None,
    target_dtype=None,
    seed: int = 42,
    default_preset: str = "v5_small",
    *,
    max_seq_len: Optional[int] = None,
    sensory_position_steps: Optional[int] = None,
    max_phase_steps: Optional[int] = None,
    rope_theta: Optional[float] = None,
    config_overrides: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Tuple[Any, Any], ModelConfigV5, dict]:
    """Unified JAX-native checkpoint loader supporting `.safetensors`, `.safetensors.zip`, and legacy `.pt`.
    Requires ZERO PyTorch for `.safetensors` and `.safetensors.zip` checkpoints.
    """
    if not HAS_JAX:
        raise RuntimeError("JAX is required to load parameters into JAX arrays.")
    if target_dtype is None:
        target_dtype = jnp.float32

    ckpt = load_raw_checkpoint_dict(ckpt_path)
    cfg = (
        config
        if config is not None
        else infer_v5_config_from_checkpoint(
            ckpt,
            default_preset=default_preset,
            max_seq_len=max_seq_len,
            sensory_position_steps=sensory_position_steps,
            max_phase_steps=max_phase_steps,
            rope_theta=rope_theta,
            config_overrides=config_overrides,
        )
    )
    params, buffers = init_params_v5(jax.random.PRNGKey(seed), cfg)
    restored, buffers = adapt_and_load_checkpoint_weights(ckpt, params, target_dtype, cfg, buffers=buffers)

    # Restore exact tract wiring buffers if present in checkpoint (unless outward-only strips legacy inward bypasses like 14->3)
    raw_state = ckpt.get("model_state") or ckpt.get("params") or ckpt.get("state_dict") or ckpt
    if isinstance(raw_state, dict) and "core.src_indices" in raw_state and "core.dst_indices" in raw_state:
        src_arr = _to_numpy(raw_state["core.src_indices"])
        dst_arr = _to_numpy(raw_state["core.dst_indices"])
        if src_arr.shape == buffers[0].shape and dst_arr.shape == buffers[1].shape:
            _inward_cnt = int(np.sum(src_arr >= dst_arr))
            if getattr(cfg, "use_outward_only_tracts", False) and _inward_cnt > 0:
                print(
                    f"✂️ [Outward-Only Rewire] Stripped {_inward_cnt}/{src_arr.size} legacy inward bypass tracts "
                    f"(e.g. 14->3) from {os.path.basename(ckpt_path)} -> strictly outward-only (src < dst)."
                )
                if "core.shortcut_gate" in params:
                    params["core.shortcut_gate"] = jnp.zeros_like(params["core.shortcut_gate"])
            else:
                buffers = (jnp.asarray(src_arr, dtype=jnp.int32), jnp.asarray(dst_arr, dtype=jnp.int32))

    fmt = ckpt.get("_checkpoint_format", "safetensors")
    print(f"✓ Loaded {restored}/{len(params)} JAX parameter arrays from {os.path.basename(ckpt_path)} [{fmt}]")

    meta = {k: v for k, v in ckpt.items() if k not in ("model_state", "params", "state_dict", "opt_state")}
    return params, buffers, cfg, meta


# ==============================================================================
# 3. LEGACY PYTORCH COMPATIBILITY & ON-DEMAND EXPORT HELPERS
# ==============================================================================

def canonicalize_pt_zip(file_path: str) -> bool:
    """Re-packs a PyTorch .pt ZIP archive into a strict RFC-compliant ZIP_STORED archive."""
    if not file_path or not os.path.exists(file_path) or not zipfile.is_zipfile(file_path):
        return False

    try:
        with zipfile.ZipFile(file_path, "r") as zin:
            infos = zin.infolist()
            if not infos:
                return False

            needs_repack = False
            expected_offset = 0
            for info in infos:
                if info.extra or (info.flag_bits & 0x08) or info.header_offset != expected_offset:
                    needs_repack = True
                    break
                expected_offset = info.header_offset + 30 + len(info.filename.encode("utf-8")) + info.compress_size

            if not needs_repack:
                with open(file_path, "rb") as fh:
                    for info in infos:
                        fh.seek(info.header_offset + 26)
                        hdr_lens = fh.read(4)
                        if len(hdr_lens) < 4:
                            needs_repack = True
                            break
                        fn_len, ex_len = struct.unpack("<HH", hdr_lens)
                        if ex_len != 0 or fn_len != len(info.filename.encode("utf-8")):
                            needs_repack = True
                            break

            if not needs_repack:
                return True

            tmp_zip = f"{file_path}.canon.{os.getpid()}.{time.time_ns()}"
            try:
                with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zout:
                    for info in infos:
                        clean_info = zipfile.ZipInfo(filename=info.filename, date_time=(1980, 1, 1, 0, 0, 0))
                        clean_info.compress_type = zipfile.ZIP_STORED
                        force_z64 = info.file_size >= 0x7FFFFFFF
                        with zin.open(info, "r") as src_f, zout.open(clean_info, "w", force_zip64=force_z64) as dst_f:
                            shutil.copyfileobj(src_f, dst_f, length=1024 * 1024)
                if zipfile.is_zipfile(tmp_zip):
                    os.replace(tmp_zip, file_path)
                    return True
            finally:
                if os.path.exists(tmp_zip):
                    try:
                        os.remove(tmp_zip)
                    except OSError:
                        pass
    except Exception:
        return False
    return False


def restore_spheroid_opt_state(
    ckpt_or_path: Union[Dict[str, Any], str],
    params: Dict[str, Any],
    key: Optional[Any] = None,
    memory_mode: str = "compact",
) -> Dict[str, Any]:
    """Restores Spheroid optimizer moments (`m`, `v`, `master_p`, `master_low16`, `power_v`) from:
    1. Companion `.opt.safetensors` (JAX-native, zero PyTorch), or
    2. Embedded `opt_state` dictionary (legacy `.pt` fallback).
    Supports cross-mode upgrades/downgrades (e.g., loading legacy FP32 `m`/`master_p` into
    `compact` or `exact` mode seamlessly).
    """
    from src.jax.spheroid_optimizer import init_spheroid_opt_state

    def _extract_low16_np(arr_f32: np.ndarray) -> np.ndarray:
        bits = np.asarray(arr_f32, dtype=np.float32).view(np.uint32)
        return (bits & np.uint32(0xFFFF)).astype(np.uint16)

    # Priority 1: Companion .opt.safetensors file
    if isinstance(ckpt_or_path, str):
        opt_st_path = _opt_safetensors_path(ckpt_or_path)
        if os.path.exists(opt_st_path) and is_safetensors_file(opt_st_path):
            try:
                with open(opt_st_path, "rb") as f:
                    opt_tensors, opt_meta = decode_safetensors_bytes(f.read(), as_jax=False)
                opt_state = init_spheroid_opt_state(params, key=key, memory_mode=memory_mode)
                if "step" in opt_meta:
                    opt_state["step"] = jnp.array(int(float(opt_meta["step"])), dtype=jnp.int32)
                restored_components = 0
                restored_low16 = set()
                for full_k, val in opt_tensors.items():
                    if "." not in full_k:
                        continue
                    sub_dict, pk = full_k.split(".", 1)
                    if sub_dict in opt_state and isinstance(opt_state[sub_dict], dict) and pk in opt_state[sub_dict]:
                        np_arr = _to_numpy(val)
                        opt_state[sub_dict][pk] = jnp.asarray(np_arr, dtype=opt_state[sub_dict][pk].dtype)
                        restored_components += 1
                        if sub_dict == "master_low16":
                            restored_low16.add(pk)
                # Cross-mode migration: extract exact low-16 bits from legacy FP32 master_p if resuming into exact mode
                if "master_low16" in opt_state and isinstance(opt_state["master_low16"], dict):
                    for full_k, val in opt_tensors.items():
                        if full_k.startswith("master_p."):
                            pk = full_k.split(".", 1)[1]
                            if pk in opt_state["master_low16"] and pk not in restored_low16:
                                opt_state["master_low16"][pk] = jnp.asarray(_extract_low16_np(_to_numpy(val)), dtype=jnp.uint16)
                                restored_components += 1
                print(
                    f"✓ Restored Spheroid optimizer state ({restored_components} moment/master tensors, "
                    f"mode={memory_mode}, step {opt_state['step']}) from {os.path.basename(opt_st_path)}"
                )
                return opt_state
            except Exception as e_opt:
                print(f"⚠️ [restore_spheroid_opt_state] Could not read {opt_st_path}: {e_opt}")

        if not os.path.exists(ckpt_or_path):
            return init_spheroid_opt_state(params, key=key, memory_mode=memory_mode)
        try:
            ckpt = load_raw_checkpoint_dict(ckpt_or_path)
        except Exception:
            return init_spheroid_opt_state(params, key=key, memory_mode=memory_mode)
    else:
        ckpt = ckpt_or_path

    raw_opt = ckpt.get("opt_state") if isinstance(ckpt, dict) else None
    if not raw_opt or not isinstance(raw_opt, dict):
        return init_spheroid_opt_state(params, key=key, memory_mode=memory_mode)

    opt_state = init_spheroid_opt_state(params, key=key, memory_mode=memory_mode)
    if "step" in raw_opt:
        raw_s = raw_opt["step"]
        opt_state["step"] = jnp.array(int(raw_s.item()) if hasattr(raw_s, "item") else int(raw_s), dtype=jnp.int32)

    restored_components = 0
    restored_low16 = set()
    for sub_dict in ["m", "v", "master_p", "master_low16", "power_v"]:
        if sub_dict in raw_opt and isinstance(raw_opt[sub_dict], dict) and sub_dict in opt_state:
            for k, val in raw_opt[sub_dict].items():
                if k in opt_state[sub_dict]:
                    np_arr = _to_numpy(val)
                    opt_state[sub_dict][k] = jnp.asarray(np_arr, dtype=opt_state[sub_dict][k].dtype)
                    restored_components += 1
                    if sub_dict == "master_low16":
                        restored_low16.add(k)

    if "master_low16" in opt_state and isinstance(raw_opt.get("master_p"), dict):
        for k, val in raw_opt["master_p"].items():
            if k in opt_state["master_low16"] and k not in restored_low16:
                opt_state["master_low16"][k] = jnp.asarray(_extract_low16_np(_to_numpy(val)), dtype=jnp.uint16)
                restored_components += 1

    print(
        f"✓ Restored Spheroid optimizer state ({restored_components} moment/master tensors, "
        f"mode={memory_mode}, step {opt_state['step']}) from checkpoint"
    )
    return opt_state


def _to_numpy(t):
    """Safely converts a NumPy or JAX array (including bfloat16) to NumPy."""
    if hasattr(t, "dtype") and str(t.dtype).endswith("bfloat16"):
        if hasattr(t, "astype"):
            return np.asarray(t, dtype=np.float32)
    if hasattr(t, "numpy") and not isinstance(t, np.ndarray):
        return t.numpy()
    return np.asarray(t)


def adapt_and_load_checkpoint_weights(
    ckpt: Dict[str, Any],
    target_params: Dict[str, Any],
    target_dtype,
    config: ModelConfigV5,
    buffers: Optional[Tuple[Any, Any]] = None,
    apply_net2net: bool = True,
) -> Union[int, Tuple[int, Tuple[Any, Any]]]:
    """Adapts checkpoint weights from any previous run (Safetensors, PyTorch state_dict, or JAX params)."""
    raw_state = ckpt.get("model_state") or ckpt.get("params") or ckpt.get("state_dict") or ckpt
    if not isinstance(raw_state, dict):
        return (0, buffers) if buffers is not None else 0

    restored_keys = set()
    K = config.num_shells
    s_dim = config.surface_dim

    # 1. Fuse 2D Intra-Shell SwiGLU weights into 3D tensors if not already 3D
    if "core.intra_swiglu.w_gate" in target_params and "core.intra_swiglu.w_gate" not in raw_state:
        gates, vals, downs, norms = [], [], [], []
        for k in range(K):
            for pfx in ["volumetric_core.intra_shell_swiglu", "core.intra_swiglu", "intra_swiglu"]:
                g_key = f"{pfx}.{k}.fc_gate.weight"
                if g_key in raw_state:
                    g = _to_numpy(raw_state[g_key])
                    gates.append(g.T if g.shape == (s_dim * 2, s_dim) else g)
                    v = _to_numpy(raw_state[f"{pfx}.{k}.fc_val.weight"])
                    vals.append(v.T if v.shape == (s_dim * 2, s_dim) else v)
                    d = _to_numpy(raw_state[f"{pfx}.{k}.fc_down.weight"])
                    downs.append(d.T if d.shape == (s_dim, s_dim * 2) else d)
                    break
            for n_pfx in ["volumetric_core.intra_norms", "core.intra_norms", "intra_norms"]:
                n_key = f"{n_pfx}.{k}.weight"
                if n_key in raw_state:
                    norms.append(_to_numpy(raw_state[n_key]))
                    break

        if len(gates) == K:
            target_params["core.intra_swiglu.w_gate"] = jnp.asarray(np.stack(gates, axis=0), dtype=target_dtype)
            target_params["core.intra_swiglu.w_val"] = jnp.asarray(np.stack(vals, axis=0), dtype=target_dtype)
            target_params["core.intra_swiglu.w_down"] = jnp.asarray(np.stack(downs, axis=0), dtype=target_dtype)
            restored_keys.update(["core.intra_swiglu.w_gate", "core.intra_swiglu.w_val", "core.intra_swiglu.w_down"])
        if len(norms) == K:
            target_params["core.intra_norms.weight"] = jnp.asarray(np.stack(norms, axis=0), dtype=target_dtype)
            restored_keys.add("core.intra_norms.weight")

    if "core.sync_inward_phi.w_gate" in target_params and "core.sync_inward_phi.w_gate" not in raw_state and K >= 2:
        s_gates, s_vals, s_downs = [], [], []
        for k in range(K - 1):
            for pfx in ["volumetric_core.sync_inward_phi", "core.sync_inward_phi"]:
                g_key = f"{pfx}.{k}.fc_gate.weight"
                if g_key in raw_state:
                    g = _to_numpy(raw_state[g_key])
                    v = _to_numpy(raw_state[f"{pfx}.{k}.fc_val.weight"])
                    d = _to_numpy(raw_state[f"{pfx}.{k}.fc_down.weight"])
                    s_gates.append(g.T if g.shape == (s_dim, s_dim) else g)
                    s_vals.append(v.T if v.shape == (s_dim, s_dim) else v)
                    s_downs.append(d.T if d.shape == (s_dim, s_dim) else d)
                    break
        if len(s_gates) == K - 1:
            target_params["core.sync_inward_phi.w_gate"] = jnp.asarray(np.stack(s_gates, axis=0), dtype=target_dtype)
            target_params["core.sync_inward_phi.w_val"] = jnp.asarray(np.stack(s_vals, axis=0), dtype=target_dtype)
            target_params["core.sync_inward_phi.w_down"] = jnp.asarray(np.stack(s_downs, axis=0), dtype=target_dtype)
            restored_keys.update(["core.sync_inward_phi.w_gate", "core.sync_inward_phi.w_val", "core.sync_inward_phi.w_down"])

    # 2. General prefix and name translations
    key_translations = [
        ("perceptual_projector.0.weight", "perceptual.norm_in.weight"),
        ("perceptual_projector.1.weight", "perceptual.linear.weight"),
        ("perceptual_projector.2.fc_gate.weight", "perceptual.swiglu.fc_gate.weight"),
        ("perceptual_projector.2.fc_val.weight", "perceptual.swiglu.fc_val.weight"),
        ("perceptual_projector.2.fc_down.weight", "perceptual.swiglu.fc_down.weight"),
        ("perceptual_projector.3.weight", "perceptual.norm_out.weight"),
        ("motor_decoder.motor_swiglu.", "motor.swiglu."),
        ("motor_decoder.swiglu.", "motor.swiglu."),
        ("motor.motor_swiglu.", "motor.swiglu."),
        ("motor_decoder.fc_gate.weight", "motor.swiglu.fc_gate.weight"),
        ("motor_decoder.fc_val.weight", "motor.swiglu.fc_val.weight"),
        ("motor_decoder.fc_down.weight", "motor.swiglu.fc_down.weight"),
        ("motor.fc_gate.weight", "motor.swiglu.fc_gate.weight"),
        ("motor.fc_val.weight", "motor.swiglu.fc_val.weight"),
        ("motor.fc_down.weight", "motor.swiglu.fc_down.weight"),
        ("motor_decoder.head.weight", "sensory.embedding.weight"),
        ("motor.head.weight", "sensory.embedding.weight"),
        ("sensory.extra_layers.", "sensory_dnn.extra_layers."),
        ("sensory_dnn.", "sensory."),
        ("volumetric_core.", "core."),
        ("motor_decoder.", "motor."),
    ]

    for raw_k, raw_v in raw_state.items():
        v = _to_numpy(raw_v)
        target_k = raw_k
        if target_k not in target_params:
            if target_k.startswith("mtp_heads."):
                parts = target_k.split(".", 2)
                if len(parts) == 3 and parts[1].isdigit():
                    m_jax = int(parts[1]) + 1
                    rest = parts[2]
                    if rest.startswith("swiglu."):
                        target_k = f"motor.mtp.{m_jax}.{rest[len('swiglu.'):]}"
                    elif rest == "norm_out.weight":
                        target_k = f"motor.mtp.{m_jax}.norm.weight"
                    elif rest == "affine_scale":
                        target_k = f"motor.mtp.{m_jax}.affine_scale"
            if target_k not in target_params:
                for old_p, new_p in key_translations:
                    if target_k.startswith(old_p):
                        target_k = target_k.replace(old_p, new_p, 1)
                        break

        if target_k in target_params and target_k not in restored_keys:
            t_shape = target_params[target_k].shape
            if t_shape == v.shape:
                target_params[target_k] = jnp.asarray(v, dtype=target_dtype)
                restored_keys.add(target_k)
            elif t_shape == v.T.shape:
                target_params[target_k] = jnp.asarray(v.T, dtype=target_dtype)
                restored_keys.add(target_k)
            elif (
                target_k in ("sensory.pos_embed.weight", "motor.phase_embed.weight")
                and v.ndim == 2
                and t_shape[1] == v.shape[1]
            ):
                rows = min(t_shape[0], v.shape[0])
                buf = np.array(target_params[target_k])
                buf[:rows] = v[:rows]
                target_params[target_k] = jnp.asarray(buf, dtype=target_dtype)
                restored_keys.add(target_k)
            elif (
                len(t_shape) == len(v.shape)
                and all(t_shape[i] >= v.shape[i] for i in range(len(t_shape)))
                and any(t_shape[i] > v.shape[i] for i in range(len(t_shape)))
            ):
                buf = np.array(target_params[target_k])
                if ("norm" in target_k or target_k.endswith(".weight") and "norm" in target_k) and t_shape[-1] > v.shape[-1]:
                    norm_scale = math.sqrt(float(t_shape[-1]) / float(v.shape[-1]))
                    if len(t_shape) == 1:
                        buf[: v.shape[0]] = v * norm_scale
                        buf[v.shape[0] :] = 1.0
                    elif len(t_shape) == 2:
                        buf[: v.shape[0], : v.shape[1]] = v * norm_scale
                        buf[: v.shape[0], v.shape[1] :] = 1.0
                        buf[v.shape[0] :, :] = 1.0
                elif target_k in ("core.w_radial_in", "core.w_radial_out") and len(t_shape) == 3:
                    buf[: v.shape[0], : v.shape[1], : v.shape[2]] = v
                    if t_shape[1] > v.shape[1] and t_shape[2] > v.shape[2]:
                        r_extra = min(t_shape[1] - v.shape[1], t_shape[2] - v.shape[2])
                        eye_block = np.eye(r_extra, dtype=buf.dtype)
                        for tr_idx in range(v.shape[0]):
                            buf[tr_idx, v.shape[1] : v.shape[1] + r_extra, v.shape[2] : v.shape[2] + r_extra] = eye_block
                    if t_shape[0] > v.shape[0]:
                        buf[v.shape[0] :] = 0.0
                elif target_k == "core.intra_swiglu.w_down" and len(t_shape) == 3:
                    buf[: v.shape[0], : v.shape[1], : v.shape[2]] = v
                    buf[: v.shape[0], v.shape[1] :, :] = 0.0
                    buf[: v.shape[0], :, v.shape[2] :] = 0.0
                    buf[v.shape[0] :, :, :] = 0.0
                elif target_k in ("core.shortcut_weight", "core.shortcut_down", "core.shortcut_up") and len(t_shape) == 3:
                    buf[: v.shape[0], : v.shape[1], : v.shape[2]] = v
                    buf[: v.shape[0], v.shape[1] :, :] = 0.0
                    buf[: v.shape[0], :, v.shape[2] :] = 0.0
                    buf[v.shape[0] :, :, :] = 0.0
                elif target_k == "core.shortcut_router.weight" and len(t_shape) == 2:
                    buf[: v.shape[0], : v.shape[1]] = v
                    buf[: v.shape[0], v.shape[1] :] = 0.0
                    buf[v.shape[0] :, :] = 0.0
                elif target_k == "core.shortcut_gate" and len(t_shape) == 1:
                    buf[: v.shape[0]] = v
                    buf[v.shape[0] :] = -10.0
                elif target_k in ("sensory.embedding.weight", "motor.head.weight") and len(t_shape) == 2:
                    buf[: v.shape[0], : v.shape[1]] = v
                    buf[: v.shape[0], v.shape[1] :] = 0.0
                else:
                    if len(t_shape) == 1:
                        buf[: v.shape[0]] = v
                    elif len(t_shape) == 2:
                        buf[: v.shape[0], : v.shape[1]] = v
                    elif len(t_shape) == 3:
                        buf[: v.shape[0], : v.shape[1], : v.shape[2]] = v

                target_params[target_k] = jnp.asarray(buf, dtype=target_dtype)
                restored_keys.add(target_k)

    has_radial_up_out = isinstance(raw_state, dict) and any(k.endswith("radial_up_out.weight") for k in raw_state.keys())
    if not has_radial_up_out and "core.radial_up_out.weight" in target_params and "core.radial_up.weight" in target_params:
        target_params["core.radial_up_out.weight"] = jnp.copy(target_params["core.radial_up.weight"])

    if "sensory.out_self.weight" in target_params and "sensory.out_self.weight" not in restored_keys:
        target_params["sensory.out_self.weight"] = jnp.zeros_like(target_params["sensory.out_self.weight"])

    if "motor.affine_scale" in target_params:
        base_affine = target_params["motor.affine_scale"]
        for tri_k in ("motor.affine_think", "motor.affine_act", "motor.affine_answer"):
            if tri_k in target_params and tri_k not in restored_keys:
                target_params[tri_k] = jnp.ones_like(base_affine)
                restored_keys.add(tri_k)

    if "motor.temporal_router.weight" in target_params and "motor.temporal_router.weight" not in restored_keys:
        target_params["motor.temporal_router.weight"] = jnp.zeros_like(target_params["motor.temporal_router.weight"])
        restored_keys.add("motor.temporal_router.weight")
    if "motor.temporal_router.bias" in target_params and "motor.temporal_router.bias" not in restored_keys:
        target_params["motor.temporal_router.bias"] = jnp.array([0.5, -0.8, 1.0], dtype=target_params["motor.temporal_router.bias"].dtype)
        restored_keys.add("motor.temporal_router.bias")

    src_shells = None
    if "core.intra_norms.weight" in raw_state:
        src_shells = raw_state["core.intra_norms.weight"].shape[0]
    elif "motor.shell_score" in raw_state:
        src_shells = raw_state["motor.shell_score"].shape[0]
    else:
        count_2d = 0
        for k in range(128):
            found = any(f"{pfx}.{k}.weight" in raw_state for pfx in ["volumetric_core.intra_norms", "core.intra_norms", "intra_norms"])
            if found:
                count_2d += 1
            else:
                break
        if count_2d > 0:
            src_shells = count_2d

    src_tracts = None
    if "core.shortcut_weight" in raw_state:
        src_tracts = raw_state["core.shortcut_weight"].shape[0]
    elif "core.shortcut_down" in raw_state:
        src_tracts = raw_state["core.shortcut_down"].shape[0]
    elif "core.shortcut_gate" in raw_state:
        src_tracts = raw_state["core.shortcut_gate"].shape[0]

    is_expanding_shells = (src_shells is not None and src_shells < config.num_shells)
    is_expanding_tracts = (src_tracts is not None and src_tracts < config.num_shortcut_tracts)
    is_structural_expansion = is_expanding_shells or is_expanding_tracts

    updated_buffers = buffers
    if buffers is not None and is_structural_expansion and "core.src_indices" in raw_state and "core.dst_indices" in raw_state:
        base_src = _to_numpy(raw_state["core.src_indices"])
        base_dst = _to_numpy(raw_state["core.dst_indices"])
        frozen_shells = src_shells if src_shells is not None else 16
        updated_buffers = generate_expanded_tract_wiring(
            num_shells=config.num_shells,
            num_tracts=config.num_shortcut_tracts,
            base_src=base_src,
            base_dst=base_dst,
            num_frozen_shells=frozen_shells,
            framework="jax",
        )

    if apply_net2net and is_structural_expansion and config.num_shells > 16:
        frozen_shells = src_shells if src_shells is not None else 16
        frozen_tracts = src_tracts if src_tracts is not None else 40
        apply_net2net_cortical_init(target_params, num_frozen_shells=frozen_shells, num_frozen_tracts=frozen_tracts)

    missing = [k for k in target_params.keys() if k not in restored_keys and k != "core.radial_up_out.weight"]
    if missing:
        print(f"ℹ️ [adapt_weights] Unmapped JAX parameter arrays ({len(missing)}/{len(target_params)}): {missing}")

    if buffers is not None:
        return len(restored_keys), updated_buffers
    return len(restored_keys)


def discover_latest_checkpoint(
    ckpt_dir: str,
    preset: Optional[str] = None,
) -> Tuple[Optional[str], int, float]:
    """Discovers the most advanced checkpoint (`.safetensors`, `.safetensors.zip`, or `.pt`) in `ckpt_dir`.
    On equal step counts, strictly prefers native `.safetensors` over legacy `.pt`.
    """
    if not os.path.exists(ckpt_dir):
        return None, 0, float("inf")

    st_files = [
        p for p in glob.glob(os.path.join(ckpt_dir, "*.safetensors"))
        if not p.endswith(".opt.safetensors")
    ]
    st_zips = glob.glob(os.path.join(ckpt_dir, "*.safetensors.zip"))
    pt_files = glob.glob(os.path.join(ckpt_dir, "*.pt"))
    candidates = st_files + st_zips + pt_files
    if not candidates:
        return None, 0, float("inf")

    best_path = None
    max_step = -1
    best_fmt_rank = -1
    best_loss = float("inf")
    known_presets = {"v5_micro", "v5_compact", "v5_small", "v5_base", "v5_large"}

    for c in candidates:
        try:
            if os.path.getsize(c) <= 0:
                continue
        except OSError:
            continue
        fname = os.path.basename(c)
        if preset:
            other_presets = {p for p in known_presets if p != preset}
            if any(other in fname for other in other_presets):
                continue
            if preset not in fname and not fname.startswith("latest") and not fname.startswith("best"):
                continue

        step = -1
        loss = float("inf")
        j_path = _sidecar_json_path(c)
        if os.path.exists(j_path):
            try:
                with open(j_path, encoding="utf-8") as jf:
                    data = json.load(jf)
                    step = int(data.get("step", -1))
                    loss = float(data.get("eval_loss", data.get("loss", float("inf"))))
            except Exception:
                pass
        if step < 0 and is_safetensors_file(c):
            try:
                with open(c, "rb") as sf:
                    hl = struct.unpack("<Q", sf.read(8))[0]
                    hdr = json.loads(sf.read(hl).decode("utf-8"))
                    sm = hdr.get("__metadata__", {})
                    if "step" in sm:
                        step = int(float(sm["step"]))
                    if "eval_loss" in sm or "loss" in sm:
                        loss = float(sm.get("eval_loss", sm.get("loss", "inf")))
            except Exception:
                pass
        if step < 0:
            match = re.search(r"step[_-]?(\d+)", fname)
            if match:
                step = int(match.group(1))
        if "latest" in fname and step < 0:
            step = 0

        fmt_rank = 2 if c.endswith(".safetensors") else (1 if c.endswith(".safetensors.zip") else 0)
        if (step > max_step) or (step == max_step and fmt_rank > best_fmt_rank):
            max_step = step
            best_fmt_rank = fmt_rank
            best_path = c
            best_loss = loss

    return best_path, max(0, max_step), best_loss


# ==============================================================================
# 4. ASYNCHRONOUS BACKGROUND CHECKPOINT MANAGER (SAFETENSORS + COMPRESSED CLOUD)
# ==============================================================================

class AsyncCheckpointManager:
    """Non-blocking background thread worker for native Safetensors saves and compressed cloud uploads."""

    def __init__(
        self,
        local_dir: str,
        target_dir: str,
        cloud_sync: bool = False,
        cloud_url: str = "https://bioflo.in/api/cerebro/sync.php",
        cloud_token: Optional[str] = None,
        min_cloud_upload_interval_sec: float = 0.0,
        cloud_weights_only: bool = True,
        save_optimizer_state: bool = True,
        checkpoint_format: str = "safetensors",
        cloud_byte_shuffle: bool = True,
        cloud_compress_level: int = 6,
    ):
        self.local_dir = local_dir
        self.target_dir = target_dir
        self.cloud_sync = cloud_sync
        self.cloud_url = cloud_url
        if cloud_token is None:
            from src.cloud_sync import get_sync_token
            self.cloud_token = get_sync_token()
        else:
            self.cloud_token = cloud_token
        self.min_cloud_upload_interval_sec = max(0.0, float(min_cloud_upload_interval_sec))
        self.cloud_weights_only = cloud_weights_only
        self.save_optimizer_state = save_optimizer_state
        self.checkpoint_format = str(checkpoint_format or "safetensors").lower()
        self.cloud_byte_shuffle = bool(cloud_byte_shuffle)
        self.cloud_compress_level = max(1, min(9, int(cloud_compress_level)))
        self._last_cloud_upload_at: Dict[str, float] = {}
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="ckpt_async")
        self._active_future: Optional[concurrent.futures.Future] = None
        self._active_lock = threading.Lock()
        self._last_futures: Dict[str, concurrent.futures.Future] = {}
        self._pending_critical: List[Tuple] = []
        self._pending_latest: Optional[Tuple] = None
        os.makedirs(self.local_dir, exist_ok=True)
        os.makedirs(self.target_dir, exist_ok=True)

    def _normalize_filename(self, filename: str) -> str:
        if self.checkpoint_format == "safetensors" and filename.endswith(".pt"):
            return filename[:-3] + ".safetensors"
        return filename

    def _mirror_file(self, src_path: str, dst_path: str) -> None:
        if os.path.exists(src_path) and os.path.abspath(src_path) != os.path.abspath(dst_path):
            tmp_target = f"{dst_path}.tmp.{os.getpid()}.{time.time_ns()}"
            shutil.copyfile(src_path, tmp_target)
            os.replace(tmp_target, dst_path)

    def _worker(
        self,
        params_cpu: Dict[str, Any],
        buffers_cpu: Tuple[Any, Any],
        filename: str,
        meta_dict: Optional[dict],
        force_cloud: bool = False,
        opt_state_cpu: Optional[Dict[str, Any]] = None,
    ):
        try:
            eff_filename = self._normalize_filename(filename)
            local_path = os.path.join(self.local_dir, eff_filename)
            save_opt = opt_state_cpu if self.save_optimizer_state else None

            save_jax_safetensors(params_cpu, buffers_cpu, local_path, meta=meta_dict, opt_state=save_opt)
            # Release host optimizer-state copy immediately before staging compressed cloud bundle
            # to avoid holding opt_state_cpu + payload_bytes + ZIP buffers simultaneously in RSS.
            save_opt = None
            opt_state_cpu = None

            # Atomically mirror weights, companion opt.safetensors, and sidecar .json to target_dir
            target_path = os.path.join(self.target_dir, eff_filename)
            self._mirror_file(local_path, target_path)
            self._mirror_file(_opt_safetensors_path(local_path), _opt_safetensors_path(target_path))
            self._mirror_file(_sidecar_json_path(local_path), _sidecar_json_path(target_path))

            # Prune old milestone files on scratch disk
            self._prune_scratch()

            # Upload minimal-size lossless BF16 compressed .safetensors.zip bundle to cloud
            if self.cloud_sync and ("latest" in eff_filename or "best" in eff_filename):
                target_type = "best" if "best" in eff_filename else "latest"
                now = time.time()
                last_up = self._last_cloud_upload_at.get(target_type, 0.0)
                if force_cloud or (self.min_cloud_upload_interval_sec <= 0.0) or ((now - last_up) >= self.min_cloud_upload_interval_sec):
                    try:
                        from src.cloud_sync import is_upload_in_flight, push_checkpoint_async
                        step_val = int(meta_dict.get("step", 0)) if meta_dict else 0
                        if target_type == "best":
                            raw_loss = meta_dict.get("eval_loss", meta_dict.get("loss", 0.0)) if meta_dict else 0.0
                        else:
                            raw_loss = meta_dict.get("loss", meta_dict.get("eval_loss", 0.0)) if meta_dict else 0.0
                        loss_f = float(raw_loss) if raw_loss is not None else 0.0
                        loss_val = loss_f if (math.isfinite(loss_f) and abs(loss_f) < 1e30) else 0.0
                        sync_model = meta_dict.get("sync_model") if meta_dict else None

                        if (not force_cloud) and is_upload_in_flight(model=sync_model, target_type=target_type, step=step_val):
                            # Avoid wasting ~25-30s CPU + ~435MB disk write compressing a bundle that
                            # push_checkpoint would immediately discard as a duplicate in-flight upload.
                            pass
                        else:
                            # Stage compressed bare-BF16 Safetensors ZIP bundle:
                            #   - Zero PyTorch needed
                            #   - ~30-35% smaller upload via BF16 byte-plane shuffle + ZIP_DEFLATED
                            #   - Strictly valid ZIP passing live bioflo.in ZipArchive::CHECKCONS
                            upload_stage = f"{local_path}.upload.{os.getpid()}.{time.time_ns()}.safetensors.zip"
                            _, raw_sz, comp_sz = save_jax_cloud_bundle(
                                params_cpu,
                                buffers_cpu,
                                upload_stage,
                                meta=meta_dict,
                                byte_shuffle=self.cloud_byte_shuffle,
                                compresslevel=self.cloud_compress_level,
                            )
                            ratio_pct = (1.0 - (comp_sz / max(raw_sz, 1))) * 100.0
                            print(
                                f"📦 [Cloud Bundle] Bare BF16 Safetensors compressed "
                                f"{raw_sz / (1024**2):.1f} MB -> {comp_sz / (1024**2):.1f} MB (-{ratio_pct:.1f}%)"
                            )
                            push_checkpoint_async(
                                upload_stage,
                                step=step_val,
                                loss=loss_val,
                                target_type=target_type,
                                model=sync_model,
                                url=self.cloud_url,
                                token=self.cloud_token,
                                chunk_size_mb=15,
                            )
                            self._last_cloud_upload_at[target_type] = now
                    except Exception as sync_err:
                        print(f"⚠️ [cloud_sync] Async upload notice: {sync_err}")
        except Exception as err:
            print(f"⚠️ [AsyncCheckpoint Error]: {err}")
        finally:
            try:
                del params_cpu, buffers_cpu, opt_state_cpu
            except Exception:
                pass
            try:
                import gc as _gc_ckpt
                _gc_ckpt.collect()
            except Exception:
                pass
            _trim_libc_heap()

    def _prune_scratch(self):
        try:
            milestone_files = [
                p for p in (
                    glob.glob(os.path.join(self.local_dir, "*_step_*.safetensors"))
                    + glob.glob(os.path.join(self.local_dir, "*_step_*.pt"))
                )
                if not p.endswith(".opt.safetensors")
            ]
            if len(milestone_files) > 3:
                milestone_files.sort(key=os.path.getmtime)
                for old_f in milestone_files[:-3]:
                    for rem in (old_f, _opt_safetensors_path(old_f), _sidecar_json_path(old_f)):
                        if os.path.exists(rem):
                            try:
                                os.remove(rem)
                            except OSError:
                                pass
        except Exception:
            pass

    def _run_job_and_drain(self, initial_job: Tuple):
        current_job: Optional[Tuple] = initial_job
        while current_job is not None:
            params_cpu, buffers_cpu, filename, meta_dict, opt_state_cpu, slot = current_job
            try:
                self._worker(params_cpu, buffers_cpu, filename, meta_dict, False, opt_state_cpu)
            except Exception as err:
                print(f"⚠️ [AsyncCheckpoint Error in _worker]: {err}")
            finally:
                try:
                    del params_cpu, buffers_cpu, opt_state_cpu, current_job
                except Exception:
                    pass
                # Lightweight gen-1 collection avoids stop-the-world GIL pauses across multi-GB RSS;
                # NumPy arrays are freed immediately by reference counting once dropped above.
                gc.collect(1)

            with self._active_lock:
                if self._pending_critical:
                    current_job = self._pending_critical.pop(0)
                elif self._pending_latest is not None:
                    current_job = self._pending_latest
                    self._pending_latest = None
                else:
                    current_job = None

    @staticmethod
    def _needs_device_get(tree: Any) -> bool:
        if not HAS_JAX or jax is None or tree is None:
            return False
        jax_array_type = getattr(jax, "Array", None)
        leaves = jax.tree_util.tree_leaves(tree) if hasattr(jax, "tree_util") else [tree]
        for leaf in leaves:
            if leaf is None or isinstance(leaf, (int, float, bool, str, bytes)):
                continue
            if HAS_NUMPY and np is not None and isinstance(leaf, (np.ndarray, np.generic)):
                continue
            if jax_array_type is not None and isinstance(leaf, jax_array_type):
                return True
            if hasattr(leaf, "block_until_ready") or hasattr(leaf, "sharding"):
                return True
        return False

    @classmethod
    def _to_host_if_device(cls, tree: Any) -> Any:
        if tree is None or not cls._needs_device_get(tree):
            return tree
        return jax.device_get(tree)

    def is_busy(self) -> bool:
        """Returns True if a background checkpoint save/compression job is currently running."""
        with self._active_lock:
            return self._active_future is not None and not self._active_future.done()

    def dispatch(
        self,
        params: Dict[str, Any],
        buffers: Tuple[Any, Any],
        filename: str,
        meta_dict: Optional[dict] = None,
        block_if_busy: bool = False,
        opt_state: Optional[Dict[str, Any]] = None,
    ) -> bool:
        eff_filename = self._normalize_filename(filename)
        target_slot = "best" if "best" in eff_filename else ("step" if "step_" in eff_filename else "latest")
        is_critical = (target_slot in ("best", "step")) or ("converged" in eff_filename)

        if block_if_busy:
            with self._active_lock:
                active_fut = self._active_future
            if active_fut is not None and not active_fut.done():
                try:
                    active_fut.result()
                except Exception as err:
                    print(f"⚠️ [AsyncCheckpoint] Previous write warning: {err}")

        # Pull any device-resident arrays to host OUTSIDE _active_lock so main-thread D2H never
        # contends with background worker lock acquisition, and skip already-host NumPy snapshots.
        t_d2h = time.perf_counter()
        params_cpu = self._to_host_if_device(params)
        buffers_cpu = self._to_host_if_device(buffers)
        opt_state_cpu = self._to_host_if_device(opt_state) if opt_state is not None else None
        d2h_sec = time.perf_counter() - t_d2h

        job = (params_cpu, buffers_cpu, eff_filename, meta_dict, opt_state_cpu, target_slot)

        with self._active_lock:
            if self._active_future is None or self._active_future.done():
                fut = self.executor.submit(self._run_job_and_drain, job)
                self._active_future = fut
                self._last_futures[target_slot] = fut
            else:
                if is_critical:
                    self._pending_critical.append(job)
                else:
                    self._pending_latest = job

            rss_gb = get_current_rss_gb()
            step_str = f" @ Step {meta_dict.get('step', '?')}" if meta_dict else ""
            d2h_note = f" | D2H: {d2h_sec:.1f}s" if d2h_sec >= 2.0 else ""
            print(f"💾 [Checkpoint Dispatch] '{eff_filename}'{step_str} | Host RSS: {rss_gb:.2f} GB{d2h_note}")
            return True

    def flush(
        self,
        params: Dict[str, Any],
        buffers: Tuple[Any, Any],
        filename: str,
        meta_dict: Optional[dict] = None,
        opt_state: Optional[Dict[str, Any]] = None,
    ):
        eff_filename = self._normalize_filename(filename)
        with self._active_lock:
            act_fut = self._active_future
        if act_fut is not None and not act_fut.done():
            try:
                act_fut.result()
            except Exception as e:
                print(f"⚠️ [AsyncCheckpoint] Flush wait notice: {e}")

        with self._active_lock:
            pending = list(self._pending_critical)
            self._pending_critical.clear()
            if self._pending_latest is not None:
                pending.append(self._pending_latest)
                self._pending_latest = None

        for p_c, b_c, f_name, m_d, o_c, _ in pending:
            self._worker(p_c, b_c, f_name, m_d, False, o_c)

        params_cpu = self._to_host_if_device(params)
        buffers_cpu = self._to_host_if_device(buffers)
        opt_state_cpu = self._to_host_if_device(opt_state) if opt_state is not None else None
        self._worker(params_cpu, buffers_cpu, eff_filename, meta_dict, True, opt_state_cpu)
        if self.cloud_sync:
            try:
                from src.cloud_sync import wait_for_in_flight_uploads
                wait_for_in_flight_uploads(timeout=30.0)
            except Exception:
                pass

    def shutdown(self, wait: bool = True):
        if wait:
            with self._active_lock:
                act_fut = self._active_future
            if act_fut is not None and not act_fut.done():
                try:
                    act_fut.result()
                except Exception:
                    pass
        self.executor.shutdown(wait=wait)
        if wait and self.cloud_sync:
            try:
                from src.cloud_sync import wait_for_in_flight_uploads
                wait_for_in_flight_uploads(timeout=30.0)
            except Exception:
                pass
