"""
CerebroSpheroid V5: Pure JAX High-Throughput Engine
===================================================

Native Cloud TPU & GPU implementation:
1. Affine-Tied Sensory-Motor Dictionary: 89.6% active compute parameters.
2. 32 Concentric Laminae with SwiGLU intra-shell and radial convection.
3. 8-Head Multi-Head Arcuate Fasciculus cross-resonance.
4. Scaled Phase Injection (p_scaled = 2.0).
5. Quintic Polar Newton-Schulz spectral radius guard (rho <= 1.0).
6. Pure functional scan loops for 0ms compilation overhead.
"""

from __future__ import annotations

from collections import Counter
from functools import partial
import inspect
import math
import os
import re
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

try:
    from jax.experimental.pallas.ops.tpu import flash_attention as _tpu_flash_attention
except Exception:
    _tpu_flash_attention = None

_TPU_FLASH_ATTN_SUPPORTED: Optional[bool] = None


def _is_tpu_flash_attention_supported() -> bool:
    """Return True if Pallas TPU FlashAttention can lower on the active TPU runtime.

    On some TPU hosts (e.g., Kaggle TPU VMs with newer JAX and an older libtpu),
    importing ``jax.experimental.pallas.ops.tpu.flash_attention`` succeeds, but
    MLIR lowering raises ``RuntimeError: Pallas TPU requires a libtpu version ...``.
    Probe lowering once and cache the result so we cleanly fall back to XLA DPA.
    """
    global _TPU_FLASH_ATTN_SUPPORTED
    if _tpu_flash_attention is None:
        return False
    if os.environ.get("CEREBRO_DISABLE_TPU_FLASH_ATTN", "0") == "1":
        return False
    # Allow unit tests to inject a lightweight fake/mock flash_attention namespace.
    if not inspect.ismodule(_tpu_flash_attention):
        return True
    if _TPU_FLASH_ATTN_SUPPORTED is not None:
        return _TPU_FLASH_ATTN_SUPPORTED
    try:
        # First check Pallas's own libtpu age gate directly (works cleanly even inside jax.jit
        # without triggering Pallas `program_id` compile-time eval errors).
        _checked = False
        try:
            from jax._src.pallas.mosaic import lowering as _mosaic_lowering
            from jax._src import libtpu_version as _libtpu_ver  # noqa: F401
        except Exception:
            _mosaic_lowering = None

        if _mosaic_lowering is not None and hasattr(_mosaic_lowering, "is_cloud_tpu_older_than"):
            try:
                _backend = jax.extend.backend.get_backend()
                if _mosaic_lowering.is_cloud_tpu_older_than(2026, 4, 1, _backend):
                    raise RuntimeError(
                        "Pallas TPU requires a newer libtpu version than the active TPU runtime."
                    )
                _checked = True
            except RuntimeError:
                raise
            except Exception:
                _checked = False

        if not _checked:
            # Plain lowering probe WITHOUT jax.ensure_compile_time_eval()
            # (ensure_compile_time_eval breaks Pallas `program_id` on ALL TPU JAX versions!).
            sd = jax.ShapeDtypeStruct((1, 1, 128, 128), jnp.bfloat16)
            jax.jit(
                lambda q, k, v: _tpu_flash_attention.flash_attention(q, k, v, causal=True)
            ).lower(sd, sd, sd)
        _TPU_FLASH_ATTN_SUPPORTED = True
    except Exception as exc:
        _TPU_FLASH_ATTN_SUPPORTED = False
        msg = str(exc).splitlines()[0] if str(exc) else exc.__class__.__name__
        print(
            f"   ⚠️ [TPU FlashAttention] Pallas TPU lowering unavailable ({msg}); "
            "falling back to XLA dot_product_attention."
        )
    return _TPU_FLASH_ATTN_SUPPORTED

try:
    from jax.sharding import PartitionSpec as _PartitionSpec
except Exception:
    _PartitionSpec = None

_SHARD_MAP = getattr(jax, "shard_map", None)
if _SHARD_MAP is None:
    try:
        from jax.experimental.shard_map import shard_map as _SHARD_MAP
    except Exception:
        _SHARD_MAP = None


try:
    from ..v5_config import ModelConfigV5, PRESETS_V5
except ImportError:
    from src.v5_config import ModelConfigV5, PRESETS_V5

try:
    from .sharding import (
        build_param_sharding_tree,
        constrain_sharding,
        get_batch_sharding,
        get_mesh_axis_sizes,
        shard_buffers,
    )
except ImportError:
    from src.jax.sharding import (
        build_param_sharding_tree,
        constrain_sharding,
        get_batch_sharding,
        get_mesh_axis_sizes,
        shard_buffers,
    )

try:
    from .engram import (
        compute_engram_residual_jax,
        compute_engram_step_jax,
        init_engram_context_jax,
        init_engram_params_jax,
        roll_engram_context_jax,
    )
except ImportError:
    from src.jax.engram import (
        compute_engram_residual_jax,
        compute_engram_step_jax,
        init_engram_context_jax,
        init_engram_params_jax,
        roll_engram_context_jax,
    )

_DPA_SUPPORTS_MASK: bool = (
    hasattr(jax.nn, "dot_product_attention")
    and "mask" in inspect.signature(jax.nn.dot_product_attention).parameters
)


# Register ModelConfigV5 as static PyTree node (guard against duplicate registration on reload)
try:
    jax.tree_util.register_pytree_node(
        ModelConfigV5,
        lambda c: ((), asdict(c)),
        lambda aux, _: ModelConfigV5(**aux),
    )
except ValueError:
    pass


def rms_norm(x: jnp.ndarray, weight: jnp.ndarray, eps: float = 1e-6) -> jnp.ndarray:
    """Root Mean Square layer normalization in JAX (accumulates variance in float32)."""
    orig_dtype = x.dtype
    x_f32 = x.astype(jnp.float32)
    variance = jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True)
    normed = x_f32 * jax.lax.rsqrt(variance + eps)
    return (normed * weight.astype(jnp.float32)).astype(orig_dtype)


def swiglu(
    x: jnp.ndarray,
    w_gate: jnp.ndarray,
    w_val: jnp.ndarray,
    w_down: jnp.ndarray,
    use_swiglu: bool = True,
    fuse_gv: bool = False,
) -> jnp.ndarray:
    """Swish Gated Linear Unit in JAX with optional non-gated SiLU bypass and fused gate+val MXU projection."""
    if not use_swiglu:
        g = jax.nn.silu(jnp.matmul(x, w_gate.T))
        return jnp.matmul(g, w_down.T)
    if fuse_gv and w_gate.shape == w_val.shape:
        w_gv_t = jnp.concatenate([w_gate, w_val], axis=0).T
        g_raw, v = jnp.split(jnp.matmul(x, w_gv_t), 2, axis=-1)
        return jnp.matmul(jax.nn.silu(g_raw) * v, w_down.T)
    g = jax.nn.silu(jnp.matmul(x, w_gate.T))
    v = jnp.matmul(x, w_val.T)
    return jnp.matmul(g * v, w_down.T)


def apply_rope(
    x: jnp.ndarray,
    positions: Union[int, jnp.ndarray],
    theta: float = 500000.0,
) -> jnp.ndarray:
    """Apply rotary position embeddings to ``[B, H, L, D]`` attention states.

    Frequencies are computed from positions rather than a finite lookup cache,
    so a new run can train past the learned absolute-position table without
    modulo collisions.
    """
    dim = x.shape[-1]
    if dim % 2:
        raise ValueError(f"RoPE head dimension must be even, got {dim}")
    inv_freq = 1.0 / (theta ** (jnp.arange(0, dim, 2, dtype=jnp.float32) / dim))
    pos_arr = jnp.asarray(positions, dtype=jnp.float32)
    angles = pos_arr[..., None] * inv_freq
    cos = jnp.cos(angles).astype(x.dtype)
    sin = jnp.sin(angles).astype(x.dtype)
    if pos_arr.ndim == 2:
        # Per-sample positions [B, L] -> [B, 1, L, D//2] for [B, H, L, D]
        cos = cos[:, None, :, :]
        sin = sin[:, None, :, :]
    else:
        # Positions are scalar () for one-token decoding or [L] for shared block training.
        cos = cos.reshape((1,) * (x.ndim - 2) + cos.shape)
        sin = sin.reshape((1,) * (x.ndim - 2) + sin.shape)
    x_even, x_odd = x[..., 0::2], x[..., 1::2]
    return jnp.stack((x_even * cos - x_odd * sin, x_even * sin + x_odd * cos), axis=-1).reshape(x.shape)


def create_dct_matrix_jax(dim: int) -> jnp.ndarray:
    """Orthonormal Discrete Cosine Transform (DCT-II) matrix in JAX (Parseval energy-conserving)."""
    n = jnp.arange(dim, dtype=jnp.float32)
    k = jnp.arange(dim, dtype=jnp.float32)[:, None]
    M = jnp.cos(math.pi / float(dim) * (n + 0.5) * k)
    M = M.at[0, :].multiply(1.0 / math.sqrt(float(dim)))
    M = M.at[1:, :].multiply(math.sqrt(2.0 / float(dim)))
    return M


def transform_spectral_core_jax(core: jnp.ndarray, params: dict, config: Any) -> jnp.ndarray:
    """Transforms deliberated Shell 0 via orthonormal DCT basis, multi-band filtering, and residual gating in JAX."""
    use_spec = getattr(config, "use_spectral_core_readout", True) if config is not None else False
    if not use_spec or "motor.spectral_band_gains" not in params:
        return core
    D = core.shape[-1]
    splits = getattr(config, "spectral_band_splits", None)
    if splits is not None and sum(splits) == D:
        low_d, mid_d, high_d = splits
    else:
        low_d = D // 4
        mid_d = D // 2
        high_d = D - (low_d + mid_d)
    dt = core.dtype
    dct_mat = create_dct_matrix_jax(D).astype(dt)
    s_hat = jnp.matmul(core, dct_mat.T)
    gains = params["motor.spectral_band_gains"].astype(dt)
    z_low = s_hat[..., :low_d] * gains[0]
    z_mid = s_hat[..., low_d : low_d + mid_d] * gains[1]
    z_high = s_hat[..., low_d + mid_d :] * gains[2]
    filtered_spec = jnp.concatenate([z_low, z_mid, z_high], axis=-1)
    # Invert orthonormal DCT-II back to spatial domain (C^T) before residual addition
    reconstructed = jnp.matmul(filtered_spec, dct_mat)
    beta = jnp.tanh(params.get("motor.spectral_residual_gate", jnp.zeros(1, dtype=jnp.float32))).astype(dt)
    norm_w = params.get("motor.spectral_norm.weight", jnp.ones(D, dtype=jnp.float32))
    return rms_norm(core + beta * reconstructed, norm_w)


def _build_bounded_span_tract_pairs(
    num_shells: int,
    num_tracts: int,
    bidirectional: bool = True,
    max_span: int = 4,
) -> Tuple[List[int], List[int]]:
    """Builds deterministic, degree-balanced, duplicate-free bounded-span dilated cortical skips.

    Guarantees 2 <= |src - dst| <= max_span (when num_shells >= 3) so outer sensory shells
    cannot teleport directly into Shell 0-1 past the middle core, while keeping O(K / max_span)
    shortcut gradient depth and uniform per-shell in/out-degree across all K shells.
    """
    k = max(1, int(num_shells))
    t = max(0, int(num_tracts))
    if t == 0 or k <= 1:
        return [0] * t, [0] * t
    if k == 2:
        srcs = [1 if (i % 2 == 0 or not bidirectional) else 0 for i in range(t)]
        dsts = [1 - s for s in srcs]
        return srcs, dsts

    eff_max = min(max(2, int(max_span)), k - 1)
    # Asymmetric corticofugal topology:
    # 1. Inward (src > dst): strictly bounded-span dilated skips (2 <= src - dst <= eff_max) so no full-radius
    #    outer->inner bypass (e.g. 14->1) can short-circuit the top-down cascade and starve middle shells.
    # 2. Outward (src < dst): multi-scale corticofugal feedback (2 <= dst - src <= K-1) spanning local,
    #    inner->mid, and deep inner->outer cross-cycle recurrence (cannot bypass the initial K-1->0 cascade).
    inward_cands: List[Tuple[int, int]] = [
        (s, d) for s in range(k) for d in range(k)
        if s > d and 2 <= (s - d) <= eff_max
    ]
    outward_cands: List[Tuple[int, int]] = [
        (s, d) for s in range(k) for d in range(k)
        if bidirectional and d > s and (d - s) >= 2
    ]
    if not inward_cands:
        inward_cands = [(s, d) for s in range(k) for d in range(k) if s != d]

    in_deg = [0] * k
    out_deg = [0] * k
    used: Dict[Tuple[int, int], int] = {}
    srcs: List[int] = []
    dsts: List[int] = []

    if bidirectional and outward_cands:
        t_in = min(len(inward_cands), (t + 1) // 2)
        t_out = t - t_in
    else:
        t_in = min(len(inward_cands), t)
        t_out = 0

    in_span_cnt: Dict[int, int] = {}
    for _ in range(t_in):
        best_pair = min(
            (p for p in inward_cands if p not in used),
            key=lambda p: (in_deg[p[1]], out_deg[p[0]], in_span_cnt.get(p[0] - p[1], 0), p[0] - p[1], p[0], p[1]),
        )
        srcs.append(best_pair[0])
        dsts.append(best_pair[1])
        used[best_pair] = 1
        out_deg[best_pair[0]] += 1
        in_deg[best_pair[1]] += 1
        sp = best_pair[0] - best_pair[1]
        in_span_cnt[sp] = in_span_cnt.get(sp, 0) + 1

    out_bucket_cnt: Dict[int, int] = {0: 0, 1: 0, 2: 0}
    mid_cut = max(eff_max + 1, k // 2)

    def _out_bucket(span_val: int) -> int:
        if span_val <= eff_max:
            return 0
        if span_val <= mid_cut:
            return 1
        return 2

    for _ in range(t_out):
        rem_out = [p for p in outward_cands if p not in used]
        if not rem_out:
            break
        best_pair = min(
            rem_out,
            key=lambda p: (
                in_deg[p[1]],
                out_deg[p[0]],
                out_bucket_cnt[_out_bucket(p[1] - p[0])],
                -(p[1] - p[0]),
                p[0],
                p[1],
            ),
        )
        srcs.append(best_pair[0])
        dsts.append(best_pair[1])
        used[best_pair] = 1
        out_deg[best_pair[0]] += 1
        in_deg[best_pair[1]] += 1
        b_id = _out_bucket(best_pair[1] - best_pair[0])
        out_bucket_cnt[b_id] += 1

    all_cands = inward_cands + outward_cands
    while len(srcs) < t:
        s_fb, d_fb = all_cands[len(srcs) % len(all_cands)]
        srcs.append(s_fb)
        dsts.append(d_fb)
    return srcs, dsts


def _build_outward_only_tract_pairs(
    num_shells: int,
    num_tracts: int,
) -> Tuple[List[int], List[int]]:
    """Builds deterministic, duplicate-free strictly outward (src < dst, span >= 2) 3-scale corticofugal tracts.

    Eliminates all inward axonal bypasses so every token must traverse the inward K-1 -> 0 cascade through the
    middle shells before any axonal feedback fires, while evenly distributing local, inner->mid, and deep
    inner->outer recurrent feedback across shells 2..K-1.
    """
    k = max(1, int(num_shells))
    t = max(0, int(num_tracts))
    if t == 0 or k <= 1:
        return [0] * t, [0] * t
    if k == 2:
        return [0] * t, [1] * t

    outward_cands: List[Tuple[int, int]] = [
        (s, d) for s in range(k) for d in range(k) if (d - s) >= 2
    ]
    short_cut = max(3, k // 4)
    mid_cut = max(short_cut + 1, k // 2)
    buckets: Dict[int, List[Tuple[int, int]]] = {0: [], 1: [], 2: []}
    for s, d in outward_cands:
        sp = d - s
        b_id = 0 if sp <= short_cut else (1 if sp <= mid_cut else 2)
        buckets[b_id].append((s, d))

    in_deg = [0] * k
    out_deg = [0] * k
    used: Dict[Tuple[int, int], int] = {}
    bucket_cnt: Dict[int, int] = {0: 0, 1: 0, 2: 0}
    scale_order = (2, 1, 0)
    srcs: List[int] = []
    dsts: List[int] = []

    for _ in range(min(t, len(outward_cands))):
        avail_scales = [b for b in scale_order if any(p not in used for p in buckets[b])]
        if not avail_scales:
            break
        b_sel = min(avail_scales, key=lambda b: (bucket_cnt[b], scale_order.index(b)))
        best_pair = min(
            (p for p in buckets[b_sel] if p not in used),
            key=lambda p: (in_deg[p[1]], out_deg[p[0]], -(p[1] - p[0]), p[0], p[1]),
        )
        srcs.append(best_pair[0])
        dsts.append(best_pair[1])
        used[best_pair] = 1
        out_deg[best_pair[0]] += 1
        in_deg[best_pair[1]] += 1
        bucket_cnt[b_sel] += 1

    while len(srcs) < t:
        s_fb, d_fb = outward_cands[len(srcs) % len(outward_cands)]
        srcs.append(s_fb)
        dsts.append(d_fb)
    return srcs, dsts


def generate_small_world_indices(
    num_shells: int,
    num_tracts: int,
    bidirectional: bool = False,
    max_span: int = 0,
    outward_only: bool = False,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Generates deterministic axonal tract wiring in JAX.

    - outward_only=True: strictly outward (src < dst, span >= 2) 3-scale corticofugal feedback (zero inward bypasses).
    - max_span > 0: asymmetric bounded-span inward skips + multi-scale outward feedback.
    - outward_only=False & max_span == 0: canonical legacy wiring for frozen checkpoints.
    """
    if outward_only:
        o_srcs, o_dsts = _build_outward_only_tract_pairs(num_shells, num_tracts)
        return jnp.array(o_srcs, dtype=jnp.int32), jnp.array(o_dsts, dtype=jnp.int32)
    if int(max_span or 0) > 0:
        b_srcs, b_dsts = _build_bounded_span_tract_pairs(
            num_shells, num_tracts, bidirectional=bidirectional, max_span=int(max_span)
        )
        return jnp.array(b_srcs, dtype=jnp.int32), jnp.array(b_dsts, dtype=jnp.int32)

    srcs, dsts = [], []
    if not bidirectional:
        for i in range(num_tracts):
            if i % 3 == 0:
                s = i % max(1, num_shells // 4)
                d = num_shells - 1 - (i % max(1, num_shells // 4))
            elif i % 3 == 1:
                s = (i * 2) % num_shells
                d = (s + num_shells // 2) % num_shells
            else:
                s = (i * 7) % num_shells
                d = (i * 13) % num_shells
                if s == d and num_shells > 1:
                    d = (s + 1) % num_shells
            srcs.append(s)
            dsts.append(d)
        return jnp.array(srcs, dtype=jnp.int32), jnp.array(dsts, dtype=jnp.int32)

    deep_span = max(1, num_shells // 4)
    for i in range(num_tracts):
        m = i // 3
        if i % 3 == 0:
            # Bidirectional subcortical <-> cortical mantle tracts (even m outward, odd m corticofugal return)
            s_deep = (m // 2) % deep_span
            d_mantle = num_shells - 1 - s_deep
            if d_mantle == s_deep and num_shells > 1:
                d_mantle = (s_deep + 1) % num_shells
            s, d = (s_deep, d_mantle) if (m % 2 == 0) else (d_mantle, s_deep)
        elif i % 3 == 1:
            # Hierarchical outer-to-inner corticofugal funnel across all shell parities
            s = (num_shells - 1 - m) % num_shells
            if s > 0:
                d = (s - 1) // 4
            else:
                d = (num_shells // 2) % num_shells
                if d == s and num_shells > 1:
                    d = (s + 1) % num_shells
        else:
            s = (i * 7) % num_shells
            d = (i * 13) % num_shells
            if s == d and num_shells > 1:
                d = (s + 1) % num_shells
        srcs.append(s)
        dsts.append(d)
    return jnp.array(srcs, dtype=jnp.int32), jnp.array(dsts, dtype=jnp.int32)


def init_params_v5(key: jax.random.PRNGKey, config: ModelConfigV5) -> Tuple[Dict[str, jnp.ndarray], Tuple[jnp.ndarray, jnp.ndarray]]:
    """Initializes CerebroSpheroid V5 parameters and small-world tract buffers."""
    keys = jax.random.split(key, 48)
    s_dim = config.surface_dim
    r_dim = config.radial_dim
    K = config.num_shells
    V = config.vocab_size
    T = config.num_shortcut_tracts

    params: Dict[str, jnp.ndarray] = {
        # 1. Sensory DNN (Shared embedding table + zero-init positional embedding)
        "sensory.embedding.weight": jax.random.normal(keys[0], (V, s_dim)) * 0.02,
        "sensory.pos_embed.weight": jnp.zeros((config.sensory_position_steps, s_dim), dtype=jnp.float32),
        "sensory.swiglu.fc_gate.weight": jax.random.normal(keys[1], (s_dim * 2, s_dim)) * (1.0 / math.sqrt(s_dim)),
        "sensory.swiglu.fc_val.weight": jax.random.normal(keys[2], (s_dim * 2, s_dim)) * (1.0 / math.sqrt(s_dim)),
        "sensory.swiglu.fc_down.weight": jax.random.normal(keys[3], (s_dim, s_dim * 2)) * (1.0 / math.sqrt(s_dim * 2)),
        "sensory.norm_in.weight": jnp.ones(s_dim, dtype=jnp.float32),
        "sensory.norm_out.weight": jnp.ones(s_dim, dtype=jnp.float32),
        "sensory.k_proj.weight": jax.random.normal(keys[4], (s_dim, s_dim)) * (1.0 / math.sqrt(s_dim)),
        "sensory.v_proj.weight": jax.random.normal(keys[5], (s_dim, s_dim)) * (1.0 / math.sqrt(s_dim)),
        # Contextual Inter-Token Multi-Head Self-Attention (zero-initialized residual for lossless weight transfer)
        "sensory.ctx_norm.weight": jnp.ones(s_dim, dtype=jnp.float32),
        "sensory.q_self.weight": jax.random.normal(keys[34], (s_dim, s_dim)) * (1.0 / math.sqrt(s_dim)),
        "sensory.k_self.weight": jax.random.normal(keys[35], (s_dim, s_dim)) * (1.0 / math.sqrt(s_dim)),
        "sensory.v_self.weight": jax.random.normal(keys[36], (s_dim, s_dim)) * (1.0 / math.sqrt(s_dim)),
        "sensory.out_self.weight": jnp.zeros((s_dim, s_dim), dtype=jnp.float32),

        # 2. Volumetric Core (concentric spherical shells)
        "core.shell_gains": jnp.ones(K, dtype=jnp.float32) * 0.25,
        "core.radial_mix_scale": jnp.array(0.1, dtype=jnp.float32),
        "core.shortcut_mix_scale": jnp.array(0.05, dtype=jnp.float32),
        "core.radial_in_proj.weight": jax.random.normal(keys[6], (r_dim, s_dim)) * (1.0 / math.sqrt(s_dim)),
        "core.radial_out_proj.weight": jax.random.normal(keys[7], (r_dim, s_dim)) * (1.0 / math.sqrt(s_dim)),
        "core.radial_up.weight": jax.random.normal(keys[8], (s_dim, r_dim)) * (1.0 / math.sqrt(r_dim)),
        "core.radial_up_out.weight": jax.random.normal(keys[27], (s_dim, r_dim)) * (1.0 / math.sqrt(r_dim)),
        "core.radial_norm.weight": jnp.ones(s_dim, dtype=jnp.float32),
        "core.w_radial_in": jax.random.normal(keys[9], (K - 1, r_dim, r_dim)) * (1.0 / math.sqrt(r_dim)),
        "core.w_radial_out": jax.random.normal(keys[10], (K - 1, r_dim, r_dim)) * (1.0 / math.sqrt(r_dim)),
        "core.shortcut_gate": jnp.zeros(T, dtype=jnp.float32),

        # 3. Premotor Motor Decoder with Affine-Tied Head
        "motor.phase_embed.weight": jax.random.normal(keys[13], (config.max_phase_steps, s_dim)) * 0.02,
        "motor.phase_scale": jnp.array(config.phase_scale, dtype=jnp.float32),
        "motor.q_proj.weight": jax.random.normal(keys[14], (s_dim, s_dim)) * (1.0 / math.sqrt(s_dim)),
        "motor.out_proj.weight": jax.random.normal(keys[15], (s_dim, s_dim)) * (1.0 / math.sqrt(s_dim)),
        "motor.resonance_norm.weight": jnp.ones(s_dim, dtype=jnp.float32),
        "motor.shell_score": jnp.zeros(K, dtype=jnp.float32),
        "motor.shell_proj.weight": jax.random.normal(keys[16], (s_dim, s_dim)) * (1.0 / math.sqrt(s_dim)),
        "motor.shell_scale": jnp.array(0.5, dtype=jnp.float32),

        # Deep motor SwiGLU fusion (5*D -> D) with per-source gating
        "motor.input_gate": jnp.ones(5, dtype=jnp.float32),
        "motor.fused_norm.weight": jnp.ones(s_dim * 5, dtype=jnp.float32),
        "motor.swiglu.fc_gate.weight": jax.random.normal(keys[17], (s_dim * 2, s_dim * 5)) * (1.0 / math.sqrt(s_dim * 5)),
        "motor.swiglu.fc_val.weight": jax.random.normal(keys[18], (s_dim * 2, s_dim * 5)) * (1.0 / math.sqrt(s_dim * 5)),
        "motor.swiglu.fc_down.weight": jax.random.normal(keys[19], (s_dim, s_dim * 2)) * (1.0 / math.sqrt(s_dim * 2)),
        "motor.norm_mid.weight": jnp.ones(s_dim, dtype=jnp.float32),

        # Recurrent Plan
        "motor.plan_gate.weight": jax.random.normal(keys[21], (s_dim, s_dim * 2)) * (1.0 / math.sqrt(s_dim * 2)),
        "motor.plan_gate.bias": jnp.zeros(s_dim, dtype=jnp.float32),
        "motor.plan_update.weight": jax.random.normal(keys[22], (s_dim, s_dim * 2)) * (1.0 / math.sqrt(s_dim * 2)),
        "motor.plan_decay": jnp.array(0.85, dtype=jnp.float32),
        "motor.plan_write": jnp.array(0.15, dtype=jnp.float32),

        # Affine-Tied Emission Head
        "motor.affine_scale": jnp.ones(s_dim, dtype=jnp.float32),
        # Tri-Head Affine Scaling Parameters (Simultaneous 3-Tier Heads)
        "motor.affine_think": jnp.ones(s_dim, dtype=jnp.float32),
        "motor.affine_act": jnp.ones(s_dim, dtype=jnp.float32),
        "motor.affine_answer": jnp.ones(s_dim, dtype=jnp.float32),
        # Temporal Output Router (Decides when to activate Think, Act, Answer)
        "motor.temporal_router.weight": jax.random.normal(keys[38], (3, s_dim)) * 0.01,
        "motor.temporal_router.bias": jnp.array([0.5, -0.8, 1.0], dtype=jnp.float32),
        "motor.temperature_scale": jnp.array(1.0, dtype=jnp.float32),
        "motor.refractory_decay": jnp.array(0.75, dtype=jnp.float32),
        "motor.refractory_strength": jnp.array(1.2, dtype=jnp.float32),

        # Persona Steering Basis & Scale
        "motor.persona_embeddings": jax.random.normal(keys[37], (4, s_dim)) * 0.05,
        "motor.persona_scale": jnp.array(0.5, dtype=jnp.float32),
    }

    # Optional per-token motor efference feedback projections (only initialized when enabled)
    if getattr(config, "use_per_token_efference", False):
        params["core.efference_gate.weight"] = jax.random.normal(keys[12], (s_dim, s_dim)) * (1.0 / math.sqrt(s_dim))
        params["motor.efference_proj.weight"] = jax.random.normal(keys[23], (s_dim, s_dim)) * (1.0 / math.sqrt(s_dim))

    # Optional untied vocabulary output projection
    if not getattr(config, "use_tied_embeddings", True):
        params["motor.head.weight"] = jax.random.normal(keys[39], (V, s_dim)) * (1.0 / math.sqrt(s_dim))

    # Core Spectral Readout parameters (Parseval orthonormal DCT-II decomposition)
    if getattr(config, "use_spectral_core_readout", True):
        params["motor.spectral_band_gains"] = jnp.ones(3, dtype=jnp.float32)
        params["motor.spectral_residual_gate"] = jnp.zeros(1, dtype=jnp.float32)
        params["motor.spectral_norm.weight"] = jnp.ones(s_dim, dtype=jnp.float32)

    # Optional Multi-Token Prediction (MTP) auxiliary heads
    if getattr(config, "num_mtp_heads", 1) > 1:
        for m in range(1, config.num_mtp_heads):
            m_key = jax.random.fold_in(keys[40], m)
            sub_k = jax.random.split(m_key, 4)
            params[f"motor.mtp.{m}.fc_gate.weight"] = jax.random.normal(sub_k[0], (s_dim * 2, s_dim * 2)) * (1.0 / math.sqrt(s_dim * 2))
            params[f"motor.mtp.{m}.fc_val.weight"] = jax.random.normal(sub_k[1], (s_dim * 2, s_dim * 2)) * (1.0 / math.sqrt(s_dim * 2))
            params[f"motor.mtp.{m}.fc_down.weight"] = jax.random.normal(sub_k[2], (s_dim, s_dim * 2)) * (1.0 / math.sqrt(s_dim * 2))
            params[f"motor.mtp.{m}.norm.weight"] = jnp.ones(s_dim, dtype=jnp.float32)
            params[f"motor.mtp.{m}.affine_scale"] = jnp.ones(s_dim, dtype=jnp.float32)

    # Axonal shortcut tract weights: canonical full-rank [T, D, D] (shortcut_rank==0) or low-rank [T, D, r] + [T, r, D]
    shortcut_rank = int(getattr(config, "shortcut_rank", 0) or 0)
    if shortcut_rank > 0:
        sk_down = jax.random.fold_in(keys[11], 1)
        sk_up = jax.random.fold_in(keys[11], 2)
        params["core.shortcut_down"] = jax.random.normal(sk_down, (T, s_dim, shortcut_rank)) * (1.0 / math.sqrt(s_dim))
        params["core.shortcut_up"] = jax.random.normal(sk_up, (T, shortcut_rank, s_dim)) * (0.05 / math.sqrt(shortcut_rank))
    else:
        params["core.shortcut_weight"] = jax.random.normal(keys[11], (T, s_dim, s_dim)) * (0.05 / math.sqrt(s_dim))
    if getattr(config, "use_dynamic_mot", False):
        # Zero-initialized source-shell axonal router so resumed checkpoints start with exact Step-0 parity
        params["core.shortcut_router.weight"] = jnp.zeros((T, s_dim), dtype=jnp.float32)
    if getattr(config, "use_shortcut_fast_exit", False):
        # Conditional easy-token axonal fast-exit reflex (Shell K-1 -> inner readout):
        # zero-init probe & up-projection with conservative -2.2 bias (~10% initial blend) so middle shells never starve.
        fast_rank = shortcut_rank if shortcut_rank > 0 else min(256, max(64, s_dim // 4))
        fk_down = jax.random.fold_in(keys[11], 3)
        params["core.shortcut_fast_gate.weight"] = jnp.zeros((s_dim,), dtype=jnp.float32)
        params["core.shortcut_fast_gate.bias"] = jnp.array([-2.2], dtype=jnp.float32)
        params["core.shortcut_fast_down"] = jax.random.normal(fk_down, (s_dim, fast_rank)) * (1.0 / math.sqrt(s_dim))
        params["core.shortcut_fast_up"] = jnp.zeros((fast_rank, s_dim), dtype=jnp.float32)

    # 3D Tensorized Batched Intra-Shell SwiGLU across all K shells in parallel
    params["core.intra_norms.weight"] = jnp.ones((K, s_dim), dtype=jnp.float32)
    params["core.intra_swiglu.w_gate"] = jax.random.normal(keys[24], (K, s_dim, s_dim * 2)) * (1.0 / math.sqrt(s_dim))
    params["core.intra_swiglu.w_val"] = jax.random.normal(keys[25], (K, s_dim, s_dim * 2)) * (1.0 / math.sqrt(s_dim))
    params["core.intra_swiglu.w_down"] = jax.random.normal(keys[26], (K, s_dim * 2, s_dim)) * (1.0 / math.sqrt(s_dim * 2))

    # Synchronous inward cascade connectors (K-1 -> 0): M_k(x) = alpha_k * [beta_k * x + (1 - beta_k) * Phi_k(RMSNorm(x))]
    if getattr(config, "use_sync_inward_cascade", False) and K >= 2:
        sync_key = jax.random.fold_in(key, 1001)
        sk_g, sk_v, sk_d = jax.random.split(sync_key, 3)
        params["core.sync_inward_norm.weight"] = jnp.ones(s_dim, dtype=jnp.float32)
        params["core.sync_inward_phi.w_gate"] = jax.random.normal(sk_g, (K - 1, s_dim, s_dim)) * (1.0 / math.sqrt(s_dim))
        params["core.sync_inward_phi.w_val"] = jax.random.normal(sk_v, (K - 1, s_dim, s_dim)) * (1.0 / math.sqrt(s_dim))
        params["core.sync_inward_phi.w_down"] = jax.random.normal(sk_d, (K - 1, s_dim, s_dim)) * (1.0 / math.sqrt(s_dim))
        params["core.sync_inward_alpha"] = jnp.full((K - 1,), 2.0, dtype=jnp.float32)
        params["core.sync_inward_beta"] = jnp.full((K - 1,), 1.0, dtype=jnp.float32)

    # Optional Subconscious Deliberation Memory Probe
    if getattr(config, "use_deliberation_probe", False):
        probe_key = jax.random.fold_in(key, 999)
        params["core.deliberation_probe.weight"] = jax.random.normal(probe_key, (s_dim, s_dim)) * (1.0 / math.sqrt(s_dim))
        params["core.deliberation_probe_norm.weight"] = jnp.ones(s_dim, dtype=jnp.float32)
        params["core.evidence_core_gate"] = jnp.zeros(1, dtype=jnp.float32)

    # 4. Multimodal Perceptual Projections (Images, Audio, Continuous Sensors)
    if getattr(config, "enable_multimodal", False):
        v_dim = getattr(config, "visual_dim", s_dim)
        p_size = getattr(config, "image_patch_size", 16)
        params["image_stem.conv.weight"] = jax.random.normal(keys[41], (v_dim, 3, p_size, p_size)) * (1.0 / math.sqrt(3 * p_size * p_size))
        params["image_stem.norm.weight"] = jnp.ones(v_dim, dtype=jnp.float32)

        params["audio_stem.conv.weight"] = jax.random.normal(keys[42], (v_dim, 1, 400)) * (1.0 / math.sqrt(400))
        params["audio_stem.norm.weight"] = jnp.ones(v_dim, dtype=jnp.float32)

        params["perceptual.norm_in.weight"] = jnp.ones(v_dim, dtype=jnp.float32)
        params["perceptual.linear.weight"] = jax.random.normal(keys[43], (s_dim, v_dim)) * (1.0 / math.sqrt(v_dim))
        params["perceptual.swiglu.fc_gate.weight"] = jax.random.normal(keys[31], (s_dim * 2, s_dim)) * (1.0 / math.sqrt(s_dim))
        params["perceptual.swiglu.fc_val.weight"] = jax.random.normal(keys[32], (s_dim * 2, s_dim)) * (1.0 / math.sqrt(s_dim))
        params["perceptual.swiglu.fc_down.weight"] = jax.random.normal(keys[33], (s_dim, s_dim * 2)) * (1.0 / math.sqrt(s_dim * 2))
        params["perceptual.norm_out.weight"] = jnp.ones(s_dim, dtype=jnp.float32)

    num_sens_layers = getattr(config, "num_sensory_layers", 1)
    if num_sens_layers > 1:
        extra_keys = jax.random.split(keys[44], (num_sens_layers - 1) * 6)
        for idx in range(num_sens_layers - 1):
            pfx = f"sensory_dnn.extra_layers.{idx}."
            k_base = idx * 6
            params[f"{pfx}norm1.weight"] = jnp.ones(s_dim, dtype=jnp.float32)
            params[f"{pfx}q_proj.weight"] = jax.random.normal(extra_keys[k_base], (s_dim, s_dim)) * (1.0 / math.sqrt(s_dim))
            params[f"{pfx}k_proj.weight"] = jax.random.normal(extra_keys[k_base + 1], (s_dim, s_dim)) * (1.0 / math.sqrt(s_dim))
            params[f"{pfx}v_proj.weight"] = jax.random.normal(extra_keys[k_base + 2], (s_dim, s_dim)) * (1.0 / math.sqrt(s_dim))
            params[f"{pfx}out_proj.weight"] = jnp.zeros((s_dim, s_dim), dtype=jnp.float32)
            params[f"{pfx}norm2.weight"] = jnp.ones(s_dim, dtype=jnp.float32)
            params[f"{pfx}swiglu.fc_gate.weight"] = jax.random.normal(extra_keys[k_base + 3], (s_dim * 2, s_dim)) * (1.0 / math.sqrt(s_dim))
            params[f"{pfx}swiglu.fc_val.weight"] = jax.random.normal(extra_keys[k_base + 4], (s_dim * 2, s_dim)) * (1.0 / math.sqrt(s_dim))
            params[f"{pfx}swiglu.fc_down.weight"] = jax.random.normal(extra_keys[k_base + 5], (s_dim, s_dim * 2)) * (1.0 / math.sqrt(s_dim * 2))

    # 5. Dynamic Halting Gate for Adaptive Deliberation (System-2 Reasoning)
    if getattr(config, "use_adaptive_thinking", False) or getattr(config, "use_confidence_thinking", False):
        params["core.halting_gate.weight"] = jnp.zeros((1, s_dim), dtype=jnp.float32)
        params["core.halting_gate.bias"] = jnp.array([-1.5], dtype=jnp.float32)

    # 6. Laminar-specific directional transport gates (zero-initialized for exact baseline parity)
    if getattr(config, "use_laminar_transport", True):
        params["core.laminar_in_gate"] = jnp.zeros(K - 1, dtype=jnp.float32)
        params["core.laminar_out_gate"] = jnp.zeros(K - 1, dtype=jnp.float32)

    # 7. Optional Engram N-Gram Conditional Memory (Single Packed TPU Table + RMSNorm + -4.0 Sigmoid Gate)
    if getattr(config, "use_engram", False):
        engram_key = jax.random.fold_in(key, 2026)
        params.update(init_engram_params_jax(engram_key, config))

    use_bi = bool(getattr(config, "use_bidirectional_tracts", False))
    max_span = int(getattr(config, "shortcut_max_span", 0) or 0)
    out_only = bool(getattr(config, "use_outward_only_tracts", False))
    src_idx, dst_idx = generate_small_world_indices(K, T, bidirectional=use_bi, max_span=max_span, outward_only=out_only)
    buffers = (src_idx, dst_idx)
    return params, buffers


def encode_image_stem(
    params: Dict[str, jnp.ndarray],
    images: jnp.ndarray,
    patch_size: int = 16,
) -> jnp.ndarray:
    """
    2D Convolutional Patchify Stem:
    images: [B, 3, H, W] -> [B, P, visual_dim]
    """
    w_conv = params["image_stem.conv.weight"]  # [v_dim, 3, p_size, p_size] (OIHW)
    out = lax.conv_general_dilated(
        lhs=images,
        rhs=w_conv,
        window_strides=(patch_size, patch_size),
        padding="VALID",
        dimension_numbers=("NCHW", "OIHW", "NCHW"),
    )
    B, C, H, W = out.shape
    h = out.reshape(B, C, H * W).swapaxes(1, 2)  # [B, P, v_dim]
    return rms_norm(h, params["image_stem.norm.weight"])


def encode_audio_stem(
    params: Dict[str, jnp.ndarray],
    audio: jnp.ndarray,
    kernel_size: int = 400,
    stride: int = 160,
) -> jnp.ndarray:
    """
    1D Convolutional Acoustic Stem:
    audio: [B, T_samples] or [B, 1, T_samples] -> [B, T_frames, audio_dim]
    """
    if audio.ndim == 2:
        audio = audio[:, None, :]  # [B, 1, T]
    w_conv = params["audio_stem.conv.weight"]  # [audio_dim, 1, kernel_size] (OIW)
    pad = kernel_size // 2
    out = lax.conv_general_dilated(
        lhs=audio,
        rhs=w_conv,
        window_strides=(stride,),
        padding=[(pad, pad)],
        dimension_numbers=("NCW", "OIW", "NCW"),
    )
    h = out.swapaxes(1, 2)  # [B, T_frames, audio_dim]
    return rms_norm(h, params["audio_stem.norm.weight"])


def project_perceptual(
    params: Dict[str, jnp.ndarray],
    perceptual_flux: jnp.ndarray,
) -> jnp.ndarray:
    """
    Projects raw perceptual tokens [B, P_total, v_dim] into surface_dim space:
    RMSNorm(v_dim) -> Linear(v_dim, s_dim) -> SwiGLU(s_dim) -> RMSNorm(s_dim)
    """
    h = rms_norm(perceptual_flux, params["perceptual.norm_in.weight"])
    h_lin = jnp.matmul(h, params["perceptual.linear.weight"].T)
    h_swiglu = swiglu(
        h_lin,
        params["perceptual.swiglu.fc_gate.weight"],
        params["perceptual.swiglu.fc_val.weight"],
        params["perceptual.swiglu.fc_down.weight"],
    )
    return rms_norm(h_swiglu, params["perceptual.norm_out.weight"])


def _chunked_mha_jax(
    q: jnp.ndarray,
    k: jnp.ndarray,
    v: jnp.ndarray,
    attn_mask: Optional[jnp.ndarray] = None,
    is_causal: bool = False,
    query_pos_offset: Union[int, jnp.ndarray] = 0,
    top_k_res: int = 0,
    chunk_size: int = 512,
    use_remat: bool = False,
    mesh: Optional[Any] = None,
) -> jnp.ndarray:
    """Memory-bounded multi-head attention with XLA fused dot_product_attention fast path and 2D GSPMD sharding."""
    if mesh is not None:
        q = constrain_sharding(q, ("fsdp", "mp", None, None), mesh)
        k = constrain_sharding(k, ("fsdp", "mp", None, None), mesh)
        v = constrain_sharding(v, ("fsdp", "mp", None, None), mesh)
    B, H, Q_len, Dh = q.shape
    K_len = k.shape[2]
    can_use_dpa_mask = (attn_mask is None) or _DPA_SUPPORTS_MASK
    is_std_causal_or_bi = (not is_causal) or (
        isinstance(query_pos_offset, int) and query_pos_offset == 0 and Q_len == K_len
    )
    # Keep offset-causal explicit-mask DPA restricted to short aligned sequences (<= 1024);
    # for long/offset sequences (e.g. SFT Q=1792, K=2048 or shifted pretrain Q=2048, K=2049),
    # left-pad Q by query_pos_offset (and right-pad to 128 when needed) so dot_product_attention
    # runs natively with is_causal=True and ZERO 4D bool masks on TPU FlashAttention!
    max_offset_dpa_len = 1024
    is_left_pad_causal_dpa = (
        is_causal
        and (not is_std_causal_or_bi)
        and isinstance(query_pos_offset, int)
        and (query_pos_offset > 0)
        and (K_len == query_pos_offset + Q_len)
        and (K_len >= 128 or K_len > max_offset_dpa_len)
    )
    is_offset_causal_dpa = (
        is_causal
        and _DPA_SUPPORTS_MASK
        and (not is_std_causal_or_bi)
        and (not is_left_pad_causal_dpa)
        and Q_len <= max_offset_dpa_len
        and K_len <= max_offset_dpa_len
        and (K_len % 8 == 0 or K_len <= 256)
    )
    is_tpu_backend = False
    try:
        is_tpu_backend = jax.default_backend() == "tpu"
    except Exception:
        is_tpu_backend = False

    can_use_tpu_flash = (
        is_tpu_backend
        and (_tpu_flash_attention is not None)
        and (os.environ.get("CEREBRO_DISABLE_TPU_FLASH_ATTN", "0") != "1")
        and (top_k_res == 0)
        and (Dh % 128 == 0)
        and (is_std_causal_or_bi or is_left_pad_causal_dpa)
        and (
            attn_mask is None
            or (attn_mask.ndim == 4 and attn_mask.shape[1] == 1 and attn_mask.shape[2] == 1)
        )
        and _is_tpu_flash_attention_supported()
    )
    if can_use_tpu_flash:
        eff_q_len = (int(query_pos_offset) + Q_len + ((128 - (K_len % 128)) % 128 if K_len >= 128 else 0)) if is_left_pad_causal_dpa else Q_len
        eff_k_len = (K_len + ((128 - (K_len % 128)) % 128 if K_len >= 128 else 0)) if is_left_pad_causal_dpa else K_len
        if (eff_q_len % 128 != 0) or (eff_k_len % 128 != 0):
            can_use_tpu_flash = False
        elif mesh is not None:
            if _SHARD_MAP is None or _PartitionSpec is None:
                can_use_tpu_flash = False
            else:
                _fsdp_sz, _mp_sz = get_mesh_axis_sizes(mesh)
                if (B % max(1, _fsdp_sz) != 0) or (H % max(1, _mp_sz) != 0):
                    can_use_tpu_flash = False

    if can_use_tpu_flash:
        sm_scale = 1.0 / math.sqrt(Dh)
        if is_left_pad_causal_dpa:
            q_off = int(query_pos_offset)
            pad_tail = (128 - (K_len % 128)) % 128 if K_len >= 128 else 0
            q_parts = [jnp.zeros((B, H, q_off, Dh), dtype=q.dtype), q]
            if pad_tail > 0:
                q_parts.append(jnp.zeros((B, H, pad_tail, Dh), dtype=q.dtype))
            q_fa = jnp.concatenate(q_parts, axis=2)
            k_fa = jnp.concatenate([k, jnp.zeros((B, H, pad_tail, Dh), dtype=k.dtype)], axis=2) if pad_tail > 0 else k
            v_fa = jnp.concatenate([v, jnp.zeros((B, H, pad_tail, Dh), dtype=v.dtype)], axis=2) if pad_tail > 0 else v
            causal_fa = True
        else:
            pad_tail = 0
            q_off = 0
            q_fa, k_fa, v_fa = q, k, v
            causal_fa = bool(is_causal)

        if attn_mask is not None or pad_tail > 0:
            if attn_mask is not None:
                m_kv = attn_mask[:, 0, 0, :].astype(jnp.bool_)
                if m_kv.shape[0] == 1 and B > 1:
                    m_kv = jnp.broadcast_to(m_kv, (B, K_len))
            else:
                m_kv = jnp.ones((B, K_len), dtype=jnp.bool_)
            if pad_tail > 0:
                m_kv = jnp.concatenate([m_kv, jnp.zeros((B, pad_tail), dtype=jnp.bool_)], axis=1)
            q_seg = jnp.ones((B, q_fa.shape[2]), dtype=jnp.int32)
            if pad_tail > 0:
                q_valid = jnp.arange(q_fa.shape[2], dtype=jnp.int32) < (q_off + Q_len)
                q_seg = jnp.where(q_valid[None, :], q_seg, jnp.int32(2))
            kv_seg = jnp.where(m_kv, jnp.int32(1), jnp.int32(0))
        else:
            q_seg = None
            kv_seg = None

        def _call_flash(q_in, k_in, v_in, q_s, kv_s):
            seg = _tpu_flash_attention.SegmentIds(q=q_s, kv=kv_s) if (q_s is not None and kv_s is not None) else None
            return _tpu_flash_attention.flash_attention(
                q_in,
                k_in,
                v_in,
                segment_ids=seg,
                causal=causal_fa,
                sm_scale=sm_scale,
            )

        if mesh is not None:
            _fsdp_sz, _mp_sz = get_mesh_axis_sizes(mesh)
            _mesh_shape = getattr(mesh, "shape", {}) or {}
            _fsdp_sz = max(1, int(_fsdp_sz), int(_mesh_shape.get("fsdp", 1)))
            _mp_sz = max(1, int(_mp_sz), int(_mesh_shape.get("mp", 1)))
            _can_shard_fa = (
                (_SHARD_MAP is not None)
                and (_PartitionSpec is not None)
                and (q_fa.shape[0] >= _fsdp_sz)
                and (q_fa.shape[0] % _fsdp_sz == 0)
                and (q_fa.shape[1] >= _mp_sz)
                and (q_fa.shape[1] % _mp_sz == 0)
                and (q_seg is None or (q_seg.shape[0] % _fsdp_sz == 0))
                and (kv_seg is None or (kv_seg.shape[0] % _fsdp_sz == 0))
            )
            if not _can_shard_fa:
                can_use_tpu_flash = False
            else:
                _qkv_spec = _PartitionSpec("fsdp", "mp", None, None)
                _seg_spec = _PartitionSpec("fsdp", None) if (q_seg is not None) else None
                if q_seg is not None:
                    _sm_fn = _SHARD_MAP(
                        _call_flash,
                        mesh=mesh,
                        in_specs=(_qkv_spec, _qkv_spec, _qkv_spec, _seg_spec, _seg_spec),
                        out_specs=_qkv_spec,
                        check_vma=False,
                    )
                    out_fa = _sm_fn(q_fa, k_fa, v_fa, q_seg, kv_seg)
                else:
                    _sm_fn = _SHARD_MAP(
                        lambda qi, ki, vi: _call_flash(qi, ki, vi, None, None),
                        mesh=mesh,
                        in_specs=(_qkv_spec, _qkv_spec, _qkv_spec),
                        out_specs=_qkv_spec,
                        check_vma=False,
                    )
                    out_fa = _sm_fn(q_fa, k_fa, v_fa)
        else:
            out_fa = _call_flash(q_fa, k_fa, v_fa, q_seg, kv_seg)

        if can_use_tpu_flash:
            if is_left_pad_causal_dpa:
                out_fa = out_fa[:, :, q_off : q_off + Q_len, :]
            out_bthd = jnp.swapaxes(out_fa, 1, 2)
            out_flat = out_bthd.reshape(B, Q_len, H * Dh)
            return constrain_sharding(out_flat, ("fsdp", None, "mp"), mesh)

    if top_k_res == 0 and hasattr(jax.nn, "dot_product_attention") and can_use_dpa_mask and (is_std_causal_or_bi or is_left_pad_causal_dpa or is_offset_causal_dpa):
        q_bthd = jnp.swapaxes(q, 1, 2)
        k_bthd = jnp.swapaxes(k, 1, 2)
        v_bthd = jnp.swapaxes(v, 1, 2)
        # FlashAttention already uses O(N) custom VJP HBM; only checkpoint huge long-context calls.
        _remat_dpa = bool(use_remat and (B * max(Q_len, K_len) > 65536))
        if is_std_causal_or_bi:
            def _run_std_dpa(qb, kb, vb):
                dpa_kwargs: Dict[str, Any] = {"is_causal": is_causal}
                if attn_mask is not None:
                    dpa_kwargs["mask"] = attn_mask.astype(jnp.bool_)
                return jax.nn.dot_product_attention(qb, kb, vb, **dpa_kwargs)

            out_bthd = (jax.checkpoint(_run_std_dpa) if _remat_dpa else _run_std_dpa)(q_bthd, k_bthd, v_bthd)
        elif is_left_pad_causal_dpa:
            q_off = int(query_pos_offset)
            pad_tail = (128 - (K_len % 128)) % 128 if K_len >= 128 else 0
            q_pad = jnp.concatenate(
                [
                    jnp.zeros((B, q_off, H, Dh), dtype=q_bthd.dtype),
                    q_bthd,
                    jnp.zeros((B, pad_tail, H, Dh), dtype=q_bthd.dtype),
                ],
                axis=1,
            ) if pad_tail > 0 else jnp.concatenate([jnp.zeros((B, q_off, H, Dh), dtype=q_bthd.dtype), q_bthd], axis=1)
            k_pad = jnp.concatenate([k_bthd, jnp.zeros((B, pad_tail, H, Dh), dtype=k_bthd.dtype)], axis=1) if pad_tail > 0 else k_bthd
            v_pad = jnp.concatenate([v_bthd, jnp.zeros((B, pad_tail, H, Dh), dtype=v_bthd.dtype)], axis=1) if pad_tail > 0 else v_bthd
            if attn_mask is not None:
                m_base = attn_mask.astype(jnp.bool_)
                m_pad = (
                    jnp.concatenate([m_base, jnp.zeros((m_base.shape[0], 1, 1, pad_tail), dtype=jnp.bool_)], axis=-1)
                    if pad_tail > 0
                    else m_base
                )
            else:
                m_pad = None

            def _run_left_pad_dpa(qb, kb, vb):
                dpa_kwargs: Dict[str, Any] = {"is_causal": True}
                if m_pad is not None:
                    dpa_kwargs["mask"] = m_pad
                return jax.nn.dot_product_attention(qb, kb, vb, **dpa_kwargs)

            out_full = (jax.checkpoint(_run_left_pad_dpa) if _remat_dpa else _run_left_pad_dpa)(q_pad, k_pad, v_pad)
            out_bthd = out_full[:, q_off : q_off + Q_len, :, :]
        else:
            def _run_offset_dpa(qb, kb, vb):
                q_pos = query_pos_offset + jnp.arange(Q_len, dtype=jnp.int32)
                k_pos = jnp.arange(K_len, dtype=jnp.int32)[None, :]
                c_mask = (k_pos <= q_pos[:, None])[None, None, :, :]
                comb_mask = c_mask if attn_mask is None else (c_mask & attn_mask.astype(jnp.bool_))
                return jax.nn.dot_product_attention(qb, kb, vb, mask=comb_mask, is_causal=False)

            out_bthd = (jax.checkpoint(_run_offset_dpa) if use_remat else _run_offset_dpa)(q_bthd, k_bthd, v_bthd)
        out_flat = out_bthd.reshape(B, Q_len, H * Dh)
        return constrain_sharding(out_flat, ("fsdp", None, "mp"), mesh)
    k_t = jnp.swapaxes(k, -1, -2)
    scale = 1.0 / math.sqrt(Dh)

    def _attend_block(q_blk, q_pos_blk):
        scores = jnp.matmul(q_blk, k_t) * scale
        if attn_mask is not None:
            scores = jnp.where(attn_mask, scores, -1e4)
        if is_causal:
            k_pos = jnp.arange(K_len, dtype=jnp.int32)[None, :]
            c_mask = (k_pos <= q_pos_blk[:, None])[None, None, :, :]
            scores = jnp.where(c_mask, scores, -1e4)
        if top_k_res > 0 and K_len > top_k_res:
            top_vals, _ = lax.top_k(scores, top_k_res)
            scores = jnp.where(scores >= top_vals[..., -1:], scores, -1e4)
        attn_w = jax.nn.softmax(scores.astype(jnp.float32), axis=-1).astype(q.dtype)
        return jnp.matmul(attn_w, v)

    c_sz = chunk_size if (Q_len > chunk_size and Q_len % chunk_size == 0) else next(
        (c for c in (chunk_size, 384, 256, 192, 128) if Q_len > c and Q_len % c == 0),
        Q_len,
    )
    if c_sz >= Q_len:
        q_pos = query_pos_offset + jnp.arange(Q_len, dtype=jnp.int32)
        out = _attend_block(q, q_pos)
        return jnp.swapaxes(out, 1, 2).reshape(B, Q_len, H * Dh)

    n_chunks = Q_len // c_sz
    q_chunks = jnp.swapaxes(q.reshape(B, H, n_chunks, c_sz, Dh), 0, 2)  # [n_chunks, H, B, c_sz, Dh]
    q_chunks = jnp.swapaxes(q_chunks, 1, 2)  # [n_chunks, B, H, c_sz, Dh]
    q_pos_all = (query_pos_offset + jnp.arange(Q_len, dtype=jnp.int32)).reshape(n_chunks, c_sz)

    blk_fn = jax.checkpoint(_attend_block) if use_remat else _attend_block
    _, out_chunks = lax.scan(lambda _, inp: (None, blk_fn(inp[0], inp[1])), None, (q_chunks, q_pos_all))
    # out_chunks: [n_chunks, B, H, c_sz, Dh] -> [B, H, Q_len, Dh]
    out = jnp.swapaxes(jnp.swapaxes(out_chunks, 0, 1), 1, 2).reshape(B, H, Q_len, Dh)
    return jnp.swapaxes(out, 1, 2).reshape(B, Q_len, H * Dh)


def encode_sensory(
    params: Dict[str, jnp.ndarray],
    input_tokens_or_emb: jnp.ndarray,
    config: Optional[ModelConfigV5] = None,
    pos_offset: Union[int, jnp.ndarray] = 0,
    is_causal: bool = False,
    attn_mask: Optional[jnp.ndarray] = None,
    use_remat: bool = False,
    mesh: Optional[Any] = None,
    return_layer_kv: bool = False,
    prefix_tokens: Optional[jnp.ndarray] = None,
    engram_token_ids: Optional[jnp.ndarray] = None,
):
    """Encodes sensory input tokens into Arcuate KV pairs and position-aware representations.

    When `return_layer_kv=True`, always runs all sensory self-attention layers (including
    when `L == 1`, so slot 0 / BOS populates the sensory KV cache) and additionally returns
    `(layer_k, layer_v)` of shape `[num_sens_layers, B, H, L, head_dim]` with pre-rotated keys.
    """
    w_emb = params["sensory.embedding.weight"]
    if input_tokens_or_emb.dtype in (jnp.int32, jnp.int64):
        x = w_emb[input_tokens_or_emb]
    else:
        x = input_tokens_or_emb

    is_2d = x.ndim == 2
    if is_2d:
        x = x[:, None, :]
    x = constrain_sharding(x, ("fsdp", None, None), mesh)

    B, L, D = x.shape
    num_heads = config.num_heads if config is not None else 8
    head_dim = D // num_heads

    pos_off_arr = jnp.asarray(pos_offset, dtype=jnp.int32)
    sens_pos = (
        jnp.arange(L, dtype=jnp.int32)[None, :] + pos_off_arr[:, None]
        if pos_off_arr.ndim == 1
        else jnp.arange(L, dtype=jnp.int32) + pos_off_arr
    )

    # Additive zero-init positional encoding (preserves legacy weights identically at step 0 of transfer)
    if "sensory.pos_embed.weight" in params:
        pos_tbl = params["sensory.pos_embed.weight"]
        max_p = pos_tbl.shape[0]
        # Do not alias position 0 with 1024, 2048, ... .  RoPE supplies
        # position information outside this learned-table training range.
        pos_ids = jnp.clip(sens_pos, 0, max_p - 1)
        in_table = (sens_pos < max_p).astype(pos_tbl.dtype)[..., None]
        pos_enc = pos_tbl[pos_ids] * in_table
        if pos_enc.ndim == 2:
            pos_enc = pos_enc[None, :, :]
        x = x + pos_enc.astype(x.dtype)

    _mp_sens = get_mesh_axis_sizes(mesh)[1] if mesh is not None else 1
    _fuse_sens = _mp_sens <= 1
    h = rms_norm(x, params["sensory.norm_in.weight"])
    h_swiglu = swiglu(
        h,
        params["sensory.swiglu.fc_gate.weight"],
        params["sensory.swiglu.fc_val.weight"],
        params["sensory.swiglu.fc_down.weight"],
        use_swiglu=getattr(config, "use_swiglu", True),
        fuse_gv=_fuse_sens,
    )
    flux = constrain_sharding(rms_norm(x + h_swiglu, params["sensory.norm_out.weight"]), ("fsdp", None, None), mesh)

    layer_ks: List[jnp.ndarray] = []
    layer_vs: List[jnp.ndarray] = []
    run_self_attn = (L > 1) or return_layer_kv

    # Contextual Inter-Token Multi-Head Self-Attention (zero-init residual)
    if run_self_attn and "sensory.out_self.weight" in params and getattr(config, "use_sensory_self_attn", True):
        h_ctx = rms_norm(flux, params["sensory.ctx_norm.weight"])
        if _fuse_sens:
            w_qkv_s = jnp.concatenate(
                [params["sensory.q_self.weight"], params["sensory.k_self.weight"], params["sensory.v_self.weight"]],
                axis=0,
            ).T
            qkv_s = jnp.matmul(h_ctx, w_qkv_s).reshape(B, L, 3, num_heads, head_dim)
            q_s = constrain_sharding(jnp.swapaxes(qkv_s[:, :, 0], 1, 2), ("fsdp", "mp", None, None), mesh)
            k_s = constrain_sharding(jnp.swapaxes(qkv_s[:, :, 1], 1, 2), ("fsdp", "mp", None, None), mesh)
            v_s = constrain_sharding(jnp.swapaxes(qkv_s[:, :, 2], 1, 2), ("fsdp", "mp", None, None), mesh)
        else:
            q_s = jnp.matmul(h_ctx, params["sensory.q_self.weight"].T).reshape(B, L, num_heads, head_dim)
            q_s = constrain_sharding(jnp.swapaxes(q_s, 1, 2), ("fsdp", "mp", None, None), mesh)  # [B, H, L, head_dim]
            k_s = jnp.matmul(h_ctx, params["sensory.k_self.weight"].T).reshape(B, L, num_heads, head_dim)
            k_s = constrain_sharding(jnp.swapaxes(k_s, 1, 2), ("fsdp", "mp", None, None), mesh)  # [B, H, L, head_dim]
            v_s = jnp.matmul(h_ctx, params["sensory.v_self.weight"].T).reshape(B, L, num_heads, head_dim)
            v_s = constrain_sharding(jnp.swapaxes(v_s, 1, 2), ("fsdp", "mp", None, None), mesh)  # [B, H, L, head_dim]

        if config is not None and getattr(config, "use_rope", True):
            q_s = apply_rope(q_s, sens_pos, theta=config.rope_theta)
            k_s = apply_rope(k_s, sens_pos, theta=config.rope_theta)

        if return_layer_kv:
            layer_ks.append(k_s)
            layer_vs.append(v_s)

        ctx = _chunked_mha_jax(
            q_s, k_s, v_s,
            attn_mask=attn_mask,
            is_causal=is_causal,
            query_pos_offset=0,
            chunk_size=256 if use_remat else 512,
            use_remat=use_remat,
            mesh=mesh,
        )
        flux = constrain_sharding(flux + jnp.matmul(ctx, params["sensory.out_self.weight"].T), ("fsdp", None, None), mesh)
    elif return_layer_kv:
        z_kv = jnp.zeros((B, num_heads, L, head_dim), dtype=flux.dtype)
        layer_ks.append(z_kv)
        layer_vs.append(z_kv)

    # Engram N-Gram Conditional Memory: single fused TPU gather ONCE per sequence step
    # (never re-queried across thinking cycles or concentric shells -> zero 4x AllToAll overhead).
    if "engram.table.weight" in params and (config is None or getattr(config, "use_engram", True)):
        eg_toks = (
            engram_token_ids
            if engram_token_ids is not None
            else (input_tokens_or_emb if input_tokens_or_emb.dtype in (jnp.int32, jnp.int64) else None)
        )
        if eg_toks is not None:
            eg_res = compute_engram_residual_jax(
                params,
                eg_toks,
                config=config,
                prefix_tokens=prefix_tokens,
                mesh=mesh,
            )
            flux = constrain_sharding(flux + eg_res.astype(flux.dtype), ("fsdp", None, None), mesh)

    # Stacked extra sensory layers (if num_sensory_layers > 1)
    num_sens_layers = getattr(config, "num_sensory_layers", 1) if config is not None else 1
    if run_self_attn and num_sens_layers > 1:
        use_rope_extra = bool(config is not None and getattr(config, "use_rope", True))
        rope_theta_extra = config.rope_theta if config is not None else 500000.0
        use_swiglu_extra = getattr(config, "use_swiglu", True)
        for idx in range(num_sens_layers - 1):
            pfx = f"sensory_dnn.extra_layers.{idx}."
            if f"{pfx}norm1.weight" not in params:
                pfx = f"sensory.extra_layers.{idx}."
            if f"{pfx}norm1.weight" in params:
                def _extra_layer(flx, _pfx=pfx):
                    h_l = rms_norm(flx, params[f"{_pfx}norm1.weight"])
                    if _fuse_sens:
                        w_qkv_l = jnp.concatenate(
                            [params[f"{_pfx}q_proj.weight"], params[f"{_pfx}k_proj.weight"], params[f"{_pfx}v_proj.weight"]],
                            axis=0,
                        ).T
                        qkv_l = jnp.matmul(h_l, w_qkv_l).reshape(B, L, 3, num_heads, head_dim)
                        q_l = constrain_sharding(jnp.swapaxes(qkv_l[:, :, 0], 1, 2), ("fsdp", "mp", None, None), mesh)
                        k_l = constrain_sharding(jnp.swapaxes(qkv_l[:, :, 1], 1, 2), ("fsdp", "mp", None, None), mesh)
                        v_l = constrain_sharding(jnp.swapaxes(qkv_l[:, :, 2], 1, 2), ("fsdp", "mp", None, None), mesh)
                    else:
                        q_l = jnp.matmul(h_l, params[f"{_pfx}q_proj.weight"].T).reshape(B, L, num_heads, head_dim)
                        q_l = constrain_sharding(jnp.swapaxes(q_l, 1, 2), ("fsdp", "mp", None, None), mesh)
                        k_l = jnp.matmul(h_l, params[f"{_pfx}k_proj.weight"].T).reshape(B, L, num_heads, head_dim)
                        k_l = constrain_sharding(jnp.swapaxes(k_l, 1, 2), ("fsdp", "mp", None, None), mesh)
                        v_l = jnp.matmul(h_l, params[f"{_pfx}v_proj.weight"].T).reshape(B, L, num_heads, head_dim)
                        v_l = constrain_sharding(jnp.swapaxes(v_l, 1, 2), ("fsdp", "mp", None, None), mesh)

                    if use_rope_extra:
                        q_l = apply_rope(q_l, sens_pos, theta=rope_theta_extra)
                        k_l = apply_rope(k_l, sens_pos, theta=rope_theta_extra)

                    ctx_l = _chunked_mha_jax(
                        q_l, k_l, v_l,
                        attn_mask=attn_mask,
                        is_causal=is_causal,
                        query_pos_offset=0,
                        chunk_size=256 if use_remat else 512,
                        use_remat=False,
                        mesh=mesh,
                    )
                    flx = flx + jnp.matmul(ctx_l, params[f"{_pfx}out_proj.weight"].T)

                    h2 = rms_norm(flx, params[f"{_pfx}norm2.weight"])
                    h2_swiglu = swiglu(
                        h2,
                        params[f"{_pfx}swiglu.fc_gate.weight"],
                        params[f"{_pfx}swiglu.fc_val.weight"],
                        params[f"{_pfx}swiglu.fc_down.weight"],
                        use_swiglu=use_swiglu_extra,
                        fuse_gv=_fuse_sens,
                    )
                    out_flx = constrain_sharding(flx + h2_swiglu, ("fsdp", None, None), mesh)
                    if return_layer_kv:
                        return out_flx, k_l, v_l
                    return out_flx

                if return_layer_kv:
                    flux, k_l_out, v_l_out = _extra_layer(flux)
                    layer_ks.append(k_l_out)
                    layer_vs.append(v_l_out)
                else:
                    flux = jax.checkpoint(_extra_layer)(flux) if use_remat else _extra_layer(flux)
            elif return_layer_kv:
                z_kv = jnp.zeros((B, num_heads, L, head_dim), dtype=flux.dtype)
                layer_ks.append(z_kv)
                layer_vs.append(z_kv)
        flux = rms_norm(flux, params["sensory.norm_out.weight"])

    if _fuse_sens:
        w_kv_out = jnp.concatenate([params["sensory.k_proj.weight"], params["sensory.v_proj.weight"]], axis=0).T
        kv_out = jnp.matmul(flux, w_kv_out).reshape(B, L, 2, num_heads, head_dim)
        k = constrain_sharding(jnp.swapaxes(kv_out[:, :, 0], 1, 2), ("fsdp", "mp", None, None), mesh)
        v = constrain_sharding(jnp.swapaxes(kv_out[:, :, 1], 1, 2), ("fsdp", "mp", None, None), mesh)
    else:
        k = jnp.matmul(flux, params["sensory.k_proj.weight"].T).reshape(B, L, num_heads, head_dim)
        k = constrain_sharding(jnp.swapaxes(k, 1, 2), ("fsdp", "mp", None, None), mesh)  # [B, H, L, head_dim]
        v = jnp.matmul(flux, params["sensory.v_proj.weight"].T).reshape(B, L, num_heads, head_dim)
        v = constrain_sharding(jnp.swapaxes(v, 1, 2), ("fsdp", "mp", None, None), mesh)  # [B, H, L, head_dim]

    if is_2d:
        flux = flux.squeeze(1)

    if return_layer_kv:
        sens_layer_k = jnp.stack([lk.astype(flux.dtype) for lk in layer_ks], axis=0)
        sens_layer_v = jnp.stack([lv.astype(flux.dtype) for lv in layer_vs], axis=0)
        return flux, (k, v), (sens_layer_k, sens_layer_v)

    return flux, (k, v)


def _effective_sync_inward_alphas(
    params: Dict[str, jnp.ndarray],
    config: Optional[ModelConfigV5],
    dtype: Any,
) -> jnp.ndarray:
    """Clamps core.sync_inward_alpha logits above sync_inward_alpha_min before sigmoid so inward shells stay open."""
    alpha_min = float(getattr(config, "sync_inward_alpha_min", -0.5)) if config is not None else -0.5
    raw_alpha = params["core.sync_inward_alpha"].astype(jnp.float32)
    return jax.nn.sigmoid(jnp.maximum(raw_alpha, alpha_min)).astype(dtype)


def _effective_shell_gains(
    params: Dict[str, jnp.ndarray],
    config: Optional[ModelConfigV5],
    dtype: Any,
) -> jnp.ndarray:
    """Clamps core.shell_gains above shell_gain_min so dormant middle shells immediately receive active compute."""
    gain_min = float(getattr(config, "shell_gain_min", 0.20)) if config is not None else 0.20
    return jnp.maximum(params["core.shell_gains"].astype(jnp.float32), gain_min).astype(dtype)


def _unit_rms_norm(x: jnp.ndarray, eps: float = 1e-6) -> jnp.ndarray:
    """Parameter-free float32 unit-RMS normalization for scale-invariant branch balancing."""
    x_f32 = x.astype(jnp.float32)
    inv_rms = jax.lax.rsqrt(jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True) + eps)
    return (x_f32 * inv_rms).astype(x.dtype)


def _softcap_shortcut_logits(
    logits_f32: jnp.ndarray,
    config: Optional[ModelConfigV5],
) -> jnp.ndarray:
    """Smooth Gemma-2 tanh soft-capping on shortcut router logits (bounded with non-zero gradient everywhere)."""
    cap = float(getattr(config, "shortcut_logit_softcap", 4.0)) if config is not None else 4.0
    if cap <= 0.0:
        return logits_f32
    return cap * jnp.tanh(logits_f32 / cap)


def _route_dynamic_mot_simplex(
    raw_logits_f32: jnp.ndarray,
    config: Optional[ModelConfigV5],
    dropout_key: Optional[jax.Array],
    is_low_rank: bool = False,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, int]:
    """Routes per-token dynamic MoT on the exact probability simplex (sum(tok_gates) == 1.0).

    Uses smooth tanh logit soft-capping, logit-space tract dropout (no variance spikes), and
    renormalized Top-k softmax so total shortcut conductance is invariant to k_tok and T and
    matches the Switch-style load-balancing softmax distribution identically.
    """
    t_total = int(raw_logits_f32.shape[-1])
    soft_logits = _softcap_shortcut_logits(raw_logits_f32, config)
    route_logits = soft_logits
    if dropout_key is not None and config is not None:
        drop_p = float(getattr(config, "shortcut_dropout_rate", 0.0))
        if 0.0 < drop_p < 1.0 and t_total > 1:
            keep_p = 1.0 - drop_p
            mask_shape = (1,) * max(0, soft_logits.ndim - 1) + (t_total,)
            keep_mask = jax.random.bernoulli(dropout_key, p=keep_p, shape=mask_shape)
            any_kept = jnp.any(keep_mask, axis=-1, keepdims=True)
            keep_mask = jnp.where(any_kept, keep_mask, jnp.ones_like(keep_mask))
            route_logits = jnp.where(keep_mask, soft_logits, -1e4)
    if config is not None and getattr(config, "use_sparse_mot", False):
        k_tok, m_blk = _resolve_mot_top_k(t_total, config, is_low_rank=is_low_rank)
        if k_tok < t_total:
            _, topk_idx = lax.top_k(route_logits, k_tok)
            tok_mask = jnp.sum(jax.nn.one_hot(topk_idx, t_total, dtype=jnp.float32), axis=-2)
            masked_logits = jnp.where(tok_mask > 0.0, route_logits, -1e9)
            tok_gates = jax.nn.softmax(masked_logits, axis=-1) * tok_mask
        else:
            tok_mask = jnp.ones_like(soft_logits)
            tok_gates = jax.nn.softmax(route_logits, axis=-1)
    else:
        m_blk = t_total
        tok_mask = jnp.ones_like(soft_logits)
        tok_gates = jax.nn.softmax(route_logits, axis=-1)
    return tok_gates, tok_mask, soft_logits, m_blk


def _compute_fast_exit_gate(
    h_top: jnp.ndarray,
    params: Dict[str, jnp.ndarray],
    config: Optional[ModelConfigV5],
    dropout_key: Optional[jax.Array] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Computes per-token conditional easy-token activation probability p_easy in (0, 1) from outer Shell K-1.

    Easy tokens drive p_easy -> 1 (activating the 1-shell fast-output reflex axon and attenuating deep cortical
    axonal links); hard tokens keep p_easy -> 0 (forcing full K-shell cascade + full bounded-span cortical tracts).
    During training (dropout_key is not None), randomly zeroes p_easy on a small fraction of tokens without
    rescaling above 1.0 so deep middle shells remain calibrated on all token types.
    """
    d_dim = float(h_top.shape[-1])
    w_gate = params["core.shortcut_fast_gate.weight"].astype(h_top.dtype)
    b_gate = params["core.shortcut_fast_gate.bias"].astype(jnp.float32)
    raw_logit = (jnp.einsum("...d,d->...", h_top, w_gate, preferred_element_type=jnp.float32) / math.sqrt(d_dim)) + b_gate[0]
    logit = _softcap_shortcut_logits(raw_logit, config)
    p_easy = jax.nn.sigmoid(logit)
    if dropout_key is not None and config is not None:
        drop_p = min(0.25, max(0.0, float(getattr(config, "shortcut_dropout_rate", 0.15))))
        if 0.0 < drop_p < 1.0:
            keep = jax.random.bernoulli(dropout_key, p=(1.0 - drop_p), shape=p_easy.shape).astype(jnp.float32)
            p_easy = p_easy * keep
    return p_easy, logit


def _apply_fast_exit_axon(
    s_top_out: jnp.ndarray,
    h_top: jnp.ndarray,
    params: Dict[str, jnp.ndarray],
) -> jnp.ndarray:
    """Low-rank 1-shell fast-output reflex axon projecting outer mantle state directly into readout space."""
    w_down = params["core.shortcut_fast_down"]
    w_up = params["core.shortcut_fast_up"]
    delta = jnp.matmul(jnp.matmul(h_top, w_down), w_up)
    return (s_top_out + delta).astype(s_top_out.dtype)


def _project_shell_pool(
    sp_pre: jnp.ndarray,
    w_shell_t: jnp.ndarray,
    w_shell_scaled: jnp.ndarray,
    shell_scale_dt: jnp.ndarray,
    use_balanced: bool,
) -> jnp.ndarray:
    """Projects multi-shell pool into motor space, optionally RMS-balanced to match core & resonance variance."""
    if use_balanced:
        return (_unit_rms_norm(jnp.matmul(sp_pre, w_shell_t)) * shell_scale_dt).astype(sp_pre.dtype)
    return jnp.matmul(sp_pre, w_shell_scaled)


def _effective_shortcut_mix_scale(
    params: Dict[str, jnp.ndarray],
    config: Optional[ModelConfigV5],
    dtype: Any,
) -> jnp.ndarray:
    """Smoothly bounds core.shortcut_mix_scale below shortcut_mix_max via tanh ceiling (non-zero gradient everywhere)."""
    mix_max = max(0.01, float(getattr(config, "shortcut_mix_max", 0.20)) if config is not None else 0.20)
    raw_s = jnp.maximum(
        params.get("core.shortcut_mix_scale", jnp.array(0.05, dtype=jnp.float32)).astype(jnp.float32),
        0.005,
    )
    return (mix_max * jnp.tanh(raw_s / mix_max)).astype(dtype)


def _effective_shortcut_gate(
    params: Dict[str, jnp.ndarray],
    config: Optional[ModelConfigV5],
) -> jnp.ndarray:
    """Clips static core.shortcut_gate logits into [shortcut_gate_min, shortcut_gate_max] so tracts stay unsaturated."""
    g_min = float(getattr(config, "shortcut_gate_min", -2.5)) if config is not None else -2.5
    g_max = float(getattr(config, "shortcut_gate_max", 2.0)) if config is not None else 2.0
    return jnp.clip(params["core.shortcut_gate"].astype(jnp.float32), g_min, max(g_min + 0.1, g_max))


def _cap_shortcut_conductances(
    gates_f32: jnp.ndarray,
    config: Optional[ModelConfigV5],
) -> jnp.ndarray:
    """Caps total active shortcut conductance per token along axis -1 at shortcut_flux_cap (exact pass-through below cap)."""
    flux_cap = float(getattr(config, "shortcut_flux_cap", 4.0)) if config is not None else 4.0
    if flux_cap <= 0.0:
        return gates_f32
    total = jnp.sum(gates_f32, axis=-1, keepdims=True)
    scale = jnp.minimum(1.0, flux_cap / jnp.maximum(total, 1e-6))
    return gates_f32 * scale


def _apply_shortcut_tract_dropout(
    cond_f32: jnp.ndarray,
    config: Optional[ModelConfigV5],
    dropout_key: Optional[jax.Array],
) -> jnp.ndarray:
    """Applies per-tract inverted Bernoulli dropout along axis -1 during training so dominant shortcuts cannot bypass middle shells."""
    if dropout_key is None or config is None:
        return cond_f32
    drop_p = float(getattr(config, "shortcut_dropout_rate", 0.0))
    if drop_p <= 0.0 or drop_p >= 1.0:
        return cond_f32
    keep_p = 1.0 - drop_p
    mask_shape = (1,) * max(0, cond_f32.ndim - 1) + (cond_f32.shape[-1],)
    keep_mask = jax.random.bernoulli(dropout_key, p=keep_p, shape=mask_shape).astype(jnp.float32)
    return cond_f32 * (keep_mask / keep_p)


def _resolve_mot_top_k(
    num_tracts: int,
    config: Optional[ModelConfigV5],
    is_low_rank: bool = False,
) -> Tuple[int, int]:
    """Resolves (k_tok, m_blk) for input-conditioned dynamic MoT."""
    t_total = max(1, int(num_tracts))
    top_k_cfg = int(getattr(config, "top_k_tracts", 16) or 16) if config is not None else 16
    tok_cfg = int(getattr(config, "mot_token_top_k", 0) or 0) if config is not None else 0
    if tok_cfg > 0:
        k_tok = min(t_total, tok_cfg)
    else:
        k_tok = min(t_total, max(1, min(top_k_cfg, max(4, top_k_cfg // 2))))
    blk_cfg = int(getattr(config, "mot_block_top_k", 0) or 0) if config is not None else 0
    if blk_cfg > 0:
        m_blk = min(t_total, max(k_tok, blk_cfg))
    elif is_low_rank:
        # Low-rank D/8 tracts are 4x cheaper than full-rank: run all T<=64 densely, or >=64 candidates for T>=128
        m_blk = t_total if t_total <= 64 else min(t_total, max(top_k_cfg * 2, 64))
    else:
        m_blk = min(t_total, max(k_tok, top_k_cfg, int(round(top_k_cfg * 1.5))))
    return k_tok, m_blk


def _compute_mot_balance_loss(
    logits_f32: jnp.ndarray,
    tok_mask_f32: jnp.ndarray,
    config: Optional[ModelConfigV5],
) -> jnp.ndarray:
    """Switch-style load-balancing regularizer T * sum(stop_grad(f_m) * P_m) - 1 over all T tracts."""
    if config is None:
        return jnp.array(0.0, dtype=jnp.float32)
    w = float(getattr(config, "mot_balance_loss_weight", 0.0))
    t_tracts = int(logits_f32.shape[-1])
    if w <= 0.0 or t_tracts < 2:
        return jnp.array(0.0, dtype=jnp.float32)
    probs = jax.nn.softmax(logits_f32, axis=-1)
    reduce_axes = tuple(range(logits_f32.ndim - 1))
    p_mean = jnp.mean(probs, axis=reduce_axes)
    tok_frac = tok_mask_f32 / jnp.maximum(jnp.sum(tok_mask_f32, axis=-1, keepdims=True), 1.0)
    f_mean = lax.stop_gradient(jnp.mean(tok_frac, axis=reduce_axes))
    load_bal = jnp.maximum(float(t_tracts) * jnp.sum(f_mean * p_mean) - 1.0, 0.0)
    return jnp.asarray(w, dtype=jnp.float32) * load_bal


def _contract_shortcut_tracts(
    src_acts: jnp.ndarray,
    params: Dict[str, jnp.ndarray],
    tract_idx: Optional[jnp.ndarray] = None,
    token_major: bool = False,
) -> jnp.ndarray:
    """Contracts shortcut tracts using either low-rank [T,D,r]+[T,r,D] or canonical full-rank [T,D,D] weights.
    When `token_major=True`, expects `src_acts` of shape `[M, N_tok, D]` and lowers directly to M batched
    contiguous `[N_tok, D] @ [D, E]` MXU matmuls with zero 4D HBM transposes."""
    if "core.shortcut_down" in params and "core.shortcut_up" in params:
        w_down = params["core.shortcut_down"] if tract_idx is None else params["core.shortcut_down"][tract_idx]
        w_up = params["core.shortcut_up"] if tract_idx is None else params["core.shortcut_up"][tract_idx]
        if token_major:
            return jnp.matmul(jnp.matmul(src_acts, w_down), w_up)
        if src_acts.ndim == 4:
            mid = jnp.einsum("bmtd,mdr->bmtr", src_acts, w_down)
            return jnp.einsum("bmtr,mrd->bmtd", mid, w_up)
        mid = jnp.einsum("btd,tdr->btr", src_acts, w_down)
        return jnp.einsum("btr,trd->btd", mid, w_up)
    w_full = params["core.shortcut_weight"] if tract_idx is None else params["core.shortcut_weight"][tract_idx]
    if token_major:
        return jnp.matmul(src_acts, w_full)
    if src_acts.ndim == 4:
        return jnp.einsum("bmtd,mde->bmte", src_acts, w_full)
    return jnp.einsum("btd,tde->bte", src_acts, w_full)


def _compute_shell_balance_loss(
    params: Dict[str, jnp.ndarray],
    config: Optional[ModelConfigV5],
) -> jnp.ndarray:
    """Normalized reverse-KL anti-starvation regularizer on motor.shell_score (0 when uniform, >0 when shells starve)."""
    if config is None:
        return jnp.array(0.0, dtype=jnp.float32)
    w = float(getattr(config, "shell_balance_loss_weight", 0.0))
    if w <= 0.0 or "motor.shell_score" not in params:
        return jnp.array(0.0, dtype=jnp.float32)
    scores = params["motor.shell_score"].astype(jnp.float32)
    k_shells = int(scores.shape[0])
    if k_shells < 2:
        return jnp.array(0.0, dtype=jnp.float32)
    log_probs = jax.nn.log_softmax(scores, axis=0)
    log_k = math.log(float(k_shells))
    rev_kl = jnp.maximum(-jnp.mean(log_probs) - log_k, 0.0) / max(log_k, 1e-6)
    return jnp.asarray(w, dtype=jnp.float32) * rev_kl


def _apply_shortcut_tracts(
    state_radial: jnp.ndarray,
    h_rad: jnp.ndarray,
    params: Dict[str, jnp.ndarray],
    src_idx: jnp.ndarray,
    dst_idx: jnp.ndarray,
    s_mix: jnp.ndarray,
    st_dtype: Any,
    config: Optional[ModelConfigV5],
    shortcut_dropout_key: Optional[jax.Array] = None,
    cond_scale: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    """Applies small-world shortcut tracts with optional source-shell input-conditioned dynamic MoT & low-rank support."""
    t_total = int(params["core.shortcut_gate"].shape[0])
    is_low_rank = ("core.shortcut_down" in params) and ("core.shortcut_up" in params)
    use_dyn_mot = (
        config is not None
        and getattr(config, "use_dynamic_mot", False)
        and ("core.shortcut_router.weight" in params)
    )
    if use_dyn_mot:
        B = h_rad.shape[0]
        D = h_rad.shape[-1]
        router_w_dt = params["core.shortcut_router.weight"].astype(st_dtype)  # [T, D]
        h_src_all = h_rad[:, src_idx, :]  # [B, T, D]
        dyn_logits = jnp.einsum("btd,td->bt", h_src_all.astype(st_dtype), router_w_dt, preferred_element_type=jnp.float32) / math.sqrt(float(D))
        raw_logits_bt = params["core.shortcut_gate"].astype(jnp.float32)[None, :] + dyn_logits  # [B, T]
        tok_gates, _, _, m_blk = _route_dynamic_mot_simplex(
            raw_logits_bt, config, shortcut_dropout_key, is_low_rank=is_low_rank
        )
        if cond_scale is not None:
            tok_gates = tok_gates * cond_scale.astype(jnp.float32)[:, None]
        if getattr(config, "use_sparse_mot", False):
            k_tok, _ = _resolve_mot_top_k(t_total, config, is_low_rank=is_low_rank)
            m_sel = k_tok if B == 1 else m_blk
            if m_sel < t_total:
                _, sel_idx = lax.top_k(jnp.sum(tok_gates, axis=0), m_sel)
                sel_src = src_idx[sel_idx]
                sel_dst = dst_idx[sel_idx]
                src_acts = h_rad[:, sel_src, :]
                sel_gates = tok_gates[:, sel_idx].astype(st_dtype)
                shortcut_flux = _contract_shortcut_tracts(src_acts, params, sel_idx) * sel_gates[:, :, None]
                return state_radial.at[:, sel_dst, :].add(s_mix * shortcut_flux).astype(st_dtype)
        shortcut_flux = _contract_shortcut_tracts(h_src_all, params, None) * tok_gates.astype(st_dtype)[:, :, None]
        return state_radial.at[:, dst_idx, :].add(s_mix * shortcut_flux).astype(st_dtype)

    cond_f32 = _apply_shortcut_tract_dropout(
        jax.nn.sigmoid(_effective_shortcut_gate(params, config)),
        config,
        shortcut_dropout_key,
    )
    if config is not None and getattr(config, "use_sparse_mot", False):
        k_val = min(int(getattr(config, "top_k_tracts", 8)), cond_f32.shape[0])
        if k_val < cond_f32.shape[0]:
            top_cond_f32, top_idx = lax.top_k(cond_f32, k_val)
            top_cond = _cap_shortcut_conductances(top_cond_f32, config).astype(st_dtype)
            sel_src = src_idx[top_idx]
            sel_dst = dst_idx[top_idx]
            src_acts = h_rad[:, sel_src, :]
            shortcut_flux = _contract_shortcut_tracts(src_acts, params, top_idx) * top_cond[None, :, None]
            if cond_scale is not None:
                shortcut_flux = shortcut_flux * cond_scale.astype(st_dtype)[:, None, None]
            return state_radial.at[:, sel_dst, :].add(s_mix * shortcut_flux).astype(st_dtype)
    conductances = _cap_shortcut_conductances(cond_f32, config).astype(st_dtype)
    src_acts = h_rad[:, src_idx, :]
    shortcut_flux = _contract_shortcut_tracts(src_acts, params, None) * conductances[None, :, None]
    if cond_scale is not None:
        shortcut_flux = shortcut_flux * cond_scale.astype(st_dtype)[:, None, None]
    return state_radial.at[:, dst_idx, :].add(s_mix * shortcut_flux).astype(st_dtype)


def deliberate_step(
    params: Dict[str, jnp.ndarray],
    state: jnp.ndarray,
    buffers: Tuple[jnp.ndarray, jnp.ndarray],
    config: Optional[ModelConfigV5] = None,
    mesh: Optional[Any] = None,
    use_remat: bool = False,
    shortcut_dropout_key: Optional[jax.Array] = None,
    allow_fast_exit_skip: bool = False,
) -> jnp.ndarray:
    """Executes a single subconscious deliberation step across all concentric laminae with fused 3D tensor contractions."""
    state = constrain_sharding(state, ("fsdp", None, None), mesh)
    B, K, D = state.shape
    src_idx, dst_idx = buffers
    st_dtype = state.dtype

    if getattr(config, "use_sync_inward_cascade", False) and ("core.sync_inward_alpha" in params) and K >= 2:
        # Full K-1 -> 0 inward cascade within a single thinking cycle, followed by axonal shortcut links:
        # M_k(x) = alpha_k * [beta_k * x + (1 - beta_k) * Phi_k(RMSNorm(x))]
        # Executed via lax.scan (+ jax.checkpoint when use_remat=True) so XLA compiles 1 shell body
        # instead of unrolling K-1 copies and streams FSDP parameter slices 1 shell at a time.
        alphas = _effective_sync_inward_alphas(params, config, st_dtype)
        betas = jax.nn.sigmoid(params["core.sync_inward_beta"]).astype(st_dtype)
        s_mix = _effective_shortcut_mix_scale(params, config, st_dtype)
        use_swiglu = bool(getattr(config, "use_swiglu", True))
        use_convex_inward = bool(getattr(config, "use_convex_inward_cascade", False))

        sync_inward_norm_w = params["core.sync_inward_norm.weight"]
        phi_w_gate = params["core.sync_inward_phi.w_gate"]
        phi_w_val = params["core.sync_inward_phi.w_val"]
        phi_w_down = params["core.sync_inward_phi.w_down"]
        intra_norms_w = params["core.intra_norms.weight"]
        intra_w_gate = params["core.intra_swiglu.w_gate"]
        intra_w_val = params["core.intra_swiglu.w_val"]
        intra_w_down = params["core.intra_swiglu.w_down"]
        shell_gains = _effective_shell_gains(params, config, st_dtype)
        _mp_ds = get_mesh_axis_sizes(mesh)[1] if mesh is not None else 1
        _fuse_ds_gv = (_mp_ds <= 1) and use_swiglu
        phi_gv_ds = jnp.concatenate([phi_w_gate, phi_w_val], axis=-1) if _fuse_ds_gv else phi_w_gate
        intra_gv_ds = jnp.concatenate([intra_w_gate, intra_w_val], axis=-1) if _fuse_ds_gv else intra_w_gate

        s_top = state[:, K - 1, :]
        s_top_f32 = s_top.astype(jnp.float32)
        v_top = jnp.mean(jnp.square(s_top_f32), axis=-1, keepdims=True)
        h_top = (s_top_f32 * jax.lax.rsqrt(v_top + 1e-6) * intra_norms_w[K - 1][None, :].astype(jnp.float32)).astype(st_dtype)
        if _fuse_ds_gv:
            g_top_raw, val_top = jnp.split(jnp.matmul(h_top, intra_gv_ds[K - 1]), 2, axis=-1)
            down_top = jnp.matmul(jax.nn.silu(g_top_raw) * val_top, intra_w_down[K - 1])
        else:
            g_top = jax.nn.silu(jnp.matmul(h_top, intra_w_gate[K - 1]))
            down_top = jnp.matmul(g_top * jnp.matmul(h_top, intra_w_val[K - 1]), intra_w_down[K - 1]) if use_swiglu else jnp.matmul(g_top, intra_w_down[K - 1])
        s_top_out = constrain_sharding(s_top + down_top * shell_gains[K - 1], ("fsdp", None), mesh)

        def _cascade_shell_step(x_kp1, xs):
            s_k_in, a_k, b_k, phi_g_k, phi_v_k, phi_d_k, intra_n_k, intra_g_k, intra_v_k, intra_d_k, gain_k = xs
            x_kp1 = constrain_sharding(x_kp1, ("fsdp", None), mesh)
            s_k_in = constrain_sharding(s_k_in, ("fsdp", None), mesh)
            normed_kp1 = rms_norm(x_kp1, sync_inward_norm_w)
            if _fuse_ds_gv:
                pg_raw, phi_v = jnp.split(jnp.matmul(normed_kp1, phi_g_k), 2, axis=-1)
                phi_k = jnp.matmul(jax.nn.silu(pg_raw) * phi_v, phi_d_k)
            else:
                phi_g = constrain_sharding(jax.nn.silu(jnp.matmul(normed_kp1, phi_g_k)), ("fsdp", "mp"), mesh)
                phi_v = constrain_sharding(jnp.matmul(normed_kp1, phi_v_k), ("fsdp", "mp"), mesh)
                phi_k = jnp.matmul(phi_g * phi_v, phi_d_k)
            msg_k = a_k * (b_k * x_kp1 + (1.0 - b_k) * phi_k)
            s_k = ((1.0 - a_k) * s_k_in + msg_k) if use_convex_inward else (s_k_in + msg_k)

            s_f32 = s_k.astype(jnp.float32)
            v_k = jnp.mean(jnp.square(s_f32), axis=-1, keepdims=True)
            h_k = (s_f32 * jax.lax.rsqrt(v_k + 1e-6) * intra_n_k[None, :].astype(jnp.float32)).astype(st_dtype)
            if _fuse_ds_gv:
                gk_raw, val_k = jnp.split(jnp.matmul(h_k, intra_g_k), 2, axis=-1)
                down_k = jnp.matmul(jax.nn.silu(gk_raw) * val_k, intra_d_k)
            else:
                g_k = constrain_sharding(jax.nn.silu(jnp.matmul(h_k, intra_g_k)), ("fsdp", "mp"), mesh)
                down_k = jnp.matmul(g_k * constrain_sharding(jnp.matmul(h_k, intra_v_k), ("fsdp", "mp"), mesh), intra_d_k) if use_swiglu else jnp.matmul(g_k, intra_d_k)
            s_k_out = constrain_sharding(s_k + down_k * gain_k, ("fsdp", None), mesh)
            return s_k_out, s_k_out

        cascade_body = jax.checkpoint(_cascade_shell_step) if use_remat else _cascade_shell_step
        s_in_rev = jnp.swapaxes(state[:, :-1, :], 0, 1)[::-1]  # [K - 1, B, D]
        cascade_xs = (
            s_in_rev, alphas[::-1], betas[::-1], phi_gv_ds[::-1], phi_w_val[::-1], phi_w_down[::-1],
            intra_norms_w[:-1][::-1], intra_gv_ds[:-1][::-1], intra_w_val[:-1][::-1], intra_w_down[:-1][::-1], shell_gains[:-1][::-1],
        )
        use_fast_exit = (
            bool(getattr(config, "use_shortcut_fast_exit", False))
            and ("core.shortcut_fast_gate.weight" in params)
            and ("core.shortcut_fast_down" in params)
            and ("core.shortcut_fast_up" in params)
        )
        if use_fast_exit:
            h_top = rms_norm(s_top_out, params["core.radial_norm.weight"])
            fast_drop_key = jax.random.fold_in(shortcut_dropout_key, 777) if shortcut_dropout_key is not None else None
            p_easy_eff, _ = _compute_fast_exit_gate(h_top, params, config, dropout_key=fast_drop_key)
            fast_vec = _apply_fast_exit_axon(s_top_out, h_top, params)

            def _deep_cascade_and_blend(_):
                _, updated_rev = lax.scan(cascade_body, s_top_out, cascade_xs)
                updated_inner = jnp.swapaxes(updated_rev[::-1], 0, 1)  # [B, K - 1, D]
                work = constrain_sharding(
                    jnp.concatenate([updated_inner, s_top_out[:, None, :]], axis=1),
                    ("fsdp", None, None),
                    mesh,
                )
                h_rad = rms_norm(work, params["core.radial_norm.weight"])
                work_tracts = _apply_shortcut_tracts(
                    work,
                    h_rad,
                    params,
                    src_idx,
                    dst_idx,
                    s_mix,
                    st_dtype,
                    config,
                    shortcut_dropout_key=shortcut_dropout_key,
                    cond_scale=(1.0 - p_easy_eff),
                )
                p_b11 = p_easy_eff[:, None, None].astype(st_dtype)
                blended = ((1.0 - p_b11) * work_tracts + p_b11 * fast_vec[:, None, :]).astype(st_dtype)
                return constrain_sharding(blended, ("fsdp", None, None), mesh)

            def _fast_exit_skip(_):
                # True 1-shell fast output on easy tokens: bypasses all K-1 deep cascade shells & all T cortical tracts.
                fast_state = jnp.broadcast_to(fast_vec[:, None, :], (B, K, D)).astype(st_dtype)
                return constrain_sharding(fast_state, ("fsdp", None, None), mesh)

            fast_thresh = float(getattr(config, "shortcut_fast_exit_threshold", 0.75)) if config is not None else 0.75
            if allow_fast_exit_skip and (shortcut_dropout_key is None) and (fast_thresh > 0.0):
                return lax.cond(
                    jnp.all(p_easy_eff >= fast_thresh),
                    _fast_exit_skip,
                    _deep_cascade_and_blend,
                    operand=None,
                )
            return _deep_cascade_and_blend(None)

        _, updated_rev = lax.scan(cascade_body, s_top_out, cascade_xs)
        updated_inner = jnp.swapaxes(updated_rev[::-1], 0, 1)  # [B, K - 1, D]
        work = constrain_sharding(
            jnp.concatenate([updated_inner, s_top_out[:, None, :]], axis=1),
            ("fsdp", None, None),
            mesh,
        )

        h_rad = rms_norm(work, params["core.radial_norm.weight"])
        return _apply_shortcut_tracts(work, h_rad, params, src_idx, dst_idx, s_mix, st_dtype, config, shortcut_dropout_key=shortcut_dropout_key)

    if getattr(config, "use_sequential_cascade", False):
        # Sequential K-1 -> 0 Transformer-like shell cascade: each shell feeds directly into the next inward shell
        # in the same pass so all K shells receive direct O(1) gradient, followed by vectorized outward/shortcut flux.
        K = state.shape[1]
        r_mix = jnp.clip(params.get("core.radial_mix_scale", jnp.array(0.1, dtype=jnp.float32)), 0.01, 1.0).astype(st_dtype)
        s_mix = _effective_shortcut_mix_scale(params, config, st_dtype)
        seq_shell_gains = _effective_shell_gains(params, config, st_dtype)
        w_up_out = params.get("core.radial_up_out.weight", params["core.radial_up.weight"])
        use_laminar = getattr(config, "use_laminar_transport", True) and ("core.laminar_in_gate" in params)
        if use_laminar:
            tau_in_all = 2.0 * jax.nn.sigmoid(params["core.laminar_in_gate"]).astype(st_dtype) * r_mix
            tau_out_all = 2.0 * jax.nn.sigmoid(params["core.laminar_out_gate"]).astype(st_dtype) * r_mix

        work = state
        for k in range(K - 1, -1, -1):
            s_k = work[:, k, :]
            if k < K - 1:
                h_prev = rms_norm(work[:, k + 1, :], params["core.radial_norm.weight"])
                rad_in = jnp.matmul(h_prev, params["core.radial_in_proj.weight"].T)
                in_flux = jnp.matmul(rad_in, params["core.w_radial_in"][k])
                in_up = jnp.matmul(in_flux, params["core.radial_up.weight"].T)
                t_in = tau_in_all[k] if use_laminar else r_mix
                s_k = s_k + (0.7071 * work[:, k + 1, :]) + (t_in * in_up)

            s_f32 = s_k.astype(jnp.float32)
            v_k = jnp.mean(jnp.square(s_f32), axis=-1, keepdims=True)
            h_k = (s_f32 * jax.lax.rsqrt(v_k + 1e-6) * params["core.intra_norms.weight"][k][None, :].astype(jnp.float32)).astype(st_dtype)
            g_k = jax.nn.silu(jnp.matmul(h_k, params["core.intra_swiglu.w_gate"][k]))
            if getattr(config, "use_swiglu", True):
                val_k = jnp.matmul(h_k, params["core.intra_swiglu.w_val"][k])
                down_k = jnp.matmul(g_k * val_k, params["core.intra_swiglu.w_down"][k])
            else:
                down_k = jnp.matmul(g_k, params["core.intra_swiglu.w_down"][k])
            s_k_out = s_k + down_k * seq_shell_gains[k]
            work = work.at[:, k, :].set(s_k_out)

        h_rad = rms_norm(work, params["core.radial_norm.weight"])
        rad_out = jnp.matmul(h_rad[:, :-1, :], params["core.radial_out_proj.weight"].T)
        out_flux = jnp.einsum("bkd,kde->bke", rad_out, params["core.w_radial_out"])
        out_up = jnp.matmul(out_flux, w_up_out.T)
        if use_laminar:
            state_radial = work.at[:, 1:, :].add(tau_out_all[None, :, None] * out_up)
        else:
            state_radial = work.at[:, 1:, :].add(r_mix * out_up)

        return _apply_shortcut_tracts(
            state_radial, h_rad, params, src_idx, dst_idx, s_mix, st_dtype, config, shortcut_dropout_key=shortcut_dropout_key
        )

    # 1. Batched Intra-shell Pre-Norm across all K shells simultaneously (float32 accumulation)
    state_f32 = state.astype(jnp.float32)
    var = jnp.mean(jnp.square(state_f32), axis=-1, keepdims=True)
    h = (state_f32 * jax.lax.rsqrt(var + 1e-6) * params["core.intra_norms.weight"][None, :, :].astype(jnp.float32)).astype(st_dtype)

    # 2. Batched 3D SwiGLU: Single systolic tensor contraction across all K shells in parallel
    gate = constrain_sharding(
        jax.nn.silu(jnp.einsum("bkd,kde->bke", h, params["core.intra_swiglu.w_gate"])),
        ("fsdp", None, "mp"),
        mesh,
    )
    if getattr(config, "use_swiglu", True):
        val = constrain_sharding(
            jnp.einsum("bkd,kde->bke", h, params["core.intra_swiglu.w_val"]),
            ("fsdp", None, "mp"),
            mesh,
        )
        down = jnp.einsum("bke,ked->bkd", gate * val, params["core.intra_swiglu.w_down"])
    else:
        down = jnp.einsum("bke,ked->bkd", gate, params["core.intra_swiglu.w_down"])
    eff_gains = _effective_shell_gains(params, config, st_dtype)
    state_intra = constrain_sharding(
        state + down * eff_gains[None, :, None],
        ("fsdp", None, None),
        mesh,
    )

    # 3. Pre-Norm before radial convection & shortcuts (eliminates global RMSNorm shell collapse)
    h_rad = rms_norm(state_intra, params["core.radial_norm.weight"])

    # Learnable radial and shortcut mixing scales (initialized to 0.1 and 0.05)
    r_mix = jnp.clip(params.get("core.radial_mix_scale", jnp.array(0.1, dtype=jnp.float32)), 0.01, 1.0).astype(st_dtype)
    s_mix = _effective_shortcut_mix_scale(params, config, st_dtype)
    w_up_out = params.get("core.radial_up_out.weight", params["core.radial_up.weight"])

    # Inter-shell bi-directional radial wave propagation with decoupled inward/outward projections
    rad_in = jnp.matmul(h_rad[:, 1:, :], params["core.radial_in_proj.weight"].T)
    in_flux = jnp.einsum("bkd,kde->bke", rad_in, params["core.w_radial_in"])
    in_up = jnp.matmul(in_flux, params["core.radial_up.weight"].T)

    rad_out = jnp.matmul(h_rad[:, :-1, :], params["core.radial_out_proj.weight"].T)
    out_flux = jnp.einsum("bkd,kde->bke", rad_out, params["core.w_radial_out"])
    out_up = jnp.matmul(out_flux, w_up_out.T)

    if getattr(config, "use_laminar_transport", True) and "core.laminar_in_gate" in params:
        tau_in = 2.0 * jax.nn.sigmoid(params["core.laminar_in_gate"])[None, :, None].astype(st_dtype) * r_mix
        tau_out = 2.0 * jax.nn.sigmoid(params["core.laminar_out_gate"])[None, :, None].astype(st_dtype) * r_mix
        state_radial = state_intra.at[:, :-1, :].add(tau_in * in_up)
        state_radial = state_radial.at[:, 1:, :].add(tau_out * out_up)
    else:
        state_radial = state_intra.at[:, :-1, :].add(r_mix * in_up)
        state_radial = state_radial.at[:, 1:, :].add(r_mix * out_up)

    # 4. Small-world hierarchical axonal shortcut tracts in 1 vectorized step
    return _apply_shortcut_tracts(
        state_radial, h_rad, params, src_idx, dst_idx, s_mix, st_dtype, config, shortcut_dropout_key=shortcut_dropout_key
    )


def _per_token_delib_cycles_jax(
    params: Dict[str, jnp.ndarray],
    state: jnp.ndarray,
    buffers: Tuple[jnp.ndarray, jnp.ndarray],
    config: Optional[ModelConfigV5] = None,
    mesh: Optional[Any] = None,
    use_remat: bool = False,
    shortcut_dropout_key: Optional[jax.Array] = None,
    allow_fast_exit_skip: bool = False,
    is_training: bool = False,
) -> jnp.ndarray:
    """Executes `thinking_cycles` recurrent deliberate_step passes per token, sharing the exact
    thinking-cycle controls (`thinking_bptt_cycles`, `use_contractive_deliberation` /
    `contractive_delib_decay`, `preserve_shell_norm_clamp`, `use_adaptive_thinking` /
    `use_confidence_thinking`, `thinking_halt_threshold`, `min_thinking_cycles`).

    When `thinking_cycles <= 1`, dispatches straight to `deliberate_step` with zero overhead.
    """
    n_cycles = max(1, int(getattr(config, "thinking_cycles", 1))) if config is not None else 1
    if n_cycles <= 1:
        return deliberate_step(
            params,
            state,
            buffers,
            config=config,
            mesh=mesh,
            use_remat=use_remat,
            shortcut_dropout_key=shortcut_dropout_key,
            allow_fast_exit_skip=allow_fast_exit_skip,
        )

    st_dtype = state.dtype
    use_sync_cascade = bool(getattr(config, "use_sync_inward_cascade", False)) if config is not None else False
    use_contract = (not use_sync_cascade) and (bool(getattr(config, "use_contractive_deliberation", True)) if config is not None else False)
    delib_decay = float(getattr(config, "contractive_delib_decay", 0.75)) if config is not None else 0.75
    norm_clamp = bool(getattr(config, "preserve_shell_norm_clamp", True)) if (config is not None and use_contract) else False
    target_scale = (
        jnp.sqrt(jnp.sum(jnp.square(state.astype(jnp.float32)), axis=-1, keepdims=True) + 1e-8).astype(st_dtype)
        if norm_clamp
        else None
    )
    raw_bptt = int(getattr(config, "thinking_bptt_cycles", 0))
    bptt_cutoff = (n_cycles - raw_bptt) if (is_training and 0 < raw_bptt < n_cycles) else 0

    def _step_once(curr_s: jnp.ndarray, step_idx: jnp.ndarray) -> jnp.ndarray:
        step_drop_key = jax.random.fold_in(shortcut_dropout_key, step_idx) if shortcut_dropout_key is not None else None
        raw_next = deliberate_step(
            params,
            curr_s,
            buffers,
            config=config,
            mesh=mesh,
            use_remat=False,
            shortcut_dropout_key=step_drop_key,
            allow_fast_exit_skip=allow_fast_exit_skip,
        )
        if use_contract:
            alpha = (delib_decay ** step_idx).astype(st_dtype)
            updated = curr_s + alpha * (raw_next - curr_s)
            if norm_clamp and target_scale is not None:
                norm_up = jnp.sqrt(jnp.sum(jnp.square(updated.astype(jnp.float32)), axis=-1, keepdims=True) + 1e-8).astype(st_dtype)
                updated = ((updated / norm_up) * target_scale).astype(st_dtype)
        else:
            updated = raw_next
        return updated.astype(st_dtype)

    has_gate = ("core.halting_gate.weight" in params) and ("core.halting_gate.bias" in params)
    use_adaptive = (
        bool(getattr(config, "use_adaptive_thinking", False))
        or bool(getattr(config, "use_confidence_thinking", False))
    ) and has_gate
    if use_adaptive and (not is_training) and allow_fast_exit_skip:
        threshold = float(getattr(config, "thinking_halt_threshold", 0.75))
        min_cycles = max(1, min(n_cycles, int(getattr(config, "min_thinking_cycles", 1))))
        w_gate = params["core.halting_gate.weight"].astype(jnp.float32)
        b_gate = params["core.halting_gate.bias"].astype(jnp.float32)
        use_core_halt = bool(getattr(config, "use_core_halting", True))
        B_st = state.shape[0]

        def _compute_halt_prob(ns: jnp.ndarray) -> jnp.ndarray:
            core_s = ns[:, 0, :].astype(jnp.float32) if use_core_halt else jnp.mean(ns.astype(jnp.float32), axis=1)
            logit = jnp.squeeze(jnp.matmul(core_s, w_gate.T), axis=-1) + b_gate[0]
            return jax.nn.sigmoid(logit)

        def _cond_fn(carry):
            step_idx, _, _, halted_mask = carry
            return (step_idx < n_cycles) & (~jnp.all(halted_mask))

        def _body_fn(carry):
            step_idx, curr_s, latched_s, halted_mask = carry
            next_s = _step_once(curr_s, step_idx)
            conf_prob = _compute_halt_prob(next_s)
            can_halt = (step_idx + 1) >= min_cycles
            newly_halted = (~halted_mask) & ((can_halt & (conf_prob >= threshold)) | (step_idx == n_cycles - 1))
            next_latched = jnp.where(newly_halted[:, None, None], next_s, latched_s).astype(st_dtype)
            return (step_idx + jnp.int32(1), next_s, next_latched, halted_mask | newly_halted)

        init_carry = (jnp.int32(0), state, state, jnp.zeros((B_st,), dtype=jnp.bool_))
        _, _, final_state, _ = lax.while_loop(_cond_fn, _body_fn, init_carry)
        return final_state

    # Checkpoint each thinking cycle individually when use_remat=True (zero double-remat, ~C x lower HBM).
    _step_fn_mc = jax.checkpoint(_step_once) if use_remat else _step_once

    def _scan_body(curr_s: jnp.ndarray, step_idx: jnp.ndarray):
        return _step_fn_mc(curr_s, step_idx), None

    cur_state = state
    if bptt_cutoff > 0:
        cur_state = lax.stop_gradient(
            lax.scan(_scan_body, cur_state, jnp.arange(bptt_cutoff, dtype=jnp.int32))[0]
        )
    final_state, _ = lax.scan(_scan_body, cur_state, jnp.arange(bptt_cutoff, n_cycles, dtype=jnp.int32))
    return final_state


def deliberate_cycles_jax(
    params: Dict[str, jnp.ndarray],
    state: jnp.ndarray,
    buffers: Tuple[jnp.ndarray, jnp.ndarray],
    config: Optional[ModelConfigV5] = None,
    is_training: bool = False,
    sensory_kv: Optional[Tuple[jnp.ndarray, jnp.ndarray]] = None,
    return_energy: bool = False,
    mesh: Optional[Any] = None,
    keys_pre_rotated: bool = False,
    return_halt_logits: bool = False,
    shortcut_dropout_key: Optional[jax.Array] = None,
    attn_mask: Optional[jnp.ndarray] = None,
    use_remat: bool = False,
) -> Union[
    Tuple[jnp.ndarray, jnp.ndarray],
    Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray],
    Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, Optional[jnp.ndarray]],
]:
    """
    Executes subconscious deliberation cycles across concentric laminae with:
      1. Fixed static cycles (pretraining / non-adaptive mode).
      2. Static-iteration ACT / PonderNet deliberation during training (TPU/XLA friendly).
      3. True confidence-gated dynamic early-exit (`jax.lax.while_loop`) during inference
         when `use_confidence_thinking=True`, allowing easy prompts to exit at 1-2 cycles
         while uncertain/reasoning prompts deliberate up to `max_thinking_cycles`.

    Returns:
        (final_state, ponder_cost)
        or (final_state, ponder_cost, energy_loss) when return_energy=True
        or (final_state, ponder_cost, energy_loss, halt_logits_bc) when return_halt_logits=True
    """
    B, K, D = state.shape
    st_dtype = state.dtype
    init_scale = jnp.sqrt(jnp.sum(jnp.square(state.astype(jnp.float32)), axis=-1, keepdims=True) + 1e-8).astype(st_dtype)
    preserve_shell_clamp = bool(getattr(config, "preserve_shell_norm_clamp", True)) if config is not None else True
    target_scale = init_scale if preserve_shell_clamp else jnp.mean(init_scale, axis=1, keepdims=True)
    use_sync_cascade = bool(getattr(config, "use_sync_inward_cascade", False)) if config is not None else False
    use_contract = (not use_sync_cascade) and (bool(getattr(config, "use_contractive_deliberation", True)) if config is not None else False)
    delib_decay = float(getattr(config, "contractive_delib_decay", 0.75)) if config is not None else 0.75
    if config is None:
        use_conf_think = False
        use_adapt = False
        cycles = 4
        min_cycles = 1
        bptt_cutoff = 0
    else:
        has_gate = ("core.halting_gate.weight" in params) and ("core.halting_gate.bias" in params)
        use_conf_think = bool(getattr(config, "use_confidence_thinking", False)) and has_gate
        use_adapt = (bool(getattr(config, "use_adaptive_thinking", False)) or use_conf_think) and has_gate
        cycles = max(
            1,
            int(getattr(config, "max_thinking_cycles", getattr(config, "thinking_cycles", 4)))
            if use_adapt
            else int(getattr(config, "thinking_cycles", 4)),
        )
        min_cycles = max(1, min(cycles, int(getattr(config, "min_thinking_cycles", 1))))
        raw_bptt = int(getattr(config, "thinking_bptt_cycles", 0))
        bptt_cutoff = (cycles - raw_bptt) if (is_training and 0 < raw_bptt < cycles) else 0

    # Pre-rotate probe keys once outside the thinking-cycle loop (avoids cycles x redundant RoPE).
    _probe_active = (
        sensory_kv is not None
        and "core.deliberation_probe.weight" in params
        and getattr(config, "use_deliberation_probe", False)
    )
    _probe_keys_r = None
    _probe_values = None
    _probe_L_kv = 0
    if _probe_active:
        _p_keys, _probe_values = sensory_kv
        _probe_L_kv = _p_keys.shape[2]
        if getattr(config, "use_rope", True) and (not keys_pre_rotated) and (_probe_L_kv > 1):
            _probe_keys_r = apply_rope(_p_keys, jnp.arange(_probe_L_kv, dtype=jnp.int32), theta=config.rope_theta)
        else:
            _probe_keys_r = _p_keys

    def _apply_probe(curr_s, step_idx):
        if _probe_active:
            L_kv = _probe_L_kv
            # Fast-path L_kv == 1 (unmasked BOS-only pretraining): 1-key softmax is identically [1.0],
            # so probe_q projection/RoPE/matmul is mathematically vacuous.
            if L_kv == 1 and attn_mask is None:
                retrieved = _probe_values[:, :, 0, :].astype(curr_s.dtype).reshape(B, D)
            else:
                num_h = _probe_keys_r.shape[1]
                h_dim = _probe_keys_r.shape[3]
                if getattr(config, "use_core_inquiry", True):
                    query_vec = curr_s[:, 0, :]
                else:
                    query_vec = jnp.mean(curr_s, axis=1)
                probe_q = jnp.matmul(query_vec, params["core.deliberation_probe.weight"].T).reshape(B, 1, num_h, h_dim)
                probe_q = jnp.swapaxes(probe_q, 1, 2)
                if getattr(config, "use_rope", True):
                    probe_q = apply_rope(probe_q, step_idx, theta=config.rope_theta)
                scores = jnp.matmul(probe_q, jnp.swapaxes(_probe_keys_r, -1, -2)) / math.sqrt(h_dim)
                if attn_mask is not None and attn_mask.shape[-1] == L_kv:
                    scores = jnp.where(attn_mask, scores, -1e4)
                top_k_res = getattr(config, "top_k_resonance", 0) if config is not None else 0
                if top_k_res > 0 and L_kv > top_k_res:
                    topk_v, _ = lax.top_k(scores, top_k_res)
                    scores = jnp.where(scores >= topk_v[..., -1:], scores, -1e4)
                attn_p = jax.nn.softmax(scores.astype(jnp.float32), axis=-1).astype(curr_s.dtype)
                retrieved = jnp.matmul(attn_p, _probe_values)
                retrieved = jnp.swapaxes(retrieved, 1, 2).reshape(B, D)
            retrieved_normed = rms_norm(retrieved, params["core.deliberation_probe_norm.weight"])
            if getattr(config, "use_dual_evidence_grounding", True) and "core.evidence_core_gate" in params:
                beta_core = jnp.tanh(params.get("core.evidence_core_gate", jnp.zeros(1, dtype=jnp.float32))).astype(curr_s.dtype)
                scale = float(getattr(config, "sensory_evidence_core_scale", 0.05))
                state_core = curr_s[:, :1, :] + beta_core * scale * retrieved_normed[:, None, :]
                state_mantle = curr_s[:, -1:, :] + scale * retrieved_normed[:, None, :]
                if K > 2:
                    return jnp.concatenate([state_core, curr_s[:, 1:-1, :], state_mantle], axis=1)
                else:
                    return jnp.concatenate([state_core, state_mantle], axis=1)
            else:
                state_mantle = curr_s[:, -1:, :] + 0.1 * retrieved_normed[:, None, :]
                return jnp.concatenate([curr_s[:, :-1, :], state_mantle], axis=1)
        return curr_s

    def _single_cycle(curr_s, step_idx):
        probed_state = _apply_probe(curr_s, step_idx)
        step_drop_key = jax.random.fold_in(shortcut_dropout_key, step_idx) if shortcut_dropout_key is not None else None
        raw_next = deliberate_step(
            params,
            probed_state,
            buffers,
            config=config,
            mesh=mesh,
            use_remat=use_remat,
            shortcut_dropout_key=step_drop_key,
        )
        step_energy = jnp.mean((raw_next.astype(jnp.float32) - probed_state.astype(jnp.float32)) ** 2)
        if use_contract:
            alpha = (delib_decay ** step_idx).astype(st_dtype)
            updated = probed_state + alpha * (raw_next - probed_state)
            norm_up = jnp.sqrt(jnp.sum(jnp.square(updated.astype(jnp.float32)), axis=-1, keepdims=True) + 1e-8).astype(st_dtype)
            next_state = ((updated / norm_up) * target_scale).astype(st_dtype)
        else:
            next_state = raw_next.astype(st_dtype)
        return next_state, step_energy

    def _format_return(final_s, p_cost, tot_energy, h_logits=None):
        if return_halt_logits:
            return final_s, p_cost, tot_energy, h_logits
        if return_energy:
            return final_s, p_cost, tot_energy
        return final_s, p_cost

    if not use_adapt:
        def step_fn(carry, step_idx):
            curr_state, cum_energy = carry
            next_state, step_energy = _single_cycle(curr_state, step_idx)
            return (next_state, cum_energy + step_energy), None

        init_fixed_carry = (state, jnp.array(0.0, dtype=jnp.float32))
        if bptt_cutoff > 0:
            init_fixed_carry = lax.stop_gradient(
                lax.scan(
                    step_fn,
                    init_fixed_carry,
                    jnp.arange(bptt_cutoff, dtype=jnp.int32),
                )[0]
            )
        (final_state, total_energy), _ = lax.scan(
            step_fn,
            init_fixed_carry,
            jnp.arange(bptt_cutoff, cycles, dtype=jnp.int32),
        )
        return _format_return(final_state, jnp.array(0.0, dtype=jnp.float32), total_energy, None)

    threshold = float(getattr(config, "thinking_halt_threshold", 0.75))
    w_gate = params["core.halting_gate.weight"].astype(jnp.float32)
    b_gate = params["core.halting_gate.bias"].astype(jnp.float32)
    use_core_halt = bool(getattr(config, "use_core_halting", True))

    def _compute_halt_logit(next_state):
        if use_core_halt:
            core_state = next_state[:, 0, :].astype(jnp.float32)
        else:
            core_state = jnp.mean(next_state.astype(jnp.float32), axis=1)
        return jnp.squeeze(jnp.matmul(core_state, w_gate.T), axis=-1) + b_gate[0]

    if use_conf_think and (not is_training) and (not return_halt_logits):
        def _cond_fn(carry):
            step_idx, _, _, halted_mask, _, _ = carry
            return (step_idx < cycles) & (~jnp.all(halted_mask))

        def _body_fn(carry):
            step_idx, curr_state, latched_state, halted_mask, cycles_used, cum_energy = carry
            next_state, step_energy = _single_cycle(curr_state, step_idx)
            halt_logit = _compute_halt_logit(next_state)
            conf_prob = jax.nn.sigmoid(halt_logit)
            can_halt = (step_idx + 1) >= min_cycles
            newly_halted = (~halted_mask) & ((can_halt & (conf_prob >= threshold)) | (step_idx == cycles - 1))
            next_latched = jnp.where(newly_halted[:, None, None], next_state, latched_state).astype(st_dtype)
            next_halted = halted_mask | newly_halted
            next_cycles_used = cycles_used + (~halted_mask).astype(jnp.float32)
            return (
                step_idx + jnp.int32(1),
                next_state,
                next_latched,
                next_halted,
                next_cycles_used,
                cum_energy + step_energy,
            )

        init_carry = (
            jnp.int32(0),
            state,
            state,
            jnp.zeros((B,), dtype=jnp.bool_),
            jnp.zeros((B,), dtype=jnp.float32),
            jnp.array(0.0, dtype=jnp.float32),
        )
        _, _, final_state, _, cycles_used, total_energy = lax.while_loop(_cond_fn, _body_fn, init_carry)
        avg_cycles_executed = jnp.mean(cycles_used)
        return _format_return(final_state, avg_cycles_executed, total_energy, None)

    init_accum = jnp.zeros_like(state)
    init_cum_p = jnp.zeros((B,), dtype=jnp.float32)
    init_ponder = jnp.zeros((B,), dtype=jnp.float32)
    init_survive = jnp.ones((B,), dtype=jnp.float32)

    if use_conf_think:
        def conf_scan_body(carry, step_idx):
            curr_state, accum_state, survive_p, cum_energy = carry
            next_state, step_energy = _single_cycle(curr_state, step_idx)
            halt_logit = _compute_halt_logit(next_state)
            halt_prob = jax.nn.sigmoid(halt_logit)
            is_last = (step_idx == cycles - 1)
            can_halt = (step_idx + 1) >= min_cycles
            eff_halt_p = jnp.where(can_halt, halt_prob, jnp.zeros_like(halt_prob))
            step_weight = jnp.where(is_last, survive_p, survive_p * eff_halt_p)
            next_survive_p = jnp.where(is_last, jnp.zeros_like(survive_p), survive_p * (1.0 - eff_halt_p))
            accum_state = (accum_state + step_weight[:, None, None].astype(st_dtype) * next_state).astype(st_dtype)
            return (next_state, accum_state, next_survive_p, cum_energy + step_energy), (halt_logit, step_weight)

        init_conf_carry = (state, init_accum, init_survive, jnp.array(0.0, dtype=jnp.float32))
        if bptt_cutoff > 0:
            init_conf_carry, (w_halt_logits_cb, w_exit_probs_cb) = lax.stop_gradient(
                lax.scan(
                    conf_scan_body,
                    init_conf_carry,
                    jnp.arange(bptt_cutoff, dtype=jnp.int32),
                )
            )
            (_, final_state, _, total_energy), (t_halt_logits_cb, t_exit_probs_cb) = lax.scan(
                conf_scan_body,
                init_conf_carry,
                jnp.arange(bptt_cutoff, cycles, dtype=jnp.int32),
            )
            halt_logits_cb = jnp.concatenate([w_halt_logits_cb, t_halt_logits_cb], axis=0)
            exit_probs_cb = jnp.concatenate([w_exit_probs_cb, t_exit_probs_cb], axis=0)
        else:
            (_, final_state, _, total_energy), (halt_logits_cb, exit_probs_cb) = lax.scan(
                conf_scan_body,
                init_conf_carry,
                jnp.arange(cycles, dtype=jnp.int32),
            )
        if use_contract:
            norm_final = jnp.sqrt(jnp.sum(jnp.square(final_state.astype(jnp.float32)), axis=-1, keepdims=True) + 1e-8).astype(st_dtype)
            final_state = ((final_state / norm_final) * target_scale).astype(st_dtype)

        halt_logits_bc = jnp.swapaxes(halt_logits_cb, 0, 1)
        exit_probs_bc = jnp.swapaxes(exit_probs_cb, 0, 1)
        target_avg = max(float(min_cycles), float(getattr(config, "thinking_target_avg_cycles", 2.5)))
        lam_prior = min(0.95, max(0.05, 1.0 / max(1.0, target_avg - float(min_cycles - 1))))
        idx_c = jnp.arange(cycles, dtype=jnp.float32)
        shifted_idx = jnp.maximum(0.0, idx_c - float(min_cycles - 1))
        q_raw = jnp.where(
            idx_c >= float(min_cycles - 1),
            jnp.power(1.0 - lam_prior, shifted_idx) * lam_prior,
            0.0,
        )
        q_tail = jnp.maximum(0.0, 1.0 - jnp.sum(q_raw))
        q_prior = q_raw.at[cycles - 1].add(q_tail)
        active_mask = (idx_c >= float(min_cycles - 1)).astype(jnp.float32)[None, :]
        p_safe = jnp.clip(exit_probs_bc, 1e-7, 1.0)
        q_safe = jnp.clip(q_prior[None, :], 1e-7, 1.0)
        kl_per_sample = jnp.sum(active_mask * exit_probs_bc * (jnp.log(p_safe) - jnp.log(q_safe)), axis=-1)
        ponder_kl = jnp.mean(jnp.maximum(0.0, kl_per_sample))
        return _format_return(final_state, ponder_kl, total_energy, halt_logits_bc)

    def scan_body(carry, step_idx):
        curr_state, accum_state, cum_p, cum_ponder, cum_energy = carry
        next_state, step_energy = _single_cycle(curr_state, step_idx)
        halt_logit = _compute_halt_logit(next_state)
        halt_prob = jax.nn.sigmoid(halt_logit)
        is_last = (step_idx == cycles - 1)
        rem_p = jnp.maximum(0.0, 1.0 - cum_p)
        step_weight = jnp.where(is_last, rem_p, jnp.minimum(halt_prob, rem_p))
        new_cum_p = cum_p + step_weight
        accum_state = (accum_state + step_weight[:, None, None].astype(st_dtype) * next_state).astype(st_dtype)
        cum_ponder = cum_ponder + rem_p
        return (next_state, accum_state, new_cum_p, cum_ponder, cum_energy + step_energy), halt_logit

    init_act_carry = (state, init_accum, init_cum_p, init_ponder, jnp.array(0.0, dtype=jnp.float32))
    if bptt_cutoff > 0:
        init_act_carry, w_halt_logits_cb = lax.stop_gradient(
            lax.scan(
                scan_body,
                init_act_carry,
                jnp.arange(bptt_cutoff, dtype=jnp.int32),
            )
        )
        (_, final_accum, final_cum_p, cum_ponder, total_energy), t_halt_logits_cb = lax.scan(
            scan_body,
            init_act_carry,
            jnp.arange(bptt_cutoff, cycles, dtype=jnp.int32),
        )
        halt_logits_cb = jnp.concatenate([w_halt_logits_cb, t_halt_logits_cb], axis=0)
    else:
        (_, final_accum, final_cum_p, cum_ponder, total_energy), halt_logits_cb = lax.scan(
            scan_body,
            init_act_carry,
            jnp.arange(cycles, dtype=jnp.int32),
        )

    norm_factor = jnp.maximum(final_cum_p[:, None, None], 1e-6)
    final_state = (final_accum / norm_factor).astype(st_dtype)
    if use_contract:
        norm_final = jnp.sqrt(jnp.sum(jnp.square(final_state.astype(jnp.float32)), axis=-1, keepdims=True) + 1e-8).astype(st_dtype)
        final_state = ((final_state / norm_final) * target_scale).astype(st_dtype)

    ponder_cost = jnp.mean(cum_ponder)
    halt_logits_bc = jnp.swapaxes(halt_logits_cb, 0, 1)
    return _format_return(final_state, ponder_cost, total_energy, halt_logits_bc)


def _compute_calibrated_thinking_confidence_loss(
    halt_logits_bc: jnp.ndarray,
    per_sample_ce: jnp.ndarray,
    targets: jnp.ndarray,
    config: Optional[ModelConfigV5],
) -> jnp.ndarray:
    """Calibrated BCE supervision for `core.halting_gate` during SFT."""
    B, C = halt_logits_bc.shape
    target_ce_pivot = float(getattr(config, "thinking_confidence_target_ce", 2.0)) if config is not None else 2.0
    ease = lax.stop_gradient(jax.nn.sigmoid((target_ce_pivot - per_sample_ce.astype(jnp.float32))))
    th_id = int(getattr(config, "think_token_id", None) or 29) if config is not None else 29
    act_id = int((getattr(config, "tool_token_id", None) or getattr(config, "act_token_id", None) or 31)) if config is not None else 31
    is_reasoning = lax.stop_gradient(
        (jnp.any(targets == th_id, axis=-1) | jnp.any(targets == act_id, axis=-1)).astype(jnp.float32)
    )
    cycle_frac = jnp.linspace(0.0, 1.0, C, dtype=jnp.float32)[None, :] if C > 1 else jnp.ones((1, 1), dtype=jnp.float32)
    ramp_chat = 0.75 + 0.25 * cycle_frac
    ramp_reason = 0.25 + 0.75 * cycle_frac
    ramp = is_reasoning[:, None] * ramp_reason + (1.0 - is_reasoning[:, None]) * ramp_chat
    target_conf = jnp.clip(ease[:, None] * ramp, 0.02, 0.98)
    logits_f32 = halt_logits_bc.astype(jnp.float32)
    bce = jnp.maximum(logits_f32, 0.0) - logits_f32 * target_conf + jnp.log1p(jnp.exp(-jnp.abs(logits_f32)))

    min_c = max(1, min(C, int(getattr(config, "min_thinking_cycles", 1)))) if config is not None else 1
    if min_c > 1 and min_c <= C:
        c_mask = (jnp.arange(C, dtype=jnp.int32) >= (min_c - 1)).astype(jnp.float32)[None, :]
        return jnp.sum(bce * c_mask) / jnp.maximum(jnp.sum(c_mask) * float(B), 1.0)
    return jnp.mean(bce)

def _compute_radial_profile_jax(
    num_shells: int,
    config: Optional[ModelConfigV5] = None,
    dtype: Any = jnp.float32,
) -> jnp.ndarray:
    """Computes [1, K, 1] radial depth taper; uses balanced [0.5 .. 1.0] for synchronous inward cascade."""
    use_sync_inward = bool(getattr(config, "use_sync_inward_cascade", False)) if config is not None else False
    if use_sync_inward and num_shells > 1:
        prof = 0.5 + 0.5 * (jnp.arange(num_shells, dtype=jnp.float32) / float(num_shells - 1))
    else:
        prof = jnp.arange(1, num_shells + 1, dtype=jnp.float32) / float(max(1, num_shells))
    return prof[None, :, None].astype(dtype)


def _extract_surface_readout_jax(
    state: jnp.ndarray,
    config: Optional[ModelConfigV5] = None,
    encephalization_alpha: float = 1.0,
    shell_score: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    """Extracts motor surface vector [B, D], reading post-cascade inner shells [1..K//2) when sync inward cascade is active."""
    K = state.shape[1]
    use_sync_inward = bool(getattr(config, "use_sync_inward_cascade", False)) if config is not None else False
    if use_sync_inward and K >= 2:
        inner_end = max(2, K // 2)
        inner_shells = state[:, 1:inner_end, :].astype(jnp.float32)
        if shell_score is not None and shell_score.shape[0] >= inner_end:
            inner_w = jax.nn.softmax(shell_score[1:inner_end].astype(jnp.float32), axis=0)
            return jnp.sum(inner_shells * inner_w[None, :, None], axis=1).astype(state.dtype)
        return jnp.mean(inner_shells, axis=1).astype(state.dtype)
    if K > 16:
        return (1.0 - encephalization_alpha) * state[:, 15, :] + encephalization_alpha * state[:, -1, :]
    return state[:, -1, :]


def emit_step(
    params: Dict[str, jnp.ndarray],
    state: jnp.ndarray,
    sensory_kv: Tuple[jnp.ndarray, jnp.ndarray],
    plan: jnp.ndarray,
    refractory_trace: Optional[jnp.ndarray],
    step_idx: Union[int, jnp.ndarray],
    buffers: Tuple[jnp.ndarray, jnp.ndarray],
    config: Optional[ModelConfigV5] = None,
    auditory_feedback: Optional[jnp.ndarray] = None,
    repetition_penalty: float = 1.25,
    attn_mask: Optional[jnp.ndarray] = None,
    return_hidden: bool = False,
    encephalization_alpha: float = 1.0,
    query_position: Optional[Union[int, jnp.ndarray]] = None,
    affine_scale: Optional[jnp.ndarray] = None,
    keys_pre_rotated: bool = False,
    mesh: Optional[Any] = None,
) -> Union[
    Tuple[jnp.ndarray, jnp.ndarray, Optional[jnp.ndarray], jnp.ndarray],
    Tuple[jnp.ndarray, jnp.ndarray, Optional[jnp.ndarray], jnp.ndarray, jnp.ndarray],
]:
    """Single motor emission step with affine-tied dictionary projection and progressive encephalization."""
    B, K, D = state.shape
    st_dtype = state.dtype
    base_state = state
    num_heads = config.num_heads if config is not None else 8
    head_dim = D // num_heads
    top_k_res = getattr(config, "top_k_resonance", 0) if config is not None else 0
    q_pos = step_idx if query_position is None else query_position
    step_idx_arr = jnp.asarray(step_idx, dtype=jnp.int32)
    q_pos_arr = jnp.asarray(q_pos, dtype=jnp.int32)
    q_pos_rope = q_pos_arr[:, None] if q_pos_arr.ndim == 1 else q_pos_arr

    keys, values = sensory_kv
    keys = constrain_sharding(keys, ("fsdp", "mp", None, None), mesh)
    values = constrain_sharding(values, ("fsdp", "mp", None, None), mesh)
    if config is not None and config.use_rope and not keys_pre_rotated:
        keys = apply_rope(keys, jnp.arange(keys.shape[2], dtype=jnp.int32), theta=config.rope_theta)

    if getattr(config, "use_sensory_core_coupling", False) and auditory_feedback is not None:
        rad_prof = _compute_radial_profile_jax(K, config=config, dtype=st_dtype)
        coupled_s = base_state + (0.1 * auditory_feedback[:, None, :].astype(st_dtype) * rad_prof)
        if (
            getattr(config, "use_deliberation_probe", False)
            and ("core.deliberation_probe.weight" in params)
            and ("core.deliberation_probe_norm.weight" in params)
        ):
            probe_in = coupled_s[:, 0, :] if getattr(config, "use_core_inquiry", True) else jnp.mean(coupled_s, axis=1)
            q_probe = jnp.matmul(probe_in, params["core.deliberation_probe.weight"].T).reshape(B, 1, num_heads, head_dim)
            q_probe = constrain_sharding(jnp.swapaxes(q_probe, 1, 2), ("fsdp", "mp", None, None), mesh)
            if config is not None and config.use_rope:
                q_probe = apply_rope(q_probe, q_pos_rope, theta=config.rope_theta)
            p_scores = jnp.matmul(q_probe, jnp.swapaxes(keys, -1, -2)) / math.sqrt(head_dim)
            if attn_mask is not None:
                p_scores = jnp.where(attn_mask, p_scores, -1e4)
            if top_k_res > 0 and p_scores.shape[-1] > top_k_res:
                p_top, _ = lax.top_k(p_scores, top_k_res)
                p_scores = jnp.where(p_scores >= p_top[..., -1:], p_scores, -1e4)
            p_weights = jax.nn.softmax(p_scores.astype(jnp.float32), axis=-1).astype(st_dtype)
            p_ret = jnp.matmul(p_weights, values)
            p_ret = constrain_sharding(jnp.swapaxes(p_ret, 1, 2).reshape(B, D), ("fsdp", "mp"), mesh)
            p_normed = rms_norm(p_ret, params["core.deliberation_probe_norm.weight"])
            if getattr(config, "use_dual_evidence_grounding", True) and "core.evidence_core_gate" in params:
                beta_core = jnp.tanh(params.get("core.evidence_core_gate", jnp.zeros(1, dtype=jnp.float32))).astype(st_dtype)
                ev_scale = float(getattr(config, "sensory_evidence_core_scale", 0.05))
                c_core = coupled_s[:, :1, :] + beta_core * ev_scale * p_normed[:, None, :]
                c_mantle = coupled_s[:, -1:, :] + ev_scale * p_normed[:, None, :]
                coupled_s = (
                    jnp.concatenate([c_core, coupled_s[:, 1:-1, :], c_mantle], axis=1)
                    if K > 2
                    else jnp.concatenate([c_core, c_mantle], axis=1)
                )
            else:
                c_mantle = coupled_s[:, -1:, :] + 0.1 * p_normed[:, None, :]
                coupled_s = jnp.concatenate([coupled_s[:, :-1, :], c_mantle], axis=1)
        state = _per_token_delib_cycles_jax(
            params,
            coupled_s,
            buffers,
            config=config,
            mesh=mesh,
            allow_fast_exit_skip=True,
            is_training=False,
        )
    core = state[:, 0, :]
    surface = _extract_surface_readout_jax(
        state, config=config, encephalization_alpha=encephalization_alpha, shell_score=params.get("motor.shell_score")
    )

    # 1. Learnable Scaled Phase Injection
    max_phase = params["motor.phase_embed.weight"].shape[0]
    p_idx = jnp.clip(step_idx_arr, 0, max_phase - 1)
    phase = params["motor.phase_embed.weight"][p_idx].astype(jnp.float32)
    p_norm = jnp.maximum(jnp.linalg.norm(phase, axis=-1, keepdims=True), 1e-6)
    p_scale_val = jnp.clip(params.get("motor.phase_scale", jnp.array(2.0, dtype=jnp.float32)), 0.05, 5.0).astype(jnp.float32)
    p_scaled = (phase * (p_scale_val / p_norm)).astype(st_dtype)

    use_cent_readout = getattr(config, "use_centralized_readout", True) if config is not None else False
    eff_core = transform_spectral_core_jax(core, params, config) if use_cent_readout else core
    if use_cent_readout:
        core_phase = eff_core + p_scaled
        query_surface = (core_phase + auditory_feedback.astype(st_dtype)) if auditory_feedback is not None else core_phase
        motor_surface = jnp.zeros_like(query_surface)
    else:
        motor_surface = surface + p_scaled
        query_surface = (motor_surface + auditory_feedback.astype(st_dtype)) if auditory_feedback is not None else motor_surface

    # 2. Multi-Head Arcuate Fasciculus Cross-Resonance with Causal Prefix (O(1) RoPE when keys_pre_rotated=True)
    q = jnp.matmul(query_surface, params["motor.q_proj.weight"].T).reshape(B, 1, num_heads, head_dim)
    q = constrain_sharding(jnp.swapaxes(q, 1, 2), ("fsdp", "mp", None, None), mesh)  # [B, H, 1, head_dim]
    if config is not None and config.use_rope:
        q = apply_rope(q, q_pos_rope, theta=config.rope_theta)
    scores = jnp.matmul(q, jnp.swapaxes(keys, -1, -2)) / math.sqrt(head_dim)
    if attn_mask is not None:
        scores = jnp.where(attn_mask, scores, -1e4)
    if top_k_res > 0 and scores.shape[-1] > top_k_res:
        top_vals, _ = lax.top_k(scores, top_k_res)
        min_top = top_vals[..., -1:]
        scores = jnp.where(scores >= min_top, scores, -1e4)
    attn_weights = jax.nn.softmax(scores.astype(jnp.float32), axis=-1).astype(st_dtype)
    res_heads = jnp.matmul(attn_weights, values)  # [B, H, 1, head_dim]
    res_heads = constrain_sharding(jnp.swapaxes(res_heads, 1, 2).reshape(B, D), ("fsdp", "mp"), mesh)
    resonance = rms_norm(jnp.matmul(res_heads, params["motor.out_proj.weight"].T), params["motor.resonance_norm.weight"])

    # 3. Multi-Shell Softmax Pooling
    if getattr(config, "use_shell_tap", True) and (not use_cent_readout):
        shell_weights = jax.nn.softmax(params["motor.shell_score"].astype(jnp.float32), axis=0)[None, :, None].astype(st_dtype)
        if bool(getattr(config, "use_balanced_shell_readout", False)):
            sp_pre_emit = jnp.sum(shell_weights * state, axis=1)
            sp_proj_emit = jnp.matmul(sp_pre_emit, params["motor.shell_proj.weight"].T)
            shell_pool = (_unit_rms_norm(sp_proj_emit) * params["motor.shell_scale"].astype(st_dtype)).astype(st_dtype)
        else:
            shell_proj = jnp.matmul(state, params["motor.shell_proj.weight"].T)
            norm_factor = math.sqrt(float(state.shape[1]))
            shell_pool = (jnp.sum(shell_weights * shell_proj, axis=1) * (params["motor.shell_scale"].astype(st_dtype) * norm_factor)).astype(st_dtype)
    else:
        shell_pool = jnp.zeros((B, D), dtype=st_dtype)

    # 4. Gated Deep Motor Integration via SwiGLU (per-source learnable importance gating)
    use_plan = getattr(config, "use_plan", True)
    use_par_plan = bool(getattr(config, "use_parallel_plan_scan", False)) and (not bool(getattr(config, "use_per_token_efference", False)))
    ig = jnp.clip(params.get("motor.input_gate", jnp.ones(5, dtype=jnp.float32)), -5.0, 5.0).astype(st_dtype)
    fused_in = jnp.concatenate([
        ig[0] * motor_surface,
        ig[1] * eff_core,
        ig[2] * resonance,
        ig[3] * shell_pool,
        jnp.zeros_like(plan) if use_par_plan else (ig[4] * (plan if use_plan else jnp.zeros_like(plan))),
    ], axis=-1)
    fused = rms_norm(fused_in, params["motor.fused_norm.weight"])
    h_pre = rms_norm(
        swiglu(
            fused,
            params["motor.swiglu.fc_gate.weight"],
            params["motor.swiglu.fc_val.weight"],
            params["motor.swiglu.fc_down.weight"],
            use_swiglu=getattr(config, "use_swiglu", True),
        ),
        params["motor.norm_mid.weight"],
    )

    # 5. Premotor Recurrent Executive Plan Update
    if use_plan:
        phase_batch = jnp.broadcast_to(p_scaled[None, :], (B, D)) if p_scaled.ndim == 1 else p_scaled
        plan_input = jnp.concatenate([h_pre, phase_batch], axis=-1)
        p_gate = jax.nn.sigmoid(
            jnp.matmul(plan_input, params["motor.plan_gate.weight"].T) + params["motor.plan_gate.bias"].astype(st_dtype)
        )
        plan_decay = jnp.clip(params["motor.plan_decay"].astype(jnp.float32), 0.0, 0.92).astype(st_dtype)
        plan_write = params["motor.plan_write"].astype(st_dtype)
        plan_update = jnp.matmul(plan_input, params["motor.plan_update.weight"].T)
        next_plan = jnp.clip(
            plan_decay * plan + plan_write * p_gate * plan_update,
            -50.0,
            50.0,
        ).astype(st_dtype)
        h = rms_norm(h_pre + ig[4] * plan, params["motor.norm_mid.weight"]) if use_par_plan else h_pre
    else:
        next_plan = plan
        h = h_pre

    # 6. Affine-Tied (or Untied) Dictionary Projection (W_motor = gamma * W_sensory or W_motor)
    # Memory-optimal: Scale hidden vector [B, D] instead of vocabulary matrix [V, D]
    temp = jnp.clip(params["motor.temperature_scale"].astype(jnp.float32), 0.1, 5.0).astype(st_dtype)
    active_affine = affine_scale if affine_scale is not None else params["motor.affine_scale"][None, :].astype(st_dtype)
    h_scaled = (h * active_affine) / temp
    w_out = params.get("motor.head.weight", params["sensory.embedding.weight"])
    raw_logits = constrain_sharding(jnp.matmul(h_scaled, w_out.T), ("fsdp", "mp"), mesh)

    # 7. Two-Tier Refractory Adaptation
    if refractory_trace is not None:
        alpha = jnp.clip(params.get("motor.refractory_strength", jnp.array(1.2, dtype=jnp.float32)).astype(jnp.float32), 0.1, 5.0)
        tier1_penalty = 3.0 * alpha * refractory_trace.astype(jnp.float32)

        active_mask = (refractory_trace > 0.02).astype(jnp.float32)
        raw_f32 = raw_logits.astype(jnp.float32)
        rep_scale = jnp.where(raw_f32 > 0, 1.0 / repetition_penalty, repetition_penalty)
        scaled_logits = raw_f32 * (1.0 - active_mask) + (raw_f32 * rep_scale) * active_mask
        adapted_logits = (scaled_logits - tier1_penalty).astype(st_dtype)

        decay = jax.nn.sigmoid(params.get("motor.refractory_decay", jnp.array(0.75, dtype=jnp.float32)).astype(jnp.float32))
        current_prob = lax.stop_gradient(jax.nn.softmax(raw_f32, axis=-1))
        top1_idx = jnp.argmax(adapted_logits, axis=-1)
        top1_pulse = lax.stop_gradient(jax.nn.one_hot(top1_idx, raw_logits.shape[-1]))
        next_trace = lax.stop_gradient(decay * refractory_trace.astype(jnp.float32) + (1.0 - decay) * current_prob + 1.0 * top1_pulse).astype(st_dtype)
    else:
        adapted_logits, next_trace = raw_logits, None

    # 8. Vectorized Depth-Decayed Efference Update across all concentric shells (O(1) overhead)
    if getattr(config, "use_per_token_efference", False) and ("motor.efference_proj.weight" in params) and ("core.efference_gate.weight" in params):
        efference = jnp.matmul(h, params["motor.efference_proj.weight"].T)
        eff_projected = jnp.matmul(jax.nn.silu(efference), params["core.efference_gate.weight"].T)
        eff_normed = rms_norm(eff_projected, params["core.radial_norm.weight"]).astype(st_dtype)

        K = state.shape[1]
        if K > 1:
            gamma_0 = 0.15
            gamma_end = 0.02
            decay_rate = math.exp(math.log(gamma_end / gamma_0) / float(max(K - 2, 1)))
            gamma_vals = [gamma_0 * (decay_rate ** k) for k in range(K - 1)] + [0.0]
            if K > 16:
                gamma_vals[15] = 0.0
            gammas = jnp.array(gamma_vals, dtype=jnp.float32)[None, :, None].astype(st_dtype)
            next_state = ((1.0 - gammas) * state + gammas * eff_normed[:, None, :]).astype(st_dtype)
        else:
            new_core = (0.85 * core + 0.15 * eff_normed).astype(st_dtype)
            next_state = state.at[:, 0, :].set(new_core)
    else:
        # Preserve unmutated base_state when sensory-core coupling is used without per-token efference
        # so autoregressive decode matches parallel teacher-forcing (zero multi-token state drift).
        next_state = base_state

    if return_hidden:
        return adapted_logits, next_state, next_trace, next_plan, h
    return adapted_logits, next_state, next_trace, next_plan


def _compute_token_ce_and_z_loss(
    ce_c: jnp.ndarray,
    lse: jnp.ndarray,
    mask_c: jnp.ndarray,
    eff_w: jnp.ndarray,
    config: Optional[ModelConfigV5],
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Computes per-token weighted CE (with optional noise-capped selective weighting) and optional Z-loss."""
    use_sel = bool(getattr(config, "use_selective_loss", False)) if config is not None else False
    if use_sel:
        gamma = float(getattr(config, "selective_focal_gamma", 0.5))
        noise_cap = float(getattr(config, "selective_noise_cap", 8.5))
        p_t = jax.lax.stop_gradient(jnp.exp(-jnp.clip(ce_c, 0.0, 20.0)))
        focal_w = jnp.power(jnp.maximum(1.0 - p_t, 1e-4), gamma)
        noise_w = jnp.minimum(1.0, noise_cap / jnp.maximum(ce_c, 1e-4))
        sel_w = jax.lax.stop_gradient(focal_w * noise_w)
        sel_mean = jnp.sum(sel_w * mask_c) / jnp.maximum(jnp.sum(mask_c), 1.0)
        sel_w = sel_w / jnp.maximum(sel_mean, 1e-4)
        opt_w = eff_w * sel_w
    else:
        opt_w = eff_w

    loss_c = ce_c * opt_w
    z_w = float(getattr(config, "z_loss_weight", 0.0)) if config is not None else 0.0
    if z_w > 0.0:
        loss_c = loss_c + (z_w * jnp.square(lse) * eff_w)
    return loss_c, opt_w


KV_CACHE_BUCKETS: Tuple[int, ...] = (
    64, 128, 256, 512, 1024, 2048,
    4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576,
)
MEMORY_KV_BUCKETS: Tuple[int, ...] = (0, 64, 128, 192, 256, 512, 1024, 2048, 4096)


def _select_static_bucket(length: int, buckets: Optional[Tuple[int, ...]]) -> int:
    """Rounds `length` up to the smallest static bucket to avoid XLA recompilation."""
    if not buckets:
        return int(length)
    return next((int(b) for b in buckets if int(b) >= int(length) and int(b) > 0), int(length))


def pack_sensory_memory_kv_jax(
    params: Dict[str, jnp.ndarray],
    memory_ids: jnp.ndarray,
    config: Optional[ModelConfigV5] = None,
    pad_id: int = 0,
    memory_buckets: Optional[Tuple[int, ...]] = MEMORY_KV_BUCKETS,
    pre_rotate: bool = True,
    mesh: Optional[Any] = None,
) -> Tuple[Tuple[jnp.ndarray, jnp.ndarray], jnp.ndarray]:
    """
    Pre-encodes and optionally pre-rotates a Pillar 2 `memory_ids` fact pack into a
    static-bucketed `(k_mem, v_mem)` prefix (`[B, H, L_bucket, head_dim]`) and boolean
    `memory_valid_mask` (`[B, 1, 1, L_bucket]`).

    Pass the returned pair to `generate_causal_prefill_jax` or `build_fast_generate_fn`
    with `memory_keys_pre_rotated=pre_rotate` to reuse the prefix across requests without
    re-running `encode_sensory` or re-rotating keys.
    """
    m_ids = jnp.asarray(memory_ids, dtype=jnp.int32)
    if m_ids.ndim == 1:
        m_ids = m_ids[None, :]
    B, Lm = m_ids.shape
    bucket_len = _select_static_bucket(Lm, memory_buckets) if memory_buckets else Lm
    if bucket_len > Lm:
        pad_blk = jnp.full((B, bucket_len - Lm), pad_id, dtype=jnp.int32)
        m_ids = jnp.concatenate([m_ids, pad_blk], axis=1)
    m_valid = (m_ids != pad_id)[:, None, None, :]
    m_2d = m_valid[:, 0, 0, :]
    safe_m = jnp.where(jnp.any(m_2d, axis=1, keepdims=True), m_2d, jnp.ones_like(m_2d))[:, None, None, :]
    _, (k_mem, v_mem) = encode_sensory(
        params,
        m_ids,
        config=config,
        pos_offset=0,
        is_causal=False,
        attn_mask=safe_m,
        mesh=mesh,
    )
    if pre_rotate and config is not None and getattr(config, "use_rope", True):
        k_mem = apply_rope(k_mem, jnp.arange(bucket_len, dtype=jnp.int32), theta=config.rope_theta)
    z_mask = jnp.swapaxes(m_valid, 2, 3).astype(k_mem.dtype)
    return (k_mem * z_mask, v_mem * z_mask), m_valid


def _prepare_sensory_memory_prefix_jax(
    params: Dict[str, jnp.ndarray],
    batch_size: int,
    config: Optional[ModelConfigV5] = None,
    pad_id: int = 0,
    memory_ids: Optional[jnp.ndarray] = None,
    memory_kv: Optional[Tuple[jnp.ndarray, jnp.ndarray]] = None,
    memory_valid_mask: Optional[jnp.ndarray] = None,
    use_remat: bool = False,
    mesh: Optional[Any] = None,
) -> Tuple[Optional[Tuple[jnp.ndarray, jnp.ndarray]], Optional[jnp.ndarray], int]:
    """
    Prepares (K_mem, V_mem) of shape [B, H, L_mem, head_dim] and boolean
    memory_valid_mask [B, 1, 1, L_mem] for direct Arcuate Fasciculus Resonance injection in JAX.
    """
    if memory_kv is not None:
        k_mem, v_mem = memory_kv
        if k_mem.shape[0] == 1 and batch_size > 1:
            k_mem = jnp.broadcast_to(k_mem, (batch_size,) + k_mem.shape[1:])
            v_mem = jnp.broadcast_to(v_mem, (batch_size,) + v_mem.shape[1:])
        L_mem = int(k_mem.shape[2])
        if memory_valid_mask is not None:
            m_v = jnp.asarray(memory_valid_mask, dtype=jnp.bool_)
            if m_v.ndim == 2:
                m_v = m_v[:, None, None, :]
            elif m_v.ndim == 1:
                m_v = m_v[None, None, None, :]
            if m_v.shape[0] == 1 and batch_size > 1:
                m_v = jnp.broadcast_to(m_v, (batch_size, 1, 1, L_mem))
        else:
            m_v = jnp.ones((batch_size, 1, 1, L_mem), dtype=jnp.bool_)
        z_mask = jnp.swapaxes(m_v, 2, 3).astype(k_mem.dtype)  # [B, 1, L_mem, 1]
        return (k_mem * z_mask, v_mem * z_mask), m_v, L_mem

    if memory_ids is not None and memory_ids.size > 0:
        m_ids = jnp.asarray(memory_ids, dtype=jnp.int32)
        if m_ids.ndim == 1:
            m_ids = m_ids[None, :]
        if m_ids.shape[0] == 1 and batch_size > 1:
            m_ids = jnp.broadcast_to(m_ids, (batch_size, m_ids.shape[1]))
        L_mem = int(m_ids.shape[1])
        if memory_valid_mask is not None:
            m_v = jnp.asarray(memory_valid_mask, dtype=jnp.bool_)
            if m_v.ndim == 2:
                m_v = m_v[:, None, None, :]
            elif m_v.ndim == 1:
                m_v = m_v[None, None, None, :]
            if m_v.shape[0] == 1 and batch_size > 1:
                m_v = jnp.broadcast_to(m_v, (batch_size, 1, 1, L_mem))
        else:
            m_v = (m_ids != pad_id)[:, None, None, :]
        m_2d = m_v[:, 0, 0, :]
        safe_m = jnp.where(jnp.any(m_2d, axis=1, keepdims=True), m_2d, jnp.ones_like(m_2d))[:, None, None, :]
        _, (k_mem, v_mem) = encode_sensory(
            params,
            m_ids,
            config=config,
            pos_offset=0,
            is_causal=False,
            attn_mask=safe_m,
            use_remat=use_remat,
            mesh=mesh,
        )
        z_mask = jnp.swapaxes(m_v, 2, 3).astype(k_mem.dtype)
        return (k_mem * z_mask, v_mem * z_mask), m_v, L_mem

    return None, None, 0


def training_rollout(
    params: Dict[str, jnp.ndarray],
    prompts: jnp.ndarray,
    target_len: int,
    buffers: Tuple[jnp.ndarray, jnp.ndarray],
    config: Optional[ModelConfigV5] = None,
    feedback_tokens: Optional[jnp.ndarray] = None,
    sampling_p: float = 1.0,
    pitfall_prob: float = 0.0,
    pad_id: int = 0,
    repetition_penalty: float = 1.25,
    targets: Optional[jnp.ndarray] = None,
    remat: bool = False,
    persona_id: Optional[int] = None,
    feedback_is_shifted: bool = True,
    pure_teacher_forcing: Optional[bool] = None,
    seed_token_id: Optional[int] = None,
    deliberation_mode: str = "scheduled",
    interleave_stride: int = 2,
    predictive_gain: float = 0.5,
    images: Optional[jnp.ndarray] = None,
    audio: Optional[jnp.ndarray] = None,
    perceptual_inputs: Optional[jnp.ndarray] = None,
    anchor_token_id: int = 3191,
    anchor_weight: float = 3.5,
    use_anchor_loss: bool = True,
    encephalization_alpha: float = 1.0,
    target_weights: Optional[jnp.ndarray] = None,
    temperature: Optional[float] = None,
    key: Optional[jax.Array] = None,
    return_tokens: bool = False,
    mesh: Optional[Any] = None,
    memory_ids: Optional[jnp.ndarray] = None,
    memory_kv: Optional[Tuple[jnp.ndarray, jnp.ndarray]] = None,
    memory_valid_mask: Optional[jnp.ndarray] = None,
    memory_keys_pre_rotated: bool = False,
    prefill_tokens: Optional[jnp.ndarray] = None,
    prefill_len: Optional[Union[int, jnp.ndarray]] = None,
    shortcut_dropout_key: Optional[jax.Array] = None,
) -> Union[jnp.ndarray, Tuple[jnp.ndarray, jnp.ndarray]]:
    """Differentiable training and autoregressive generation rollout in pure JAX."""
    # Dual-Pass Twin Resonance: runs teacher-forcing pass and deliberative rollout pass on identical tokens
    if deliberation_mode == "dual_pass" and targets is not None:
        loss_tf = training_rollout(
            params=params,
            prompts=prompts,
            target_len=target_len,
            buffers=buffers,
            config=config,
            feedback_tokens=feedback_tokens,
            sampling_p=1.0,
            pitfall_prob=0.0,
            pad_id=pad_id,
            repetition_penalty=repetition_penalty,
            targets=targets,
            remat=remat,
            persona_id=persona_id,
            feedback_is_shifted=feedback_is_shifted,
            pure_teacher_forcing=True,
            deliberation_mode="teacher_forcing",
            images=images,
            audio=audio,
            perceptual_inputs=perceptual_inputs,
            seed_token_id=seed_token_id,
            interleave_stride=interleave_stride,
            predictive_gain=predictive_gain,
            anchor_token_id=anchor_token_id,
            anchor_weight=anchor_weight,
            use_anchor_loss=use_anchor_loss,
            encephalization_alpha=encephalization_alpha,
            target_weights=target_weights,
            temperature=temperature,
            key=key,
            mesh=mesh,
            memory_ids=memory_ids,
            memory_kv=memory_kv,
            memory_valid_mask=memory_valid_mask,
            memory_keys_pre_rotated=memory_keys_pre_rotated,
            shortcut_dropout_key=(jax.random.fold_in(shortcut_dropout_key, 10) if shortcut_dropout_key is not None else None),
        )
        loss_delib = training_rollout(
            params=params,
            prompts=prompts,
            target_len=target_len,
            buffers=buffers,
            config=config,
            feedback_tokens=feedback_tokens,
            sampling_p=sampling_p,
            pitfall_prob=pitfall_prob,
            pad_id=pad_id,
            repetition_penalty=repetition_penalty,
            targets=targets,
            remat=remat,
            persona_id=persona_id,
            feedback_is_shifted=feedback_is_shifted,
            pure_teacher_forcing=False,
            deliberation_mode="scheduled",
            seed_token_id=seed_token_id,
            interleave_stride=interleave_stride,
            predictive_gain=predictive_gain,
            images=images,
            audio=audio,
            perceptual_inputs=perceptual_inputs,
            anchor_token_id=anchor_token_id,
            anchor_weight=anchor_weight,
            use_anchor_loss=use_anchor_loss,
            encephalization_alpha=encephalization_alpha,
            target_weights=target_weights,
            temperature=temperature,
            key=key,
            mesh=mesh,
            memory_ids=memory_ids,
            memory_kv=memory_kv,
            memory_valid_mask=memory_valid_mask,
            memory_keys_pre_rotated=memory_keys_pre_rotated,
            shortcut_dropout_key=(jax.random.fold_in(shortcut_dropout_key, 11) if shortcut_dropout_key is not None else None),
        )
        return 0.5 * loss_tf + 0.5 * loss_delib

    target_dtype = params["sensory.embedding.weight"].dtype
    _remat_mode = str(remat).lower() if isinstance(remat, str) else ("true" if remat else "false")
    _is_selective_remat = (_remat_mode == "selective") and (targets is not None)
    use_remat = bool(remat) and (_remat_mode != "false") and (targets is not None)
    use_sensory_remat = use_remat and (not _is_selective_remat)

    # 0. Optional Pillar 2 sensory_kv Memory Prefix (positions 0 .. L_mem - 1)
    mem_kv, mem_valid_mask, L_mem = _prepare_sensory_memory_prefix_jax(
        params=params,
        batch_size=int(prompts.shape[0]),
        config=config,
        pad_id=pad_id,
        memory_ids=memory_ids,
        memory_kv=memory_kv,
        memory_valid_mask=memory_valid_mask,
        use_remat=use_sensory_remat,
        mesh=mesh,
    )

    # 1. Sensory Ingestion (Multimodal Images, Audio, Perceptual Flux or Text)
    sensory_tokens_list = []
    if images is not None and "image_stem.conv.weight" in params:
        p_size = getattr(config, "image_patch_size", 16) if config is not None else 16
        sensory_tokens_list.append(encode_image_stem(params, images, patch_size=p_size))
    if audio is not None and "audio_stem.conv.weight" in params:
        sensory_tokens_list.append(encode_audio_stem(params, audio))
    if perceptual_inputs is not None:
        sensory_tokens_list.append(perceptual_inputs)

    has_perceptual = len(sensory_tokens_list) > 0 and "perceptual.linear.weight" in params
    if has_perceptual:
        raw_p_flux = jnp.concatenate(sensory_tokens_list, axis=1)  # [B, P_total, v_dim]
        B_vis, P_vis, _ = raw_p_flux.shape
        vis_flux = project_perceptual(params, raw_p_flux)  # [B, P_total, surface_dim]
        w_emb = params["sensory.embedding.weight"]
        if prompts.ndim == 2 and prompts.dtype in (jnp.int32, jnp.int64):
            txt_emb = w_emb[prompts]
            combined_emb = jnp.concatenate([vis_flux, txt_emb], axis=1)
            sensory_flux, sensory_kv = encode_sensory(params, combined_emb, config=config, pos_offset=L_mem, use_remat=use_sensory_remat, mesh=mesh)
            vis_mask = jnp.ones((B_vis, P_vis), dtype=jnp.float32)
            txt_mask = (prompts != pad_id).astype(jnp.float32)
            combined_mask = jnp.concatenate([vis_mask, txt_mask], axis=1)
            total_prompt_L = L_mem + P_vis + prompts.shape[1]
            pos_idx = jnp.arange(P_vis + prompts.shape[1], dtype=jnp.float32)[None, :]
            last_valid_pos = jnp.max(jnp.where(combined_mask > 0.0, pos_idx, 0.0), axis=1, keepdims=True)
            recency_weights = jnp.exp(0.05 * (pos_idx - last_valid_pos)) * combined_mask
            weight_sum = jnp.maximum(jnp.sum(recency_weights, axis=1, keepdims=True), 1.0)
            prompt_flux = (
                jnp.sum(sensory_flux.astype(jnp.float32) * recency_weights[:, :, None], axis=1) / weight_sum
            ).astype(target_dtype)
            prompt_valid = (combined_mask > 0.0)[:, None, None, :]
            has_valid_p = jnp.any(combined_mask > 0.0, axis=1)
            resp_pos_offset = L_mem + jnp.where(has_valid_p, last_valid_pos[:, 0].astype(jnp.int32) + 1, 0)
        else:
            combined_emb = jnp.concatenate([vis_flux, prompts], axis=1)
            sensory_flux, sensory_kv = encode_sensory(params, combined_emb, config=config, pos_offset=L_mem, use_remat=use_sensory_remat, mesh=mesh)
            comb_L = combined_emb.shape[1]
            total_prompt_L = L_mem + comb_L
            pos_idx = jnp.arange(comb_L, dtype=jnp.float32)[None, :]
            recency_weights = jnp.exp(0.05 * (pos_idx - float(max(comb_L - 1, 0))))
            weight_sum = jnp.maximum(jnp.sum(recency_weights, axis=1, keepdims=True), 1.0)
            prompt_flux = (
                jnp.sum(sensory_flux.astype(jnp.float32) * recency_weights[:, :, None], axis=1) / weight_sum
            ).astype(target_dtype)
            prompt_valid = jnp.ones((B_vis, 1, 1, comb_L), dtype=bool)
            resp_pos_offset = total_prompt_L
        B = B_vis
    else:
        B, L = prompts.shape
        total_prompt_L = L_mem + L
        prompt_valid = (prompts != pad_id)[:, None, None, :]
        sensory_flux, sensory_kv = encode_sensory(
            params, prompts, config=config, pos_offset=L_mem, attn_mask=prompt_valid, use_remat=use_sensory_remat, mesh=mesh
        )
        mask_2d = (prompts != pad_id).astype(jnp.float32)  # [B, L]
        pos_idx = jnp.arange(L, dtype=jnp.float32)[None, :]  # [1, L]
        last_valid_pos = jnp.max(jnp.where(mask_2d > 0.0, pos_idx, 0.0), axis=1, keepdims=True)
        recency_weights = jnp.exp(0.05 * (pos_idx - last_valid_pos)) * mask_2d
        weight_sum = jnp.maximum(jnp.sum(recency_weights, axis=1, keepdims=True), 1.0)
        prompt_flux = (
            jnp.sum(sensory_flux.astype(jnp.float32) * recency_weights[:, :, None], axis=1) / weight_sum
        ).astype(target_dtype)
        # Per-sample response position offset equals L_mem + actual non-pad prompt length
        has_valid_p = jnp.any(mask_2d > 0.0, axis=1)
        resp_pos_offset = L_mem + jnp.where(has_valid_p, last_valid_pos[:, 0].astype(jnp.int32) + 1, 0)

    use_rope_rollout = bool(config is not None and getattr(config, "use_rope", True))
    rope_theta_rollout = config.rope_theta if config is not None else 500000.0
    delib_keys_pre_rotated = False
    if mem_kv is not None and L_mem > 0:
        if memory_keys_pre_rotated and use_rope_rollout:
            p_only_len = sensory_kv[0].shape[2]
            p_k_rot = apply_rope(
                sensory_kv[0],
                jnp.arange(p_only_len, dtype=jnp.int32) + L_mem,
                theta=rope_theta_rollout,
            )
            sensory_kv = (
                jnp.concatenate([mem_kv[0].astype(p_k_rot.dtype), p_k_rot], axis=2),
                jnp.concatenate([mem_kv[1].astype(sensory_kv[1].dtype), sensory_kv[1]], axis=2),
            )
            delib_keys_pre_rotated = True
        else:
            sensory_kv = (
                jnp.concatenate([mem_kv[0].astype(sensory_kv[0].dtype), sensory_kv[0]], axis=2),
                jnp.concatenate([mem_kv[1].astype(sensory_kv[1].dtype), sensory_kv[1]], axis=2),
            )
        prompt_valid = jnp.concatenate([mem_valid_mask, prompt_valid], axis=-1)

    num_shells = config.num_shells if config is not None else 32
    surface_dim = config.surface_dim if config is not None else 768
    vocab_size = config.vocab_size if config is not None else 32000
    thinking_cycles = config.thinking_cycles if config is not None else 4

    # Initial concentric state with radial laminar depth profile ensuring all shells receive signal
    radial_profile = _compute_radial_profile_jax(num_shells, config=config, dtype=jnp.float32)
    state = (jnp.broadcast_to(prompt_flux[:, None, :], (B, num_shells, surface_dim)).astype(jnp.float32) * radial_profile).astype(target_dtype)

    # Subconscious deliberation cycles with ACT / Calibrated Confidence-Gated PonderNet
    _want_conf_logits = bool(targets is not None and config is not None and getattr(config, "use_confidence_thinking", False))
    if _want_conf_logits:
        delib_drop_key = jax.random.fold_in(shortcut_dropout_key, 1) if shortcut_dropout_key is not None else None
        state, ponder_cost, energy_loss, delib_halt_logits = deliberate_cycles_jax(
            params,
            state,
            buffers,
            config=config,
            is_training=True,
            sensory_kv=sensory_kv,
            return_energy=True,
            mesh=mesh,
            keys_pre_rotated=delib_keys_pre_rotated,
            return_halt_logits=True,
            shortcut_dropout_key=delib_drop_key,
            attn_mask=prompt_valid,
            use_remat=use_remat,
        )
    else:
        delib_halt_logits = None
        delib_drop_key = jax.random.fold_in(shortcut_dropout_key, 1) if (targets is not None and shortcut_dropout_key is not None) else None
        state, ponder_cost, energy_loss = deliberate_cycles_jax(
            params,
            state,
            buffers,
            config=config,
            is_training=(targets is not None),
            sensory_kv=sensory_kv,
            return_energy=True,
            mesh=mesh,
            keys_pre_rotated=delib_keys_pre_rotated,
            shortcut_dropout_key=delib_drop_key,
            attn_mask=prompt_valid,
            use_remat=use_remat,
        )

    # Initial executive plan and refractory trace
    init_plan = jnp.zeros((B, surface_dim), dtype=target_dtype)
    if persona_id is not None and "motor.persona_embeddings" in params:
        p_idx = jnp.clip(persona_id, 0, params["motor.persona_embeddings"].shape[0] - 1)
        p_emb = params["motor.persona_embeddings"][p_idx].astype(target_dtype)
        p_scale = params.get("motor.persona_scale", jnp.array(0.5, dtype=jnp.float32)).astype(target_dtype)
        init_plan = init_plan + p_scale * p_emb[None, :]
    # When training (teacher-forced MLE), disable refractory penalty so loss accurately reflects true likelihood
    if targets is not None:
        init_refractory = None
        repetition_penalty = 1.0
    else:
        init_refractory = jnp.zeros((B, vocab_size), dtype=target_dtype)
    init_thought = jnp.zeros((B, surface_dim), dtype=target_dtype)

    # Pillar 2: Dynamic Answer-Anchor Loss Weighting (AALW) or Teacher Digested Weights
    if target_weights is not None:
        target_weights = target_weights[:, :target_len].astype(jnp.float32)
    elif targets is not None and use_anchor_loss:
        tgt_cur = targets[:, :target_len]
        is_anchor = (tgt_cur == anchor_token_id)
        after_anchor = (jnp.cumsum(is_anchor.astype(jnp.int32), axis=-1) > 0)
        has_anchor = jnp.any(is_anchor, axis=-1, keepdims=True)
        base_w = jnp.where(has_anchor, jnp.where(after_anchor, anchor_weight, 1.0), anchor_weight)
        valid_mask = (tgt_cur >= 0) & (tgt_cur != -100)
        target_weights = jnp.where(valid_mask, base_w, 0.0).astype(jnp.float32)
    elif targets is not None:
        target_weights = (targets[:, :target_len] >= 0).astype(jnp.float32)
    else:
        target_weights = None

    # Build strictly non-leaking prev_tokens[0..target_len-1] aligned 1:1 with emission step 0..target_len-1
    if feedback_tokens is None and targets is not None:
        bos_pad = jnp.full((B, 1), -100, dtype=targets.dtype)
        if target_len > 1:
            prev_tokens = jnp.concatenate([bos_pad, targets[:, :target_len - 1]], axis=1)
        else:
            prev_tokens = bos_pad[:, :target_len]
    elif feedback_tokens is not None:
        fb_slice = feedback_tokens[:, :target_len]
        if feedback_is_shifted:
            prev_tokens = fb_slice
        else:
            bos_pad = jnp.full((B, 1), -100, dtype=fb_slice.dtype)
            prev_tokens = jnp.concatenate([bos_pad, fb_slice[:, :target_len - 1]], axis=1) if target_len > 1 else bos_pad[:, :target_len]
    else:
        prev_tokens = None

    # Track independent tri-head affine scale specialization strictly without target leakage
    th_start = (getattr(config, "think_token_id", None) or 29) if config is not None else 29
    th_end = (getattr(config, "think_end_token_id", None) or 30) if config is not None else 30
    act_start = (getattr(config, "tool_token_id", None) or getattr(config, "act_token_id", None) or 31) if config is not None else 31
    act_end = (getattr(config, "tool_end_token_id", None) or getattr(config, "act_end_token_id", None) or 32) if config is not None else 32

    # Check whether prompt had unclosed think or act tokens
    if prompts is not None and prompts.ndim == 2:
        prompt_th_unclosed = (jnp.sum(prompts == th_start, axis=-1) > jnp.sum(prompts == th_end, axis=-1))
        prompt_ac_unclosed = (jnp.sum(prompts == act_start, axis=-1) > jnp.sum(prompts == act_end, axis=-1))
    else:
        prompt_th_unclosed = jnp.zeros((B,), dtype=bool)
        prompt_ac_unclosed = jnp.zeros((B,), dtype=bool)

    aff_base = params["motor.affine_scale"][None, None, :].astype(target_dtype)
    aff_th = params.get("motor.affine_think")
    aff_ac = params.get("motor.affine_act")
    aff_an = params.get("motor.affine_answer")
    if prev_tokens is not None and aff_th is not None and aff_ac is not None and aff_an is not None:
        is_th_start = (prev_tokens == th_start).astype(jnp.int32)
        is_th_end = (prev_tokens == th_end).astype(jnp.int32)
        is_ac_start = (prev_tokens == act_start).astype(jnp.int32)
        is_ac_end = (prev_tokens == act_end).astype(jnp.int32)

        th_depth = jnp.cumsum(is_th_start - is_th_end, axis=-1) + prompt_th_unclosed[:, None].astype(jnp.int32)
        in_th = th_depth > 0

        ac_depth = jnp.cumsum(is_ac_start - is_ac_end, axis=-1) + prompt_ac_unclosed[:, None].astype(jnp.int32)
        in_ac = ac_depth > 0

        in_an = (~in_th) & (~in_ac)

        m_th = in_th[:, :, None].astype(target_dtype)
        m_ac = in_ac[:, :, None].astype(target_dtype)
        m_an = in_an[:, :, None].astype(target_dtype)

        head_mod = (
            m_th * aff_th[None, None, :].astype(target_dtype)
            + m_ac * aff_ac[None, None, :].astype(target_dtype)
            + m_an * aff_an[None, None, :].astype(target_dtype)
        )
        per_token_affine = aff_base * head_mod
    else:
        per_token_affine = aff_base

    prompt_k, prompt_v = sensory_kv
    num_heads = prompt_k.shape[1]
    head_dim = prompt_k.shape[3]

    if prev_tokens is not None:
        safe_feed = jnp.maximum(prev_tokens, 0)
        valid_feed = (prev_tokens >= 0)[:, :, None].astype(target_dtype)
        target_valid = (prev_tokens >= 0)[:, None, None, :]  # [B, 1, 1, target_len]
        eg_prefix_toks = (
            prompts[:, -3:]
            if (prompts is not None and prompts.ndim == 2 and prompts.dtype in (jnp.int32, jnp.int64))
            else None
        )
        _tail_len = target_len - 1
        _pad_tail = (128 - (_tail_len % 128)) % 128 if _tail_len >= 127 else 0
        if feedback_tokens is None or (not feedback_is_shifted):
            # Slot 0 is statically -100 (silence). Encoding safe_feed[:, 1:] with attn_mask=None
            # prevents slot-0 contamination while preserving fused zero-HBM TPU dot_product_attention.
            # When _tail_len >= 127 (e.g. 2047 -> 2048), pad trailing dummy slot for 128-aligned MXU/FlashAttention;
            # both causal attention and causal Engram strictly ignore trailing dummy positions.
            if target_len > 1:
                _tail_in = (
                    jnp.concatenate([safe_feed[:, 1:], jnp.zeros((B, _pad_tail), dtype=safe_feed.dtype)], axis=1)
                    if _pad_tail > 0
                    else safe_feed[:, 1:]
                )
                tf_flux_tail, (tf_k_tail, tf_v_tail) = encode_sensory(
                    params,
                    _tail_in,
                    config=config,
                    pos_offset=resp_pos_offset + 1,
                    is_causal=True,
                    attn_mask=None,
                    use_remat=use_sensory_remat,
                    mesh=mesh,
                    prefix_tokens=eg_prefix_toks,
                )
                if _pad_tail > 0:
                    tf_flux_tail = tf_flux_tail[:, :_tail_len, :]
                    tf_k_tail = tf_k_tail[:, :, :_tail_len, :]
                    tf_v_tail = tf_v_tail[:, :, :_tail_len, :]
                tf_flux = jnp.concatenate([jnp.zeros((B, 1, surface_dim), dtype=tf_flux_tail.dtype), tf_flux_tail], axis=1)
                tf_k = jnp.concatenate([jnp.zeros((B, num_heads, 1, head_dim), dtype=tf_k_tail.dtype), tf_k_tail], axis=2)
                tf_v = jnp.concatenate([jnp.zeros((B, num_heads, 1, head_dim), dtype=tf_v_tail.dtype), tf_v_tail], axis=2)
            else:
                tf_flux = jnp.zeros((B, 1, surface_dim), dtype=target_dtype)
                tf_k = jnp.zeros((B, num_heads, 1, head_dim), dtype=target_dtype)
                tf_v = jnp.zeros((B, num_heads, 1, head_dim), dtype=target_dtype)
        else:
            # Shifted feedback: keep safe_feed[:, 1:] fast path when slot 0 is silence (-100) across batch;
            # otherwise encode all slots including slot 0 with target_valid masking.
            if target_len > 1:
                def _enc_shifted_sil0(_):
                    _tail_in = (
                        jnp.concatenate([safe_feed[:, 1:], jnp.zeros((B, _pad_tail), dtype=safe_feed.dtype)], axis=1)
                        if _pad_tail > 0 else safe_feed[:, 1:]
                    )
                    _tail_mask_base = target_valid[:, :, :, 1:].at[:, :, :, 0].set(True)
                    _tail_mask = (
                        jnp.concatenate([_tail_mask_base, jnp.zeros((B, 1, 1, _pad_tail), dtype=jnp.bool_)], axis=-1)
                        if _pad_tail > 0 else _tail_mask_base
                    )
                    _f, (_k, _v) = encode_sensory(
                        params, _tail_in, config=config, pos_offset=resp_pos_offset + 1,
                        is_causal=True, attn_mask=_tail_mask, use_remat=use_sensory_remat,
                        mesh=mesh, prefix_tokens=eg_prefix_toks,
                    )
                    if _pad_tail > 0:
                        _f, _k, _v = _f[:, :_tail_len, :], _k[:, :, :_tail_len, :], _v[:, :, :_tail_len, :]
                    return (
                        jnp.concatenate([jnp.zeros((B, 1, surface_dim), dtype=target_dtype), _f.astype(target_dtype)], axis=1),
                        jnp.concatenate([jnp.zeros((B, num_heads, 1, head_dim), dtype=target_dtype), _k.astype(target_dtype)], axis=2),
                        jnp.concatenate([jnp.zeros((B, num_heads, 1, head_dim), dtype=target_dtype), _v.astype(target_dtype)], axis=2),
                    )

                def _enc_shifted_full(_):
                    _f, (_k, _v) = encode_sensory(
                        params, safe_feed, config=config, pos_offset=resp_pos_offset,
                        is_causal=True, attn_mask=target_valid, use_remat=use_sensory_remat,
                        mesh=mesh, prefix_tokens=eg_prefix_toks,
                    )
                    return _f.astype(target_dtype), _k.astype(target_dtype), _v.astype(target_dtype)

                tf_flux, tf_k, tf_v = lax.cond(jnp.all(prev_tokens[:, 0] < 0), _enc_shifted_sil0, _enc_shifted_full, None)
            else:
                def _enc_shifted_one(_):
                    _f, (_k, _v) = encode_sensory(
                        params, safe_feed, config=config, pos_offset=resp_pos_offset,
                        is_causal=True, attn_mask=target_valid, use_remat=use_sensory_remat,
                        mesh=mesh, prefix_tokens=eg_prefix_toks,
                    )
                    return _f.astype(target_dtype), _k.astype(target_dtype), _v.astype(target_dtype)

                tf_flux, tf_k, tf_v = lax.cond(
                    jnp.all(prev_tokens[:, 0] < 0),
                    lambda _: (
                        jnp.zeros((B, 1, surface_dim), dtype=target_dtype),
                        jnp.zeros((B, num_heads, 1, head_dim), dtype=target_dtype),
                        jnp.zeros((B, num_heads, 1, head_dim), dtype=target_dtype),
                    ),
                    _enc_shifted_one,
                    None,
                )
        valid_kv = (prev_tokens >= 0)[:, None, :, None].astype(target_dtype)
        tf_flux = (tf_flux * valid_feed).astype(target_dtype)
        tf_k = (tf_k * valid_kv).astype(target_dtype)
        tf_v = (tf_v * valid_kv).astype(target_dtype)

        # Causal Key/Value Accumulation:
        # Prompt keys [B, H, total_prompt_L, head_dim] + prev_tokens keys [B, H, target_len, head_dim]
        # When prompt_k (mem_kv + prompt) is already RoPE-rotated, rotate only the unrotated tf_k suffix
        # at offset total_prompt_L so downstream _emit and pure_teacher_forcing never double-rotate keys.
        if delib_keys_pre_rotated and config is not None and config.use_rope:
            tf_k_aligned = apply_rope(
                tf_k,
                total_prompt_L + jnp.arange(tf_k.shape[2], dtype=jnp.int32),
                theta=config.rope_theta,
            ).astype(prompt_k.dtype)
        else:
            tf_k_aligned = tf_k
        causal_keys = jnp.concatenate([prompt_k, tf_k_aligned], axis=2)
        causal_values = jnp.concatenate([prompt_v, tf_v], axis=2)

        all_valid = jnp.concatenate([prompt_valid, target_valid], axis=-1)  # [B, 1, 1, total_prompt_L + target_len]
    else:
        causal_keys, causal_values = prompt_k, prompt_v
        tf_flux = jnp.zeros((B, target_len, surface_dim), dtype=target_dtype)
        all_valid = prompt_valid

    def _emit(carry, step_idx):
        cur_state, cur_trace, cur_plan, prev_thought = carry
        tf_aud = tf_flux[:, step_idx, :]
        internal_feed = jnp.where(step_idx == 0, 0.0, prev_thought)

        if deliberation_mode == "interleaved":
            is_delib = (step_idx % interleave_stride) == 1
            step_p = jnp.where(is_delib, sampling_p, 1.0)
            feed = step_p * tf_aud + (1.0 - step_p) * internal_feed
        elif deliberation_mode == "predictive_coding":
            feed = jnp.where(step_idx == 0, tf_aud, internal_feed + predictive_gain * (tf_aud - internal_feed))
        else:
            feed = sampling_p * tf_aud + (1.0 - sampling_p) * internal_feed

        # Causal Attention Mask: prev_tokens[0..step_idx] (up to total_prompt_L + step_idx) strictly precede targets[step_idx]
        total_len = causal_keys.shape[2]
        pos = jnp.arange(total_len)
        causal_mask = (pos <= (total_prompt_L + step_idx))[None, None, None, :]
        step_mask = all_valid & causal_mask

        step_aff = per_token_affine[:, step_idx, :] if per_token_affine is not None else None
        logits, nxt_s, nxt_t, nxt_p = emit_step(
            params,
            cur_state,
            (causal_keys, causal_values),
            cur_plan,
            cur_trace,
            step_idx,
            buffers,
            config=config,
            auditory_feedback=feed,
            repetition_penalty=repetition_penalty,
            attn_mask=step_mask,
            encephalization_alpha=encephalization_alpha,
            query_position=total_prompt_L + step_idx,
            affine_scale=step_aff,
            keys_pre_rotated=delib_keys_pre_rotated,
        )

        # Scheduled sampling re-afference using full sensory encoder (position + SwiGLU aligned)
        if pitfall_prob > 0.0:
            top2 = lax.top_k(logits, 2)[1]
            hash_val = jnp.sin(step_idx * 12.9898 + 78.233) * 43758.5453
            pitfall_mask = (hash_val - jnp.floor(hash_val)) < pitfall_prob
            tok_idx = lax.stop_gradient(jnp.where(pitfall_mask, top2[:, 1], top2[:, 0]))
        else:
            tok_idx = lax.stop_gradient(jnp.argmax(logits, axis=-1))
        tok_flux, _ = encode_sensory(params, tok_idx[:, None], config=config, pos_offset=total_prompt_L + step_idx)
        nxt_thought = lax.stop_gradient(tok_flux[:, 0, :]).astype(target_dtype)

        # Enforce exact carry type alignment
        nxt_s = nxt_s.astype(target_dtype)
        nxt_p = nxt_p.astype(target_dtype)
        if nxt_t is not None:
            nxt_t = nxt_t.astype(target_dtype)

        if targets is not None:
            cur_target = targets[:, step_idx]
            logits_f32 = logits.astype(jnp.float32)
            lse = jax.nn.logsumexp(logits_f32, axis=-1)
            safe_targets = jnp.maximum(cur_target, 0)
            tgt_logits = jnp.take_along_axis(logits_f32, safe_targets[:, None], axis=-1).squeeze(-1)
            ce_c = lse - tgt_logits
            mask_t = (cur_target >= 0).astype(jnp.float32)
            cur_w = target_weights[:, step_idx] if target_weights is not None else mask_t
            eff_w = mask_t * cur_w
            step_loss, _ = _compute_token_ce_and_z_loss(ce_c, lse, mask_t, eff_w, config)
            if deliberation_mode == "predictive_coding":
                thought_err = jnp.mean((prev_thought.astype(jnp.float32) - lax.stop_gradient(tf_aud.astype(jnp.float32))) ** 2, axis=-1)
                step_loss = step_loss + (0.1 * thought_err * eff_w * (step_idx > 0).astype(jnp.float32))
            return (nxt_s, nxt_t, nxt_p, nxt_thought), (step_loss, eff_w, ce_c * eff_w)

        return (nxt_s, nxt_t, nxt_p, nxt_thought), logits

    # Autoregressive Generation Engine with Unified Pre-Rotated Causal Motor + Sensory KV Cache
    if targets is None and feedback_tokens is None:
        num_sens_layers = max(1, int(getattr(config, "num_sensory_layers", 1))) if config is not None else 1
        use_rope_gen = bool(config is not None and config.use_rope)
        rope_theta_gen = config.rope_theta if config is not None else 500000.0
        total_kv_len = total_prompt_L + target_len
        prompt_k_rot = (
            prompt_k
            if (delib_keys_pre_rotated or not use_rope_gen)
            else apply_rope(prompt_k, jnp.arange(total_prompt_L, dtype=jnp.int32), theta=rope_theta_gen)
        )
        init_full_k = jnp.zeros((B, num_heads, total_kv_len, head_dim), dtype=target_dtype).at[:, :, :total_prompt_L, :].set(
            prompt_k_rot.astype(target_dtype)
        )
        init_full_v = jnp.zeros((B, num_heads, total_kv_len, head_dim), dtype=target_dtype).at[:, :, :total_prompt_L, :].set(
            prompt_v.astype(target_dtype)
        )
        init_full_k = constrain_sharding(init_full_k, ("fsdp", "mp", None, None), mesh)
        init_full_v = constrain_sharding(init_full_v, ("fsdp", "mp", None, None), mesh)
        init_sens_k_buf = jnp.zeros((num_sens_layers, B, num_heads, target_len, head_dim), dtype=target_dtype)
        init_sens_v_buf = jnp.zeros((num_sens_layers, B, num_heads, target_len, head_dim), dtype=target_dtype)
        init_sens_valid = jnp.zeros((B, 1, 1, target_len), dtype=bool)
        # Align with prev_tokens: slot 0 is the step-0 silence placeholder (masked out)
        target_gen_valid = jnp.concatenate(
            [jnp.zeros((B, 1, 1, 1), dtype=bool), jnp.ones((B, 1, 1, max(0, target_len - 1)), dtype=bool)], axis=-1
        ) if target_len > 1 else jnp.zeros((B, 1, 1, 1), dtype=bool)
        gen_valid = jnp.concatenate([prompt_valid, target_gen_valid], axis=-1)
        pos_kv_all = jnp.arange(total_kv_len, dtype=jnp.int32)

        init_engram_ctx_gen = init_engram_context_jax(
            B,
            config=config,
            prompt_ids=(prompts if (prompts is not None and prompts.ndim == 2 and prompts.dtype in (jnp.int32, jnp.int64)) else None),
        )

        def _emit_gen(carry, step_idx):
            cur_state, cur_trace, cur_plan, prev_thought, full_k_buf, full_v_buf, sens_k_buf, sens_v_buf, sens_valid, mode_th, mode_ac, eg_ctx = carry
            internal_feed = jnp.where(step_idx == 0, 0.0, prev_thought)
            step_mask = gen_valid & (pos_kv_all <= (total_prompt_L + step_idx))[None, None, None, :]

            if aff_th is not None and aff_ac is not None and aff_an is not None:
                head_mod = jnp.where(
                    mode_th[:, None],
                    aff_th[None, :],
                    jnp.where(
                        mode_ac[:, None],
                        aff_ac[None, :],
                        aff_an[None, :]
                    )
                ).astype(target_dtype)
                active_affine = aff_base.squeeze(1) * head_mod
            else:
                active_affine = aff_base.squeeze(1)

            logits, nxt_s, nxt_t, nxt_p = emit_step(
                params,
                cur_state,
                (full_k_buf, full_v_buf),
                cur_plan,
                cur_trace,
                step_idx,
                buffers,
                config=config,
                auditory_feedback=internal_feed,
                repetition_penalty=repetition_penalty,
                attn_mask=step_mask,
                encephalization_alpha=encephalization_alpha,
                query_position=total_prompt_L + step_idx,
                affine_scale=active_affine,
                keys_pre_rotated=True,
                mesh=mesh,
            )

            if temperature is not None and key is not None:
                step_key = jax.random.fold_in(key, step_idx)
                temp_f = jnp.asarray(temperature, dtype=jnp.float32)
                safe_temp = jnp.maximum(temp_f, 1e-4)
                scaled_logits = logits.astype(jnp.float32) / safe_temp
                sampled_tok = lax.stop_gradient(jax.random.categorical(step_key, scaled_logits, axis=-1))
                greedy_tok = lax.stop_gradient(jnp.argmax(logits, axis=-1))
                tok_idx = jnp.where(temp_f > 1e-4, sampled_tok, greedy_tok)
            else:
                tok_idx = lax.stop_gradient(jnp.argmax(logits, axis=-1))

            if seed_token_id is not None:
                tok_idx = jnp.where(
                    step_idx == 0,
                    jnp.asarray(seed_token_id, dtype=tok_idx.dtype),
                    tok_idx,
                )
            if prefill_tokens is not None:
                safe_pf_idx = jnp.minimum(step_idx, prefill_tokens.shape[1] - 1)
                pf_tok = prefill_tokens[:, safe_pf_idx]
                eff_pf_len = prefill_tokens.shape[1] if prefill_len is None else prefill_len
                eff_pf_len_arr = jnp.asarray(eff_pf_len, dtype=jnp.int32)
                is_pf_1d = (
                    (step_idx < eff_pf_len_arr)
                    if eff_pf_len_arr.ndim > 0
                    else jnp.broadcast_to(step_idx < eff_pf_len_arr, (B,))
                )
                tok_idx = jnp.where(is_pf_1d, pf_tok, tok_idx)
                # Keep refractory trace clean during prompt prefill (matches training where refractory_trace=None)
                nxt_t = jnp.where(is_pf_1d[:, None], cur_trace, nxt_t)
            # Insert at slot step_idx + 1 to align 1:1 with prev_tokens[1..] and run full cached sensory self-attention
            update_slot = jnp.minimum(step_idx + 1, target_len - 1)
            nxt_sens_valid = sens_valid.at[:, :, :, update_slot].set(True)
            sens_mask = nxt_sens_valid & (jnp.arange(target_len, dtype=jnp.int32)[None, None, None, :] <= update_slot)
            tok_flux, (new_k, new_v), nxt_sens_k, nxt_sens_v = _encode_sensory_cached_step(
                params,
                tok_idx[:, None],
                resp_pos_offset + step_idx + 1,
                sens_k_buf,
                sens_v_buf,
                sens_mask,
                config=config,
                cache_slot=update_slot,
                engram_ctx_tokens=eg_ctx,
            )
            nxt_eg_ctx = roll_engram_context_jax(eg_ctx, tok_idx)
            nxt_thought = lax.stop_gradient(tok_flux[:, 0, :]).astype(target_dtype)
            kv_write_pos = total_prompt_L + update_slot
            new_k_rot = apply_rope(new_k, kv_write_pos, theta=rope_theta_gen) if use_rope_gen else new_k
            new_k_rot = lax.stop_gradient(new_k_rot).astype(target_dtype)
            new_v = lax.stop_gradient(new_v).astype(target_dtype)
            nxt_sens_k = lax.stop_gradient(nxt_sens_k).astype(target_dtype)
            nxt_sens_v = lax.stop_gradient(nxt_sens_v).astype(target_dtype)

            nxt_full_k = lax.dynamic_update_slice(full_k_buf, new_k_rot, (0, 0, kv_write_pos, 0))
            nxt_full_v = lax.dynamic_update_slice(full_v_buf, new_v, (0, 0, kv_write_pos, 0))

            nxt_mode_th = (mode_th | (tok_idx == th_start)) & (tok_idx != th_end)
            nxt_mode_ac = (mode_ac | (tok_idx == act_start)) & (tok_idx != act_end)

            return (
                nxt_s.astype(target_dtype),
                nxt_t,
                nxt_p.astype(target_dtype),
                nxt_thought,
                nxt_full_k,
                nxt_full_v,
                nxt_sens_k,
                nxt_sens_v,
                nxt_sens_valid,
                nxt_mode_th,
                nxt_mode_ac,
                nxt_eg_ctx,
            ), (logits, tok_idx)

        _, (all_logits, all_toks) = lax.scan(
            _emit_gen,
            (
                state,
                init_refractory,
                init_plan,
                init_thought,
                init_full_k,
                init_full_v,
                init_sens_k_buf,
                init_sens_v_buf,
                init_sens_valid,
                prompt_th_unclosed,
                prompt_ac_unclosed,
                init_engram_ctx_gen,
            ),
            jnp.arange(target_len, dtype=jnp.int32),
        )
        if return_tokens:
            return jnp.swapaxes(all_logits, 0, 1), jnp.swapaxes(all_toks, 0, 1)
        return jnp.swapaxes(all_logits, 0, 1)

    # Use activation checkpointing (remat) for training to reduce HBM activation memory
    use_remat = bool(remat) and (_remat_mode != "false") and (targets is not None)
    use_per_tok_eff_cfg = bool(getattr(config, "use_per_token_efference", False)) if config is not None else False
    use_cent_readout_cfg = bool(getattr(config, "use_centralized_readout", True)) if config is not None else False
    use_sync_inward_cfg = bool(getattr(config, "use_sync_inward_cascade", False)) if config is not None else False
    # Vectorized Pure-TF precomputes cross-resonance queries before the token scan, which is
    # valid only when the query source shell is invariant across steps. When num_shells == 1 or
    # efference mutates S_0 (which also enters post-cascade surface when use_sync_inward_cascade=True),
    # cross-resonance depends serially on prior motor states -> use _emit.
    is_pure_tf = (
        (targets is not None)
        and (num_shells >= 2)
        and (not (use_per_tok_eff_cfg and (use_cent_readout_cfg or use_sync_inward_cfg)))
        and (
            pure_teacher_forcing is True
            or (
                (pure_teacher_forcing is not False)
                and (deliberation_mode in ("teacher_forcing", "pure_tf"))
            )
        )
    )

    if is_pure_tf:
        T = int(target_len)
        use_cent_readout = use_cent_readout_cfg
        use_core_coupling = bool(getattr(config, "use_sensory_core_coupling", False))
        use_par_plan = bool(getattr(config, "use_parallel_plan_scan", False)) and (not getattr(config, "use_per_token_efference", False))
        samp_p_f32 = jnp.clip(jnp.asarray(sampling_p, dtype=jnp.float32), 0.0, 1.0)
        samp_p_dt = samp_p_f32.astype(target_dtype)
        one_minus_p_dt = (1.0 - samp_p_f32).astype(target_dtype)
        use_self_feed_tf = (
            isinstance(sampling_p, jax.Array)
            or (float(sampling_p) < 1.0 - 1e-4)
        )

        # 1. Precompute all T normalized phase clocks and motor surface vectors outside scan
        max_phase = params["motor.phase_embed.weight"].shape[0]
        p_indices = jnp.clip(jnp.arange(T), 0, max_phase - 1)
        phases = params["motor.phase_embed.weight"][p_indices].astype(jnp.float32)
        p_norms = jnp.maximum(jnp.linalg.norm(phases, axis=-1, keepdims=True), 1e-6)
        p_scale_val = jnp.clip(
            params.get("motor.phase_scale", jnp.array(2.0, dtype=jnp.float32)), 0.05, 5.0
        ).astype(jnp.float32)
        p_scaled_all = (phases * (p_scale_val / p_norms)).astype(target_dtype)  # [T, D]

        use_shell_tap = getattr(config, "use_shell_tap", True) and (not use_cent_readout)
        use_balanced_shell_ro = bool(getattr(config, "use_balanced_shell_readout", False))
        w_shell_t = params["motor.shell_proj.weight"].T
        shell_scale_raw_dt = params["motor.shell_scale"].astype(target_dtype)
        if use_shell_tap:
            shell_weights = jax.nn.softmax(params["motor.shell_score"].astype(jnp.float32), axis=0).astype(target_dtype)
            norm_factor = math.sqrt(float(num_shells))
            shell_scale = (shell_scale_raw_dt * norm_factor).astype(target_dtype)
            w_shell_scaled = (w_shell_t * shell_scale).astype(target_dtype)
        else:
            shell_weights = jnp.zeros(num_shells, dtype=target_dtype)
            w_shell_scaled = jnp.zeros_like(w_shell_t)

        total_len = causal_keys.shape[2]
        keys_att = (
            causal_keys
            if (delib_keys_pre_rotated or config is None or not config.use_rope)
            else apply_rope(causal_keys, jnp.arange(total_len, dtype=jnp.int32), theta=config.rope_theta)
        )
        top_k_res = getattr(config, "top_k_resonance", 0) if config is not None else 0
        # When total_prompt_L == 1 and slot total_prompt_L (prev_tokens[:, 0] == -100) is statically False,
        # drop that single dead KV slot after RoPE alignment so Q_len == K_len == T (e.g. 2048 == 2048)
        # with query_pos_offset == 0 -> exact 128-aligned zero-pad TPU FlashAttention in probe & resonance!
        if (prev_tokens is not None) and (feedback_tokens is None or (not feedback_is_shifted)) and (total_prompt_L == 1) and (total_len > 1):
            dpa_keys = jnp.concatenate([keys_att[:, :, :1, :], keys_att[:, :, 2:, :]], axis=2)
            dpa_values = jnp.concatenate([causal_values[:, :, :1, :], causal_values[:, :, 2:, :]], axis=2)
            dpa_valid = jnp.concatenate([all_valid[:, :, :, :1], all_valid[:, :, :, 2:]], axis=-1)
            dpa_q_offset = 0
        else:
            dpa_keys = keys_att
            dpa_values = causal_values
            dpa_valid = all_valid
            dpa_q_offset = total_prompt_L
        mot_balance_loss = jnp.array(0.0, dtype=jnp.float32)
        fast_exit_logits_all = None

        if use_core_coupling:
            # T-chunked parallel per-token concentric core coupling from teacher-forced tf_flux.
            # Broadcasts `state` INSIDE the checkpointed chunk body rather than materializing
            # [B*T, K, D] upfront (saves 6.4+ GB/TPU on v5_base) and keeps axis 0 sharded on "fsdp".
            rad_prof = _compute_radial_profile_jax(num_shells, config=config, dtype=target_dtype)
            tf_seq_dt = constrain_sharding(tf_flux.astype(target_dtype), ("fsdp", None, None), mesh)
            fsdp_size = 1
            if mesh is not None:
                fsdp_size, _ = get_mesh_axis_sizes(mesh)
            local_b = max(1, B // max(1, fsdp_size))
            max_local_bt = 512 if num_shells >= 32 else (1024 if num_shells >= 16 else 2048)
            _n_delib_cpl = max(1, int(getattr(config, "thinking_cycles", 1)))
            if use_remat and _n_delib_cpl > 1:
                max_local_bt = max_local_bt * 4
            max_t_chunk = max(1, max_local_bt // local_b)
            if T <= max_t_chunk:
                t_chunk = T
            else:
                t_chunk = next(
                    (c for c in (2048, 1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1) if c <= max_t_chunk and T % c == 0),
                    1,
                )

            use_delib_probe_cpl = (
                bool(getattr(config, "use_deliberation_probe", False))
                and ("core.deliberation_probe.weight" in params)
                and ("core.deliberation_probe_norm.weight" in params)
            )
            use_dual_ground = bool(getattr(config, "use_dual_evidence_grounding", True)) and ("core.evidence_core_gate" in params)
            beta_core_val = (
                jnp.tanh(params.get("core.evidence_core_gate", jnp.zeros(1, dtype=jnp.float32))).astype(target_dtype)
                if use_dual_ground
                else jnp.zeros(1, dtype=target_dtype)
            )
            ev_scale_val = float(getattr(config, "sensory_evidence_core_scale", 0.05))

            if use_delib_probe_cpl:
                if getattr(config, "use_core_inquiry", True):
                    probe_in_all = state[:, None, 0, :] + (0.1 * tf_seq_dt * rad_prof[0, 0, 0])
                else:
                    probe_in_all = jnp.mean(state, axis=1)[:, None, :] + (0.1 * tf_seq_dt * jnp.mean(rad_prof))

                def _parallel_delib_probe(p_in_all):
                    qp_all = jnp.matmul(p_in_all, params["core.deliberation_probe.weight"].T).reshape(B, T, num_heads, head_dim)
                    qp_all = jnp.swapaxes(qp_all, 1, 2)
                    if config is not None and config.use_rope:
                        qp_all = apply_rope(qp_all, total_prompt_L + jnp.arange(T, dtype=jnp.int32), theta=config.rope_theta)
                    p_heads = _chunked_mha_jax(
                        qp_all,
                        dpa_keys,
                        dpa_values,
                        attn_mask=dpa_valid,
                        is_causal=True,
                        query_pos_offset=dpa_q_offset,
                        top_k_res=top_k_res,
                        chunk_size=512,
                        use_remat=use_remat,
                        mesh=mesh,
                    )
                    return rms_norm(p_heads, params["core.deliberation_probe_norm.weight"])

                # Single-level remat lives inside _chunked_mha_jax's 512-token chunk scan
                # (zero nested double-remat, 4x lower peak attention HBM during backprop).
                probe_seq = constrain_sharding(_parallel_delib_probe(probe_in_all), ("fsdp", None, None), mesh)
            else:
                probe_seq = None

            n_delib_so = max(1, int(getattr(config, "thinking_cycles", 1)))
            raw_bptt_so = int(getattr(config, "thinking_bptt_cycles", 0))
            bptt_cut_so = (n_delib_so - raw_bptt_so) if (targets is not None and 0 < raw_bptt_so < n_delib_so) else 0
            use_shell_outer = (
                use_sync_inward_cfg
                and ("core.sync_inward_alpha" in params)
                and (num_shells >= 2)
            )

            if use_shell_outer:
                # Shell-outer per-token core coupling (Transformer layer-major execution):
                # Processes up to 4096..16384 local tokens per block through Shell K-1 -> 0 so each
                # shell's weights load from HBM once per block at full MXU saturation, with per-shell
                # jax.checkpoint (zero nested remat) and linear shortcut-tract / shell-tap folding
                # (zero [K, B, T, D] st_out copy and 1 shell_tap matmul instead of K).
                K_so = num_shells
                src_idx_so, dst_idx_so = buffers
                alphas_so = _effective_sync_inward_alphas(params, config, target_dtype)
                betas_so = jax.nn.sigmoid(params["core.sync_inward_beta"]).astype(target_dtype)
                s_mix_so = _effective_shortcut_mix_scale(params, config, target_dtype)
                use_swiglu_so = bool(getattr(config, "use_swiglu", True))
                use_convex_inward_so = bool(getattr(config, "use_convex_inward_cascade", False))
                sync_norm_w_so = params["core.sync_inward_norm.weight"]
                phi_g_so = params["core.sync_inward_phi.w_gate"]
                phi_v_so = params["core.sync_inward_phi.w_val"]
                phi_d_so = params["core.sync_inward_phi.w_down"]
                intra_n_so = params["core.intra_norms.weight"]
                intra_g_so = params["core.intra_swiglu.w_gate"]
                intra_v_so = params["core.intra_swiglu.w_val"]
                intra_d_so = params["core.intra_swiglu.w_down"]
                gains_so = _effective_shell_gains(params, config, target_dtype)
                rad_norm_w_so = params["core.radial_norm.weight"]

                tf_drop_key_base = jax.random.fold_in(shortcut_dropout_key, 2) if shortcut_dropout_key is not None else None
                tf_drop_key = (
                    jax.random.fold_in(tf_drop_key_base, n_delib_so - 1)
                    if (tf_drop_key_base is not None and n_delib_so > 1)
                    else tf_drop_key_base
                )
                t_total_so = int(params["core.shortcut_gate"].shape[0])
                is_low_rank_so = ("core.shortcut_down" in params) and ("core.shortcut_up" in params)
                use_dyn_mot_so = (
                    config is not None
                    and getattr(config, "use_dynamic_mot", False)
                    and ("core.shortcut_router.weight" in params)
                )
                use_fast_exit_so = (
                    config is not None
                    and bool(getattr(config, "use_shortcut_fast_exit", False))
                    and ("core.shortcut_fast_gate.weight" in params)
                    and ("core.shortcut_fast_down" in params)
                    and ("core.shortcut_fast_up" in params)
                )
                fast_drop_key_so = jax.random.fold_in(tf_drop_key, 777) if tf_drop_key is not None else None
                inner_end_so = max(2, K_so // 2)
                raw_score_so = params.get("motor.shell_score")
                if raw_score_so is not None and raw_score_so.shape[0] >= inner_end_so:
                    inner_w_so = jax.nn.softmax(raw_score_so[1:inner_end_so].astype(jnp.float32), axis=0)
                else:
                    inner_w_so = jnp.full((inner_end_so - 1,), 1.0 / float(inner_end_so - 1), dtype=jnp.float32)
                sf_shell_w_so = jnp.zeros((K_so,), dtype=jnp.float32).at[1:inner_end_so].set(inner_w_so)
                sp_shell_w_so = shell_weights.astype(jnp.float32) if use_shell_tap else jnp.zeros((K_so,), dtype=jnp.float32)
                c0_shell_w_so = jnp.zeros((K_so,), dtype=jnp.float32).at[0].set(1.0)

                if not use_dyn_mot_so:
                    cond_so_f32 = _apply_shortcut_tract_dropout(
                        jax.nn.sigmoid(_effective_shortcut_gate(params, config)),
                        config,
                        tf_drop_key,
                    )
                    if config is not None and getattr(config, "use_sparse_mot", False):
                        k_tr_so = min(int(getattr(config, "top_k_tracts", 8)), cond_so_f32.shape[0])
                        if k_tr_so < cond_so_f32.shape[0]:
                            tr_cond_f32, tr_idx_so = lax.top_k(cond_so_f32, k_tr_so)
                            tr_cond_so = _cap_shortcut_conductances(tr_cond_f32, config).astype(target_dtype)
                            tr_src_so = src_idx_so[tr_idx_so]
                            tr_dst_so = dst_idx_so[tr_idx_so]
                        else:
                            tr_cond_so = _cap_shortcut_conductances(cond_so_f32, config).astype(target_dtype)
                            tr_idx_so, tr_src_so, tr_dst_so = None, src_idx_so, dst_idx_so
                    else:
                        tr_cond_so = _cap_shortcut_conductances(cond_so_f32, config).astype(target_dtype)
                        tr_idx_so, tr_src_so, tr_dst_so = None, src_idx_so, dst_idx_so
                    tr_scale_so = (s_mix_so * tr_cond_so).astype(target_dtype)
                    tr_w_c0_so = c0_shell_w_so[tr_dst_so]
                    tr_w_sf_so = sf_shell_w_so[tr_dst_so]
                    tr_w_sp_so = sp_shell_w_so[tr_dst_so]

                state_rev_so = jnp.swapaxes(state[:, :-1, :], 0, 1)[::-1]  # [K-1, B, D]
                rad_rev_so = rad_prof[0, :-1, 0][::-1]  # [K-1]
                k_indices_so = jnp.arange(K_so - 2, -1, -1, dtype=jnp.int32)
                core_ev_scale_rev_so = jnp.where(
                    k_indices_so == 0,
                    beta_core_val * ev_scale_val,
                    0.0,
                ).astype(target_dtype)
                _mp_so = get_mesh_axis_sizes(mesh)[1] if mesh is not None else 1
                _fuse_so_gv = (_mp_so <= 1) and use_swiglu_so
                phi_gv_so = jnp.concatenate([phi_g_so, phi_v_so], axis=-1) if _fuse_so_gv else phi_g_so
                intra_gv_so = jnp.concatenate([intra_g_so, intra_v_so], axis=-1) if _fuse_so_gv else intra_g_so
                router_w_so_dt = params["core.shortcut_router.weight"].astype(target_dtype) if use_dyn_mot_so else None

                # Stream reversed per-shell weights through lax.scan xs (axis 0 unsharded in FSDP)
                # so XLA pipelines 1-shell AllGathers behind compute and eliminates dynamic scatter-add grads.
                # Eliminate the full [K, N_tok, D] work_kn buffer:
                #   1. Accumulate c0_base, sf_base, sp_base inline across K-1..0 (zero [K, N_tok, D] copy).
                #   2. Retain RMS-normalized h_k ONLY for source shells 0..k_src_keep-1 (splitting outer
                #      non-source shells into a zero-output scan so shells k_src_keep..K-1 never allocate
                #      any stacked buffer or backward cotangent buffer).
                #   3. For Dynamic MoT, eliminate the [N_tok, K, T] all_scores FP32 buffer completely.
                _src_is_concrete = isinstance(src_idx_so, (np.ndarray, list, tuple)) or (
                    isinstance(src_idx_so, jax.Array) and not isinstance(src_idx_so, jax.core.Tracer)
                )
                if _src_is_concrete:
                    _src_np_so = np.asarray(src_idx_so, dtype=np.int32).reshape(-1)
                    k_src_keep_so = max(1, min(K_so, int(_src_np_so.max()) + 1)) if _src_np_so.size > 0 else 1
                else:
                    _src_np_so = None
                    k_src_keep_so = (
                        (K_so - 2)
                        if (bool(getattr(config, "use_outward_only_tracts", False)) and K_so >= 3)
                        else K_so
                    )
                n_inner_src_so = min(K_so - 1, k_src_keep_so)
                n_outer_nosrc_so = (K_so - 1) - n_inner_src_so
                _keep_top_src_so = k_src_keep_so >= K_so

                shell_scan_xs_so = (
                    state_rev_so,
                    rad_rev_so,
                    core_ev_scale_rev_so,
                    alphas_so[::-1],
                    betas_so[::-1],
                    phi_gv_so[::-1],
                    phi_v_so[::-1],
                    phi_d_so[::-1],
                    intra_n_so[:-1][::-1],
                    intra_gv_so[:-1][::-1],
                    intra_v_so[:-1][::-1],
                    intra_d_so[:-1][::-1],
                    gains_so[:-1][::-1],
                    sf_shell_w_so[:-1][::-1],
                    sp_shell_w_so[:-1][::-1],
                )
                outer_scan_xs_so = tuple(x[:n_outer_nosrc_so] for x in shell_scan_xs_so)
                inner_scan_xs_so = tuple(x[n_outer_nosrc_so:] for x in shell_scan_xs_so)

                if use_dyn_mot_so and (_src_np_so is not None):
                    _dyn_src_groups_so = []
                    _dyn_perm_list = []
                    for _s_id in sorted(set(int(v) for v in _src_np_so)):
                        if 0 <= _s_id < k_src_keep_so:
                            _t_ids = np.where(_src_np_so == _s_id)[0].astype(np.int32)
                            if _t_ids.size > 0:
                                # h_src_buf is stored in descending shell order: shell s is at index (k_src_keep_so - 1) - s
                                _dyn_src_groups_so.append(((k_src_keep_so - 1) - _s_id, _t_ids))
                                _dyn_perm_list.append(_t_ids)
                    if _dyn_perm_list:
                        _dyn_cat_ids = np.concatenate(_dyn_perm_list, axis=0)
                        _dyn_inv_arr = np.argsort(_dyn_cat_ids).astype(np.int32)
                        _dyn_inv_perm_so = (
                            None
                            if np.array_equal(_dyn_inv_arr, np.arange(_dyn_inv_arr.shape[0], dtype=np.int32))
                            else _dyn_inv_arr
                        )
                    else:
                        _dyn_inv_perm_so = None
                else:
                    _dyn_src_groups_so = None
                    _dyn_inv_perm_so = None

                def _run_shell_outer_block(tf_b, pr_b):
                    tb_so = int(tf_b.shape[1])
                    n_tok_so = B * tb_so

                    def _eval_top(s_top):
                        s_top = constrain_sharding(s_top, ("fsdp", None), mesh)
                        st_f32 = s_top.astype(jnp.float32)
                        ht = (st_f32 * jax.lax.rsqrt(jnp.mean(jnp.square(st_f32), axis=-1, keepdims=True) + 1e-6) * intra_n_so[K_so - 1][None, :].astype(jnp.float32)).astype(target_dtype)
                        if _fuse_so_gv:
                            gr, vt = jnp.split(jnp.matmul(ht, intra_gv_so[K_so - 1]), 2, axis=-1)
                            dt = jnp.matmul(jax.nn.silu(gr) * vt, intra_d_so[K_so - 1])
                        else:
                            gt = constrain_sharding(jax.nn.silu(jnp.matmul(ht, intra_g_so[K_so - 1])), ("fsdp", "mp"), mesh)
                            dt = jnp.matmul(gt * constrain_sharding(jnp.matmul(ht, intra_v_so[K_so - 1]), ("fsdp", "mp"), mesh), intra_d_so[K_so - 1]) if use_swiglu_so else jnp.matmul(gt, intra_d_so[K_so - 1])
                        return constrain_sharding(s_top + dt * gains_so[K_so - 1], ("fsdp", None), mesh)

                    def _eval_shell_k(x_kp1, s_k_in, a_k, b_k, phi_g_or_gv_k, phi_v_k, phi_d_k, intra_n_k, intra_g_or_gv_k, intra_v_k, intra_d_k, gain_k):
                        x_kp1 = constrain_sharding(x_kp1, ("fsdp", None), mesh)
                        s_k_in = constrain_sharding(s_k_in, ("fsdp", None), mesh)
                        n_kp1 = rms_norm(x_kp1, sync_norm_w_so)
                        if _fuse_so_gv:
                            pgr, pv = jnp.split(jnp.matmul(n_kp1, phi_g_or_gv_k), 2, axis=-1)
                            phi_k = jnp.matmul(jax.nn.silu(pgr) * pv, phi_d_k)
                        else:
                            pg = constrain_sharding(jax.nn.silu(jnp.matmul(n_kp1, phi_g_or_gv_k)), ("fsdp", "mp"), mesh)
                            pv = constrain_sharding(jnp.matmul(n_kp1, phi_v_k), ("fsdp", "mp"), mesh)
                            phi_k = jnp.matmul(pg * pv, phi_d_k)
                        msg_k = a_k * (b_k * x_kp1 + (1.0 - b_k) * phi_k)
                        s_k = ((1.0 - a_k) * s_k_in + msg_k) if use_convex_inward_so else (s_k_in + msg_k)
                        sf32 = s_k.astype(jnp.float32)
                        hk = (sf32 * jax.lax.rsqrt(jnp.mean(jnp.square(sf32), axis=-1, keepdims=True) + 1e-6) * intra_n_k[None, :].astype(jnp.float32)).astype(target_dtype)
                        if _fuse_so_gv:
                            gkr, vk = jnp.split(jnp.matmul(hk, intra_g_or_gv_k), 2, axis=-1)
                            dk = jnp.matmul(jax.nn.silu(gkr) * vk, intra_d_k)
                        else:
                            gk = constrain_sharding(jax.nn.silu(jnp.matmul(hk, intra_g_or_gv_k)), ("fsdp", "mp"), mesh)
                            dk = jnp.matmul(gk * constrain_sharding(jnp.matmul(hk, intra_v_k), ("fsdp", "mp"), mesh), intra_d_k) if use_swiglu_so else jnp.matmul(gk, intra_d_k)
                        return constrain_sharding(s_k + dk * gain_k, ("fsdp", None), mesh)

                    # Multi-cycle shell_outer: run cycles 0..C-2 with fused per-shell weights loaded ONCE per cycle
                    # (instead of 32x per cycle in _couple_step), then feed final cycle into zero-work_kn readout.
                    mc_state_kn = None
                    if n_delib_so > 1:
                        init_bt = state[:, None, :, :] + (0.1 * tf_b[:, :, None, :] * rad_prof[None, :, :, :])
                        if use_delib_probe_cpl and pr_b is not None:
                            if use_dual_ground:
                                c0_p = init_bt[:, :, :1, :] + beta_core_val * ev_scale_val * pr_b[:, :, None, :]
                                cm_p = init_bt[:, :, -1:, :] + ev_scale_val * pr_b[:, :, None, :]
                                init_bt = jnp.concatenate([c0_p, init_bt[:, :, 1:-1, :], cm_p], axis=2) if K_so > 2 else jnp.concatenate([c0_p, cm_p], axis=2)
                            else:
                                init_bt = jnp.concatenate([init_bt[:, :, :-1, :], init_bt[:, :, -1:, :] + 0.1 * pr_b[:, :, None, :]], axis=2)
                        init_kn = constrain_sharding(jnp.swapaxes(init_bt.reshape(n_tok_so, K_so, surface_dim), 0, 1), (None, "fsdp", None), mesh)
                        _use_loop_delta_so = bool(getattr(config, "use_adaptive_loop_delta", False))
                        _loop_decay_so = float(getattr(config, "contractive_delib_decay", 0.75))
                        _loop_norm_clamp_so = bool(getattr(config, "preserve_shell_norm_clamp", True)) and _use_loop_delta_so
                        _init_scale_kn = (
                            jnp.sqrt(jnp.sum(jnp.square(init_kn.astype(jnp.float32)), axis=-1, keepdims=True) + 1e-8).astype(target_dtype)
                            if _loop_norm_clamp_so
                            else None
                        )
                        _mc_sh_fn = jax.checkpoint(lambda x, xs: _eval_shell_k(x, *xs)) if use_remat else (lambda x, xs: _eval_shell_k(x, *xs))
                        _mc_top_fn = jax.checkpoint(_eval_top) if use_remat else _eval_top
                        _mc_w_xs = shell_scan_xs_so[3:-2]

                        def _mc_cycle(curr_kn, cyc_idx):
                            s_top_c = _mc_top_fn(curr_kn[K_so - 1])
                            _, inner_rev_c = lax.scan(lambda x, xs: (lambda o: (o, o))(_mc_sh_fn(x, xs)), s_top_c, (curr_kn[:-1][::-1], *_mc_w_xs))
                            wk_nk = jnp.swapaxes(jnp.concatenate([inner_rev_c[::-1], s_top_c[None, :, :]], axis=0), 0, 1)
                            h_rad_nk = rms_norm(wk_nk, rad_norm_w_so)
                            drop_c = jax.random.fold_in(tf_drop_key_base, cyc_idx) if tf_drop_key_base is not None else None
                            if use_fast_exit_so:
                                h_top_c = h_rad_nk[:, K_so - 1, :]
                                f_drop_c = jax.random.fold_in(drop_c, 777) if drop_c is not None else None
                                pe_c, _ = _compute_fast_exit_gate(h_top_c, params, config, dropout_key=f_drop_c)
                                fv_c = _apply_fast_exit_axon(s_top_c, h_top_c, params)
                                wk_tr = _apply_shortcut_tracts(wk_nk, h_rad_nk, params, src_idx_so, dst_idx_so, s_mix_so, target_dtype, config, shortcut_dropout_key=drop_c, cond_scale=(1.0 - pe_c))
                                wk_out = ((1.0 - pe_c[:, None, None].astype(target_dtype)) * wk_tr + pe_c[:, None, None].astype(target_dtype) * fv_c[:, None, :]).astype(target_dtype)
                            else:
                                wk_out = _apply_shortcut_tracts(wk_nk, h_rad_nk, params, src_idx_so, dst_idx_so, s_mix_so, target_dtype, config, shortcut_dropout_key=drop_c)
                            next_kn = jnp.swapaxes(wk_out, 0, 1)
                            if _use_loop_delta_so:
                                alpha_c = (_loop_decay_so ** cyc_idx).astype(target_dtype)
                                next_kn = curr_kn + alpha_c * (next_kn - curr_kn)
                                if _init_scale_kn is not None:
                                    n_up = jnp.sqrt(jnp.sum(jnp.square(next_kn.astype(jnp.float32)), axis=-1, keepdims=True) + 1e-8).astype(target_dtype)
                                    next_kn = ((next_kn / n_up) * _init_scale_kn).astype(target_dtype)
                            return constrain_sharding(next_kn, (None, "fsdp", None), mesh), None

                        mc_state_kn = init_kn
                        if bptt_cut_so > 0:
                            mc_state_kn, _ = lax.scan(_mc_cycle, mc_state_kn, jnp.arange(min(bptt_cut_so, n_delib_so - 1), dtype=jnp.int32))
                            mc_state_kn = lax.stop_gradient(mc_state_kn)
                        if bptt_cut_so < n_delib_so - 1:
                            mc_state_kn, _ = lax.scan(_mc_cycle, mc_state_kn, jnp.arange(bptt_cut_so, n_delib_so - 1, dtype=jnp.int32))

                    def _top_shell_step(tf_in, pr_in):
                        if mc_state_kn is not None:
                            return _eval_top(mc_state_kn[K_so - 1])
                        s_top_bt = state[:, None, K_so - 1, :] + (0.1 * rad_prof[0, K_so - 1, 0]) * tf_in
                        if use_delib_probe_cpl and pr_in is not None:
                            s_top_bt = s_top_bt + (ev_scale_val if use_dual_ground else 0.1) * pr_in
                        return _eval_top(s_top_bt.reshape(n_tok_so, surface_dim))

                    top_fn = jax.checkpoint(_top_shell_step) if use_remat else _top_shell_step
                    s_top_out = top_fn(tf_b, pr_b)  # [N_tok, D]

                    def _shell_outer_compute(x_kp1, xs_core):
                        st_k, rad_k, core_ev_k = xs_core[:3]
                        if mc_state_kn is not None:
                            s_k_in = st_k
                        else:
                            s_k_bt = st_k[:, None, :] + (0.1 * rad_k) * tf_b
                            if use_delib_probe_cpl and pr_b is not None and use_dual_ground:
                                s_k_bt = s_k_bt + core_ev_k * pr_b
                            s_k_in = s_k_bt.reshape(n_tok_so, surface_dim)
                        return _eval_shell_k(x_kp1, s_k_in, *xs_core[3:])

                    def _shell_outer_compute_src(x_kp1, xs_core):
                        s_k_out = _shell_outer_compute(x_kp1, xs_core)
                        return s_k_out, constrain_sharding(rms_norm(s_k_out, rad_norm_w_so), ("fsdp", None), mesh)

                    shell_nosrc_fn = jax.checkpoint(_shell_outer_compute) if use_remat else _shell_outer_compute
                    shell_src_fn = jax.checkpoint(_shell_outer_compute_src) if use_remat else _shell_outer_compute_src

                    # Keep sf_acc/sp_acc strictly OUTSIDE the jax.checkpoint boundary so the
                    # checkpointed shell body only retains x_kp1 (zero extra carry remat HBM).
                    sf_init_so = sf_shell_w_so[K_so - 1] * s_top_out.astype(jnp.float32)
                    sp_init_so = sp_shell_w_so[K_so - 1] * s_top_out.astype(jnp.float32) if use_shell_tap else jnp.zeros((), dtype=jnp.float32)

                    def _scan_nosrc_step(carry, xs):
                        x_kp1, sf_acc, sp_acc = carry
                        s_k_out = shell_nosrc_fn(x_kp1, xs[:-2])
                        return (s_k_out, sf_acc + xs[-2] * s_k_out.astype(jnp.float32), (sp_acc + xs[-1] * s_k_out.astype(jnp.float32)) if use_shell_tap else sp_acc), None

                    def _scan_src_step(carry, xs):
                        x_kp1, sf_acc, sp_acc = carry
                        s_k_out, h_rad_k = shell_src_fn(x_kp1, xs[:-2])
                        return (s_k_out, sf_acc + xs[-2] * s_k_out.astype(jnp.float32), (sp_acc + xs[-1] * s_k_out.astype(jnp.float32)) if use_shell_tap else sp_acc), h_rad_k

                    carry_so = (s_top_out, sf_init_so, sp_init_so)
                    if mc_state_kn is None:
                        if n_outer_nosrc_so > 0:
                            carry_so, _ = lax.scan(_scan_nosrc_step, carry_so, outer_scan_xs_so)
                        (c0_out_raw, sf_base_acc, sp_base_acc), h_src_rev = lax.scan(
                            _scan_src_step, carry_so, inner_scan_xs_so
                        )
                    else:
                        _xs_fin_so = (mc_state_kn[:-1][::-1], *shell_scan_xs_so[1:])
                        if n_outer_nosrc_so > 0:
                            carry_so, _ = lax.scan(_scan_nosrc_step, carry_so, tuple(x[:n_outer_nosrc_so] for x in _xs_fin_so))
                        (c0_out_raw, sf_base_acc, sp_base_acc), h_src_rev = lax.scan(
                            _scan_src_step, carry_so, tuple(x[n_outer_nosrc_so:] for x in _xs_fin_so)
                        )
                    # Keep h_src_rev in descending shell order (shell s -> index (k_src_keep_so - 1) - s)
                    # to eliminate the full [n_inner, N_tok, D] flip copy before tract gather/readout.
                    if _keep_top_src_so:
                        h_top_src = constrain_sharding(rms_norm(s_top_out, rad_norm_w_so), ("fsdp", None), mesh)
                        h_src_buf = constrain_sharding(
                            jnp.concatenate([h_top_src[None, :, :], h_src_rev], axis=0),
                            (None, "fsdp", None),
                            mesh,
                        )
                    else:
                        h_src_buf = constrain_sharding(h_src_rev, (None, "fsdp", None), mesh)

                    def _tracts_and_readout(h_src_kn, s_top_wk, c0_raw_in, sf_base_in, sp_base_in):
                        h_src_kn = constrain_sharding(h_src_kn, (None, "fsdp", None), mesh)
                        c0_base = c0_raw_in.astype(jnp.float32)
                        sf_base = sf_base_in
                        sp_base = sp_base_in

                        if use_fast_exit_so:
                            h_top_wk = (
                                h_src_kn[0]
                                if _keep_top_src_so
                                else rms_norm(s_top_wk, rad_norm_w_so)
                            )
                            p_easy_b, fast_logit_b = _compute_fast_exit_gate(
                                h_top_wk, params, config, dropout_key=fast_drop_key_so
                            )
                            fast_vec_b = _apply_fast_exit_axon(s_top_wk, h_top_wk, params)
                            axon_cond_so = (1.0 - p_easy_b).astype(target_dtype)  # [N_tok]
                        else:
                            p_easy_b = None
                            fast_logit_b = jnp.zeros((1,), dtype=jnp.float32)
                            fast_vec_b = None
                            axon_cond_so = None

                        if use_dyn_mot_so:
                            # Compute exact per-token source-shell router logits [N_tok, T] with ZERO [N_tok, K, T] buffer.
                            inv_sqrt_d = 1.0 / math.sqrt(float(surface_dim))
                            if _dyn_src_groups_so is not None:
                                logit_parts = [
                                    jnp.matmul(
                                        h_src_kn[_buf_idx],
                                        router_w_so_dt[_t_ids].T,
                                        preferred_element_type=jnp.float32,
                                    )
                                    for _buf_idx, _t_ids in _dyn_src_groups_so
                                ]
                                dyn_logits = jnp.concatenate(logit_parts, axis=-1)
                                if _dyn_inv_perm_so is not None:
                                    dyn_logits = dyn_logits[:, _dyn_inv_perm_so]
                                dyn_logits = dyn_logits * inv_sqrt_d
                            else:
                                src_mask_kt = (
                                    jnp.arange(k_src_keep_so - 1, -1, -1, dtype=jnp.int32)[:, None] == src_idx_so[None, :]
                                ).astype(jnp.float32)

                                def _score_shell_logits(acc_nt, inp_km):
                                    h_k_in, mask_t = inp_km
                                    sc_nt = jnp.matmul(
                                        h_k_in, router_w_so_dt.T, preferred_element_type=jnp.float32
                                    )
                                    return acc_nt + sc_nt * mask_t[None, :], None

                                dyn_logits, _ = lax.scan(
                                    _score_shell_logits,
                                    jnp.zeros((n_tok_so, t_total_so), dtype=jnp.float32),
                                    (h_src_kn, src_mask_kt),
                                )
                                dyn_logits = dyn_logits * inv_sqrt_d
                            raw_logits_bmt = params["core.shortcut_gate"].astype(jnp.float32)[None, :] + dyn_logits
                            tok_gates_so, tok_mask_so, soft_logits_bmt, m_blk_so = _route_dynamic_mot_simplex(
                                raw_logits_bmt, config, tf_drop_key, is_low_rank=is_low_rank_so
                            )
                            block_mot_bal = _compute_mot_balance_loss(soft_logits_bmt, tok_mask_so, config)
                            if m_blk_so < t_total_so:
                                _, blk_idx_so = lax.top_k(jnp.sum(tok_gates_so, axis=0), m_blk_so)
                                sel_src_so = src_idx_so[blk_idx_so]
                                sel_dst_so = dst_idx_so[blk_idx_so]
                                tr_tok_gates = jnp.swapaxes(tok_gates_so[:, blk_idx_so], 0, 1)  # [M, N_tok]
                                sel_tr_idx = blk_idx_so
                            else:
                                sel_src_so = src_idx_so
                                sel_dst_so = dst_idx_so
                                tr_tok_gates = jnp.swapaxes(tok_gates_so, 0, 1)  # [M, N_tok]
                                sel_tr_idx = None
                            h_src = h_src_kn[(k_src_keep_so - 1) - sel_src_so]  # [M, N_tok, D]
                            tr_dyn_scale = s_mix_so * tr_tok_gates.astype(target_dtype)
                            if axon_cond_so is not None:
                                tr_dyn_scale = tr_dyn_scale * axon_cond_so[None, :]
                            flux_raw = _contract_shortcut_tracts(h_src, params, sel_tr_idx, token_major=True)
                            w_c0_use = c0_shell_w_so[sel_dst_so]
                            w_sf_use = sf_shell_w_so[sel_dst_so]
                            w_sp_use = sp_shell_w_so[sel_dst_so]
                            w_ro_stack = jnp.stack([w_c0_use, w_sf_use, w_sp_use] if use_shell_tap else [w_c0_use, w_sf_use], axis=0)
                            eff_ro_mn = (w_ro_stack[:, :, None] * tr_dyn_scale[None, :, :].astype(jnp.float32)).astype(target_dtype)
                            ro_deltas = jnp.einsum("rmn,mnd->rnd", eff_ro_mn, flux_raw, preferred_element_type=jnp.float32)
                        else:
                            block_mot_bal = jnp.array(0.0, dtype=jnp.float32)
                            h_src = h_src_kn[(k_src_keep_so - 1) - tr_src_so]  # [M, N_tok, D] (already RMS-normalized)
                            flux_raw = _contract_shortcut_tracts(h_src, params, tr_idx_so, token_major=True)
                            w_ro_stack = jnp.stack([tr_w_c0_so, tr_w_sf_so, tr_w_sp_so] if use_shell_tap else [tr_w_c0_so, tr_w_sf_so], axis=0)
                            eff_ro_m = w_ro_stack * tr_scale_so[None, :].astype(jnp.float32)
                            if axon_cond_so is not None:
                                eff_ro_mn = (eff_ro_m[:, :, None] * axon_cond_so[None, None, :].astype(jnp.float32)).astype(target_dtype)
                                ro_deltas = jnp.einsum("rmn,mnd->rnd", eff_ro_mn, flux_raw, preferred_element_type=jnp.float32)
                            else:
                                ro_deltas = jnp.einsum("rm,mnd->rnd", eff_ro_m.astype(target_dtype), flux_raw, preferred_element_type=jnp.float32)

                        c0_f32 = c0_base + ro_deltas[0]
                        sf_f32 = sf_base + ro_deltas[1]
                        sp_pre_f32 = (sp_base + ro_deltas[2]) if use_shell_tap else sp_base
                        if p_easy_b is not None and fast_vec_b is not None:
                            p_w = p_easy_b[..., None]
                            deep_w = 1.0 - p_w
                            fast_f32 = fast_vec_b.astype(jnp.float32)
                            c0_f32 = deep_w * c0_f32 + p_w * fast_f32
                            sf_f32 = deep_w * sf_f32 + p_w * fast_f32
                            if use_shell_tap:
                                sp_pre_f32 = deep_w * sp_pre_f32 + p_w * fast_f32

                        c0_dt = c0_f32.astype(target_dtype)
                        c0_out_n = transform_spectral_core_jax(c0_dt, params, config) if use_cent_readout else c0_dt
                        sf_out_n = sf_f32.astype(target_dtype)
                        sp_out_n = (
                            _project_shell_pool(
                                sp_pre_f32.astype(target_dtype),
                                w_shell_t,
                                w_shell_scaled,
                                shell_scale_raw_dt,
                                use_balanced_shell_ro,
                            )
                            if use_shell_tap
                            else jnp.zeros_like(c0_dt)
                        )
                        c0_out = c0_out_n.reshape(B, tb_so, surface_dim)
                        sf_out = sf_out_n.reshape(B, tb_so, surface_dim)
                        sp_out = sp_out_n.reshape(B, tb_so, surface_dim)
                        fast_logit_b = fast_logit_b.reshape(B, tb_so) if use_fast_exit_so else fast_logit_b
                        return (
                            constrain_sharding(c0_out, ("fsdp", None, None), mesh),
                            constrain_sharding(sf_out, ("fsdp", None, None), mesh),
                            constrain_sharding(sp_out, ("fsdp", None, None), mesh),
                            block_mot_bal,
                            constrain_sharding(fast_logit_b, ("fsdp", None), mesh) if use_fast_exit_so else fast_logit_b,
                        )

                    readout_fn = jax.checkpoint(_tracts_and_readout) if use_remat else _tracts_and_readout
                    return readout_fn(h_src_buf, s_top_out, c0_out_raw, sf_base_acc, sp_base_acc)

                shell_dim_prod = int(num_shells) * int(surface_dim)
                if use_remat:
                    if shell_dim_prod >= 96000:
                        shell_outer_max_bt = 1024
                    elif shell_dim_prod >= 52000:
                        shell_outer_max_bt = 2048
                    elif shell_dim_prod >= 24000:
                        shell_outer_max_bt = 4096
                    elif shell_dim_prod >= 18000:
                        shell_outer_max_bt = 8192
                    else:
                        shell_outer_max_bt = 16384
                else:
                    if shell_dim_prod >= 96000:
                        shell_outer_max_bt = 512
                    elif shell_dim_prod >= 52000:
                        shell_outer_max_bt = 1024
                    elif shell_dim_prod >= 24000:
                        shell_outer_max_bt = 2048
                    elif shell_dim_prod >= 20000:
                        shell_outer_max_bt = 4096
                    else:
                        shell_outer_max_bt = 8192
                if n_delib_so > 1:
                    shell_outer_max_bt = min(shell_outer_max_bt, 512 if shell_dim_prod >= 96000 else (1024 if shell_dim_prod >= 52000 else (2048 if shell_dim_prod >= 24000 else 4096)))
                if jnp.dtype(target_dtype).itemsize >= 4:
                    shell_outer_max_bt = max(256, shell_outer_max_bt // 2)
                max_t_blk = max(1, shell_outer_max_bt // local_b)
                if T <= max_t_blk:
                    t_blk = T
                else:
                    t_blk = next(
                        (c for c in (2048, 1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1) if c <= max_t_blk and T % c == 0),
                        1,
                    )

                if t_blk == T:
                    eff_core_all, surface_all, shell_pool_all, mot_balance_loss, fl_single = _run_shell_outer_block(tf_seq_dt, probe_seq)
                    if use_fast_exit_so:
                        fast_exit_logits_all = constrain_sharding(fl_single, ("fsdp", None), mesh)
                else:
                    n_blk = T // t_blk
                    tf_blocks = jnp.swapaxes(tf_seq_dt.reshape(B, n_blk, t_blk, surface_dim), 0, 1)
                    if probe_seq is not None:
                        pr_blocks = jnp.swapaxes(probe_seq.reshape(B, n_blk, t_blk, surface_dim), 0, 1)
                        _, (ec_chunks, sf_chunks, sp_chunks, mb_chunks, fl_chunks) = lax.scan(
                            lambda _, inp: (None, _run_shell_outer_block(inp[0], inp[1])),
                            None,
                            (tf_blocks, pr_blocks),
                        )
                    else:
                        _, (ec_chunks, sf_chunks, sp_chunks, mb_chunks, fl_chunks) = lax.scan(
                            lambda _, tf_b: (None, _run_shell_outer_block(tf_b, None)),
                            None,
                            tf_blocks,
                        )
                    mot_balance_loss = jnp.mean(mb_chunks)
                    if use_fast_exit_so:
                        fast_exit_logits_all = constrain_sharding(
                            jnp.swapaxes(fl_chunks, 0, 1).reshape(B, T), ("fsdp", None), mesh
                        )
                    eff_core_all = constrain_sharding(
                        jnp.swapaxes(ec_chunks, 0, 1).reshape(B, T, surface_dim), ("fsdp", None, None), mesh
                    )
                    surface_all = constrain_sharding(
                        jnp.swapaxes(sf_chunks, 0, 1).reshape(B, T, surface_dim), ("fsdp", None, None), mesh
                    )
                    shell_pool_all = constrain_sharding(
                        jnp.swapaxes(sp_chunks, 0, 1).reshape(B, T, surface_dim), ("fsdp", None, None), mesh
                    )
            else:
                def _couple_step(tf_c, pr_c):
                    # tf_c: [B, tc, D] sharded ("fsdp", None, None)
                    tc = tf_c.shape[1]
                    coupled_4d = state[:, None, :, :] + (0.1 * tf_c[:, :, None, :] * rad_prof[None, :, :, :])
                    coupled = constrain_sharding(
                        coupled_4d.reshape(B * tc, num_shells, surface_dim),
                        ("fsdp", None, None),
                        mesh,
                    )
                    if use_delib_probe_cpl and pr_c is not None:
                        pr_flat_c = constrain_sharding(pr_c.reshape(B * tc, surface_dim), ("fsdp", None), mesh)
                        if use_dual_ground:
                            c_core = coupled[:, :1, :] + beta_core_val * ev_scale_val * pr_flat_c[:, None, :]
                            c_mantle = coupled[:, -1:, :] + ev_scale_val * pr_flat_c[:, None, :]
                            coupled = (
                                jnp.concatenate([c_core, coupled[:, 1:-1, :], c_mantle], axis=1)
                                if num_shells > 2
                                else jnp.concatenate([c_core, c_mantle], axis=1)
                            )
                        else:
                            c_mantle = coupled[:, -1:, :] + 0.1 * pr_flat_c[:, None, :]
                            coupled = jnp.concatenate([coupled[:, :-1, :], c_mantle], axis=1)
                    # Outer _couple_step is already checkpointed via couple_fn when use_remat=True;
                    # pass use_remat=False here to avoid nested double-rematerialization during backprop.
                    if use_remat and _n_delib_cpl > 1:
                        tf_drop_key_c = jax.random.fold_in(shortcut_dropout_key, 2) if shortcut_dropout_key is not None else None
                        st_out = _per_token_delib_cycles_jax(
                            params, coupled, buffers, config=config, mesh=mesh,
                            use_remat=True, shortcut_dropout_key=tf_drop_key_c,
                            allow_fast_exit_skip=False, is_training=(targets is not None),
                        )
                    elif shortcut_dropout_key is not None:
                        tf_drop_key_c = jax.random.fold_in(shortcut_dropout_key, 2)
                        st_out = _per_token_delib_cycles_jax(
                            params, coupled, buffers, config=config, mesh=mesh,
                            use_remat=False, shortcut_dropout_key=tf_drop_key_c,
                            allow_fast_exit_skip=False, is_training=(targets is not None),
                        )
                    else:
                        st_out = _per_token_delib_cycles_jax(
                            params, coupled, buffers, config=config, mesh=mesh,
                            use_remat=False, allow_fast_exit_skip=False,
                            is_training=(targets is not None),
                        )
                    c0 = transform_spectral_core_jax(st_out[:, 0, :], params, config) if use_cent_readout else st_out[:, 0, :]
                    sf = _extract_surface_readout_jax(
                        st_out, config=config, encephalization_alpha=encephalization_alpha, shell_score=params.get("motor.shell_score")
                    )
                    if use_shell_tap:
                        sp_pre = jnp.sum(shell_weights[None, :, None] * st_out, axis=1)
                        sp = _project_shell_pool(sp_pre, w_shell_t, w_shell_scaled, shell_scale_raw_dt, use_balanced_shell_ro)
                    else:
                        sp = jnp.zeros((st_out.shape[0], surface_dim), dtype=target_dtype)
                    return (
                        constrain_sharding(c0.reshape(B, tc, surface_dim), ("fsdp", None, None), mesh),
                        constrain_sharding(sf.reshape(B, tc, surface_dim), ("fsdp", None, None), mesh),
                        constrain_sharding(sp.reshape(B, tc, surface_dim), ("fsdp", None, None), mesh),
                    )

                couple_fn = jax.checkpoint(_couple_step) if (use_remat and _n_delib_cpl <= 1) else _couple_step
                if t_chunk == T:
                    eff_core_all, surface_all, shell_pool_all = couple_fn(tf_seq_dt, probe_seq)
                else:
                    n_c = T // t_chunk
                    tf_chunks = jnp.swapaxes(tf_seq_dt.reshape(B, n_c, t_chunk, surface_dim), 0, 1)  # [n_c, B, t_chunk, D]
                    if probe_seq is not None:
                        pr_chunks = jnp.swapaxes(probe_seq.reshape(B, n_c, t_chunk, surface_dim), 0, 1)
                        _, (ec_chunks, sf_chunks, sp_chunks) = lax.scan(
                            lambda _, inp: (None, couple_fn(inp[0], inp[1])),
                            None,
                            (tf_chunks, pr_chunks),
                        )
                    else:
                        _, (ec_chunks, sf_chunks, sp_chunks) = lax.scan(
                            lambda _, tf_c: (None, couple_fn(tf_c, None)),
                            None,
                            tf_chunks,
                        )
                    eff_core_all = constrain_sharding(
                        jnp.swapaxes(ec_chunks, 0, 1).reshape(B, T, surface_dim), ("fsdp", None, None), mesh
                    )
                    surface_all = constrain_sharding(
                        jnp.swapaxes(sf_chunks, 0, 1).reshape(B, T, surface_dim), ("fsdp", None, None), mesh
                    )
                    shell_pool_all = constrain_sharding(
                        jnp.swapaxes(sp_chunks, 0, 1).reshape(B, T, surface_dim), ("fsdp", None, None), mesh
                    )

            init_core = eff_core_all[:, 0, :]
            eff_core = init_core
            if use_cent_readout:
                query_surface_all = eff_core_all + p_scaled_all[None, :, :] + tf_flux.astype(target_dtype)
                motor_surface_all = jnp.zeros_like(query_surface_all)
            else:
                motor_surface_all = surface_all + p_scaled_all[None, :, :]
                query_surface_all = motor_surface_all + tf_flux.astype(target_dtype)
        else:
            surface = _extract_surface_readout_jax(
                state, config=config, encephalization_alpha=encephalization_alpha, shell_score=params.get("motor.shell_score")
            )
            init_core = state[:, 0, :]
            eff_core = transform_spectral_core_jax(init_core, params, config) if use_cent_readout else init_core
            eff_core_all = jnp.broadcast_to(eff_core[:, None, :], (B, T, surface_dim))
            shell_pool_all = None
            if use_cent_readout:
                core_t = eff_core[:, None, :] + p_scaled_all[None, :, :]
                query_surface_all = core_t + tf_flux.astype(target_dtype)
                motor_surface_all = jnp.zeros_like(query_surface_all)
            else:
                motor_surface_all = surface[:, None, :] + p_scaled_all[None, :, :]
                query_surface_all = motor_surface_all + tf_flux.astype(target_dtype)

        # 2. Query-Chunked Multi-Head Arcuate Cross-Resonance (hoist RoPE keys outside remat boundary)

        def _parallel_cross_resonance(ms_all):
            q_all = jnp.matmul(ms_all, params["motor.q_proj.weight"].T).reshape(B, T, num_heads, head_dim)
            q_all = jnp.swapaxes(q_all, 1, 2)  # [B, H, T, head_dim]
            if config is not None and config.use_rope:
                q_all = apply_rope(q_all, total_prompt_L + jnp.arange(T, dtype=jnp.int32), theta=config.rope_theta)
            res_heads = _chunked_mha_jax(
                q_all,
                dpa_keys,
                dpa_values,
                attn_mask=dpa_valid,
                is_causal=True,
                query_pos_offset=dpa_q_offset,
                top_k_res=top_k_res,
                chunk_size=512,
                use_remat=use_remat,
                mesh=mesh,
            )
            return rms_norm(
                jnp.matmul(res_heads, params["motor.out_proj.weight"].T),
                params["motor.resonance_norm.weight"],
            )

        # Single-level remat lives inside _chunked_mha_jax's 512-token chunk scan
        # (zero nested double-remat, 4x lower peak attention HBM during backprop).
        resonance_all = _parallel_cross_resonance(query_surface_all)  # [B, T, D]

        # 3. Dynamic concentric shell pooling & vectorized depth-decayed efference recurrence setup
        if num_shells > 1:
            gamma_0 = 0.15
            gamma_end = 0.02
            decay_rate = math.exp(math.log(gamma_end / gamma_0) / float(max(num_shells - 2, 1)))
            gamma_vals = [gamma_0 * (decay_rate ** k) for k in range(num_shells - 1)] + [0.0]
            if num_shells > 16:
                gamma_vals[15] = 0.0
            gammas = jnp.array(gamma_vals, dtype=jnp.float32)[None, :, None].astype(target_dtype)
        else:
            gammas = jnp.array([[[0.15]]], dtype=target_dtype)

        ig = jnp.clip(params.get("motor.input_gate", jnp.ones(5, dtype=jnp.float32)), -5.0, 5.0).astype(target_dtype)
        gated_ms_seq = jnp.swapaxes(ig[0] * motor_surface_all, 0, 1)  # [T, B, D]
        gated_res_seq = jnp.swapaxes(ig[2] * resonance_all, 0, 1)     # [T, B, D]

        fused_norm_w = params["motor.fused_norm.weight"]
        fc_gate_w = params["motor.swiglu.fc_gate.weight"]
        fc_val_w = params["motor.swiglu.fc_val.weight"]
        fc_down_w = params["motor.swiglu.fc_down.weight"]
        norm_mid_w = params["motor.norm_mid.weight"]
        plan_gate_w_t = params["motor.plan_gate.weight"].T
        plan_gate_b = params["motor.plan_gate.bias"].astype(target_dtype)
        plan_decay = jnp.clip(params["motor.plan_decay"].astype(jnp.float32), 0.0, 0.92).astype(target_dtype)
        plan_write = params["motor.plan_write"].astype(target_dtype)
        plan_update_w_t = params["motor.plan_update.weight"].T
        eff_proj_w = params.get("motor.efference_proj.weight")
        eff_gate_w = params.get("core.efference_gate.weight")
        eff_proj_t = eff_proj_w.T if eff_proj_w is not None else None
        eff_gate_t = eff_gate_w.T if eff_gate_w is not None else None
        radial_norm_w = params["core.radial_norm.weight"]
        use_plan = getattr(config, "use_plan", True)
        use_swiglu_motor = getattr(config, "use_swiglu", True)
        use_per_tok_eff = bool(getattr(config, "use_per_token_efference", False)) and (eff_proj_t is not None) and (eff_gate_t is not None)

        def _tf_motor_step(carry, xs):
            cur_state, cur_plan, prev_h = carry
            ms_t, res_t, p_scaled_t = xs

            cur_core = cur_state[:, 0, :]
            if use_shell_tap:
                shell_proj = jnp.matmul(cur_state, w_shell_scaled)
                shell_pool = jnp.sum(shell_weights[None, :, None] * shell_proj, axis=1)
            else:
                shell_pool = jnp.zeros((B, surface_dim), dtype=target_dtype)

            ms_blended = jnp.where(
                samp_p_f32 < 1.0 - 1e-4,
                samp_p_dt * ms_t + one_minus_p_dt * (ms_t + ig[0] * prev_h),
                ms_t,
            ) if use_self_feed_tf else ms_t
            fused_in = jnp.concatenate([
                ms_blended,
                ig[1] * cur_core,
                res_t,
                ig[3] * shell_pool,
                ig[4] * (cur_plan if use_plan else jnp.zeros_like(cur_plan)),
            ], axis=-1)
            fused = rms_norm(fused_in, fused_norm_w)
            h = rms_norm(swiglu(fused, fc_gate_w, fc_val_w, fc_down_w, use_swiglu=use_swiglu_motor), norm_mid_w)

            if use_plan:
                phase_batch = jnp.broadcast_to(p_scaled_t[None, :], (B, surface_dim))
                plan_input = jnp.concatenate([h, phase_batch], axis=-1)
                p_gate = jax.nn.sigmoid(jnp.matmul(plan_input, plan_gate_w_t) + plan_gate_b)
                plan_update = jnp.matmul(plan_input, plan_update_w_t)
                nxt_plan = jnp.clip(plan_decay * cur_plan + plan_write * p_gate * plan_update, -50.0, 50.0).astype(target_dtype)
            else:
                nxt_plan = cur_plan

            if use_per_tok_eff:
                efference = jnp.matmul(h, eff_proj_t)
                eff_projected = jnp.matmul(jax.nn.silu(efference), eff_gate_t)
                eff_normed = rms_norm(eff_projected, radial_norm_w).astype(target_dtype)

                if num_shells > 1:
                    nxt_state = ((1.0 - gammas) * cur_state + gammas * eff_normed[:, None, :]).astype(target_dtype)
                else:
                    nxt_core = (0.85 * cur_core + 0.15 * eff_normed).astype(target_dtype)
                    nxt_state = cur_state.at[:, 0, :].set(nxt_core)
            else:
                nxt_state = cur_state

            return (nxt_state, nxt_plan, lax.stop_gradient(h)), h

        if use_par_plan:
            # Parallel associative scan over T tokens (log2(T) depth instead of T-step sequential scan)
            if shell_pool_all is None:
                if use_shell_tap:
                    sp_static_pre = jnp.sum(shell_weights[None, :, None] * state, axis=1)
                    sp_static = _project_shell_pool(sp_static_pre, w_shell_t, w_shell_scaled, shell_scale_raw_dt, use_balanced_shell_ro)
                    sp_all = jnp.broadcast_to(sp_static[:, None, :], (B, T, surface_dim))
                else:
                    sp_all = jnp.zeros((B, T, surface_dim), dtype=target_dtype)
            else:
                sp_all = shell_pool_all

            _mp_motor = get_mesh_axis_sizes(mesh)[1] if mesh is not None else 1
            _fuse_motor_gv = _mp_motor <= 1

            def _par_plan_motor(ms_all, ec_all, res_all, sp_in, init_plan):
                fused_par = jnp.concatenate([
                    ig[0] * ms_all,
                    ig[1] * ec_all,
                    ig[2] * res_all,
                    ig[3] * sp_in,
                    jnp.zeros((B, T, surface_dim), dtype=target_dtype),
                ], axis=-1)
                h_pre = rms_norm(
                    swiglu(
                        rms_norm(fused_par, fused_norm_w),
                        fc_gate_w,
                        fc_val_w,
                        fc_down_w,
                        use_swiglu=use_swiglu_motor,
                        fuse_gv=_fuse_motor_gv,
                    ),
                    norm_mid_w,
                )
                if use_plan:
                    phase_bt = jnp.broadcast_to(p_scaled_all[None, :, :], (B, T, surface_dim))
                    plan_in = jnp.concatenate([h_pre, phase_bt], axis=-1)
                    if _fuse_motor_gv:
                        plan_gv_w_t = jnp.concatenate([plan_gate_w_t, plan_update_w_t], axis=-1)
                        p_gate_raw, p_upd = jnp.split(jnp.matmul(plan_in, plan_gv_w_t), 2, axis=-1)
                        p_gate = jax.nn.sigmoid(p_gate_raw + plan_gate_b)
                    else:
                        p_gate = jax.nn.sigmoid(jnp.matmul(plan_in, plan_gate_w_t) + plan_gate_b)
                        p_upd = jnp.matmul(plan_in, plan_update_w_t)
                    b_seq = (plan_write * p_gate * p_upd).astype(jnp.float32)
                    a_seq = jnp.broadcast_to(plan_decay.astype(jnp.float32), b_seq.shape)
                    # Fold plan_decay * init_plan into step 0 so associative_scan preserves persona/initial plan across all steps
                    b_seq = b_seq.at[:, 0, :].add(plan_decay.astype(jnp.float32) * init_plan.astype(jnp.float32))

                    def _assoc_op(left, right):
                        a1, b1 = left
                        a2, b2 = right
                        return a2 * a1, a2 * b1 + b2

                    _, plan_out = lax.associative_scan(_assoc_op, (a_seq, b_seq), axis=1)
                    plan_prev = jnp.concatenate([init_plan[:, None, :].astype(jnp.float32), plan_out[:, :-1, :]], axis=1)
                    plan_prev = jnp.clip(plan_prev, -50.0, 50.0).astype(target_dtype)
                    h_comb = h_pre + ig[4] * plan_prev
                    if use_self_feed_tf and T > 1:
                        h_self_prev = jnp.concatenate(
                            [jnp.zeros((B, 1, surface_dim), dtype=target_dtype), lax.stop_gradient(h_pre[:, :-1, :])],
                            axis=1,
                        )
                        h_comb = jnp.where(
                            samp_p_f32 < 1.0 - 1e-4,
                            samp_p_dt * h_comb + one_minus_p_dt * (h_comb + ig[0] * h_self_prev),
                            h_comb,
                        )
                    return jnp.swapaxes(rms_norm(h_comb, norm_mid_w), 0, 1)
                if use_self_feed_tf and T > 1:
                    h_self_prev = jnp.concatenate(
                        [jnp.zeros((B, 1, surface_dim), dtype=target_dtype), lax.stop_gradient(h_pre[:, :-1, :])],
                        axis=1,
                    )
                    h_blended = jnp.where(
                        samp_p_f32 < 1.0 - 1e-4,
                        samp_p_dt * h_pre + one_minus_p_dt * (h_pre + ig[0] * h_self_prev),
                        h_pre,
                    )
                    h_pre = rms_norm(h_blended, norm_mid_w)
                return jnp.swapaxes(h_pre, 0, 1)

            par_motor_fn = jax.checkpoint(_par_plan_motor) if use_remat else _par_plan_motor
            h_seq = par_motor_fn(motor_surface_all, eff_core_all, resonance_all, sp_all, init_plan)
        elif use_core_coupling and (not getattr(config, "use_per_token_efference", False)):
            gated_core_seq = jnp.swapaxes(ig[1] * eff_core_all, 0, 1)
            gated_sp_seq = jnp.swapaxes(
                ig[3] * (shell_pool_all if shell_pool_all is not None else jnp.zeros((B, T, surface_dim), dtype=target_dtype)),
                0, 1,
            )

            def _tf_coupled_step(carry, xs):
                cur_plan, prev_h = carry
                ms_t, core_t, res_t, sp_t, p_scaled_t = xs
                ms_blended = jnp.where(
                    samp_p_f32 < 1.0 - 1e-4,
                    samp_p_dt * ms_t + one_minus_p_dt * (ms_t + ig[0] * prev_h),
                    ms_t,
                ) if use_self_feed_tf else ms_t
                fused_in = jnp.concatenate([
                    ms_blended,
                    core_t,
                    res_t,
                    sp_t,
                    ig[4] * (cur_plan if use_plan else jnp.zeros_like(cur_plan)),
                ], axis=-1)
                fused = rms_norm(fused_in, fused_norm_w)
                h = rms_norm(swiglu(fused, fc_gate_w, fc_val_w, fc_down_w, use_swiglu=use_swiglu_motor), norm_mid_w)
                if use_plan:
                    phase_batch = jnp.broadcast_to(p_scaled_t[None, :], (B, surface_dim))
                    plan_input = jnp.concatenate([h, phase_batch], axis=-1)
                    p_gate = jax.nn.sigmoid(jnp.matmul(plan_input, plan_gate_w_t) + plan_gate_b)
                    plan_update = jnp.matmul(plan_input, plan_update_w_t)
                    nxt_plan = jnp.clip(plan_decay * cur_plan + plan_write * p_gate * plan_update, -50.0, 50.0).astype(target_dtype)
                else:
                    nxt_plan = cur_plan
                return (nxt_plan, lax.stop_gradient(h)), h

            c_scan_fn = jax.checkpoint(_tf_coupled_step) if use_remat else _tf_coupled_step
            _, h_seq = lax.scan(
                c_scan_fn,
                (init_plan, jnp.zeros((B, surface_dim), dtype=target_dtype)),
                (gated_ms_seq, gated_core_seq, gated_res_seq, gated_sp_seq, p_scaled_all),
            )
        else:
            motor_scan_fn = jax.checkpoint(_tf_motor_step) if use_remat else _tf_motor_step
            motor_init_state = state.at[:, 0, :].set(eff_core) if use_cent_readout else state
            _, h_seq = lax.scan(
                motor_scan_fn,
                (motor_init_state, init_plan, jnp.zeros((B, surface_dim), dtype=target_dtype)),
                (gated_ms_seq, gated_res_seq, p_scaled_all),
            )

        # 4. Chunked Systolic Vocabulary Projection & Cross-Entropy Outside Sequential Scan
        temp = jnp.clip(params["motor.temperature_scale"].astype(jnp.float32), 0.1, 5.0).astype(target_dtype)
        affine = params["motor.affine_scale"][None, None, :].astype(target_dtype)
        active_affine = per_token_affine if per_token_affine is not None else affine
        h_scaled_btd = constrain_sharding(
            (jnp.swapaxes(h_seq, 0, 1) * active_affine) / temp,
            ("fsdp", None, None),
            mesh,
        )
        targets_bt = constrain_sharding(targets[:, :T], ("fsdp", None), mesh)
        w_emb_t = params.get("motor.head.weight", params["sensory.embedding.weight"]).T

        fsdp_ways_ce = int(mesh.shape.get("fsdp", 1)) if (mesh is not None and hasattr(mesh, "shape")) else 1
        local_b_ce = max(1, B // max(1, fsdp_ways_ce))
        max_chunk_t = max(1, 4096 // local_b_ce)
        chunk_t = T if T <= max_chunk_t else next(
            (c for c in (1024, 768, 512, 384, 256, 192, 128, 96, 64, 48, 32, 16, 8, 4, 2, 1) if c <= max_chunk_t and T % c == 0),
            1,
        )
        num_chunks = T // chunk_t
        weights_bt = (
            constrain_sharding(target_weights[:, :T].astype(jnp.float32), ("fsdp", None), mesh)
            if target_weights is not None
            else jnp.ones((B, T), dtype=jnp.float32)
        )

        fast_exit_w = float(getattr(config, "shortcut_fast_exit_loss_weight", 0.05)) if config is not None else 0.0
        use_fast_exit_ce = (fast_exit_logits_all is not None) and (fast_exit_w > 0.0)
        fast_ce_pivot = float(getattr(config, "shortcut_fast_exit_ce_pivot", 1.5)) if config is not None else 1.5

        def _ce_loss_chunk(h_c, t_c, w_c, fl_c=None):
            h_c = constrain_sharding(h_c, ("fsdp", None, None), mesh)
            t_c = constrain_sharding(t_c, ("fsdp", None), mesh)
            w_c = constrain_sharding(w_c, ("fsdp", None), mesh)
            logits_c = constrain_sharding(jnp.matmul(h_c, w_emb_t).astype(jnp.float32), ("fsdp", None, "mp"), mesh)
            safe_t = jnp.maximum(t_c, 0)
            tgt_logits = jnp.take_along_axis(logits_c, safe_t[..., None], axis=-1).squeeze(-1)
            lse = jax.nn.logsumexp(logits_c, axis=-1)
            ce_c = lse - tgt_logits
            mask_c = (t_c >= 0).astype(jnp.float32)
            eff_w = mask_c * w_c
            loss_c, _ = _compute_token_ce_and_z_loss(ce_c, lse, mask_c, eff_w, config)
            if fl_c is not None:
                fl_c = constrain_sharding(fl_c.astype(jnp.float32), ("fsdp", None), mesh)
                # Detached token-difficulty calibration: easy tokens (CE < pivot) unlock fast-exit, hard tokens stay deep.
                y_easy_c = lax.stop_gradient(jax.nn.sigmoid((fast_ce_pivot - ce_c) / 0.75))
                fast_bce_c = jnp.maximum(fl_c, 0.0) - fl_c * y_easy_c + jnp.log1p(jnp.exp(-jnp.abs(fl_c)))
                fast_bce_sum_c = jnp.sum(fast_bce_c * eff_w)
                fast_prob_sum_c = jnp.sum(jax.nn.sigmoid(fl_c) * eff_w)
            else:
                fast_bce_sum_c = jnp.array(0.0, dtype=jnp.float32)
                fast_prob_sum_c = jnp.array(0.0, dtype=jnp.float32)
            return (
                jnp.sum(loss_c),
                jnp.sum(eff_w),
                jnp.sum(ce_c * eff_w),
                jnp.sum(ce_c * eff_w, axis=-1),
                jnp.sum(eff_w, axis=-1),
                fast_bce_sum_c,
                fast_prob_sum_c,
            )

        if num_chunks == 1:
            loss_sum, mask_sum, raw_ce_sum, sample_ce_num, sample_ce_den, fast_bce_sum, fast_prob_sum = _ce_loss_chunk(
                h_scaled_btd, targets_bt, weights_bt, fast_exit_logits_all if use_fast_exit_ce else None
            )
        else:
            h_chunks = jnp.swapaxes(h_scaled_btd.reshape(B, num_chunks, chunk_t, surface_dim), 0, 1)
            t_chunks = jnp.swapaxes(targets_bt.reshape(B, num_chunks, chunk_t), 0, 1)
            w_chunks = jnp.swapaxes(weights_bt.reshape(B, num_chunks, chunk_t), 0, 1)
            if use_fast_exit_ce:
                fl_ce_chunks = jnp.swapaxes(fast_exit_logits_all.reshape(B, num_chunks, chunk_t), 0, 1)
                ce_fn = lambda _, inp: (None, _ce_loss_chunk(inp[0], inp[1], inp[2], inp[3]))
                ce_scan = jax.checkpoint(ce_fn) if (use_remat or num_chunks > 2) else ce_fn
                _, (chunk_losses, chunk_masks, chunk_raw_ces, chunk_s_ce, chunk_s_w, chunk_fbce, chunk_fprob) = lax.scan(
                    ce_scan, None, (h_chunks, t_chunks, w_chunks, fl_ce_chunks)
                )
            else:
                ce_fn = lambda _, inp: (None, _ce_loss_chunk(inp[0], inp[1], inp[2], None))
                ce_scan = jax.checkpoint(ce_fn) if (use_remat or num_chunks > 2) else ce_fn
                _, (chunk_losses, chunk_masks, chunk_raw_ces, chunk_s_ce, chunk_s_w, chunk_fbce, chunk_fprob) = lax.scan(
                    ce_scan, None, (h_chunks, t_chunks, w_chunks)
                )
            loss_sum = jnp.sum(chunk_losses)
            mask_sum = jnp.sum(chunk_masks)
            raw_ce_sum = jnp.sum(chunk_raw_ces)
            sample_ce_num = jnp.sum(chunk_s_ce, axis=0)
            sample_ce_den = jnp.sum(chunk_s_w, axis=0)
            fast_bce_sum = jnp.sum(chunk_fbce)
            fast_prob_sum = jnp.sum(chunk_fprob)

        mask_denom = jnp.maximum(mask_sum, 1.0)
        opt_loss = loss_sum / mask_denom
        opt_loss = opt_loss + _compute_shell_balance_loss(params, config) + mot_balance_loss
        if use_fast_exit_ce:
            fast_max_rate = float(getattr(config, "shortcut_fast_exit_max_rate", 0.50))
            mean_p_easy = fast_prob_sum / mask_denom
            rate_excess = jnp.maximum(0.0, mean_p_easy - fast_max_rate)
            opt_loss = opt_loss + jnp.asarray(fast_exit_w, dtype=jnp.float32) * (
                (fast_bce_sum / mask_denom) + 4.0 * rate_excess * rate_excess
            )
        raw_ce = raw_ce_sum / mask_denom
        base_loss = opt_loss + lax.stop_gradient(raw_ce - opt_loss)
        if ponder_cost is not None and (getattr(config, "use_adaptive_thinking", False) or getattr(config, "use_confidence_thinking", False)):
            base_loss = base_loss + float(getattr(config, "thinking_cost_weight", 0.001)) * ponder_cost
        if delib_halt_logits is not None and getattr(config, "use_confidence_thinking", False):
            conf_w = float(getattr(config, "thinking_confidence_loss_weight", 0.15))
            if conf_w > 0.0:
                per_sample_ce = sample_ce_num / jnp.maximum(sample_ce_den, 1.0)
                conf_loss = _compute_calibrated_thinking_confidence_loss(delib_halt_logits, per_sample_ce, targets_bt, config)
                base_loss = base_loss + conf_w * conf_loss

        # Multi-Token Prediction (MTP) auxiliary cross-entropy (chunked along T preserving FSDP axis 0)
        if getattr(config, "num_mtp_heads", 1) > 1:
            mtp_loss_sum = 0.0
            h_btd = constrain_sharding(jnp.swapaxes(h_seq, 0, 1), ("fsdp", None, None), mesh)  # [B, T, D]
            h_prev = h_btd
            w_tok_emb = params.get("sensory.embedding.weight")
            for m in range(1, config.num_mtp_heads):
                if T > m and f"motor.mtp.{m}.fc_gate.weight" in params:
                    Tm = T - m
                    tok_prefix = targets[:, m - 1 : T - 1]
                    emb_prefix = w_tok_emb[jnp.maximum(tok_prefix, 0)]  # [B, Tm, D]
                    h_m_in = jnp.concatenate([h_prev[:, :Tm, :], emb_prefix], axis=-1)
                    gate_m = jax.nn.silu(jnp.matmul(h_m_in, params[f"motor.mtp.{m}.fc_gate.weight"].T))
                    val_m = jnp.matmul(h_m_in, params[f"motor.mtp.{m}.fc_val.weight"].T)
                    down_m = jnp.matmul(gate_m * val_m, params[f"motor.mtp.{m}.fc_down.weight"].T)
                    h_m = constrain_sharding(
                        rms_norm(h_prev[:, :Tm, :] + down_m, params[f"motor.mtp.{m}.norm.weight"]),
                        ("fsdp", None, None),
                        mesh,
                    )
                    scale_m = params[f"motor.mtp.{m}.affine_scale"][None, None, :].astype(target_dtype)
                    h_m_scaled = (h_m * scale_m) / temp
                    tgt_m = constrain_sharding(targets[:, m:T], ("fsdp", None), mesh)
                    w_m_all = (
                        constrain_sharding(target_weights[:, m:T].astype(jnp.float32), ("fsdp", None), mesh)
                        if target_weights is not None
                        else jnp.ones((B, Tm), dtype=jnp.float32)
                    )
                    mtp_chunk_t = Tm if Tm <= max_chunk_t else next(
                        (c for c in (4096, 3072, 2048, 1536, 1024, 768, 512, 384, 256, 192, 128, 96, 64, 48, 32, 16, 8, 4, 2, 1) if c <= max_chunk_t and Tm % c == 0),
                        1,
                    )
                    mtp_n_chunks = Tm // mtp_chunk_t

                    def _mtp_ce_chunk(hc, tc, wc):
                        hc = constrain_sharding(hc, ("fsdp", None, None), mesh)
                        tc = constrain_sharding(tc, ("fsdp", None), mesh)
                        wc = constrain_sharding(wc, ("fsdp", None), mesh)
                        lg_c = constrain_sharding(jnp.matmul(hc, w_emb_t).astype(jnp.float32), ("fsdp", None, "mp"), mesh)
                        st_c = jnp.maximum(tc, 0)
                        tl_c = jnp.take_along_axis(lg_c, st_c[..., None], axis=-1).squeeze(-1)
                        lse_c = jax.nn.logsumexp(lg_c, axis=-1)
                        ce_c = lse_c - tl_c
                        mk_c = (tc >= 0).astype(jnp.float32)
                        ew_c = mk_c * wc
                        return jnp.sum(ce_c * ew_c), jnp.sum(ew_c)

                    if mtp_n_chunks == 1:
                        m_lsum, m_msum = _mtp_ce_chunk(h_m_scaled, tgt_m, w_m_all)
                    else:
                        mtp_scan_fn = lambda _, inp: (None, _mtp_ce_chunk(inp[0], inp[1], inp[2]))
                        mtp_scan_fn = jax.checkpoint(mtp_scan_fn) if (use_remat or mtp_n_chunks > 2) else mtp_scan_fn
                        hc_s = jnp.swapaxes(h_m_scaled.reshape(B, mtp_n_chunks, mtp_chunk_t, surface_dim), 0, 1)
                        tc_s = jnp.swapaxes(tgt_m.reshape(B, mtp_n_chunks, mtp_chunk_t), 0, 1)
                        wc_s = jnp.swapaxes(w_m_all.reshape(B, mtp_n_chunks, mtp_chunk_t), 0, 1)
                        _, (c_ls, c_ms) = lax.scan(mtp_scan_fn, None, (hc_s, tc_s, wc_s))
                        m_lsum = jnp.sum(c_ls)
                        m_msum = jnp.sum(c_ms)

                    mtp_loss_m = m_lsum / jnp.maximum(m_msum, 1.0)
                    mtp_loss_sum = mtp_loss_sum + (0.3 / float(config.num_mtp_heads - 1)) * mtp_loss_m
                    h_prev = h_m
            base_loss = base_loss + mtp_loss_sum

        if energy_loss is not None and getattr(config, "use_energy_regularization", False):
            base_loss = base_loss + float(getattr(config, "energy_reg_weight", 0.01)) * (energy_loss / max(thinking_cycles, 1))

        # Optional Temporal Router supervision (Strictly 0.0 during pretraining to allow free exploration)
        router_weight = float(getattr(config, "router_loss_weight", 0.0))
        if router_weight > 0.0:
            w_r = params.get("motor.temporal_router.weight")
            b_r = params.get("motor.temporal_router.bias")
            if w_r is not None and b_r is not None:
                router_logits = jnp.matmul(prompt_flux.astype(jnp.float32), w_r.T) + b_r
                act_id = getattr(config, "tool_token_id", None) or getattr(config, "act_token_id", 31) if config is not None else 31
                th_id = getattr(config, "think_token_id", 29) if config is not None else 29
                tgt_act = jnp.any(targets == act_id, axis=-1).astype(jnp.float32)
                tgt_th = jnp.any(targets == th_id, axis=-1).astype(jnp.float32)
                tgt_an = jnp.ones_like(tgt_act)
                tgt_gates = jnp.stack([tgt_th, tgt_act, tgt_an], axis=-1)
                max_val = jnp.maximum(router_logits, 0.0)
                router_bce = max_val - router_logits * tgt_gates + jnp.log1p(jnp.exp(-jnp.abs(router_logits)))
                gate_loss = jnp.mean(router_bce)
                return base_loss + router_weight * gate_loss

        return base_loss

    scan_fn = jax.checkpoint(_emit) if use_remat else _emit

    if targets is not None:
        _, (all_loss, all_mask, all_raw_ce) = lax.scan(scan_fn, (state, init_refractory, init_plan, init_thought), jnp.arange(target_len))
        mask_denom = jnp.maximum(jnp.sum(all_mask), 1.0)
        opt_ce = jnp.sum(all_loss) / mask_denom
        raw_ce = jnp.sum(all_raw_ce) / mask_denom
        base_ce = opt_ce + lax.stop_gradient(raw_ce - opt_ce)
        if ponder_cost is not None and (getattr(config, "use_adaptive_thinking", False) or getattr(config, "use_confidence_thinking", False)):
            base_ce = base_ce + float(getattr(config, "thinking_cost_weight", 0.001)) * ponder_cost
        if delib_halt_logits is not None and getattr(config, "use_confidence_thinking", False):
            conf_w = float(getattr(config, "thinking_confidence_loss_weight", 0.15))
            if conf_w > 0.0:
                per_sample_ce = jnp.sum(all_raw_ce, axis=0) / jnp.maximum(jnp.sum(all_mask, axis=0), 1.0)
                conf_loss = _compute_calibrated_thinking_confidence_loss(delib_halt_logits, per_sample_ce, targets, config)
                base_ce = base_ce + conf_w * conf_loss
        if energy_loss is not None and getattr(config, "use_energy_regularization", False):
            base_ce = base_ce + float(getattr(config, "energy_reg_weight", 0.01)) * (energy_loss / max(thinking_cycles, 1))
        router_weight = float(getattr(config, "router_loss_weight", 0.0))
        if router_weight > 0.0:
            w_r = params.get("motor.temporal_router.weight")
            b_r = params.get("motor.temporal_router.bias")
            if w_r is not None and b_r is not None:
                router_logits = jnp.matmul(prompt_flux.astype(jnp.float32), w_r.T) + b_r
                act_id = getattr(config, "tool_token_id", None) or getattr(config, "act_token_id", 31) if config is not None else 31
                th_id = getattr(config, "think_token_id", 29) if config is not None else 29
                tgt_act = jnp.any(targets == act_id, axis=-1).astype(jnp.float32)
                tgt_th = jnp.any(targets == th_id, axis=-1).astype(jnp.float32)
                tgt_an = jnp.ones_like(tgt_act)
                tgt_gates = jnp.stack([tgt_th, tgt_act, tgt_an], axis=-1)
                max_val = jnp.maximum(router_logits, 0.0)
                router_bce = max_val - router_logits * tgt_gates + jnp.log1p(jnp.exp(-jnp.abs(router_logits)))
                gate_loss = jnp.mean(router_bce)
                return base_ce + router_weight * gate_loss
        return base_ce

    _, all_logits = lax.scan(scan_fn, (state, init_refractory, init_plan, init_thought), jnp.arange(target_len))
    return jnp.swapaxes(all_logits, 0, 1)


def compute_manifold_diagnostics_jax(state: jnp.ndarray) -> Dict[str, Any]:
    """
    Computes geometric diagnostics across all concentric spheroid shells in JAX.
    Tracks:
    - Shell RMS energy propagation (thalamic core -> cortical surface)
    - Inter-shell cosine similarity (radial wave convection smoothness)
    """
    state_f = state.astype(jnp.float32)
    num_shells = state.shape[1]
    rms_per_shell = [float(jnp.sqrt(jnp.mean(jnp.square(state_f[:, k, :])))) for k in range(num_shells)]
    adjacent_cosines = []
    for k in range(num_shells - 1):
        s_curr = state_f[:, k, :]
        s_next = state_f[:, k + 1, :]
        cos = jnp.mean(
            jnp.sum(s_curr * s_next, axis=-1)
            / (jnp.linalg.norm(s_curr, axis=-1) * jnp.linalg.norm(s_next, axis=-1) + 1e-6)
        )
        adjacent_cosines.append(float(cos))

    return {
        "mean_shell_rms": float(sum(rms_per_shell) / len(rms_per_shell)),
        "shell_rms": rms_per_shell,
        "mean_adjacent_cosine": float(sum(adjacent_cosines) / len(adjacent_cosines)) if adjacent_cosines else 1.0,
        "adjacent_cosines": adjacent_cosines,
    }


def _encode_sensory_cached_step(
    params: Dict[str, jnp.ndarray],
    tok_ids: jnp.ndarray,
    pos_offset: Union[int, jnp.ndarray],
    sens_k_buf: jnp.ndarray,
    sens_v_buf: jnp.ndarray,
    valid_mask: jnp.ndarray,
    config: Optional[ModelConfigV5] = None,
    cache_slot: Optional[Union[int, jnp.ndarray]] = None,
    engram_ctx_tokens: Optional[jnp.ndarray] = None,
) -> Tuple[jnp.ndarray, Tuple[jnp.ndarray, jnp.ndarray], jnp.ndarray, jnp.ndarray]:
    """Single-token sensory forward pass with causal KV cache over prior sensory tokens."""
    w_emb = params["sensory.embedding.weight"]
    x = w_emb[tok_ids]  # [B, 1, D]
    B, _, D = x.shape
    num_heads = config.num_heads if config is not None else 8
    head_dim = D // num_heads

    pos_off_arr = jnp.asarray(pos_offset, dtype=jnp.int32)
    rope_pos = pos_off_arr[:, None] if pos_off_arr.ndim == 1 else pos_off_arr

    if "sensory.pos_embed.weight" in params:
        pos_tbl = params["sensory.pos_embed.weight"]
        max_p = pos_tbl.shape[0]
        pos_id = jnp.clip(pos_off_arr, 0, max_p - 1)
        in_table = (pos_off_arr < max_p).astype(pos_tbl.dtype)
        if pos_off_arr.ndim == 1:
            pos_vec = (pos_tbl[pos_id] * in_table[:, None])[:, None, :]
        else:
            pos_vec = (pos_tbl[pos_id] * in_table)[None, None, :]
        x = x + pos_vec.astype(x.dtype)

    h = rms_norm(x, params["sensory.norm_in.weight"])
    h_swiglu = swiglu(
        h,
        params["sensory.swiglu.fc_gate.weight"],
        params["sensory.swiglu.fc_val.weight"],
        params["sensory.swiglu.fc_down.weight"],
        use_swiglu=getattr(config, "use_swiglu", True),
    )
    flux = rms_norm(x + h_swiglu, params["sensory.norm_out.weight"])
    use_rope_cfg = bool(config is not None and getattr(config, "use_rope", True))
    rope_theta = config.rope_theta if config is not None else 500000.0
    slot_raw = pos_off_arr if cache_slot is None else jnp.asarray(cache_slot, dtype=jnp.int32)
    slot = jnp.clip(slot_raw, 0, sens_k_buf.shape[3] - 1)

    if "sensory.out_self.weight" in params and getattr(config, "use_sensory_self_attn", True):
        h_ctx = rms_norm(flux, params["sensory.ctx_norm.weight"])
        q_s = jnp.swapaxes(jnp.matmul(h_ctx, params["sensory.q_self.weight"].T).reshape(B, 1, num_heads, head_dim), 1, 2)
        k_s = jnp.swapaxes(jnp.matmul(h_ctx, params["sensory.k_self.weight"].T).reshape(B, 1, num_heads, head_dim), 1, 2)
        v_s = jnp.swapaxes(jnp.matmul(h_ctx, params["sensory.v_self.weight"].T).reshape(B, 1, num_heads, head_dim), 1, 2)
        if use_rope_cfg:
            q_s = apply_rope(q_s, rope_pos, theta=rope_theta)
            k_s = apply_rope(k_s, rope_pos, theta=rope_theta)
        if slot.ndim == 1:
            b_idx = jnp.arange(B, dtype=jnp.int32)
            kb0 = sens_k_buf[0].at[b_idx, :, slot, :].set(k_s[:, :, 0, :].astype(sens_k_buf.dtype))
            vb0 = sens_v_buf[0].at[b_idx, :, slot, :].set(v_s[:, :, 0, :].astype(sens_v_buf.dtype))
        else:
            kb0 = lax.dynamic_update_slice(sens_k_buf[0], k_s.astype(sens_k_buf.dtype), (0, 0, slot, 0))
            vb0 = lax.dynamic_update_slice(sens_v_buf[0], v_s.astype(sens_v_buf.dtype), (0, 0, slot, 0))
        sens_k_buf = sens_k_buf.at[0].set(kb0)
        sens_v_buf = sens_v_buf.at[0].set(vb0)
        scores = jnp.matmul(q_s, jnp.swapaxes(kb0, -1, -2)) / math.sqrt(head_dim)
        scores = jnp.where(valid_mask, scores, -1e4)
        attn_w = jax.nn.softmax(scores.astype(jnp.float32), axis=-1).astype(flux.dtype)
        ctx = jnp.swapaxes(jnp.matmul(attn_w, vb0), 1, 2).reshape(B, 1, D)
        flux = flux + jnp.matmul(ctx, params["sensory.out_self.weight"].T)

    if "engram.table.weight" in params and (config is None or getattr(config, "use_engram", True)):
        eg_step = compute_engram_step_jax(params, tok_ids, engram_ctx_tokens, config=config)
        flux = flux + eg_step.astype(flux.dtype)

    num_sens_layers = getattr(config, "num_sensory_layers", 1) if config is not None else 1
    if num_sens_layers > 1:
        for idx in range(num_sens_layers - 1):
            pfx = f"sensory_dnn.extra_layers.{idx}."
            if f"{pfx}norm1.weight" not in params:
                pfx = f"sensory.extra_layers.{idx}."
            if f"{pfx}norm1.weight" in params:
                h_l = rms_norm(flux, params[f"{pfx}norm1.weight"])
                q_l = jnp.swapaxes(jnp.matmul(h_l, params[f"{pfx}q_proj.weight"].T).reshape(B, 1, num_heads, head_dim), 1, 2)
                k_l = jnp.swapaxes(jnp.matmul(h_l, params[f"{pfx}k_proj.weight"].T).reshape(B, 1, num_heads, head_dim), 1, 2)
                v_l = jnp.swapaxes(jnp.matmul(h_l, params[f"{pfx}v_proj.weight"].T).reshape(B, 1, num_heads, head_dim), 1, 2)
                if use_rope_cfg:
                    q_l = apply_rope(q_l, rope_pos, theta=rope_theta)
                    k_l = apply_rope(k_l, rope_pos, theta=rope_theta)
                if slot.ndim == 1:
                    b_idx = jnp.arange(B, dtype=jnp.int32)
                    kbi = sens_k_buf[idx + 1].at[b_idx, :, slot, :].set(k_l[:, :, 0, :].astype(sens_k_buf.dtype))
                    vbi = sens_v_buf[idx + 1].at[b_idx, :, slot, :].set(v_l[:, :, 0, :].astype(sens_v_buf.dtype))
                else:
                    kbi = lax.dynamic_update_slice(sens_k_buf[idx + 1], k_l.astype(sens_k_buf.dtype), (0, 0, slot, 0))
                    vbi = lax.dynamic_update_slice(sens_v_buf[idx + 1], v_l.astype(sens_v_buf.dtype), (0, 0, slot, 0))
                sens_k_buf = sens_k_buf.at[idx + 1].set(kbi)
                sens_v_buf = sens_v_buf.at[idx + 1].set(vbi)
                scores_l = jnp.matmul(q_l, jnp.swapaxes(kbi, -1, -2)) / math.sqrt(head_dim)
                scores_l = jnp.where(valid_mask, scores_l, -1e4)
                attn_w_l = jax.nn.softmax(scores_l.astype(jnp.float32), axis=-1).astype(flux.dtype)
                ctx_l = jnp.swapaxes(jnp.matmul(attn_w_l, vbi), 1, 2).reshape(B, 1, D)
                flux = flux + jnp.matmul(ctx_l, params[f"{pfx}out_proj.weight"].T)
                h2 = rms_norm(flux, params[f"{pfx}norm2.weight"])
                flux = flux + swiglu(
                    h2,
                    params[f"{pfx}swiglu.fc_gate.weight"],
                    params[f"{pfx}swiglu.fc_val.weight"],
                    params[f"{pfx}swiglu.fc_down.weight"],
                    use_swiglu=getattr(config, "use_swiglu", True),
                )
        flux = rms_norm(flux, params["sensory.norm_out.weight"])

    k = jnp.swapaxes(jnp.matmul(flux, params["sensory.k_proj.weight"].T).reshape(B, 1, num_heads, head_dim), 1, 2)
    v = jnp.swapaxes(jnp.matmul(flux, params["sensory.v_proj.weight"].T).reshape(B, 1, num_heads, head_dim), 1, 2)
    return flux, (k, v), sens_k_buf, sens_v_buf


# ---------------------------------------------------------------------------
# Lazy backward-compatible re-exports from `src.jax.kv_generation` (PEP 562)
# Avoids circular imports regardless of whether callers import `v5_model`
# or `kv_generation` first.
# ---------------------------------------------------------------------------
_KV_GENERATION_EXPORTS: Tuple[str, ...] = (
    "_broadcast_prefill_to_n",
    "_extract_normalized_answer_text",
    "_parse_skeleton_points",
    "_prefill_single_prompt_jax",
    "_propose_mtp_draft_jax",
    "_sample_per_stream_with_logprob",
    "_speculative_accept_step",
    "build_fast_generate_fn",
    "compute_temporal_gates_jax",
    "emit_tri_head_logits_jax",
    "generate_best_of_n_speculative_jax",
    "generate_causal_prefill_jax",
    "generate_closed_loop_tool_jax",
    "generate_skeleton_of_thought_jax",
    "generate_text_jax",
    "generate_tri_stream_jax",
)


def __getattr__(name: str) -> Any:
    if name in _KV_GENERATION_EXPORTS:
        try:
            from . import kv_generation as _kv_gen
        except ImportError:
            from src.jax import kv_generation as _kv_gen
        for _sym in _KV_GENERATION_EXPORTS:
            if hasattr(_kv_gen, _sym):
                globals()[_sym] = getattr(_kv_gen, _sym)
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> List[str]:
    return sorted(set(globals().keys()) | set(_KV_GENERATION_EXPORTS))
