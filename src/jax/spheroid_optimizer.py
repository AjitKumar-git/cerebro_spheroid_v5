"""
SpheroidOptimizer (Pure JAX Implementation):
Manifold & Spectral-Aware Optimizer for CerebroSpheroid Architectures on Cloud TPUs and GPUs.

Architecture Parity with PyTorch / GPU SpheroidOptimizer:
1. Manifold Matrix Operators (rank >= 2):
   Updated along nearest orthogonal manifold via Quintic Newton-Schulz iterations (Muon style).
   Preserves continuous Riemannian rotational isometry without AdamW coordinate-wise distortion.
   Maintains a single momentum buffer (50% memory saving).
2. Linear Recurrent Manifold Core (w_radial_in, w_radial_out, shortcut_weight, intra_shell, reentrant_field, shortcut_tracts):
   Orthogonal polar updates with persistent power-iteration contractive spectral clamp (sigma_max <= 1.0).
   Non-linear SwiGLU MLPs (intra_swiglu, sync_inward_phi) use standard Polar NS without spectral clamping.
3. Large Vocabulary Tables & Output Heads:
   Optimized with AdamW (first and second moments) to gracefully handle sparse tokens and frequency skew.
4. 1D Parameters (Scalars, Pacemakers, Biases, RMSNorm weights):
   Optimized with AdamW (zero weight decay) to handle heterogeneous parameter scales stably.
"""

from functools import partial
from typing import Dict, Tuple, Set, Optional, Callable, Any, Union
import math
import zlib

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

OPT_MEMORY_MODES: Tuple[str, ...] = ("compact", "exact", "fp32")
DEFAULT_OPT_MEMORY_MODE: str = "compact"

try:
    from .v5_model import ModelConfigV5, training_rollout
except ImportError:
    pass

try:
    from .scmer import compute_scmer_step
except ImportError:
    try:
        from scmer import compute_scmer_step
    except ImportError:
        from src.jax.scmer import compute_scmer_step

try:
    from .negative_covariance import compute_negative_covariance_step
except ImportError:
    from negative_covariance import compute_negative_covariance_step

RECURRENT_KEYS: Set[str] = {
    "core.intra_shell", "core.reentrant_field", "core.shortcut_tracts",
    "volumetric_core.w_radial_in", "volumetric_core.w_radial_out", "volumetric_core.shortcut_weight",
    "core.w_radial_in", "core.w_radial_out", "core.shortcut_weight",
    "core.shortcut_down", "core.shortcut_up",
    "volumetric_core.shortcut_down", "volumetric_core.shortcut_up",
    "core.shortcut_fast_down", "core.shortcut_fast_up",
    "volumetric_core.shortcut_fast_down", "volumetric_core.shortcut_fast_up",
}
VOCAB_KEYS: Set[str] = {
    "sensory.embedding.weight", "sensory_dnn.embedding.weight",
    "sensory.pos_embed.weight", "sensory_dnn.pos_embed.weight",
    "motor.head.weight", "motor_decoder.head.weight",
    "motor.phase_embed.weight", "motor_decoder.phase_embed.weight",
    "motor.persona_embeddings", "motor_decoder.persona_embeddings",
    "engram.table.weight",
}
NORM_KEYS: Set[str] = {
    "core.intra_norms.weight",
    "volumetric_core.intra_norms.weight",
    "core.shortcut_router.weight",
    "volumetric_core.shortcut_router.weight",
    "core.shortcut_fast_gate.weight",
    "volumetric_core.shortcut_fast_gate.weight",
}


def is_manifold_operator(k: str, p: jnp.ndarray) -> bool:
    """Returns True for 2D, 3D, and 4D linear operator matrices updated via Polar Newton-Schulz."""
    if k in VOCAB_KEYS or k in NORM_KEYS or "norm" in k.lower():
        return False
    return p.ndim >= 2


def zeropower_via_newtonschulz5_jax(G: jnp.ndarray, steps: int = 2, eps: float = 1e-7) -> jnp.ndarray:
    """Vectorized Quintic Newton-Schulz iteration mapping update matrices to the orthogonal manifold.
    Computes Frobenius normalization & slice trust scaling in float32, then runs the Muon quintic
    matmuls natively in bfloat16 on TPU/BF16 MXU (full 197 TFLOP/s v5e throughput, 2x less VMEM/HBM)
    when `G.dtype == jnp.bfloat16`, while keeping float32 for FP32/FP16 inputs to avoid FP16 overflow.
    For batched 3D tensors (e.g. concentric shell stacks), applies slice-relative trust scaling
    to prevent noisy, low-gradient slices from taking disproportionately massive updates."""
    orig_dtype = G.dtype
    ns_dtype = jnp.bfloat16 if orig_dtype == jnp.bfloat16 else jnp.float32
    orig_shape = G.shape
    if G.ndim > 2:
        G_mat = G.reshape(-1, orig_shape[-2], orig_shape[-1])
    else:
        G_mat = G[None, ...]

    rows, cols = G_mat.shape[-2], G_mat.shape[-1]
    transposed = rows > cols
    if transposed:
        G_mat = jnp.swapaxes(G_mat, -2, -1)

    G_f32 = G_mat.astype(jnp.float32)
    slice_norms = jnp.sqrt(jnp.sum(jnp.square(G_f32), axis=(-2, -1), keepdims=True) + eps)
    # If 3D batched tensor with multiple slices, scale polar update by relative slice confidence
    if G.ndim > 2 and orig_shape[0] > 1:
        max_slice_norm = jnp.maximum(jnp.max(slice_norms), 1e-6)
        # Only suppress numerical-zero / masked-out slices (1e-4 floor) so quiet middle shells keep full polar updates
        slice_scale = jnp.clip(slice_norms / (1e-4 * max_slice_norm + eps), 0.0, 1.0)
    else:
        slice_scale = None

    X = (G_f32 / slice_norms).astype(ns_dtype)

    # Quintic Newton-Schulz polynomial coefficients (Muon BF16-calibrated; static unroll for XLA MXU pipelining)
    a = jnp.asarray(3.4445, dtype=ns_dtype)
    b = jnp.asarray(-4.7750, dtype=ns_dtype)
    c = jnp.asarray(2.0315, dtype=ns_dtype)
    for _ in range(int(steps)):
        A = jnp.matmul(X, jnp.swapaxes(X, -2, -1), precision=lax.Precision.DEFAULT)
        B = b * A + c * jnp.matmul(A, A, precision=lax.Precision.DEFAULT)
        X = a * X + jnp.matmul(B, X, precision=lax.Precision.DEFAULT)

    if slice_scale is not None:
        X = X * slice_scale.astype(ns_dtype)
    if transposed:
        X = jnp.swapaxes(X, -2, -1)
    return X.reshape(orig_shape).astype(orig_dtype)


def clamp_spectral_norm_jax(
    W: jnp.ndarray,
    v: jnp.ndarray,
    max_spec_norm: float = 1.0,
    power_steps: int = 3,
    eps: float = 1e-6,
    compute_dtype: Optional[jnp.dtype] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Contractive spectral guard via persistent power iteration. Enforces sigma_max <= 1.0.
    Uses v_norm = ||W^T u|| from the final power step directly as sigma (strictly tighter than ||W v||,
    eliminating the redundant trailing W @ v sweep) and runs power matvecs in BF16 when requested
    while applying the final contractive scale in float32."""
    orig_dtype = W.dtype
    W_f32 = W.astype(jnp.float32)
    v_f32 = v.astype(jnp.float32)
    orig_shape = W_f32.shape
    if W_f32.ndim > 3:
        W_mat = W_f32.reshape(-1, orig_shape[-2], orig_shape[-1])
    elif W_f32.ndim == 2:
        W_mat = W_f32[None, ...]
    else:
        W_mat = W_f32

    mat_dtype = jnp.bfloat16 if compute_dtype == jnp.bfloat16 else jnp.float32
    W_mv = W_mat.astype(mat_dtype) if mat_dtype != jnp.float32 else W_mat
    W_mv_t = jnp.swapaxes(W_mv, -2, -1)

    v_final = v_f32
    n_steps = max(1, int(power_steps))
    sigma = jnp.ones((W_mat.shape[0], 1, 1), dtype=jnp.float32)
    for _ in range(n_steps):
        u = jnp.matmul(W_mv, v_final.astype(mat_dtype), precision=lax.Precision.DEFAULT).astype(jnp.float32)
        u_norm = jnp.sqrt(jnp.sum(jnp.square(u), axis=1, keepdims=True) + eps)
        u = u / u_norm
        v_next = jnp.matmul(W_mv_t, u.astype(mat_dtype), precision=lax.Precision.DEFAULT).astype(jnp.float32)
        sigma = jnp.sqrt(jnp.sum(jnp.square(v_next), axis=1, keepdims=True) + eps)
        v_final = v_next / sigma

    # Calibrated 1.05 safety factor accounts for finite-step power iteration underestimation of exact SVD
    scale = jnp.minimum(1.0, max_spec_norm / (sigma * 1.05 + eps))
    W_clamped = (W_mat * scale).reshape(orig_shape).astype(orig_dtype)
    return W_clamped, v_final.astype(v.dtype)


def _spmd_local_newtonschulz5_jax(
    G: jnp.ndarray,
    steps: int = 3,
    eps: float = 1e-7,
    mesh: Optional[Any] = None,
    param_key: str = "",
) -> jnp.ndarray:
    """
    Runs `zeropower_via_newtonschulz5_jax` without cross-chip ICI matmul collectives when `G` is
    sharded across an FSDP/MP SPMD mesh.

    For 2D tensors (<=33M elements), gathers ONCE to `PartitionSpec()`, runs all 3 quintic
    iterations locally on MXU (natively in BF16 when G is BF16, halving AllGather ICI traffic),
    and re-applies the parameter PartitionSpec.
    For 3D/4D stacked tensors (e.g. [K, D, E] shell stacks or [T_tracts, D, D]), computes the
    exact global `slice_norms` and `slice_scale` first, then processes slices in bounded chunks
    (<=16M elements/chunk) with 1 AllGather per chunk and 0 collectives inside the NS-5 loop.
    """
    if mesh is None:
        return zeropower_via_newtonschulz5_jax(G, steps=steps, eps=eps).astype(jnp.float32)

    from jax.sharding import NamedSharding, PartitionSpec
    try:
        from .sharding import get_mesh_axis_sizes, get_param_partition_tuple
    except ImportError:
        from src.jax.sharding import get_mesh_axis_sizes, get_param_partition_tuple

    fsdp_size, mp_size = get_mesh_axis_sizes(mesh)
    if fsdp_size <= 1 and mp_size <= 1:
        return zeropower_via_newtonschulz5_jax(G, steps=steps, eps=eps).astype(jnp.float32)

    ptup = get_param_partition_tuple(param_key, tuple(G.shape), fsdp_size=fsdp_size, mp_size=mp_size) if param_key else tuple(None for _ in G.shape)
    if all(ax is None for ax in ptup):
        return zeropower_via_newtonschulz5_jax(G, steps=steps, eps=eps).astype(jnp.float32)

    rep_sharding = NamedSharding(mesh, PartitionSpec())
    out_sharding = NamedSharding(mesh, PartitionSpec(*ptup))
    numel = int(math.prod(G.shape))

    if G.ndim <= 2:
        if numel <= 33_554_432:
            g_rep = jax.lax.with_sharding_constraint(G, rep_sharding)
            out = zeropower_via_newtonschulz5_jax(g_rep, steps=steps, eps=eps).astype(jnp.float32)
            return jax.lax.with_sharding_constraint(out, out_sharding)
        return zeropower_via_newtonschulz5_jax(G, steps=steps, eps=eps).astype(jnp.float32)

    orig_shape = G.shape
    ns_dtype = jnp.bfloat16 if G.dtype == jnp.bfloat16 else jnp.float32
    g_mat = G.astype(ns_dtype).reshape(-1, orig_shape[-2], orig_shape[-1])
    n_slices, rows, cols = g_mat.shape
    transposed = rows > cols

    slice_norms = jnp.sqrt(jnp.sum(jnp.square(g_mat.astype(jnp.float32)), axis=(-2, -1), keepdims=True) + eps)
    if orig_shape[0] > 1:
        max_slice_norm = jnp.maximum(jnp.max(slice_norms), 1e-6)
        slice_scale = jnp.clip(slice_norms / (1e-4 * max_slice_norm + eps), 0.0, 1.0)
    else:
        slice_scale = jnp.ones_like(slice_norms)

    max_chunk_elems = 16_777_216
    slice_elems = max(1, int(rows) * int(cols))
    chunk_sz = max(1, min(int(n_slices), max_chunk_elems // slice_elems))

    a_c = jnp.asarray(3.4445, dtype=ns_dtype)
    b_c = jnp.asarray(-4.7750, dtype=ns_dtype)
    c_c = jnp.asarray(2.0315, dtype=ns_dtype)

    if chunk_sz >= n_slices:
        g_rep = jax.lax.with_sharding_constraint(g_mat, rep_sharding)
        norm_rep = jax.lax.with_sharding_constraint(slice_norms, rep_sharding)
        scale_rep = jax.lax.with_sharding_constraint(slice_scale, rep_sharding)
        if transposed:
            g_rep = jnp.swapaxes(g_rep, -2, -1)
        X = (g_rep.astype(jnp.float32) / norm_rep).astype(ns_dtype)
        for _ in range(int(steps)):
            A = jnp.matmul(X, jnp.swapaxes(X, -2, -1), precision=lax.Precision.DEFAULT)
            B = b_c * A + c_c * jnp.matmul(A, A, precision=lax.Precision.DEFAULT)
            X = a_c * X + jnp.matmul(B, X, precision=lax.Precision.DEFAULT)
        X = X * scale_rep.astype(ns_dtype)
        if transposed:
            X = jnp.swapaxes(X, -2, -1)
        out = X.reshape(orig_shape).astype(jnp.float32)
        return jax.lax.with_sharding_constraint(out, out_sharding)

    n_chunks = (int(n_slices) + chunk_sz - 1) // chunk_sz
    pad_n = n_chunks * chunk_sz - int(n_slices)
    if pad_n > 0:
        g_pad = jnp.concatenate([g_mat, jnp.zeros((pad_n, rows, cols), dtype=ns_dtype)], axis=0)
        n_pad = jnp.concatenate([slice_norms, jnp.ones((pad_n, 1, 1), dtype=jnp.float32)], axis=0)
        s_pad = jnp.concatenate([slice_scale, jnp.zeros((pad_n, 1, 1), dtype=jnp.float32)], axis=0)
    else:
        g_pad, n_pad, s_pad = g_mat, slice_norms, slice_scale

    g_chunks = g_pad.reshape(n_chunks, chunk_sz, rows, cols)
    n_chunks_arr = n_pad.reshape(n_chunks, chunk_sz, 1, 1)
    s_chunks_arr = s_pad.reshape(n_chunks, chunk_sz, 1, 1)

    def _ns_chunk(_, inp):
        chk_g, chk_n, chk_s = inp
        chk_g = jax.lax.with_sharding_constraint(chk_g, rep_sharding)
        chk_n = jax.lax.with_sharding_constraint(chk_n, rep_sharding)
        chk_s = jax.lax.with_sharding_constraint(chk_s, rep_sharding)
        if transposed:
            chk_g = jnp.swapaxes(chk_g, -2, -1)
        x_c = (chk_g.astype(jnp.float32) / chk_n).astype(ns_dtype)
        for _ in range(int(steps)):
            A = jnp.matmul(x_c, jnp.swapaxes(x_c, -2, -1), precision=lax.Precision.DEFAULT)
            B = b_c * A + c_c * jnp.matmul(A, A, precision=lax.Precision.DEFAULT)
            x_c = a_c * x_c + jnp.matmul(B, x_c, precision=lax.Precision.DEFAULT)
        x_c = x_c * chk_s.astype(ns_dtype)
        if transposed:
            x_c = jnp.swapaxes(x_c, -2, -1)
        return None, jax.lax.with_sharding_constraint(x_c, rep_sharding)

    _, out_chunks = lax.scan(_ns_chunk, None, (g_chunks, n_chunks_arr, s_chunks_arr))
    out_flat = out_chunks.reshape(n_chunks * chunk_sz, rows, cols)[:n_slices]
    out = out_flat.reshape(orig_shape).astype(jnp.float32)
    return jax.lax.with_sharding_constraint(out, out_sharding)


def _spmd_local_clamp_spectral_norm_jax(
    W: jnp.ndarray,
    v: jnp.ndarray,
    max_spec_norm: float = 1.0,
    power_steps: int = 3,
    eps: float = 1e-6,
    mesh: Optional[Any] = None,
    param_key: str = "",
    compute_dtype: Optional[jnp.dtype] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Runs `clamp_spectral_norm_jax` without cross-chip ICI power-iteration collectives when `W`
    is sharded across an FSDP/MP SPMD mesh.
    """
    if mesh is None:
        return clamp_spectral_norm_jax(
            W, v, max_spec_norm=max_spec_norm, power_steps=power_steps, eps=eps, compute_dtype=compute_dtype
        )

    from jax.sharding import NamedSharding, PartitionSpec
    try:
        from .sharding import get_mesh_axis_sizes, get_param_partition_tuple
    except ImportError:
        from src.jax.sharding import get_mesh_axis_sizes, get_param_partition_tuple

    fsdp_size, mp_size = get_mesh_axis_sizes(mesh)
    if fsdp_size <= 1 and mp_size <= 1:
        return clamp_spectral_norm_jax(
            W, v, max_spec_norm=max_spec_norm, power_steps=power_steps, eps=eps, compute_dtype=compute_dtype
        )

    ptup = get_param_partition_tuple(param_key, tuple(W.shape), fsdp_size=fsdp_size, mp_size=mp_size) if param_key else tuple(None for _ in W.shape)
    if all(ax is None for ax in ptup):
        return clamp_spectral_norm_jax(
            W, v, max_spec_norm=max_spec_norm, power_steps=power_steps, eps=eps, compute_dtype=compute_dtype
        )

    rep_sharding = NamedSharding(mesh, PartitionSpec())
    out_sharding = NamedSharding(mesh, PartitionSpec(*ptup))
    numel = int(math.prod(W.shape))

    if W.ndim <= 2 or numel <= 16_777_216:
        w_rep = jax.lax.with_sharding_constraint(W, rep_sharding)
        v_rep = jax.lax.with_sharding_constraint(v, rep_sharding)
        w_clamped, v_next = clamp_spectral_norm_jax(
            w_rep, v_rep, max_spec_norm=max_spec_norm, power_steps=power_steps, eps=eps, compute_dtype=compute_dtype
        )
        return jax.lax.with_sharding_constraint(w_clamped, out_sharding), jax.lax.with_sharding_constraint(v_next, rep_sharding)

    orig_shape = W.shape
    w_mat = W.reshape(-1, orig_shape[-2], orig_shape[-1])
    n_slices, rows, cols = w_mat.shape
    v_mat = v.reshape(n_slices, cols, 1)
    chunk_sz = max(1, min(int(n_slices), 16_777_216 // max(1, int(rows) * int(cols))))
    n_chunks = (int(n_slices) + chunk_sz - 1) // chunk_sz
    pad_n = n_chunks * chunk_sz - int(n_slices)
    if pad_n > 0:
        w_pad = jnp.concatenate([w_mat, jnp.zeros((pad_n, rows, cols), dtype=W.dtype)], axis=0)
        v_pad = jnp.concatenate([v_mat, jnp.zeros((pad_n, cols, 1), dtype=v.dtype)], axis=0)
    else:
        w_pad, v_pad = w_mat, v_mat

    w_chunks = w_pad.reshape(n_chunks, chunk_sz, rows, cols)
    v_chunks = v_pad.reshape(n_chunks, chunk_sz, cols, 1)

    def _clamp_chunk(_, inp):
        chk_w, chk_v = inp
        chk_w = jax.lax.with_sharding_constraint(chk_w, rep_sharding)
        chk_v = jax.lax.with_sharding_constraint(chk_v, rep_sharding)
        wc, vn = clamp_spectral_norm_jax(
            chk_w, chk_v, max_spec_norm=max_spec_norm, power_steps=power_steps, eps=eps, compute_dtype=compute_dtype
        )
        return None, (jax.lax.with_sharding_constraint(wc, rep_sharding), jax.lax.with_sharding_constraint(vn, rep_sharding))

    _, (wc_chunks, vn_chunks) = lax.scan(_clamp_chunk, None, (w_chunks, v_chunks))
    wc_flat = wc_chunks.reshape(n_chunks * chunk_sz, rows, cols)[:n_slices].reshape(orig_shape)
    vn_flat = vn_chunks.reshape(n_chunks * chunk_sz, cols, 1)[:n_slices].reshape(v.shape)
    return jax.lax.with_sharding_constraint(wc_flat, out_sharding), jax.lax.with_sharding_constraint(vn_flat, rep_sharding)


def _normalize_opt_memory_mode(memory_mode: Optional[str]) -> str:
    mode = str(memory_mode or DEFAULT_OPT_MEMORY_MODE).strip().lower()
    if mode not in OPT_MEMORY_MODES:
        raise ValueError(f"Unsupported opt_memory_mode={memory_mode!r}. Choose from {OPT_MEMORY_MODES}.")
    return mode


def _split_fp32_to_bf16_and_low16(x_f32: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Losslessly splits IEEE-754 float32 into upper 16-bit bfloat16 + lower 16-bit uint16 residual."""
    bits = lax.bitcast_convert_type(x_f32.astype(jnp.float32), jnp.uint32)
    hi_u16 = (bits >> jnp.uint32(16)).astype(jnp.uint16)
    lo_u16 = (bits & jnp.uint32(0xFFFF)).astype(jnp.uint16)
    return lax.bitcast_convert_type(hi_u16, jnp.bfloat16), lo_u16


def _merge_bf16_and_low16_to_fp32(hi_bf16: jnp.ndarray, lo_u16: jnp.ndarray) -> jnp.ndarray:
    """Bit-exact IEEE-754 float32 reconstruction from bfloat16 upper bits + uint16 lower mantissa bits."""
    hi_u32 = lax.bitcast_convert_type(hi_bf16, jnp.uint16).astype(jnp.uint32)
    lo_u32 = lo_u16.astype(jnp.uint32)
    return lax.bitcast_convert_type((hi_u32 << jnp.uint32(16)) | lo_u32, jnp.float32)


def _stochastic_round_bf16(x_f32: jnp.ndarray, rng_key: jax.Array) -> jnp.ndarray:
    """Unbiased IEEE-754 float32 -> bfloat16 stochastic rounding (zero bias down to tiny LRs)."""
    x32 = x_f32.astype(jnp.float32)
    bits = lax.bitcast_convert_type(x32, jnp.uint32)
    # Generate 16 random bits/element directly (2x fewer Threefry2x32 PRNG rounds on TPU VPU)
    rand_u16 = jax.random.bits(rng_key, shape=x32.shape, dtype=jnp.uint16).astype(jnp.uint32)
    # Guard against inf/NaN and max-finite overflow (0x7F7F0000 is max finite BF16 magnitude)
    safe_round = (bits & jnp.uint32(0x7FFFFFFF)) < jnp.uint32(0x7F7F0000)
    rounded_bits = (bits + rand_u16) & jnp.uint32(0xFFFF0000)
    sr_bf16 = lax.bitcast_convert_type((rounded_bits >> jnp.uint32(16)).astype(jnp.uint16), jnp.bfloat16)
    return jnp.where(safe_round, sr_bf16, x32.astype(jnp.bfloat16))


def init_spheroid_opt_state(
    params: Dict[str, jnp.ndarray],
    key: Optional[jax.Array] = None,
    memory_mode: str = DEFAULT_OPT_MEMORY_MODE,
) -> Dict[str, Any]:
    """Initializes single-moment buffers for matrices, AdamW buffers for vocab/1D, and power vectors.

    memory_mode (applies to bfloat16 manifold operators and the large sparse bfloat16 `engram.table.weight`;
    dense vocab/norms/1D & FP32/FP16 params always keep FP32 states):
      - "compact" (default): bfloat16 momentum `m` (and BF16 `v` for `engram.table.weight`) + unbiased BF16 stochastic rounding (no master_p; ~60-70% smaller).
      - "exact" (backup):    bfloat16 momentum `m` (and BF16 `v` for `engram.table.weight`) + uint16 lower-16-bit `master_low16` (bit-exact FP32; ~43-47% smaller).
      - "fp32" (legacy):     full float32 `master_p` + float32 `m` (+ float32 `v`) for all parameters.
    """
    if key is None:
        key = jax.random.PRNGKey(42)
    mode = _normalize_opt_memory_mode(memory_mode)

    opt_m: Dict[str, jnp.ndarray] = {}
    opt_v: Dict[str, jnp.ndarray] = {}
    master_p: Dict[str, jnp.ndarray] = {}
    master_low16: Dict[str, jnp.ndarray] = {}
    power_v: Dict[str, jnp.ndarray] = {}

    for k, p in params.items():
        if not jnp.issubdtype(p.dtype, jnp.inexact):
            continue
        is_man = is_manifold_operator(k, p)
        is_engram_table = (k == "engram.table.weight")
        is_bf16 = (p.dtype == jnp.bfloat16)
        if (is_man or is_engram_table) and is_bf16 and mode == "compact":
            # Option 2 (default): BF16 moments + stochastic rounding on BF16 weights (0B master_p).
            # For `engram.table.weight` (246M-3.2B sparse rows, cols=64), BF16 m + BF16 v avoids
            # FP32 2x TPU tile-padding inflation (~6.0 GB -> ~1.98 GB on 1x TPU v5e) while keeping
            # the full FP32 8-bit exponent range (1e-38..3e38) so AdamW second moments never underflow.
            opt_m[k] = jnp.zeros(p.shape, dtype=jnp.bfloat16)
            if is_engram_table:
                opt_v[k] = jnp.zeros(p.shape, dtype=jnp.bfloat16)
        elif (is_man or is_engram_table) and is_bf16 and mode == "exact":
            # Option 1 (backup): BF16 moments + uint16 lower-mantissa residual (bit-exact FP32 master weights)
            opt_m[k] = jnp.zeros(p.shape, dtype=jnp.bfloat16)
            master_low16[k] = jnp.zeros(p.shape, dtype=jnp.uint16)
            if is_engram_table:
                opt_v[k] = jnp.zeros(p.shape, dtype=jnp.bfloat16)
        else:
            # Store float32 master weights only as an independent buffer copy (never alias float32 `p`,
            # which would fail XLA `donate_argnums=(0, 1)` with duplicate buffer donation).
            master_p[k] = jnp.copy(p.astype(jnp.float32))
            opt_m[k] = jnp.zeros(p.shape, dtype=jnp.float32)
        if not is_man and k not in opt_v:
            opt_v[k] = jnp.zeros(p.shape, dtype=jnp.float32)
        if k in RECURRENT_KEYS:
            key, subkey = jax.random.split(key)
            orig_shape = p.shape
            mat_b = orig_shape[0] if p.ndim == 3 else (orig_shape[0] * orig_shape[1] if p.ndim == 4 else 1)
            mat_n = orig_shape[-1]
            v_init = jax.random.normal(subkey, (mat_b, mat_n, 1), dtype=jnp.float32)
            v_init = v_init / jnp.sqrt(jnp.sum(jnp.square(v_init), axis=1, keepdims=True) + 1e-6)
            power_v[k] = v_init

    opt_state: Dict[str, Any] = {
        "step": jnp.array(0, dtype=jnp.int32),
        "m": opt_m,
        "v": opt_v,
        "master_p": master_p,
        "power_v": power_v,
        "diag": {
            "grad_norm": jnp.array(0.0, dtype=jnp.float32),
            "was_clipped": jnp.array(0.0, dtype=jnp.float32),
            "was_skipped": jnp.array(0.0, dtype=jnp.float32),
            "u_ratio_manifold": jnp.array(0.0, dtype=jnp.float32),
            "u_ratio_vocab": jnp.array(0.0, dtype=jnp.float32),
            "u_ratio_1d": jnp.array(0.0, dtype=jnp.float32),
            "replica_drift": jnp.array(0.0, dtype=jnp.float32),
            "scmer_loss": jnp.array(0.0, dtype=jnp.float32),
            "neg_cov_loss": jnp.array(0.0, dtype=jnp.float32),
        },
    }
    if master_low16:
        opt_state["master_low16"] = master_low16
    return opt_state


def _compute_loss_and_grads(
    p: Dict[str, jnp.ndarray],
    q_batch: jnp.ndarray,
    r_batch: jnp.ndarray,
    buffers: Tuple[jnp.ndarray, jnp.ndarray],
    config: ModelConfigV5,
    pad_id: int,
    repetition_penalty: float,
    remat: Union[bool, str],
    feedback_tokens: Optional[jnp.ndarray],
    sampling_p: Any,
    pure_tf: bool,
    deliberation_mode: str = "teacher_forcing",
    encephalization_alpha: float = 1.0,
    target_weights: Optional[jnp.ndarray] = None,
    mesh: Optional[Any] = None,
    memory_ids: Optional[jnp.ndarray] = None,
    dropout_key: Optional[jax.Array] = None,
):
    """Computes loss and gradients for SpheroidOptimizer with static teacher-forcing dispatch."""
    target_len = r_batch.shape[1]

    eff_drop_key = dropout_key
    if eff_drop_key is None and float(getattr(config, "shortcut_dropout_rate", 0.0)) > 0.0:
        seed_q = jnp.sum(q_batch.astype(jnp.int32) * jnp.int32(31))
        seed_r = jnp.sum(r_batch.astype(jnp.int32) * jnp.int32(131))
        eff_drop_key = jax.random.PRNGKey(seed_q ^ seed_r)

    has_fp16_params = any(getattr(v, "dtype", None) == jnp.float16 for v in p.values())
    fp16_loss_scale = 256.0 if has_fp16_params else 1.0

    def _loss_fn(param_dict):
        raw_loss = training_rollout(
            param_dict,
            q_batch,
            target_len,
            buffers,
            config=config,
            feedback_tokens=feedback_tokens,
            sampling_p=sampling_p,
            pad_id=pad_id,
            repetition_penalty=repetition_penalty,
            targets=r_batch,
            remat=remat,
            pure_teacher_forcing=pure_tf,
            deliberation_mode=deliberation_mode,
            encephalization_alpha=encephalization_alpha,
            target_weights=target_weights,
            mesh=mesh,
            memory_ids=memory_ids,
            shortcut_dropout_key=eff_drop_key,
        )
        return raw_loss * fp16_loss_scale if has_fp16_params else raw_loss

    loss_val, grads = jax.value_and_grad(_loss_fn, allow_int=True)(p)
    if has_fp16_params:
        inv_scale = jnp.asarray(1.0 / fp16_loss_scale, dtype=jnp.float32)
        loss_val = loss_val.astype(jnp.float32) * inv_scale
        grads = jax.tree_util.tree_map(
            lambda g: (
                (g.astype(jnp.float32) * inv_scale)
                if getattr(g, "dtype", None) == jnp.float16
                else (
                    (g * inv_scale.astype(g.dtype))
                    if (hasattr(g, "dtype") and jnp.issubdtype(g.dtype, jnp.floating))
                    else g
                )
            ),
            grads,
        )
    return loss_val, grads


def _scmer_grad(
    p: Dict[str, jnp.ndarray],
    opt_s: Dict[str, Any],
    strength: float,
    sample_size: int = 512,
    interval: int = 8,
    margin: float = 0.10,
    pair_samples: int = 8192,
    eps: float = 1e-6,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Selective Cosine-Margin Embedding Regularization (SCMER).

    Computes a sparse auxiliary gradient on (B, D) alongside sampled token indices (B,).
    Does NOT allocate a second full (V, D) table.

    Derives PRNG key safely from base seed, optimizer step, and regularization event:
        sampling_key = fold_in(fold_in(base_key, step), reg_event)
    """
    key = "sensory.embedding.weight"
    zero = jnp.array(0.0, dtype=jnp.float32)
    if strength < 0.0:
        raise ValueError("scmer_lambda must be non-negative")
    if sample_size < 2:
        raise ValueError("scmer_subsample must be at least 2")
    if interval < 1:
        raise ValueError("scmer_interval must be at least 1")

    if key not in p or strength == 0.0:
        width = p[key].shape[1] if key in p else 1
        dummy_ids = jnp.zeros((sample_size,), dtype=jnp.int32)
        dummy_grad = jnp.zeros((sample_size, width), dtype=jnp.float32)
        return dummy_ids, dummy_grad, zero

    raw_table = opt_s.get("master_p", {}).get(key, p[key])
    vocab_size, width = raw_table.shape
    actual_sample_size = min(max(2, int(sample_size)), int(vocab_size))
    dummy_ids = jnp.zeros((actual_sample_size,), dtype=jnp.int32)
    dummy_grad = jnp.zeros((actual_sample_size, width), dtype=jnp.float32)

    if vocab_size < 2:
        return dummy_ids, dummy_grad, zero

    next_step = opt_s["step"] + 1
    reg_event = next_step // interval

    # Reproducible resume-safe PRNG key derived from seed, step, and regularization event
    base_seed = opt_s.get("seed", 42)
    base_key = jax.random.PRNGKey(base_seed) if (not hasattr(base_seed, "ndim") or base_seed.ndim == 0) else base_seed
    sampling_key = jax.random.fold_in(jax.random.fold_in(base_key, next_step), reg_event)

    def _apply(_):
        # Cast embedding table to FP32 lazily inside _apply so non-SCMER steps pay zero HBM cast overhead
        table = raw_table.astype(jnp.float32)
        token_ids, grad_rows, reg_loss = compute_scmer_step(
            table=table,
            step_key=sampling_key,
            strength=strength,
            subsample=sample_size,
            pair_samples=pair_samples,
            margin=margin,
            eps=eps,
        )
        return token_ids, grad_rows, reg_loss

    def _noop(_):
        return dummy_ids, dummy_grad, zero

    return lax.cond((next_step % interval) == 0, _apply, _noop, operand=None)


def _apply_spheroid_grads(
    p: Dict[str, jnp.ndarray],
    opt_s: Dict[str, Any],
    grads: Dict[str, jnp.ndarray],
    base_lr: Any,
    weight_decay: float,
    param_masks: Optional[Dict[str, jnp.ndarray]] = None,
    scmer_lambda: float = 0.05,
    scmer_subsample: int = 512,
    scmer_interval: int = 8,
    scmer_margin: float = 0.12,
    scmer_pair_samples: int = 8192,
    neg_cov_lambda: Optional[float] = None,
    neg_cov_mode: str = "cosine_asymmetric",
    neg_cov_subsample: Optional[int] = None,
    neg_cov_interval: Optional[int] = None,
    neg_cov_margin: Optional[float] = None,
    neg_cov_pair_samples: Optional[int] = None,
    grad_clip_norm: float = 1.0,
    lr_1d_scale: float = 0.2,
    mesh: Optional[Any] = None,
    config: Optional[ModelConfigV5] = None,
    ns_steps: int = 3,
    spectral_power_steps: int = 1,
) -> Tuple[Dict[str, jnp.ndarray], Dict[str, Any]]:
    """Applies Polar Newton-Schulz, recurrent spectral clamp, and AdamW with zero-barrier in-place donation."""
    eff_lambda = neg_cov_lambda if neg_cov_lambda is not None else scmer_lambda
    eff_subsample = neg_cov_subsample if neg_cov_subsample is not None else scmer_subsample
    eff_interval = neg_cov_interval if neg_cov_interval is not None else scmer_interval
    eff_margin = neg_cov_margin if neg_cov_margin is not None else scmer_margin
    eff_pairs = neg_cov_pair_samples if neg_cov_pair_samples is not None else scmer_pair_samples

    if param_masks is not None:
        grads = {
            k: (g * param_masks[k] if (k in param_masks and jnp.issubdtype(g.dtype, jnp.inexact)) else g)
            for k, g in grads.items()
        }

    # Clip task gradients first so periodic SCMER updates never attenuate shell/attention updates.
    # Pre-validate BOTH grad_norm and base_lr before entering _apply_step so non-finite LR/grads
    # short-circuit cleanly via _skip_step without requiring a post-loop full-model HBM rollback scan.
    grad_norm = jnp.sqrt(
        sum(jnp.sum(jnp.square(g.astype(jnp.float32))) for g in grads.values() if jnp.issubdtype(g.dtype, jnp.inexact))
    )
    lr_f32 = jnp.asarray(base_lr, dtype=jnp.float32)
    is_finite = jnp.isfinite(grad_norm) & jnp.isfinite(lr_f32)
    clip_scale = jnp.where(is_finite, jnp.minimum(1.0, grad_clip_norm / (grad_norm + 1e-6)), 0.0)

    # Hoist static config guard thresholds outside the per-parameter update loop
    _s_mix_max = float(getattr(config, "shortcut_mix_max", 0.20)) if config is not None else 0.20
    _gate_min = float(getattr(config, "shortcut_gate_min", -2.5)) if config is not None else -2.5
    _gate_max = float(getattr(config, "shortcut_gate_max", 2.0)) if config is not None else 2.0
    _gain_min = float(getattr(config, "shell_gain_min", 0.20)) if config is not None else 0.20
    _alpha_min = float(getattr(config, "sync_inward_alpha_min", -0.5)) if config is not None else -0.5
    _use_dyn_mot = (config is not None) and bool(getattr(config, "use_dynamic_mot", True))

    def _apply_step():
        cur_step = opt_s["step"] + 1
        opt_master_dict = opt_s.get("master_p")
        has_master = isinstance(opt_master_dict, dict) and len(opt_master_dict) > 0
        opt_low16_dict = opt_s.get("master_low16")
        has_low16 = isinstance(opt_low16_dict, dict) and len(opt_low16_dict) > 0
        sr_base_key = jax.random.fold_in(jax.random.PRNGKey(42), cur_step)
        new_params = {}
        new_m = {}
        new_v = {}
        new_master_p = {}
        new_master_low16 = {}
        new_power_v = dict(opt_s["power_v"])

        scmer_token_ids, scmer_grad_rows, scmer_loss = _scmer_grad(
            p,
            opt_s,
            eff_lambda,
            sample_size=eff_subsample,
            interval=eff_interval,
            margin=eff_margin,
            pair_samples=eff_pairs,
        )

        lr_1d = lr_1d_scale * lr_f32
        lr_vocab = jnp.minimum(lr_f32, 6.0e-4)
        lr_vocab_decay = 1.0 - lr_vocab * weight_decay
        lr_manifold_decay = 1.0 - lr_f32 * weight_decay
        inv_bc1 = 1.0 / (1.0 - jnp.power(0.9, cur_step))
        inv_bc2 = 1.0 / (1.0 - jnp.power(0.95, cur_step))

        # Track squared update and parameter norms per group for diagnostic logging
        sq_diff_m = 0.0
        sq_norm_m = 0.0
        sq_diff_v = 0.0
        sq_norm_v = 0.0
        sq_diff_1d = 0.0
        sq_norm_1d = 0.0

        for k, param in p.items():
            if not jnp.issubdtype(param.dtype, jnp.inexact):
                new_params[k] = param
                continue

            # Fuse clip scaling directly per parameter in native dtype (no pre-materialized clipped_grads buffer)
            g = grads[k]
            g = (g * clip_scale.astype(g.dtype)).astype(jnp.float32)
            m_prev = opt_s["m"][k].astype(jnp.float32)
            has_k_master = has_master and (k in opt_master_dict)
            has_k_low16 = has_low16 and (k in opt_low16_dict) and (param.dtype == jnp.bfloat16)
            if has_k_master:
                p_f32 = opt_master_dict[k]
            elif has_k_low16:
                p_f32 = _merge_bf16_and_low16_to_fp32(param, opt_low16_dict[k])
            else:
                p_f32 = param.astype(jnp.float32)

            if eff_lambda > 0.0 and k == "sensory.embedding.weight":
                g = g.at[scmer_token_ids].add(scmer_grad_rows)
                # Anchor global vocabulary centroid mu_V -> 0 reusing already-loaded p_f32 (saves 98 MB cast)
                mu_v = jnp.mean(p_f32, axis=0, keepdims=True)
                g = g + eff_lambda * mu_v
                if param_masks is not None and k in param_masks:
                    g = g * param_masks[k]

            if is_manifold_operator(k, param):
                m_new = 0.95 * m_prev + 0.05 * g
                new_m[k] = m_new.astype(opt_s["m"][k].dtype)

                # Recurrent manifold weights are bounded by contractive spectral clamp; exempt from weight decay
                p_decayed = p_f32 if k in RECURRENT_KEYS else (p_f32 * lr_manifold_decay)
                # Run quintic NS-5 natively in BF16 MXU for BF16 manifold weights (FP32 for FP32/FP16)
                m_ns = m_new.astype(jnp.bfloat16) if param.dtype == jnp.bfloat16 else m_new
                O = _spmd_local_newtonschulz5_jax(m_ns, steps=ns_steps, mesh=mesh, param_key=k).astype(jnp.float32)

                rows = param.shape[-2]
                cols = param.shape[-1]
                aspect_scale = math.sqrt(max(1.0, float(rows) / float(cols)))
                p_updated = p_decayed - (lr_f32 * aspect_scale) * O

                if k in RECURRENT_KEYS:
                    p_updated, v_next = _spmd_local_clamp_spectral_norm_jax(
                        p_updated,
                        opt_s["power_v"][k],
                        max_spec_norm=1.0,
                        power_steps=spectral_power_steps,
                        mesh=mesh,
                        param_key=k,
                        compute_dtype=param.dtype,
                    )
                    new_power_v[k] = v_next

                sq_diff_m = sq_diff_m + jnp.sum(jnp.square(p_updated - p_f32))
                sq_norm_m = sq_norm_m + jnp.sum(jnp.square(p_f32))

                if has_k_master:
                    new_master_p[k] = p_updated.astype(jnp.float32)
                    new_params[k] = p_updated.astype(param.dtype)
                elif has_k_low16:
                    p_bf16, p_lo16 = _split_fp32_to_bf16_and_low16(p_updated)
                    new_params[k] = p_bf16
                    new_master_low16[k] = p_lo16
                elif param.dtype == jnp.bfloat16:
                    k_rng = jax.random.fold_in(sr_base_key, zlib.crc32(k.encode("utf-8")) & 0xFFFFFFFF)
                    new_params[k] = _stochastic_round_bf16(p_updated, k_rng)
                else:
                    new_params[k] = p_updated.astype(param.dtype)

            elif k in VOCAB_KEYS:
                v_prev = opt_s["v"][k].astype(jnp.float32)
                m_new = 0.9 * m_prev + 0.1 * g
                v_new = 0.95 * v_prev + 0.05 * jnp.square(g)
                new_m[k] = m_new.astype(opt_s["m"][k].dtype)
                new_v[k] = v_new.astype(opt_s["v"][k].dtype)

                m_hat = m_new * inv_bc1
                v_hat = v_new * inv_bc2
                step_dir = m_hat / (jnp.sqrt(v_hat) + 1e-6)
                p_decayed = p_f32 * lr_vocab_decay
                p_updated = p_decayed - lr_vocab * step_dir

                sq_diff_v = sq_diff_v + jnp.sum(jnp.square(p_updated - p_f32))
                sq_norm_v = sq_norm_v + jnp.sum(jnp.square(p_f32))

                if has_k_master:
                    new_master_p[k] = p_updated.astype(jnp.float32)
                    new_params[k] = p_updated.astype(param.dtype)
                elif has_k_low16:
                    p_bf16, p_lo16 = _split_fp32_to_bf16_and_low16(p_updated)
                    new_params[k] = p_bf16
                    new_master_low16[k] = p_lo16
                elif param.dtype == jnp.bfloat16:
                    k_rng = jax.random.fold_in(sr_base_key, zlib.crc32(k.encode("utf-8")) & 0xFFFFFFFF)
                    new_params[k] = _stochastic_round_bf16(p_updated, k_rng)
                else:
                    new_params[k] = p_updated.astype(param.dtype)

            else:
                v_prev = opt_s["v"][k].astype(jnp.float32)
                m_new = 0.9 * m_prev + 0.1 * g
                v_new = 0.95 * v_prev + 0.05 * jnp.square(g)
                new_m[k] = m_new.astype(opt_s["m"][k].dtype)
                new_v[k] = v_new.astype(opt_s["v"][k].dtype)

                m_hat = m_new * inv_bc1
                v_hat = v_new * inv_bc2
                step_dir = m_hat / (jnp.sqrt(v_hat) + 1e-6)
                is_core_valve = k.startswith("core.") and any(
                    t in k for t in ("shell_gains", "shortcut_gate", "shortcut_fast_gate", "laminar_", "_mix_scale", "sync_inward_alpha")
                )
                eff_lr_1d = lr_f32 if is_core_valve else lr_1d
                p_updated = p_f32 - eff_lr_1d * step_dir

                # Guard structural coupling scalars, shortcut gates, inward cascade gates, and shell gains from depth collapse
                if "radial_mix_scale" in k:
                    p_updated = jnp.clip(p_updated, 0.02, 1.0)
                elif "shortcut_mix_scale" in k:
                    p_updated = jnp.clip(p_updated, 0.01, max(0.02, _s_mix_max))
                elif "shortcut_gate" in k:
                    if _use_dyn_mot:
                        # Dynamic MoT uses smooth tanh logit soft-capping + shift-invariant softmax simplex; keep wide float guard only
                        p_updated = jnp.clip(p_updated, -8.0, 8.0)
                    else:
                        p_updated = jnp.clip(p_updated, _gate_min, max(_gate_min + 0.1, _gate_max))
                elif "shell_scale" in k:
                    p_updated = jnp.clip(p_updated, 0.15, 5.0)
                elif "shell_gains" in k:
                    p_updated = jnp.clip(p_updated, _gain_min, 2.0)
                elif "sync_inward_alpha" in k:
                    p_updated = jnp.clip(p_updated, _alpha_min, 6.0)
                elif "sync_inward_beta" in k:
                    p_updated = jnp.clip(p_updated, -2.0, 1.2)
                elif "shortcut_fast_gate.bias" in k:
                    p_updated = jnp.clip(p_updated, -6.0, 4.0)

                sq_diff_1d = sq_diff_1d + jnp.sum(jnp.square(p_updated - p_f32))
                sq_norm_1d = sq_norm_1d + jnp.sum(jnp.square(p_f32))

                if has_k_master:
                    new_master_p[k] = p_updated.astype(jnp.float32)
                new_params[k] = p_updated.astype(param.dtype)

            if param_masks is not None and k in param_masks:
                mask = param_masks[k]
                p_updated = jnp.where(mask > 0.0, p_updated, p_f32)
                m_new = jnp.where(mask > 0.0, new_m[k], m_prev)
                new_m[k] = m_new.astype(opt_s["m"][k].dtype)
                if k in opt_s["v"]:
                    v_prev = opt_s["v"][k].astype(jnp.float32)
                    v_new = jnp.where(mask > 0.0, new_v[k], v_prev)
                    new_v[k] = v_new.astype(opt_s["v"][k].dtype)
                if has_k_master:
                    new_master_p[k] = p_updated.astype(jnp.float32)
                    new_params[k] = p_updated.astype(param.dtype)
                elif has_k_low16:
                    p_bf16_m, p_lo16_m = _split_fp32_to_bf16_and_low16(p_updated)
                    new_params[k] = p_bf16_m
                    new_master_low16[k] = p_lo16_m
                else:
                    new_params[k] = jnp.where(mask > 0.0, new_params[k], param)

        # O(1) scalar finiteness check + direct return of new buffers (no full-model HBM barrier or old/new copy)
        # so XLA streams every parameter & moment update strictly in-place into donated buffers.
        params_finite = jnp.isfinite(sq_diff_m + sq_diff_v + sq_diff_1d)
        u_ratio_m = jnp.sqrt(sq_diff_m / (sq_norm_m + 1e-8))
        u_ratio_v = jnp.sqrt(sq_diff_v / (sq_norm_v + 1e-8))
        u_ratio_1d = jnp.sqrt(sq_diff_1d / (sq_norm_1d + 1e-8))
        was_clipped = jnp.where(grad_norm > grad_clip_norm, 1.0, 0.0)
        was_skipped = jnp.where(params_finite, 0.0, 1.0)

        step_diag = {
            "grad_norm": grad_norm,
            "was_clipped": was_clipped,
            "was_skipped": was_skipped,
            "u_ratio_manifold": jnp.where(params_finite, u_ratio_m, 0.0),
            "u_ratio_vocab": jnp.where(params_finite, u_ratio_v, 0.0),
            "u_ratio_1d": jnp.where(params_finite, u_ratio_1d, 0.0),
            "replica_drift": jnp.array(0.0, dtype=jnp.float32),
            "scmer_loss": scmer_loss,
            "neg_cov_loss": scmer_loss,
        }

        new_opt_state = dict(opt_s)
        new_opt_state.update({
            "step": cur_step,
            "m": new_m,
            "v": new_v,
            "power_v": new_power_v,
            "diag": step_diag,
        })
        if has_master and new_master_p:
            new_opt_state["master_p"] = new_master_p
        if has_low16 and new_master_low16:
            new_opt_state["master_low16"] = new_master_low16
        return new_params, new_opt_state

    def _skip_step():
        zero_scmer = jnp.array(0.0, dtype=jnp.float32)
        skip_diag = {
            "grad_norm": jnp.where(is_finite, grad_norm, jnp.array(-1.0, dtype=jnp.float32)),
            "was_clipped": jnp.array(0.0, dtype=jnp.float32),
            "was_skipped": jnp.array(1.0, dtype=jnp.float32),
            "u_ratio_manifold": jnp.array(0.0, dtype=jnp.float32),
            "u_ratio_vocab": jnp.array(0.0, dtype=jnp.float32),
            "u_ratio_1d": jnp.array(0.0, dtype=jnp.float32),
            "replica_drift": jnp.array(0.0, dtype=jnp.float32),
            "scmer_loss": zero_scmer,
            "neg_cov_loss": zero_scmer,
        }
        skip_opt_state = dict(opt_s)
        skip_opt_state["diag"] = skip_diag
        return p, skip_opt_state

    return lax.cond(is_finite, _apply_step, _skip_step)


def _is_pure_teacher_forcing(sampling_p: Any, deliberation_mode: str = "teacher_forcing") -> bool:
    return deliberation_mode in ("teacher_forcing", "pure_tf")


def _is_donation_conflict_error_global(exc: BaseException) -> bool:
    msg = str(exc or "").lower()
    return (
        "donate the same buffer twice" in msg
        or "attempt to donate" in msg
        or "buffer is already donated" in msg
        or "aliased by another" in msg
    )


def build_spheroid_train_engine(
    config: ModelConfigV5,
    buffers: Tuple[jnp.ndarray, jnp.ndarray],
    pad_id: int = 0,
    weight_decay: float = 0.01,
    repetition_penalty: float = 1.25,
    remat: Union[bool, str] = False,
    deliberation_mode: str = "teacher_forcing",
    param_masks: Optional[Dict[str, jnp.ndarray]] = None,
    scmer_lambda: float = 0.05,
    scmer_subsample: int = 512,
    scmer_interval: int = 8,
    scmer_margin: float = 0.12,
    scmer_pair_samples: int = 8192,
    neg_cov_lambda: Optional[float] = None,
    neg_cov_mode: str = "cosine_asymmetric",
    neg_cov_subsample: Optional[int] = None,
    neg_cov_interval: Optional[int] = None,
    neg_cov_margin: Optional[float] = None,
    neg_cov_pair_samples: Optional[int] = None,
    grad_clip_norm: float = 1.0,
    lr_1d_scale: float = 0.2,
    donate: bool = False,
) -> Tuple[Callable, Callable]:
    """
    Builds decoupled JIT-compiled gradient computation and optimizer application functions.
    Enables gradient accumulation across batches with zero intermediate Python overhead.
    When `donate=True`, `apply_opt_step` donates `(params, opt_state)` in-place to
    avoid keeping duplicate copies of weights, optimizer moments, and large Engram tables in HBM.
    """
    eff_lambda = neg_cov_lambda if neg_cov_lambda is not None else scmer_lambda
    eff_subsample = neg_cov_subsample if neg_cov_subsample is not None else scmer_subsample
    eff_interval = neg_cov_interval if neg_cov_interval is not None else scmer_interval
    eff_margin = neg_cov_margin if neg_cov_margin is not None else scmer_margin
    eff_pairs = neg_cov_pair_samples if neg_cov_pair_samples is not None else scmer_pair_samples

    @partial(jax.jit, static_argnames=("pure_tf", "deliberation_mode"))
    def _compute_grad_jit(p, q_batch, r_batch, feedback_tokens, sampling_p, pure_tf: bool, deliberation_mode: str, encephalization_alpha: float = 1.0, target_weights: Optional[jnp.ndarray] = None, memory_ids: Optional[jnp.ndarray] = None):
        return _compute_loss_and_grads(
            p, q_batch, r_batch, buffers, config, pad_id, repetition_penalty, remat, feedback_tokens, sampling_p, pure_tf, deliberation_mode=deliberation_mode, encephalization_alpha=encephalization_alpha, target_weights=target_weights, memory_ids=memory_ids
        )

    def compute_grad_step(p, q_batch, r_batch, feedback_tokens=None, sampling_p=1.0, deliberation_mode=deliberation_mode, encephalization_alpha=1.0, target_weights=None, memory_ids=None):
        return _compute_grad_jit(p, q_batch, r_batch, feedback_tokens, sampling_p, _is_pure_teacher_forcing(sampling_p, deliberation_mode), deliberation_mode, encephalization_alpha, target_weights, memory_ids)

    def _apply_core(p, opt_s, grads, base_lr):
        return _apply_spheroid_grads(
            p, opt_s, grads, base_lr, weight_decay, param_masks=param_masks,
            scmer_lambda=eff_lambda, scmer_subsample=eff_subsample,
            scmer_interval=eff_interval, scmer_margin=eff_margin,
            scmer_pair_samples=eff_pairs,
            grad_clip_norm=grad_clip_norm, lr_1d_scale=lr_1d_scale,
            config=config,
        )

    _apply_variants: Dict[bool, Callable] = {}
    _donation_disabled = [False]

    def _get_apply_fn(allow_don: bool) -> Callable:
        if allow_don not in _apply_variants:
            if allow_don:
                _apply_variants[allow_don] = jax.jit(_apply_core, donate_argnums=(0, 1))
            else:
                _apply_variants[allow_don] = jax.jit(_apply_core)
        return _apply_variants[allow_don]

    def apply_opt_step(p, opt_s, grads, base_lr):
        lr_arr = jnp.asarray(base_lr, dtype=jnp.float32)
        allow_don = bool(donate) and (not _donation_disabled[0])
        fn = _get_apply_fn(allow_don)
        try:
            return fn(p, opt_s, grads, lr_arr)
        except Exception as exc:
            if allow_don and _is_donation_conflict_error_global(exc):
                _donation_disabled[0] = True
                return _get_apply_fn(False)(p, opt_s, grads, lr_arr)
            raise

    apply_opt_step.clear_compiled = lambda: _apply_variants.clear()
    return compute_grad_step, apply_opt_step


def build_train_step_spheroid(
    config: ModelConfigV5,
    buffers: Tuple[jnp.ndarray, jnp.ndarray],
    pad_id: int = 0,
    weight_decay: float = 0.01,
    repetition_penalty: float = 1.25,
    remat: Union[bool, str] = False,
    deliberation_mode: str = "teacher_forcing",
    param_masks: Optional[Dict[str, jnp.ndarray]] = None,
    scmer_lambda: float = 0.05,
    scmer_subsample: int = 512,
    scmer_interval: int = 8,
    scmer_margin: float = 0.12,
    scmer_pair_samples: int = 8192,
    neg_cov_lambda: Optional[float] = None,
    neg_cov_mode: str = "cosine_asymmetric",
    neg_cov_subsample: Optional[int] = None,
    neg_cov_interval: Optional[int] = None,
    neg_cov_margin: Optional[float] = None,
    neg_cov_pair_samples: Optional[int] = None,
    grad_clip_norm: float = 1.0,
    lr_1d_scale: float = 0.2,
    donate: bool = False,
    grad_accum: int = 1,
) -> Callable:
    """Builds a single fused JIT-compiled train_step combining forward, backward, optional
    lax.scan micro-batch gradient accumulation, and SpheroidOptimizer in ONE XLA executable.

    When `donate=True`, `(params, opt_state)` are donated in-place (`donate_argnums=(0, 1)`),
    halving peak HBM/VRAM on single-device TPUs and GPUs (especially with 246M+ Engram tables).
    When `grad_accum > 1`, `q_batch`/`r_batch` (and optional `feedback_tokens`/`target_weights`)
    have leading axis `(grad_accum, B, seq)` and execute via fused `lax.scan` with zero Python
    dispatch overhead between micro-batches.
    Exposes `.aot_compile(...)` and `.clear_compiled()` for zero-mutation AOT warmup.
    """
    eff_lambda = neg_cov_lambda if neg_cov_lambda is not None else scmer_lambda
    eff_subsample = neg_cov_subsample if neg_cov_subsample is not None else scmer_subsample
    eff_interval = neg_cov_interval if neg_cov_interval is not None else scmer_interval
    eff_margin = neg_cov_margin if neg_cov_margin is not None else scmer_margin
    eff_pairs = neg_cov_pair_samples if neg_cov_pair_samples is not None else scmer_pair_samples
    n_accum = max(1, int(grad_accum))

    compiled_variants: Dict[Tuple[bool, str, bool], Callable] = {}
    aot_compiled: Dict[Tuple[Any, ...], Any] = {}
    donation_disabled: set = set()

    def _get_variant(pure_tf: bool, d_mode: str, allow_don: bool) -> Callable:
        key = (pure_tf, d_mode, allow_don)
        if key in compiled_variants:
            return compiled_variants[key]

        def _fused_core(p, opt_s, q_batch, r_batch, base_lr, feedback_tokens, sampling_p, encephalization_alpha, target_weights):
            step_drop_key = (
                jax.random.fold_in(jax.random.PRNGKey(42), opt_s["step"].astype(jnp.int32))
                if float(getattr(config, "shortcut_dropout_rate", 0.0)) > 0.0
                else None
            )
            if n_accum == 1:
                loss_val, grads = _compute_loss_and_grads(
                    p, q_batch, r_batch, buffers, config, pad_id, repetition_penalty, remat, feedback_tokens, sampling_p, pure_tf, deliberation_mode=d_mode, encephalization_alpha=encephalization_alpha, target_weights=target_weights, dropout_key=step_drop_key
                )
            else:
                zero_grads = jax.tree_util.tree_map(
                    lambda x: jnp.zeros(
                        x.shape,
                        dtype=(jnp.float32 if getattr(x, "dtype", None) == jnp.float16 else x.dtype),
                    ),
                    p,
                )
                has_fb = feedback_tokens is not None
                has_wt = target_weights is not None

                def _accum_body(carry, mb):
                    g_acc, l_acc, mb_idx = carry
                    if has_fb and has_wt:
                        qb, rb, fbb, wtb = mb
                    elif has_fb:
                        qb, rb, fbb = mb
                        wtb = None
                    elif has_wt:
                        qb, rb, wtb = mb
                        fbb = None
                    else:
                        qb, rb = mb
                        fbb, wtb = None, None
                    mb_drop_key = jax.random.fold_in(step_drop_key, mb_idx) if step_drop_key is not None else None
                    mb_loss, mb_grads = _compute_loss_and_grads(
                        p,
                        qb,
                        rb,
                        buffers,
                        config,
                        pad_id,
                        repetition_penalty,
                        remat,
                        fbb,
                        sampling_p,
                        pure_tf,
                        deliberation_mode=d_mode,
                        encephalization_alpha=encephalization_alpha,
                        target_weights=wtb,
                        dropout_key=mb_drop_key,
                    )
                    nxt_g = jax.tree_util.tree_map(lambda a, b: a + b, g_acc, mb_grads)
                    return (nxt_g, l_acc + mb_loss, mb_idx + jnp.int32(1)), None

                if has_fb and has_wt:
                    scan_xs = (q_batch, r_batch, feedback_tokens, target_weights)
                elif has_fb:
                    scan_xs = (q_batch, r_batch, feedback_tokens)
                elif has_wt:
                    scan_xs = (q_batch, r_batch, target_weights)
                else:
                    scan_xs = (q_batch, r_batch)

                (sum_grads, sum_loss, _), _ = lax.scan(
                    _accum_body, (zero_grads, jnp.array(0.0, dtype=jnp.float32), jnp.int32(0)), scan_xs
                )
                inv_n = jnp.asarray(1.0 / float(n_accum), dtype=jnp.float32)
                grads = jax.tree_util.tree_map(
                    lambda g: (g * inv_n.astype(g.dtype)) if jnp.issubdtype(g.dtype, jnp.inexact) else g,
                    sum_grads,
                )
                loss_val = sum_loss * inv_n

            new_params, new_opt_s = _apply_spheroid_grads(
                p, opt_s, grads, base_lr, weight_decay, param_masks=param_masks,
                scmer_lambda=eff_lambda, scmer_subsample=eff_subsample,
                scmer_interval=eff_interval, scmer_margin=eff_margin,
                scmer_pair_samples=eff_pairs,
                grad_clip_norm=grad_clip_norm, lr_1d_scale=lr_1d_scale,
                config=config,
            )
            return new_params, new_opt_s, loss_val

        jit_fn = jax.jit(_fused_core, donate_argnums=(0, 1)) if allow_don else jax.jit(_fused_core)
        compiled_variants[key] = jit_fn
        return jit_fn

    def _prepare_call(p, opt_s, q_batch, r_batch, base_lr, feedback_tokens, sampling_p, d_mode, encephalization_alpha, target_weights):
        pure_tf = _is_pure_teacher_forcing(sampling_p, d_mode)
        vkey = (pure_tf, d_mode)
        allow_don = bool(donate) and (vkey not in donation_disabled)
        lr_arr = jnp.asarray(base_lr, dtype=jnp.float32)
        sp_arr = jnp.asarray(sampling_p, dtype=jnp.float32)
        ea_arr = jnp.asarray(encephalization_alpha, dtype=jnp.float32)
        args_tuple = (p, opt_s, q_batch, r_batch, lr_arr, feedback_tokens, sp_arr, ea_arr, target_weights)
        akey = (
            pure_tf,
            d_mode,
            allow_don,
            tuple(q_batch.shape),
            tuple(r_batch.shape),
            None if feedback_tokens is None else tuple(feedback_tokens.shape),
            None if target_weights is None else tuple(target_weights.shape),
        )
        return pure_tf, d_mode, vkey, allow_don, args_tuple, akey

    def aot_compile(p, opt_s, q_batch, r_batch, base_lr, feedback_tokens=None, sampling_p=1.0, deliberation_mode=deliberation_mode, encephalization_alpha=1.0, target_weights=None):
        """AOT-compiles the exact single-device donating executable without mutating or invalidating weights."""
        pure_tf, d_mode, vkey, allow_don, args_tuple, akey = _prepare_call(
            p, opt_s, q_batch, r_batch, base_lr, feedback_tokens, sampling_p, deliberation_mode, encephalization_alpha, target_weights
        )
        if akey in aot_compiled:
            return aot_compiled[akey]
        fn = _get_variant(pure_tf, d_mode, allow_don)
        try:
            compiled = fn.lower(*args_tuple).compile()
        except Exception as exc:
            if allow_don and _is_donation_conflict_error_global(exc):
                donation_disabled.add(vkey)
                safe_fn = _get_variant(pure_tf, d_mode, False)
                compiled = safe_fn.lower(*args_tuple).compile()
                akey = (akey[0], akey[1], False, akey[3], akey[4], akey[5], akey[6])
            else:
                raise
        aot_compiled[akey] = compiled
        return compiled

    def train_step(p, opt_s, q_batch, r_batch, base_lr, feedback_tokens=None, sampling_p=1.0, deliberation_mode=deliberation_mode, encephalization_alpha=1.0, target_weights=None):
        pure_tf, d_mode, vkey, allow_don, args_tuple, akey = _prepare_call(
            p, opt_s, q_batch, r_batch, base_lr, feedback_tokens, sampling_p, deliberation_mode, encephalization_alpha, target_weights
        )
        compiled_exec = aot_compiled.get(akey)
        fn = compiled_exec if compiled_exec is not None else _get_variant(pure_tf, d_mode, allow_don)
        try:
            return fn(*args_tuple)
        except Exception as exc:
            if allow_don and _is_donation_conflict_error_global(exc):
                donation_disabled.add(vkey)
                aot_compiled.pop(akey, None)
                return _get_variant(pure_tf, d_mode, False)(*args_tuple)
            raise

    train_step.aot_compile = aot_compile
    train_step.clear_compiled = lambda: (compiled_variants.clear(), aot_compiled.clear())
    return train_step


def merge_spheroid_replicas(
    p: Dict[str, jnp.ndarray],
    opt_s: Dict[str, Any],
    axis_name: str = "dp",
) -> Tuple[Dict[str, jnp.ndarray], Dict[str, Any]]:
    """
    Synchronizes replicated parameters and optimizer states across TPU cores via pmean,
    preserving recurrent spectral bounds (<= 1.0) under convex averaging across all
    optimizer memory modes ('compact', 'exact', and 'fp32').
    """
    has_master = "master_p" in opt_s
    has_low16 = "master_low16" in opt_s
    opt_master = opt_s.get("master_p", {}) if has_master else {}
    opt_low16 = opt_s.get("master_low16", {}) if has_low16 else {}

    merged_m = jax.tree_util.tree_map(
        lambda x: lax.pmean(x.astype(jnp.float32), axis_name=axis_name).astype(x.dtype),
        opt_s["m"],
    )
    merged_v = jax.tree_util.tree_map(
        lambda x: lax.pmean(x.astype(jnp.float32), axis_name=axis_name).astype(x.dtype),
        opt_s["v"],
    )

    merged_master: Dict[str, jnp.ndarray] = {}
    merged_low16: Dict[str, jnp.ndarray] = {}
    merged_power_v: Dict[str, jnp.ndarray] = {}
    merged_params: Dict[str, jnp.ndarray] = {}

    # Track inter-TPU replica drift before averaging
    sq_drift = 0.0
    sq_norm = 0.0

    for k, param in p.items():
        if not jnp.issubdtype(param.dtype, jnp.inexact):
            merged_params[k] = param
            continue

        in_master = k in opt_master
        in_low16 = k in opt_low16
        if in_master:
            m_p = opt_master[k].astype(jnp.float32)
        elif in_low16:
            m_p = _merge_bf16_and_low16_to_fp32(param, opt_low16[k])
        else:
            m_p = param.astype(jnp.float32)

        avg_master = lax.pmean(m_p, axis_name=axis_name)

        sq_drift = sq_drift + jnp.sum(jnp.square(m_p - avg_master))
        sq_norm = sq_norm + jnp.sum(jnp.square(avg_master))

        if k in RECURRENT_KEYS and k in opt_s.get("power_v", {}):
            v_avg = lax.pmean(opt_s["power_v"][k].astype(jnp.float32), axis_name=axis_name)
            v_norm = v_avg / jnp.sqrt(jnp.sum(jnp.square(v_avg), axis=1, keepdims=True) + 1e-6)
            avg_master, v_next = clamp_spectral_norm_jax(avg_master, v_norm, max_spec_norm=1.0)
            merged_power_v[k] = v_next.astype(opt_s["power_v"][k].dtype)

        if in_master:
            merged_master[k] = avg_master.astype(jnp.float32)
            merged_params[k] = avg_master.astype(param.dtype)
        elif in_low16:
            new_bf16, new_low16 = _split_fp32_to_bf16_and_low16(avg_master)
            merged_params[k] = new_bf16.astype(param.dtype)
            merged_low16[k] = new_low16
        else:
            merged_params[k] = avg_master.astype(param.dtype)

    local_drift = jnp.sqrt(sq_drift / (sq_norm + 1e-12))
    mean_drift = lax.pmean(local_drift, axis_name=axis_name)

    for k, v_val in opt_s.get("power_v", {}).items():
        if k not in merged_power_v:
            v_avg = lax.pmean(v_val.astype(jnp.float32), axis_name=axis_name)
            v_norm = v_avg / jnp.sqrt(jnp.sum(jnp.square(v_avg), axis=1, keepdims=True) + 1e-6)
            merged_power_v[k] = v_norm.astype(v_val.dtype)

    prev_diag = opt_s.get("diag", {})
    merged_diag = {
        "grad_norm": lax.pmean(prev_diag.get("grad_norm", jnp.array(0.0, dtype=jnp.float32)), axis_name=axis_name),
        "was_clipped": lax.pmean(prev_diag.get("was_clipped", jnp.array(0.0, dtype=jnp.float32)), axis_name=axis_name),
        "was_skipped": lax.pmean(prev_diag.get("was_skipped", jnp.array(0.0, dtype=jnp.float32)), axis_name=axis_name),
        "u_ratio_manifold": lax.pmean(prev_diag.get("u_ratio_manifold", jnp.array(0.0, dtype=jnp.float32)), axis_name=axis_name),
        "u_ratio_vocab": lax.pmean(prev_diag.get("u_ratio_vocab", jnp.array(0.0, dtype=jnp.float32)), axis_name=axis_name),
        "u_ratio_1d": lax.pmean(prev_diag.get("u_ratio_1d", jnp.array(0.0, dtype=jnp.float32)), axis_name=axis_name),
        "replica_drift": mean_drift,
        "scmer_loss": lax.pmean(prev_diag.get("scmer_loss", jnp.array(0.0, dtype=jnp.float32)), axis_name=axis_name),
        "neg_cov_loss": lax.pmean(prev_diag.get("neg_cov_loss", jnp.array(0.0, dtype=jnp.float32)), axis_name=axis_name),
    }
    for k, v in prev_diag.items():
        if k not in merged_diag:
            merged_diag[k] = lax.pmean(v, axis_name=axis_name)

    merged_opt_state: Dict[str, Any] = {
        "step": opt_s["step"],
        "m": merged_m,
        "v": merged_v,
        "power_v": merged_power_v,
        "diag": merged_diag,
    }
    if has_master:
        merged_opt_state["master_p"] = merged_master
    if has_low16:
        merged_opt_state["master_low16"] = merged_low16
    return merged_params, merged_opt_state


def replicate_for_pmap(tree: Any, devices: Any) -> Any:
    """Replicate a pytree across `devices` along leading axis 0 for jax.pmap."""
    import numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    dev_list = list(devices)
    n_dev = len(dev_list)
    mesh = Mesh(np.array(dev_list), ("dp",))
    sharding = NamedSharding(mesh, PartitionSpec("dp"))

    def _rep_leaf(x):
        arr = np.asarray(jax.device_get(x))
        return jax.device_put(np.broadcast_to(arr[None, ...], (n_dev,) + arr.shape), sharding)

    return jax.tree_util.tree_map(_rep_leaf, tree)


def build_pmap_local_sgd_step_spheroid(
    config: ModelConfigV5,
    buffers: Tuple[jnp.ndarray, jnp.ndarray],
    pad_id: int = 0,
    weight_decay: float = 0.01,
    repetition_penalty: float = 1.25,
    remat: bool = False,
    local_steps: int = 4,
    devices: Optional[Any] = None,
    scmer_lambda: float = 0.05,
    scmer_subsample: int = 512,
    scmer_interval: int = 8,
    scmer_margin: float = 0.12,
    scmer_pair_samples: int = 8192,
    neg_cov_lambda: Optional[float] = None,
    neg_cov_mode: str = "cosine_asymmetric",
    neg_cov_subsample: Optional[int] = None,
    neg_cov_interval: Optional[int] = None,
    neg_cov_margin: Optional[float] = None,
    neg_cov_pair_samples: Optional[int] = None,
    grad_clip_norm: float = 1.0,
    lr_1d_scale: float = 0.2,
) -> Callable:
    """
    Multi-TPU pmap Local-SGD runner: each TPU replica executes `local_steps` sequential
    SpheroidOptimizer steps on distinct minibatches via lax.scan, then merges replicas with pmean.
    Inputs q_micro and r_micro have shape [num_devices, local_steps, B_per_tpu, L].
    """
    eff_lambda = neg_cov_lambda if neg_cov_lambda is not None else scmer_lambda
    eff_subsample = neg_cov_subsample if neg_cov_subsample is not None else scmer_subsample
    eff_interval = neg_cov_interval if neg_cov_interval is not None else scmer_interval
    eff_margin = neg_cov_margin if neg_cov_margin is not None else scmer_margin
    eff_pairs = neg_cov_pair_samples if neg_cov_pair_samples is not None else scmer_pair_samples

    const_buffers = tuple(jax.device_get(b) for b in buffers)
    compiled_variants: Dict[Tuple[bool, bool], Callable] = {}

    def _get_variant(pure_tf: bool, has_fb: bool, has_weights: bool = False) -> Callable:
        key = (pure_tf, has_fb, has_weights)
        if key in compiled_variants:
            return compiled_variants[key]

        def _make_round(with_weights: bool):
            in_axes = (0, 0, 0, 0, None, 0 if has_fb else None, None, 0) if with_weights else (0, 0, 0, 0, None, 0 if has_fb else None, None)

            @partial(jax.pmap, axis_name="dp", in_axes=in_axes, devices=devices)
            def _pmap_round(p, opt_s, q_micro, r_micro, base_lr, fb_micro, sampling_p, *extra):
                jax_buffers = tuple(jnp.asarray(b) for b in const_buffers)
                wt_micro = extra[0] if with_weights else None

                def _scan_body(carry, batch_slice):
                    cur_p, cur_opt = carry
                    if has_fb and with_weights:
                        q_b, r_b, fb_b, wt_b = batch_slice
                    elif has_fb:
                        q_b, r_b, fb_b = batch_slice
                        wt_b = None
                    elif with_weights:
                        q_b, r_b, wt_b = batch_slice
                        fb_b = None
                    else:
                        q_b, r_b = batch_slice
                        fb_b, wt_b = None, None
                    pmap_drop_key = (
                        jax.random.fold_in(jax.random.PRNGKey(42), cur_opt["step"].astype(jnp.int32))
                        if float(getattr(config, "shortcut_dropout_rate", 0.0)) > 0.0
                        else None
                    )
                    loss_k, grads_k = _compute_loss_and_grads(
                        cur_p,
                        q_b,
                        r_b,
                        jax_buffers,
                        config,
                        pad_id,
                        repetition_penalty,
                        remat,
                        fb_b,
                        sampling_p,
                        pure_tf,
                        target_weights=wt_b,
                        dropout_key=pmap_drop_key,
                    )
                    nxt_p, nxt_opt = _apply_spheroid_grads(
                        cur_p, cur_opt, grads_k, base_lr, weight_decay,
                        scmer_lambda=eff_lambda, scmer_subsample=eff_subsample,
                        scmer_interval=eff_interval, scmer_margin=eff_margin,
                        scmer_pair_samples=eff_pairs,
                        grad_clip_norm=grad_clip_norm, lr_1d_scale=lr_1d_scale,
                        config=config,
                    )
                    return (nxt_p, nxt_opt), loss_k

                if has_fb and with_weights:
                    scan_xs = (q_micro, r_micro, fb_micro, wt_micro)
                elif has_fb:
                    scan_xs = (q_micro, r_micro, fb_micro)
                elif with_weights:
                    scan_xs = (q_micro, r_micro, wt_micro)
                else:
                    scan_xs = (q_micro, r_micro)
                (end_p, end_opt), losses = lax.scan(_scan_body, (p, opt_s), scan_xs)
                merged_p, merged_opt = merge_spheroid_replicas(end_p, end_opt, axis_name="dp")
                mean_loss = lax.pmean(jnp.mean(losses), axis_name="dp")
                return merged_p, merged_opt, mean_loss

            return _pmap_round

        fn_variant = _make_round(has_weights)
        compiled_variants[key] = fn_variant
        return fn_variant

    def train_round(p, opt_s, q_micro, r_micro, base_lr, feedback_micro=None, sampling_p=1.0, target_weights_micro=None):
        has_weights = target_weights_micro is not None
        fn = _get_variant(_is_pure_teacher_forcing(sampling_p), feedback_micro is not None, has_weights)
        if has_weights:
            return fn(p, opt_s, q_micro, r_micro, base_lr, feedback_micro, sampling_p, target_weights_micro)
        return fn(p, opt_s, q_micro, r_micro, base_lr, feedback_micro, sampling_p)

    return train_round


def build_spmd_train_step_spheroid(
    config: ModelConfigV5,
    buffers: Tuple[jnp.ndarray, jnp.ndarray],
    mesh: Any,
    sample_params: Dict[str, jnp.ndarray],
    sample_opt_state: Dict[str, Any],
    pad_id: int = 0,
    weight_decay: float = 0.01,
    repetition_penalty: float = 1.25,
    remat: bool = False,
    grad_accum: int = 1,
    deliberation_mode: str = "teacher_forcing",
    param_masks: Optional[Dict[str, jnp.ndarray]] = None,
    scmer_lambda: float = 0.05,
    scmer_subsample: int = 512,
    scmer_interval: int = 8,
    scmer_margin: float = 0.12,
    scmer_pair_samples: int = 8192,
    neg_cov_lambda: Optional[float] = None,
    neg_cov_mode: str = "cosine_asymmetric",
    neg_cov_subsample: Optional[int] = None,
    neg_cov_interval: Optional[int] = None,
    neg_cov_margin: Optional[float] = None,
    neg_cov_pair_samples: Optional[int] = None,
    grad_clip_norm: float = 1.0,
    lr_1d_scale: float = 0.2,
    donate: bool = True,
    replicated_params: bool = False,
    replicated_opt: Optional[bool] = None,
) -> Callable:
    """
    2D Multi-TPU SPMD (FSDP x Tensor/Model Parallel) training step for SpheroidOptimizer/SCMER.

    - Shards model parameters, float32 master weights, momentum `m`, and variance `v` across
      `mesh` ("fsdp", "mp") using JAX GSPMD NamedSharding.
    - Donates (params, opt_state) buffers in-place (when `donate=True`) to eliminate the 2x HBM
      copy spike during optimizer updates.
    - Fuses gradient accumulation (`grad_accum > 1`) inside a single compiled TPU `lax.scan`
      over microbatches [grad_accum, B_global, L] with zero Python host synchronization.
    """
    from jax.sharding import NamedSharding, PartitionSpec
    try:
        from .sharding import (
            build_opt_state_sharding_tree,
            build_param_sharding_tree,
            get_batch_sharding,
            get_mesh_axis_sizes,
            shard_buffers,
        )
    except ImportError:
        from src.jax.sharding import (
            build_opt_state_sharding_tree,
            build_param_sharding_tree,
            get_batch_sharding,
            get_mesh_axis_sizes,
            shard_buffers,
        )

    eff_lambda = neg_cov_lambda if neg_cov_lambda is not None else scmer_lambda
    eff_subsample = neg_cov_subsample if neg_cov_subsample is not None else scmer_subsample
    eff_interval = neg_cov_interval if neg_cov_interval is not None else scmer_interval
    eff_margin = neg_cov_margin if neg_cov_margin is not None else scmer_margin
    eff_pairs = neg_cov_pair_samples if neg_cov_pair_samples is not None else scmer_pair_samples

    def _strip_redundant_f32_master_p(p_dict: Dict[str, Any], opt_dict: Dict[str, Any]) -> Tuple[Dict[str, Any], Tuple[str, ...]]:
        """
        Omits float32 `master_p` entries across the `jax.jit(..., donate_argnums=(0, 1))`
        boundary. When `p[k].dtype == jnp.float32` (e.g., Tesla T4 FP32 mode or 1D norms),
        `p[k]` already has full float32 precision; keeping a duplicate float32 `master_p[k]`
        allows XLA output aliasing to point both `new_p[k]` and `new_opt["master_p"][k]`
        at the same PJRT buffer, triggering `Attempt to donate the same buffer twice` on the next step.
        """
        orig_mp = opt_dict.get("master_p")
        if not isinstance(orig_mp, dict) or not orig_mp:
            return opt_dict, ()
        kept_mp: Dict[str, Any] = {}
        stripped: list = []
        for mk, mv in orig_mp.items():
            pv = p_dict.get(mk)
            if pv is not None and getattr(pv, "dtype", None) == jnp.float32:
                stripped.append(mk)
            else:
                kept_mp[mk] = mv
        if not stripped:
            return opt_dict, ()
        clean_opt = dict(opt_dict)
        clean_opt["master_p"] = kept_mp
        return clean_opt, tuple(stripped)

    def _is_donation_conflict_error(exc: BaseException) -> bool:
        msg = str(exc or "").lower()
        return (
            "donate the same buffer twice" in msg
            or "attempt to donate" in msg
            or "buffer is already donated" in msg
            or "aliased by another" in msg
        )

    fsdp_size, _ = get_mesh_axis_sizes(mesh)
    eff_rep_opt = False if replicated_opt is None else bool(replicated_opt)
    p_shard = build_param_sharding_tree(sample_params, mesh, replicated_params=replicated_params)
    # Replicated DP-SPMD can keep opt_state replicated (`eff_rep_opt=True`) when HBM has plenty
    # of headroom (1 AllReduce/step total) or shard opt_state across 'fsdp' (ZeRO-1 / FSDP).
    sample_opt_jit, _ = _strip_redundant_f32_master_p(sample_params, sample_opt_state)
    opt_shard = (
        build_opt_state_sharding_tree(sample_opt_jit, mesh, replicated_params=True)
        if eff_rep_opt
        else build_opt_state_sharding_tree(sample_opt_jit, mesh, replicated_params=False)
    )
    grad_shard = build_param_sharding_tree(sample_params, mesh, replicated_params=eff_rep_opt) if fsdp_size > 1 else None
    replicated = NamedSharding(mesh, PartitionSpec())
    sharded_buffers = shard_buffers(buffers, mesh)

    n_accum = max(1, int(grad_accum))
    if n_accum > 1:
        batch_shard = NamedSharding(mesh, PartitionSpec(None, "fsdp", None)) if fsdp_size > 1 else replicated
    else:
        batch_shard = get_batch_sharding(mesh, ndim=2)

    compiled_variants: Dict[Tuple[bool, bool, bool, bool], Callable] = {}
    aot_compiled: Dict[Tuple[Any, ...], Any] = {}
    donation_disabled_variants: Set[Tuple[bool, bool, bool]] = set()

    def _get_variant(
        pure_tf: bool,
        has_fb: bool,
        has_weights: bool,
        allow_donate: bool,
        cache_variant: bool = True,
    ) -> Callable:
        ckey = (pure_tf, has_fb, has_weights, allow_donate)
        if cache_variant and ckey in compiled_variants:
            return compiled_variants[ckey]

        in_shardings = [p_shard, opt_shard, batch_shard, batch_shard, replicated]
        if has_fb:
            in_shardings.append(batch_shard)
        in_shardings.append(replicated)  # sampling_p
        in_shardings.append(replicated)  # encephalization_alpha
        if has_weights:
            in_shardings.append(batch_shard)

        donate_argnums = (0, 1) if allow_donate else ()

        def _step_fn(p, opt_s, q_in, r_in, base_lr, *rest):
            idx = 0
            fb_in = rest[idx] if has_fb else None
            if has_fb:
                idx += 1
            sampling_p = rest[idx]
            idx += 1
            enc_alpha = rest[idx]
            idx += 1
            wt_in = rest[idx] if has_weights else None

            spmd_drop_key = (
                jax.random.fold_in(jax.random.PRNGKey(42), opt_s["step"].astype(jnp.int32))
                if float(getattr(config, "shortcut_dropout_rate", 0.0)) > 0.0
                else None
            )
            if n_accum == 1:
                loss_val, grads = _compute_loss_and_grads(
                    p,
                    q_in,
                    r_in,
                    sharded_buffers,
                    config,
                    pad_id,
                    repetition_penalty,
                    remat,
                    fb_in,
                    sampling_p,
                    pure_tf,
                    deliberation_mode=deliberation_mode,
                    encephalization_alpha=enc_alpha,
                    target_weights=wt_in,
                    mesh=mesh,
                    dropout_key=spmd_drop_key,
                )
            else:
                zero_grads = jax.tree_util.tree_map(
                    lambda x: jnp.zeros(
                        x.shape,
                        dtype=(jnp.float32 if getattr(x, "dtype", None) == jnp.float16 else x.dtype),
                    ),
                    p,
                )
                if grad_shard is not None:
                    zero_grads = jax.lax.with_sharding_constraint(zero_grads, grad_shard)

                def _accum_body(carry, mb):
                    g_acc, l_acc, mb_idx = carry
                    if has_fb and has_weights:
                        qb, rb, fbb, wtb = mb
                    elif has_fb:
                        qb, rb, fbb = mb
                        wtb = None
                    elif has_weights:
                        qb, rb, wtb = mb
                        fbb = None
                    else:
                        qb, rb = mb
                        fbb, wtb = None, None
                    mb_drop_key = jax.random.fold_in(spmd_drop_key, mb_idx) if spmd_drop_key is not None else None
                    mb_loss, mb_grads = _compute_loss_and_grads(
                        p,
                        qb,
                        rb,
                        sharded_buffers,
                        config,
                        pad_id,
                        repetition_penalty,
                        remat,
                        fbb,
                        sampling_p,
                        pure_tf,
                        deliberation_mode=deliberation_mode,
                        encephalization_alpha=enc_alpha,
                        target_weights=wtb,
                        mesh=mesh,
                        dropout_key=mb_drop_key,
                    )
                    nxt_g = jax.tree_util.tree_map(lambda a, b: a + b, g_acc, mb_grads)
                    return (nxt_g, l_acc + mb_loss, mb_idx + jnp.int32(1)), None

                if has_fb and has_weights:
                    scan_xs = (q_in, r_in, fb_in, wt_in)
                elif has_fb:
                    scan_xs = (q_in, r_in, fb_in)
                elif has_weights:
                    scan_xs = (q_in, r_in, wt_in)
                else:
                    scan_xs = (q_in, r_in)

                (sum_grads, sum_loss, _), _ = lax.scan(
                    _accum_body, (zero_grads, jnp.array(0.0, dtype=jnp.float32), jnp.int32(0)), scan_xs
                )
                if grad_shard is not None:
                    sum_grads = jax.lax.with_sharding_constraint(sum_grads, grad_shard)
                inv_n = jnp.asarray(1.0 / float(n_accum), dtype=jnp.float32)
                grads = jax.tree_util.tree_map(
                    lambda g: (g * inv_n.astype(g.dtype)) if jnp.issubdtype(g.dtype, jnp.inexact) else g,
                    sum_grads,
                )
                loss_val = sum_loss * inv_n

            new_p, new_opt = _apply_spheroid_grads(
                p,
                opt_s,
                grads,
                base_lr,
                weight_decay,
                param_masks=param_masks,
                scmer_lambda=eff_lambda,
                scmer_subsample=eff_subsample,
                scmer_interval=eff_interval,
                scmer_margin=eff_margin,
                scmer_pair_samples=eff_pairs,
                grad_clip_norm=grad_clip_norm,
                lr_1d_scale=lr_1d_scale,
                mesh=(None if eff_rep_opt else mesh),
                config=config,
            )
            return new_p, new_opt, loss_val

        jitted = jax.jit(
            _step_fn,
            in_shardings=tuple(in_shardings),
            out_shardings=(p_shard, opt_shard, replicated),
            donate_argnums=donate_argnums,
        )
        if cache_variant:
            compiled_variants[ckey] = jitted
        return jitted

    def _place_batch(arr):
        if getattr(arr, "sharding", None) == batch_shard:
            return arr
        return jax.device_put(arr, batch_shard)

    def _place_scalar_f32(val):
        return jax.device_put(np.asarray(val, dtype=np.float32), replicated)

    def _build_args_and_key(
        p,
        opt_s,
        q_batch,
        r_batch,
        base_lr,
        feedback_tokens,
        sampling_p,
        encephalization_alpha,
        target_weights,
        use_donation,
    ):
        pure_tf = _is_pure_teacher_forcing(sampling_p, deliberation_mode)
        has_fb = feedback_tokens is not None
        has_w = target_weights is not None
        vkey = (pure_tf, has_fb, has_w)
        allow_don = (donate if use_donation is None else bool(use_donation)) and (vkey not in donation_disabled_variants)
        opt_jit, stripped_mp_keys = _strip_redundant_f32_master_p(p, opt_s)
        q_dev = _place_batch(q_batch)
        r_dev = _place_batch(r_batch)
        args_list = [p, opt_jit, q_dev, r_dev, _place_scalar_f32(base_lr)]
        if has_fb:
            args_list.append(_place_batch(feedback_tokens))
        args_list.append(_place_scalar_f32(sampling_p))
        args_list.append(_place_scalar_f32(encephalization_alpha))
        if has_w:
            args_list.append(_place_batch(target_weights))
        akey = (
            pure_tf,
            has_fb,
            has_w,
            allow_don,
            tuple(q_dev.shape),
            tuple(r_dev.shape),
            tuple(feedback_tokens.shape) if has_fb else None,
            tuple(target_weights.shape) if has_w else None,
        )
        return pure_tf, has_fb, has_w, vkey, allow_don, stripped_mp_keys, args_list, akey

    def aot_compile(
        p,
        opt_s,
        q_batch,
        r_batch,
        base_lr,
        feedback_tokens=None,
        sampling_p=1.0,
        encephalization_alpha=1.0,
        target_weights=None,
    ):
        """AOT-compiles the exact donating production executable without mutating weights or pinning a throwaway copy."""
        pure_tf, has_fb, has_w, vkey, allow_don, _, args_list, akey = _build_args_and_key(
            p, opt_s, q_batch, r_batch, base_lr, feedback_tokens, sampling_p, encephalization_alpha, target_weights, None
        )
        if akey in aot_compiled:
            return aot_compiled[akey]
        fn = _get_variant(pure_tf, has_fb, has_w, allow_don, cache_variant=True)
        try:
            compiled = fn.lower(*args_list).compile()
        except Exception as exc:
            if allow_don and _is_donation_conflict_error(exc):
                donation_disabled_variants.add(vkey)
                safe_fn = _get_variant(pure_tf, has_fb, has_w, False, cache_variant=True)
                compiled = safe_fn.lower(*args_list).compile()
                akey = (akey[0], akey[1], akey[2], False, akey[4], akey[5], akey[6], akey[7])
            else:
                raise
        aot_compiled[akey] = compiled
        return compiled

    def spmd_step(
        p,
        opt_s,
        q_batch,
        r_batch,
        base_lr,
        feedback_tokens=None,
        sampling_p=1.0,
        encephalization_alpha=1.0,
        target_weights=None,
        use_donation: Optional[bool] = None,
    ):
        pure_tf, has_fb, has_w, vkey, allow_don, stripped_mp_keys, args_list, akey = _build_args_and_key(
            p, opt_s, q_batch, r_batch, base_lr, feedback_tokens, sampling_p, encephalization_alpha, target_weights, use_donation
        )
        compiled_exec = aot_compiled.get(akey)
        # Never permanently cache throwaway `use_donation=False` warmup variants when donation is enabled
        keep_in_cache = not (donate and use_donation is False)
        fn = compiled_exec if compiled_exec is not None else _get_variant(
            pure_tf, has_fb, has_w, allow_don, cache_variant=keep_in_cache
        )

        try:
            new_p, new_opt, loss_v = fn(*args_list)
        except Exception as exc:
            if allow_don and _is_donation_conflict_error(exc):
                donation_disabled_variants.add(vkey)
                aot_compiled.pop(akey, None)
                safe_fn = _get_variant(pure_tf, has_fb, has_w, False, cache_variant=True)
                new_p, new_opt, loss_v = safe_fn(*args_list)
            else:
                raise

        if stripped_mp_keys:
            rehydrated_mp = dict(new_opt.get("master_p", {}))
            for mk in stripped_mp_keys:
                if mk in new_p:
                    rehydrated_mp[mk] = new_p[mk]
            new_opt = dict(new_opt)
            new_opt["master_p"] = rehydrated_mp
        return new_p, new_opt, loss_v

    spmd_step.aot_compile = aot_compile
    spmd_step.clear_compiled = lambda: (compiled_variants.clear(), aot_compiled.clear())
    return spmd_step


def build_spmd_eval_step(
    config: ModelConfigV5,
    buffers: Tuple[jnp.ndarray, jnp.ndarray],
    mesh: Any,
    sample_params: Dict[str, jnp.ndarray],
    pad_id: int = 0,
    deliberation_mode: str = "teacher_forcing",
    replicated_params: bool = False,
) -> Callable:
    """
    Builds a 2D SPMD-sharded (or DP-replicated) JIT evaluation function that executes directly across
    all devices in `mesh` without gathering weights to a single device.
    """
    from jax.sharding import NamedSharding, PartitionSpec
    try:
        from .sharding import build_param_sharding_tree, get_batch_sharding, shard_buffers
    except ImportError:
        from src.jax.sharding import build_param_sharding_tree, get_batch_sharding, shard_buffers

    p_shard = build_param_sharding_tree(sample_params, mesh, replicated_params=replicated_params)
    b_shard = get_batch_sharding(mesh, ndim=2)
    replicated = NamedSharding(mesh, PartitionSpec())
    sharded_buffers = shard_buffers(buffers, mesh)
    compiled: Dict[bool, Callable] = {}

    def _get_fn(has_fb: bool) -> Callable:
        if has_fb in compiled:
            return compiled[has_fb]
        in_sh = (p_shard, b_shard, b_shard, b_shard, replicated) if has_fb else (p_shard, b_shard, b_shard, replicated)

        def _eval_core(p, q_b, r_b, *rest):
            fb_b = rest[0] if has_fb else None
            enc_alpha = rest[1] if has_fb else rest[0]
            return training_rollout(
                params=p,
                prompts=q_b,
                target_len=r_b.shape[1],
                buffers=sharded_buffers,
                config=config,
                feedback_tokens=fb_b,
                feedback_is_shifted=True,
                pad_id=pad_id,
                targets=r_b,
                remat=False,
                pure_teacher_forcing=True,
                deliberation_mode=deliberation_mode,
                repetition_penalty=1.0,
                encephalization_alpha=enc_alpha,
                mesh=mesh,
            )

        compiled[has_fb] = jax.jit(_eval_core, in_shardings=in_sh, out_shardings=replicated)
        return compiled[has_fb]

    def eval_fn(p, q_b, r_b, fb_b=None, enc_alpha: float = 1.0):
        has_fb = fb_b is not None
        fn = _get_fn(has_fb)
        # Ensure batch size is divisible by fsdp_size for sharding using host NumPy padding
        # (avoids staging arrays on device 0 before resharding across all TPU chips).
        fsdp_size = int(mesh.shape.get("fsdp", 1))
        if fsdp_size > 1 and (q_b.shape[0] % fsdp_size != 0):
            # Pad batch up to a multiple of fsdp_size with masked targets (-100) so loss is mathematically exact
            pad_b = fsdp_size - (q_b.shape[0] % fsdp_size)
            q_np = np.asarray(q_b)
            r_np = np.asarray(r_b)
            q_b = np.concatenate([q_np, np.full((pad_b, q_np.shape[1]), pad_id, dtype=q_np.dtype)], axis=0)
            r_b = np.concatenate([r_np, np.full((pad_b, r_np.shape[1]), -100, dtype=r_np.dtype)], axis=0)
            if has_fb:
                fb_np = np.asarray(fb_b)
                fb_b = np.concatenate([fb_np, np.full((pad_b, fb_np.shape[1]), -100, dtype=fb_np.dtype)], axis=0)
        q_dev = jax.device_put(q_b, b_shard)
        r_dev = jax.device_put(r_b, b_shard)
        enc_arr = jax.device_put(np.asarray(enc_alpha, dtype=np.float32), replicated)
        if has_fb:
            return fn(p, q_dev, r_dev, jax.device_put(fb_b, b_shard), enc_arr)
        return fn(p, q_dev, r_dev, enc_arr)

    return eval_fn

