"""
CerebroSpheroid V5: Fused TPU Engram N-Gram Conditional Memory (Pure JAX/XLA)
=============================================================================

Implements O(1) multi-order N-gram conditional memory tailored for TPU v5e-8:
  - Single packed embedding table of shape `[padded_rows, head_dim]` (e.g., 16 heads
    = 4x 2-gram + 6x 3-gram + 6x 4-gram, `head_dim=64`, concatenating directly to
    `1024` matching `v5_small` Surface Dim 1:1 with zero extra bottleneck projection).
  - Distinct verified strict prime table sizes `P_h` per head with precomputed static
    row offsets `offset[h]`, turning all 16 lookups into ONE fused XLA gather
    `table[packed_indices]` (`[B, T, 16, 64] -> [B, T, 1024]`).
  - Native TPU-speed `uint32` multiplicative-XOR hashing with distinct odd SplitMix
    constants `C_{h,k}` per head and position + Murmur3 fmix32 avalanche finalizer.
  - Strictly causal (zero future token leakage) with clean prompt->response prefix
    stitching and bit-exact autoregressive decode parity via a 3-token rolling window.
  - RMSNorm + channel-wise sigmoid gate initialized to `-4.0` (`sigmoid(-4.0) ≈ 0.018`)
    so SCMER spectral clamping and selective cosine margin geometry stay smooth from Step 0.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import jax
    import jax.numpy as jnp
    HAS_JAX = True
except Exception:
    jax = None
    jnp = None
    HAS_JAX = False

from src.v5_config import resolve_engram_layout


def _splitmix64_next(state: int) -> Tuple[int, int]:
    """Deterministic SplitMix64 PRNG step for reproducible odd hash mixing constants."""
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
    return state, z


def build_engram_hash_constants(
    num_heads: int,
    max_order: int,
    seed: int = 0xC3E8B505,
) -> Dict[str, Any]:
    """Builds deterministic, distinct, strictly-odd 32-bit mixing constants per head and lag.

    Returns:
        dict with:
          - `head_seeds`: tuple[int] of length `num_heads` (odd uint32)
          - `head_mults`: tuple[int] of length `num_heads` (odd uint32)
          - `pos_coeffs`: tuple[tuple[int, ...]] of shape `[num_heads][max_order]` (odd uint32)
    """
    state = int(seed) & 0xFFFFFFFFFFFFFFFF
    head_seeds: List[int] = []
    head_mults: List[int] = []
    pos_coeffs: List[Tuple[int, ...]] = []

    for _ in range(int(num_heads)):
        state, s_raw = _splitmix64_next(state)
        state, m_raw = _splitmix64_next(state)
        head_seeds.append(((s_raw & 0xFFFFFFFF) | 1) & 0xFFFFFFFF)
        head_mults.append(((m_raw & 0xFFFFFFFF) | 1) & 0xFFFFFFFF)
        row_c: List[int] = []
        for _k in range(int(max_order)):
            state, c_raw = _splitmix64_next(state)
            row_c.append(((c_raw & 0xFFFFFFFF) | 1) & 0xFFFFFFFF)
        pos_coeffs.append(tuple(row_c))

    return {
        "head_seeds": tuple(head_seeds),
        "head_mults": tuple(head_mults),
        "pos_coeffs": tuple(pos_coeffs),
    }


def _fmix32_py(h: int) -> int:
    """Murmur3 32-bit avalanche finalizer (pure Python uint32 reference)."""
    h &= 0xFFFFFFFF
    h ^= (h >> 16)
    h = (h * 0x85EBCA6B) & 0xFFFFFFFF
    h ^= (h >> 13)
    h = (h * 0xC2B2AE35) & 0xFFFFFFFF
    h ^= (h >> 16)
    return h & 0xFFFFFFFF


def compute_engram_indices_py(
    token_seq: Sequence[int],
    layout: Dict[str, Any],
    prefix_tokens: Optional[Sequence[int]] = None,
    seed: int = 0xC3E8B505,
) -> Tuple[List[List[int]], List[List[bool]]]:
    """Pure-Python bit-exact reference implementation of causal multiplicative-XOR Engram hashing.

    Args:
        token_seq: Sequence of token IDs of length `L` (negative values treated as invalid/pad).
        layout: Dict returned by `resolve_engram_layout(...)`.
        prefix_tokens: Optional preceding tokens `[x_{-k}, ..., x_{-1}]` for seamless boundary hashing.

    Returns:
        (packed_indices[L][H], head_valid[L][H]) matching `compute_engram_indices_jax` bit-for-bit.
    """
    orders = layout["orders"]
    primes = layout["primes"]
    offsets = layout["offsets"]
    num_heads = int(layout["num_heads"])
    max_order = int(layout["max_ngram_order"])
    pad_left = max(0, max_order - 1)
    consts = build_engram_hash_constants(num_heads, max_order, seed=seed)

    # Left-pad context of exact length `pad_left`
    ctx = [-1] * pad_left
    if prefix_tokens is not None and pad_left > 0:
        p_list = [int(t) for t in prefix_tokens][-pad_left:]
        ctx[pad_left - len(p_list) :] = p_list
    ext = ctx + [int(t) for t in token_seq]
    L = len(token_seq)

    out_indices: List[List[int]] = []
    out_valid: List[List[bool]] = []
    for t in range(L):
        pos_idx: List[int] = []
        pos_val: List[bool] = []
        base = pad_left + t
        for h in range(num_heads):
            n_ord = int(orders[h])
            h_val = consts["head_seeds"][h]
            mult_h = consts["head_mults"][h]
            coeffs_h = consts["pos_coeffs"][h]
            is_valid = True
            # Order lag from oldest (n_ord - 1) to current (0): (x_{t-n+1}, ..., x_t)
            for k in range(n_ord):
                tok = ext[base - (n_ord - 1 - k)]
                if tok < 0:
                    is_valid = False
                tok_u32 = (max(0, tok) + 1) & 0xFFFFFFFF
                mixed = (tok_u32 * coeffs_h[k]) & 0xFFFFFFFF
                h_val = ((h_val ^ mixed) * mult_h) & 0xFFFFFFFF
            h_val = _fmix32_py(h_val)
            packed = (h_val % int(primes[h])) + int(offsets[h])
            pos_idx.append(int(packed) if is_valid else int(offsets[h]))
            pos_val.append(is_valid)
        out_indices.append(pos_idx)
        out_valid.append(pos_val)
    return out_indices, out_valid


def init_engram_params_jax(
    key: Any,
    config: Any,
    table_dtype: Optional[Any] = None,
) -> Dict[str, Any]:
    """Initializes packed Engram parameters for `init_params_v5`.

    Table weights initialize directly in `bfloat16` by default so large 1.5B–3.2B
    packed tables halve initialization memory on host/device while keeping 1D norm
    and sigmoid gate in `float32`.
    """
    if not HAS_JAX:
        raise RuntimeError("JAX is required for init_engram_params_jax.")
    layout = resolve_engram_layout(config)
    padded_rows = int(layout["padded_rows"])
    head_dim = int(layout["head_dim"])
    out_dim = int(layout["out_dim"])
    s_dim = int(getattr(config, "surface_dim", out_dim))
    gate_init = float(getattr(config, "engram_gate_init", -4.0))
    eff_tbl_dtype = table_dtype if table_dtype is not None else jnp.bfloat16

    k_tbl, k_proj = jax.random.split(key, 2)
    engram_params: Dict[str, Any] = {
        "engram.table.weight": (
            jax.random.normal(k_tbl, (padded_rows, head_dim), dtype=eff_tbl_dtype)
            * jnp.asarray(0.02, dtype=eff_tbl_dtype)
        ),
        "engram.norm.weight": jnp.ones((s_dim,), dtype=jnp.float32),
        "engram.gate": jnp.full((s_dim,), gate_init, dtype=jnp.float32),
    }
    always_proj = bool(getattr(config, "engram_always_project", False))
    if out_dim != s_dim or always_proj:
        engram_params["engram.proj.weight"] = (
            jax.random.normal(k_proj, (s_dim, out_dim), dtype=jnp.float32) * (1.0 / math.sqrt(out_dim))
        )
    return engram_params


def compute_engram_indices_jax(
    token_ids: Any,
    layout: Dict[str, Any],
    prefix_tokens: Optional[Any] = None,
    seed: int = 0xC3E8B505,
) -> Tuple[Any, Any]:
    """Computes fused packed row indices `[B, L, H]` and validity mask `[B, L, H]` in native `uint32`.

    Uses strictly causal N-gram windows `(x_{t-n+1}, ..., x_t)` with distinct odd per-head/position
    constants and distinct prime moduli `P_h` + static row offsets `offset[h]`.
    """
    tok = jnp.asarray(token_ids, dtype=jnp.int32)
    if tok.ndim == 1:
        tok = tok[:, None]
    B, L = tok.shape

    orders = layout["orders"]
    primes = layout["primes"]
    offsets = layout["offsets"]
    num_heads = int(layout["num_heads"])
    max_order = int(layout["max_ngram_order"])
    pad_left = max(0, max_order - 1)
    consts = build_engram_hash_constants(num_heads, max_order, seed=seed)

    # Build left-padded extended sequence `[B, pad_left + L]`
    if pad_left > 0:
        if prefix_tokens is not None:
            p_arr = jnp.asarray(prefix_tokens, dtype=jnp.int32)
            if p_arr.ndim == 1:
                p_arr = p_arr[:, None]
            p_len = int(p_arr.shape[1])
            if p_len >= pad_left:
                ctx = p_arr[:, p_len - pad_left :]
            else:
                lead = jnp.full((B, pad_left - p_len), -1, dtype=jnp.int32)
                ctx = jnp.concatenate([lead, p_arr], axis=1)
        else:
            ctx = jnp.full((B, pad_left), -1, dtype=jnp.int32)
        ext = jnp.concatenate([ctx, tok], axis=1)
    else:
        ext = tok

    # Pre-slice lag windows: `lag_tokens[lag]` is `x_{t - lag}` for `lag = 0 .. max_order - 1`
    lag_tokens = []
    lag_valid = []
    for lag in range(max_order):
        start = pad_left - lag
        sl = ext[:, start : start + L]
        lag_valid.append(sl >= 0)
        lag_tokens.append((jnp.maximum(sl, 0) + 1).astype(jnp.uint32))

    # Group heads by N-gram order (2, 3, 4) so each order vectorizes cleanly across its heads
    head_indices_by_pos: List[Optional[Any]] = [None] * num_heads
    head_valid_by_pos: List[Optional[Any]] = [None] * num_heads

    unique_orders = sorted(set(int(o) for o in orders))
    for n_ord in unique_orders:
        h_ids = [h for h, o in enumerate(orders) if int(o) == n_ord]
        seeds_o = jnp.asarray([consts["head_seeds"][h] for h in h_ids], dtype=jnp.uint32)[None, None, :]
        mults_o = jnp.asarray([consts["head_mults"][h] for h in h_ids], dtype=jnp.uint32)[None, None, :]
        primes_o = jnp.asarray([int(primes[h]) for h in h_ids], dtype=jnp.uint32)[None, None, :]
        offsets_o = jnp.asarray([int(offsets[h]) for h in h_ids], dtype=jnp.uint32)[None, None, :]

        h_val = jnp.broadcast_to(seeds_o, (B, L, len(h_ids)))
        valid_o = jnp.ones((B, L), dtype=bool)
        for k in range(n_ord):
            lag = n_ord - 1 - k
            coeffs_k = jnp.asarray([consts["pos_coeffs"][h][k] for h in h_ids], dtype=jnp.uint32)[None, None, :]
            tok_u32 = lag_tokens[lag][:, :, None]
            valid_o = valid_o & lag_valid[lag]
            h_val = (h_val ^ (tok_u32 * coeffs_k)) * mults_o

        # Murmur3 fmix32 avalanche finalizer (native uint32 on TPU v5e)
        h_val = h_val ^ (h_val >> jnp.uint32(16))
        h_val = h_val * jnp.uint32(0x85EBCA6B)
        h_val = h_val ^ (h_val >> jnp.uint32(13))
        h_val = h_val * jnp.uint32(0xC2B2AE35)
        h_val = h_val ^ (h_val >> jnp.uint32(16))

        packed_o = ((h_val % primes_o) + offsets_o).astype(jnp.int32)
        valid_o_exp = jnp.broadcast_to(valid_o[:, :, None], packed_o.shape)
        safe_packed_o = jnp.where(valid_o_exp, packed_o, offsets_o.astype(jnp.int32))

        for local_i, h in enumerate(h_ids):
            head_indices_by_pos[h] = safe_packed_o[:, :, local_i]
            head_valid_by_pos[h] = valid_o

    packed_indices = jnp.stack(head_indices_by_pos, axis=-1)  # [B, L, H] int32
    head_valid = jnp.stack(head_valid_by_pos, axis=-1)        # [B, L, H] bool
    return packed_indices, head_valid


def compute_engram_residual_jax(
    params: Dict[str, Any],
    token_ids: Any,
    config: Optional[Any] = None,
    prefix_tokens: Optional[Any] = None,
    mesh: Optional[Any] = None,
) -> Any:
    """Computes normalized, sigmoid-gated Engram residual `[B, L, surface_dim]` in ONE fused TPU gather.

    - Issues a single unified gather `engram_table[packed_indices]` of shape `[B, L, 16, 64]`,
      avoiding 16 fragmented XLA AllToAll ops.
    - Reshapes directly `[B, L, 16, 64] -> [B, L, 1024]` (zero extra projection when `16 * 64 == surface_dim`).
    - Applies RMSNorm in float32 and channel-wise sigmoid gate (initialized to `-4.0`, `sigmoid(-4.0) ≈ 0.018`)
      before returning the residual to add to the Surface representation.
    """
    from src.jax.sharding import constrain_sharding

    table = params["engram.table.weight"]
    norm_w = params["engram.norm.weight"]
    gate_logits = params["engram.gate"]
    out_dtype = table.dtype

    layout = resolve_engram_layout(config)
    packed_idx, head_valid = compute_engram_indices_jax(
        token_ids,
        layout=layout,
        prefix_tokens=prefix_tokens,
    )
    packed_idx = constrain_sharding(packed_idx, ("fsdp", None, None), mesh)

    # Single fused gather over packed table [Total_Rows, head_dim] -> [B, L, num_heads, head_dim]
    gathered = table[packed_idx]
    gathered = gathered * head_valid[:, :, :, None].astype(gathered.dtype)

    B, L, H, hd = gathered.shape
    vec = gathered.reshape(B, L, H * hd)
    vec = constrain_sharding(vec, ("fsdp", None, None), mesh)

    if "engram.proj.weight" in params:
        vec = jnp.matmul(vec, params["engram.proj.weight"].astype(vec.dtype).T)

    # RMSNorm in float32 before gating so scale aligns with SCMER spectral geometry from Step 0
    vec_f32 = vec.astype(jnp.float32)
    rms = jax.lax.rsqrt(jnp.mean(jnp.square(vec_f32), axis=-1, keepdims=True) + 1e-6)
    normed = vec_f32 * rms * norm_w.astype(jnp.float32)[None, None, :]

    # Zero out positions where NO N-gram head was valid (e.g., position 0 with no prefix)
    any_valid = jnp.any(head_valid, axis=-1, keepdims=True).astype(jnp.float32)
    gate = jax.nn.sigmoid(gate_logits.astype(jnp.float32))[None, None, :]
    res = (normed * gate * any_valid).astype(out_dtype)
    return constrain_sharding(res, ("fsdp", None, None), mesh)


def init_engram_context_jax(
    batch_size: int,
    config: Optional[Any] = None,
    prompt_ids: Optional[Any] = None,
) -> Any:
    """Initializes the rolling `(max_order - 1)`-token causal context `[B, 3]` for autoregressive decode."""
    layout = resolve_engram_layout(config)
    ctx_len = max(1, int(layout["max_ngram_order"]) - 1)
    if prompt_ids is None:
        return jnp.full((int(batch_size), ctx_len), -1, dtype=jnp.int32)
    p = jnp.asarray(prompt_ids, dtype=jnp.int32)
    if p.ndim == 1:
        p = p[:, None]
    p_len = int(p.shape[1])
    if p_len >= ctx_len:
        return p[:, p_len - ctx_len :]
    lead = jnp.full((int(p.shape[0]), ctx_len - p_len), -1, dtype=jnp.int32)
    return jnp.concatenate([lead, p], axis=1)


def roll_engram_context_jax(ctx_tokens: Any, new_tok: Any) -> Any:
    """Shifts `[B, ctx_len]` left by 1 and appends `new_tok` (`[B]` or `[B, 1]`) at the right."""
    nt = jnp.asarray(new_tok, dtype=jnp.int32)
    if nt.ndim == 1:
        nt = nt[:, None]
    if ctx_tokens.shape[1] <= 1:
        return nt[:, -1:]
    return jnp.concatenate([ctx_tokens[:, 1:], nt[:, -1:]], axis=1)


def compute_engram_step_jax(
    params: Dict[str, Any],
    tok_ids: Any,
    ctx_tokens: Optional[Any],
    config: Optional[Any] = None,
    mesh: Optional[Any] = None,
) -> Any:
    """Single-token Engram lookup `[B, 1, surface_dim]` bit-identical to full-sequence prefill."""
    return compute_engram_residual_jax(
        params=params,
        token_ids=tok_ids,
        config=config,
        prefix_tokens=ctx_tokens,
        mesh=mesh,
    )
