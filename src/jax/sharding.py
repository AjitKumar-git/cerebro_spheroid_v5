"""
2D Multi-TPU SPMD Sharding Engine (FSDP x Tensor/Model Parallelism) for CerebroSpheroid V5.

Splits CerebroSpheroid V5 weights, float32 optimizer states (master_p, m, v, power_v),
KV caches, and activations across multi-TPU topologies using JAX GSPMD NamedSharding
on a 2D device mesh ("fsdp", "mp") without changing parameter names, shapes, or
checkpoint formats.

Supported multi-TPU layouts:
  - Pure FSDP (mp_size=1, fsdp_size=N): Shards weights, optimizer states, and batch
    dimension across all N TPUs with zero replica drift and buffer donation.
  - 2D Hybrid SPMD (fsdp_size=N/M, mp_size=M): Megatron-style head/SwiGLU/vocab
    tensor parallelism across M TPUs combined with FSDP across N/M TPUs.
  - Multi-TPU Tensor-Parallel Inference (fsdp_size=1, mp_size=N): Splits KV cache
    heads, concentric shell SwiGLUs, motor projections, and 32K vocab logits across
    all N TPUs for low-latency autoregressive generation.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple

try:
    import numpy as np
except Exception:
    np = None

try:
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    HAS_JAX = True
except Exception:
    jax = None
    jnp = None
    Mesh = Any
    NamedSharding = Any
    PartitionSpec = Any
    HAS_JAX = False


def resolve_valid_mp_size(
    num_devices: int,
    requested_mp_size: int = 1,
    config: Optional[Any] = None,
) -> int:
    """
    Resolves the largest valid tensor/model-parallel shard count `mp_size` <= requested_mp_size
    that cleanly divides `num_devices` and model attention/hidden dimensions.
    """
    n_dev = max(1, int(num_devices))
    if n_dev == 1:
        return 1

    if requested_mp_size <= 0:
        # Auto heuristic: pick largest valid divisor up to min(n_dev, 4) for large models
        s_dim = int(getattr(config, "surface_dim", 512)) if config is not None else 512
        if s_dim >= 2048:
            target = min(n_dev, 8)
        elif s_dim >= 1024:
            target = min(n_dev, 4)
        elif s_dim >= 512 and n_dev >= 4:
            target = 2
        else:
            target = 1
    else:
        target = min(n_dev, max(1, int(requested_mp_size)))

    num_heads = int(getattr(config, "num_heads", 0)) if config is not None else 0
    s_dim = int(getattr(config, "surface_dim", 0)) if config is not None else 0
    r_dim = int(getattr(config, "radial_dim", 0)) if config is not None else 0

    for cand in range(target, 0, -1):
        if n_dev % cand != 0:
            continue
        if num_heads > 0 and (num_heads % cand != 0):
            continue
        if s_dim > 0 and (s_dim % cand != 0):
            continue
        if r_dim > 0 and (r_dim % cand != 0):
            continue
        return cand
    return 1


def create_v5_mesh(
    devices: Optional[Sequence[Any]] = None,
    mp_size: int = 1,
    fsdp_size: Optional[int] = None,
    config: Optional[Any] = None,
) -> Any:
    """
    Creates a 2D JAX Mesh with axes ("fsdp", "mp").

    Examples on 8 TPUs:
      - mp_size=1 -> shape (8, 1)  [Pure FSDP]
      - mp_size=2 -> shape (4, 2)  [2D FSDP x 2-way Tensor Parallel]
      - mp_size=4 -> shape (2, 4)  [2D FSDP x 4-way Tensor Parallel]
      - mp_size=8 -> shape (1, 8)  [Pure 8-way Tensor Parallel Inference]
    """
    if not HAS_JAX:
        raise RuntimeError("JAX is required to create a multi-TPU SPMD mesh.")

    dev_list = list(devices) if devices is not None else list(jax.devices())
    n_dev = len(dev_list)
    if n_dev == 0:
        raise RuntimeError("No JAX devices available for SPMD mesh.")

    eff_mp = resolve_valid_mp_size(n_dev, requested_mp_size=mp_size, config=config)
    if fsdp_size is not None:
        eff_fsdp = max(1, int(fsdp_size))
        if eff_fsdp * eff_mp != n_dev:
            eff_fsdp = n_dev // eff_mp
    else:
        eff_fsdp = n_dev // eff_mp

    mesh_devices = np.array(dev_list[: eff_fsdp * eff_mp]).reshape(eff_fsdp, eff_mp)
    return Mesh(mesh_devices, axis_names=("fsdp", "mp"))


def get_mesh_axis_sizes(mesh: Optional[Any]) -> Tuple[int, int]:
    """Returns (fsdp_size, mp_size) for a 2D V5 mesh, or (1, 1) when mesh is None."""
    if mesh is None:
        return 1, 1
    shape = getattr(mesh, "shape", {})
    return int(shape.get("fsdp", 1)), int(shape.get("mp", 1))


def _fit_pspec_to_shape(
    raw_spec: Tuple[Optional[str], ...],
    shape: Tuple[int, ...],
    fsdp_size: int,
    mp_size: int,
) -> Tuple[Optional[str], ...]:
    """
    Validates each axis in raw_spec against tensor shape divisibility.
    Falls back any indivisible axis to None (replicated) so XLA GSPMD never fails
    on small/odd presets or uneven shell counts.
    """
    if len(raw_spec) != len(shape):
        return tuple(None for _ in shape)

    axis_sizes = {"fsdp": fsdp_size, "mp": mp_size}
    used = set()
    fitted = []
    for axis_name, dim in zip(raw_spec, shape):
        if axis_name is None:
            fitted.append(None)
            continue
        sz = axis_sizes.get(axis_name, 1)
        if sz > 1 and dim >= sz and (dim % sz == 0) and axis_name not in used:
            fitted.append(axis_name)
            used.add(axis_name)
        else:
            fitted.append(None)
    return tuple(fitted)


# Column-parallel weight suffixes (output dim sharded along "mp", input dim along "fsdp")
_COL_PARALLEL_TOKENS = (
    "q_proj.weight",
    "k_proj.weight",
    "v_proj.weight",
    "q_self.weight",
    "k_self.weight",
    "v_self.weight",
    "fc_gate.weight",
    "fc_val.weight",
    "plan_gate.weight",
    "plan_update.weight",
    "radial_in_proj.weight",
    "radial_out_proj.weight",
    "deliberation_probe.weight",
    "shell_proj.weight",
    "efference_proj.weight",
    "efference_gate.weight",
    "perceptual.linear.weight",
)

# Row-parallel weight suffixes (input dim sharded along "mp", output dim along "fsdp")
_ROW_PARALLEL_TOKENS = (
    "out_proj.weight",
    "out_self.weight",
    "fc_down.weight",
    "radial_up.weight",
    "radial_up_out.weight",
)


def get_param_partition_tuple(
    key: str,
    shape: Tuple[int, ...],
    fsdp_size: int = 1,
    mp_size: int = 1,
) -> Tuple[Optional[str], ...]:
    """
    Pure-Python deterministic mapping from CerebroSpheroid V5 parameter name + shape
    to its Megatron + FSDP 2D PartitionSpec tuple over axes ("fsdp", "mp").
    """
    ndim = len(shape)
    if ndim <= 1 or (fsdp_size <= 1 and mp_size <= 1):
        return tuple(None for _ in range(ndim))

    # 1. Vocabulary embeddings & tied/untied motor head [V, D] -> vocab-parallel on "mp", hidden on "fsdp"
    if key in ("sensory.embedding.weight", "motor.head.weight") and ndim == 2:
        raw = ("mp", "fsdp") if mp_size > 1 else ("fsdp", None)
        return _fit_pspec_to_shape(raw, shape, fsdp_size, mp_size)

    # 1b. Packed Engram N-Gram Conditional Memory table [Total_Rows, head_dim]:
    #     Shard rows across "fsdp" (and head_dim across "mp" in 2D hybrid SPMD, or rows across "mp"
    #     in pure-MP inference) so every chip owns 1/N of the 1.5B-3.2B table with zero duplication.
    if key == "engram.table.weight" and ndim == 2:
        if fsdp_size > 1 and mp_size > 1:
            raw = ("fsdp", "mp") if (shape[1] % mp_size == 0) else ("fsdp", None)
        elif fsdp_size > 1:
            raw = ("fsdp", None)
        else:
            raw = ("mp", None)
        return _fit_pspec_to_shape(raw, shape, fsdp_size, mp_size)

    # 2. Concentric Shell 3D SwiGLU tensors:
    #    Keep shell axis 0 unsharded (None) when D is FSDP-divisible so lax.scan streams 1 shell's
    #    FSDP slice at a time (matching sync_inward_phi and MaxText/Llama scanned layers), avoiding
    #    full-[K, D, 2D] AllGathers across all presets (v5_micro, v5_small, v5_compact, v5_base).
    if key in ("core.intra_swiglu.w_gate", "core.intra_swiglu.w_val") and ndim == 3:
        raw = (None, "fsdp", "mp") if (fsdp_size > 1 and shape[1] % fsdp_size == 0) else ("fsdp", None, "mp")
        return _fit_pspec_to_shape(raw, shape, fsdp_size, mp_size)
    if key == "core.intra_swiglu.w_down" and ndim == 3:
        raw = (None, "mp", "fsdp") if (fsdp_size > 1 and shape[2] % fsdp_size == 0) else ("fsdp", "mp", None)
        return _fit_pspec_to_shape(raw, shape, fsdp_size, mp_size)

    # 3. Sync Inward Cascade Phi 3D SwiGLU [K-1, D, D]
    if key in ("core.sync_inward_phi.w_gate", "core.sync_inward_phi.w_val") and ndim == 3:
        raw = (None, "fsdp", "mp")
        return _fit_pspec_to_shape(raw, shape, fsdp_size, mp_size)
    if key == "core.sync_inward_phi.w_down" and ndim == 3:
        raw = (None, "mp", "fsdp")
        return _fit_pspec_to_shape(raw, shape, fsdp_size, mp_size)

    # 4. Small-world axonal shortcut tracts [T_tracts, D, D]
    # Keep tract axis 0 unsharded when D is FSDP-divisible so sparse MoT top_k gather & backward
    # scatter-add are 100% local on axis 0 (avoids GSPMD sharded-gather layout hazards & cuts AllGather 6.7x).
    if key in ("core.shortcut_weight", "core.shortcut_down") and ndim == 3:
        raw = (None, "fsdp", "mp") if (fsdp_size > 1 and shape[1] % fsdp_size == 0) else ("fsdp", None, "mp")
        return _fit_pspec_to_shape(raw, shape, fsdp_size, mp_size)
    if key == "core.shortcut_up" and ndim == 3:
        raw = (None, "mp", "fsdp") if (fsdp_size > 1 and shape[2] % fsdp_size == 0) else ("fsdp", "mp", None)
        return _fit_pspec_to_shape(raw, shape, fsdp_size, mp_size)
    if key == "core.shortcut_router.weight" and ndim == 2:
        return (None, None)
    if key == "core.shortcut_fast_down" and ndim == 2:
        return _fit_pspec_to_shape(("fsdp", "mp"), shape, fsdp_size, mp_size)
    if key == "core.shortcut_fast_up" and ndim == 2:
        return _fit_pspec_to_shape(("mp", "fsdp"), shape, fsdp_size, mp_size)

    # 5. Radial wave propagation matrices [K-1, R, R]
    if key in ("core.w_radial_in", "core.w_radial_out") and ndim == 3:
        raw = (None, "fsdp", "mp")
        return _fit_pspec_to_shape(raw, shape, fsdp_size, mp_size)

    # 6. Learned positional / phase embedding tables [L, D]
    if key in ("sensory.pos_embed.weight", "motor.phase_embed.weight") and ndim == 2:
        raw = ("fsdp", None) if (fsdp_size > 1 and shape[0] % fsdp_size == 0) else (None, "fsdp")
        return _fit_pspec_to_shape(raw, shape, fsdp_size, mp_size)

    # 7. Standard 2D linear operators (PyTorch/JAX layout [out_features, in_features])
    if ndim == 2:
        if any(key.endswith(sfx) for sfx in _COL_PARALLEL_TOKENS):
            raw = ("mp", "fsdp") if mp_size > 1 else ("fsdp", None)
            return _fit_pspec_to_shape(raw, shape, fsdp_size, mp_size)
        if any(key.endswith(sfx) for sfx in _ROW_PARALLEL_TOKENS):
            raw = ("fsdp", "mp") if mp_size > 1 else (None, "fsdp")
            return _fit_pspec_to_shape(raw, shape, fsdp_size, mp_size)
        # Fallback for any other 2D parameter (e.g., core.intra_norms.weight [K, D], spectral_proj):
        if fsdp_size > 1 and shape[0] % fsdp_size == 0:
            return _fit_pspec_to_shape(("fsdp", None), shape, fsdp_size, mp_size)
        if fsdp_size > 1 and shape[1] % fsdp_size == 0:
            return _fit_pspec_to_shape((None, "fsdp"), shape, fsdp_size, mp_size)
        return (None, None)

    # 8. Generic >=3D fallback (e.g. conv stems): shard largest divisible dim on fsdp
    if fsdp_size > 1:
        for idx, dim in enumerate(shape):
            if dim >= fsdp_size and dim % fsdp_size == 0:
                spec = [None] * ndim
                spec[idx] = "fsdp"
                return tuple(spec)
    return tuple(None for _ in range(ndim))


def get_param_partition_spec(key: str, shape: Tuple[int, ...], mesh: Any) -> Any:
    """Returns a JAX PartitionSpec for parameter `key` on `mesh`."""
    fsdp_size, mp_size = get_mesh_axis_sizes(mesh)
    tup = get_param_partition_tuple(key, tuple(shape), fsdp_size=fsdp_size, mp_size=mp_size)
    return PartitionSpec(*tup)


def build_param_sharding_tree(
    params: Dict[str, Any],
    mesh: Any,
    replicated_params: bool = False,
) -> Dict[str, Any]:
    """Builds a dict of NamedShardings matching every tensor in `params`."""
    if replicated_params:
        replicated = NamedSharding(mesh, PartitionSpec())
        return {k: replicated for k in params.keys()}
    return {
        k: NamedSharding(mesh, get_param_partition_spec(k, tuple(v.shape), mesh))
        for k, v in params.items()
    }


def build_opt_state_sharding_tree(
    opt_state: Dict[str, Any],
    mesh: Any,
    replicated_params: bool = False,
) -> Dict[str, Any]:
    """
    Builds a pytree of NamedShardings mirroring `opt_state` so float32 master weights,
    momentum `m`, variance `v`, and `power_v` are sharded identically to `params`.
    """
    replicated = NamedSharding(mesh, PartitionSpec())
    if replicated_params:
        return jax.tree_util.tree_map(lambda _: replicated, opt_state)
    out: Dict[str, Any] = {}
    for k, val in opt_state.items():
        if k in ("m", "v", "master_p", "master_low16") and isinstance(val, dict):
            out[k] = {
                pk: NamedSharding(mesh, get_param_partition_spec(pk, tuple(pv.shape), mesh))
                for pk, pv in val.items()
            }
        elif k == "power_v" and isinstance(val, dict):
            # power_v[pk] has shape [K-1, R] or [T, D] — replicate (tiny 2D vector per operator)
            out[k] = {pk: replicated for pk in val.keys()}
        elif k == "diag" and isinstance(val, dict):
            out[k] = {dk: replicated for dk in val.keys()}
        elif isinstance(val, dict):
            out[k] = jax.tree_util.tree_map(lambda _: replicated, val)
        else:
            out[k] = replicated
    return out


def shard_params(
    params: Dict[str, Any],
    mesh: Any,
    replicated_params: bool = False,
) -> Dict[str, Any]:
    """Places every parameter tensor onto `mesh` using its 2D FSDP x MP (or replicated DP) NamedSharding."""
    shardings = build_param_sharding_tree(params, mesh, replicated_params=replicated_params)
    return {
        k: jax.device_put(v, shardings[k])
        for k, v in params.items()
    }


def shard_opt_state(
    opt_state: Dict[str, Any],
    mesh: Any,
    replicated_params: bool = False,
) -> Dict[str, Any]:
    """Places optimizer state pytree onto `mesh` matching parameter sharding."""
    shardings = build_opt_state_sharding_tree(opt_state, mesh, replicated_params=replicated_params)
    return jax.tree_util.tree_map(lambda x, s: jax.device_put(x, s), opt_state, shardings)


def shard_buffers(buffers: Tuple[Any, ...], mesh: Any) -> Tuple[Any, ...]:
    """Replicates small integer index buffers (src_idx, dst_idx) across `mesh`."""
    replicated = NamedSharding(mesh, PartitionSpec())
    return tuple(jax.device_put(b, replicated) for b in buffers)


def init_sharded_opt_state(
    init_opt_fn: Any,
    sharded_params: Dict[str, Any],
    mesh: Any,
    replicated_params: bool = False,
    replicated_opt: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Initializes optimizer state directly in its 2D FSDP x MP (or ZeRO-1 sharded DP) layout on `mesh`
    via `jax.eval_shape` + `jax.jit(..., out_shardings=...)` so device 0 never allocates
    an unsharded duplicate copy of float32 master weights and moments.

    When `replicated_params=True` and `replicated_opt` is not explicitly set, optimizer state is
    sharded across `fsdp` (ZeRO-1) while weights stay replicated — saving 50%+ VRAM on 2x T4
    with zero extra AllGathers during micro-batch forward/backward passes.
    """
    if not HAS_JAX or mesh is None:
        return init_opt_fn(sharded_params)
    eff_rep_opt = False if replicated_opt is None else bool(replicated_opt)
    param_shardings = build_param_sharding_tree(sharded_params, mesh, replicated_params=replicated_params)
    opt_shapes = jax.eval_shape(init_opt_fn, sharded_params)
    opt_shardings = build_opt_state_sharding_tree(opt_shapes, mesh, replicated_params=eff_rep_opt)
    return jax.jit(
        init_opt_fn,
        in_shardings=(param_shardings,),
        out_shardings=opt_shardings,
    )(sharded_params)


def init_sharded_params_and_opt_state(
    init_params_fn: Any,
    init_opt_fn: Any,
    key: Any,
    mesh: Any,
    target_dtype: Optional[Any] = None,
    replicated_params: bool = False,
    replicated_opt: Optional[bool] = None,
) -> Tuple[Dict[str, Any], Tuple[Any, ...], Dict[str, Any]]:
    """
    Initializes `(params, buffers, opt_state)` directly sharded (or ZeRO-1 DP-replicated weights +
    sharded optimizer state) across `mesh` without materializing unsharded duplicates on device 0.
    """
    def _init_both(rng_key):
        p, bufs = init_params_fn(rng_key)
        if target_dtype is not None and target_dtype != jnp.float32:
            p = {
                pk: pv.astype(target_dtype) if jnp.issubdtype(pv.dtype, jnp.floating) else pv
                for pk, pv in p.items()
            }
        opt = init_opt_fn(p)
        return p, bufs, opt

    if not HAS_JAX or mesh is None:
        return _init_both(key)

    eff_rep_opt = False if replicated_opt is None else bool(replicated_opt)
    p_shapes, b_shapes, o_shapes = jax.eval_shape(_init_both, key)
    p_shardings = build_param_sharding_tree(p_shapes, mesh, replicated_params=replicated_params)
    replicated = NamedSharding(mesh, PartitionSpec())
    b_shardings = jax.tree_util.tree_map(lambda _: replicated, b_shapes)
    o_shardings = build_opt_state_sharding_tree(o_shapes, mesh, replicated_params=eff_rep_opt)
    return jax.jit(
        _init_both,
        out_shardings=(p_shardings, b_shardings, o_shardings),
    )(key)


def get_batch_sharding(mesh: Optional[Any], ndim: int = 2) -> Optional[Any]:
    """Returns NamedSharding sharding leading batch dim 0 across 'fsdp' (or replicated if fsdp==1)."""
    if mesh is None:
        return None
    fsdp_size, _ = get_mesh_axis_sizes(mesh)
    if fsdp_size <= 1 or ndim < 1:
        return NamedSharding(mesh, PartitionSpec())
    return NamedSharding(mesh, PartitionSpec("fsdp", *([None] * (ndim - 1))))


def unshard_to_host(tree: Any) -> Any:
    """Gathers any sharded JAX pytree cleanly to host NumPy arrays via a single pipelined transfer."""
    if not HAS_JAX or tree is None:
        return tree
    return jax.device_get(tree)


def constrain_sharding(
    x: Any,
    spec_tuple: Tuple[Optional[str], ...],
    mesh: Optional[Any],
) -> Any:
    """
    Applies jax.lax.with_sharding_constraint when `mesh` is provided and axis sizes divide `x.shape`.
    Zero-overhead no-op when `mesh is None` (single-TPU or pmap execution).
    """
    if mesh is None or not HAS_JAX or not hasattr(x, "shape"):
        return x
    fsdp_size, mp_size = get_mesh_axis_sizes(mesh)
    if fsdp_size <= 1 and mp_size <= 1:
        return x
    fitted = _fit_pspec_to_shape(spec_tuple, tuple(x.shape), fsdp_size, mp_size)
    if all(a is None for a in fitted):
        return x
    return jax.lax.with_sharding_constraint(x, NamedSharding(mesh, PartitionSpec(*fitted)))


def estimate_sharded_memory_summary(
    params: Dict[str, Any],
    mesh: Optional[Any] = None,
    include_optimizer: bool = True,
    opt_memory_mode: str = "compact",
    replicated_params: bool = False,
    replicated_opt: Optional[bool] = None,
) -> Dict[str, float]:
    """
    Estimates total vs per-device HBM/VRAM footprint (MB) of weights and SCMER/Spheroid optimizer state
    under the active 2D (fsdp, mp) mesh sharding (or ZeRO-1 replicated_params + sharded opt,
    or fully replicated DP-SPMD with replicated_opt=True) and `opt_memory_mode` ('compact' | 'exact' | 'fp32').
    """
    fsdp_size, mp_size = get_mesh_axis_sizes(mesh)
    axis_sizes = {"fsdp": fsdp_size, "mp": mp_size}
    eff_mode = str(opt_memory_mode or "compact").strip().lower()
    eff_rep_opt = False if replicated_opt is None else bool(replicated_opt)

    total_param_bytes = 0
    per_device_param_bytes = 0
    total_opt_bytes = 0
    per_device_opt_bytes = 0

    for k, v in params.items():
        if isinstance(v, tuple):
            shape = tuple(v)
            itemsize = 2  # bf16 weight default
            is_fp16 = False
        else:
            shape = tuple(v.shape)
            dtype_obj = getattr(v, "dtype", None)
            itemsize = int(getattr(dtype_obj, "itemsize", 4)) if dtype_obj is not None else 4
            dt_name = str(dtype_obj or "").lower()
            is_fp16 = ("float16" in dt_name) and ("bfloat16" not in dt_name)
        numel = int(math.prod(shape))
        p_bytes = numel * itemsize
        is_non_manifold = (
            len(shape) <= 1
            or "norm" in k.lower()
            or k in (
                "sensory.embedding.weight",
                "motor.head.weight",
                "sensory.pos_embed.weight",
                "motor.phase_embed.weight",
                "motor.persona_embeddings",
                "engram.table.weight",
            )
        )
        if k == "engram.table.weight" and itemsize <= 2 and (not is_fp16) and eff_mode == "compact":
            # BF16 compact Engram: BF16 m (2B) + BF16 v (2B) + stochastic rounding (0B master_p) = 4B
            opt_bytes = numel * 4
        elif k == "engram.table.weight" and itemsize <= 2 and (not is_fp16) and eff_mode == "exact":
            # BF16 exact Engram: BF16 m (2B) + BF16 v (2B) + uint16 master_low16 (2B) = 6B
            opt_bytes = numel * 6
        elif is_non_manifold:
            # FP32 master_p (4B) + m (4B) + v (4B) = 12B (or 8B if param already FP32)
            opt_bytes = numel * (12 if itemsize <= 2 else 8)
        elif is_fp16:
            # FP16 keeps full FP32 master_p (4B) + FP32 m (4B) = 8B for numerical stability
            opt_bytes = numel * 8
        elif itemsize <= 2 and eff_mode == "compact":
            # Option 2 (default): BF16 m (2B) + stochastic rounding (0B master_p)
            opt_bytes = numel * 2
        elif itemsize <= 2 and eff_mode == "exact":
            # Option 1 (backup): BF16 m (2B) + uint16 master_low16 (2B)
            opt_bytes = numel * 4
        else:
            # Legacy FP32: FP32 master_p (4B) + FP32 m (4B)
            opt_bytes = numel * 8

        tup = get_param_partition_tuple(k, shape, fsdp_size=fsdp_size, mp_size=mp_size)
        shard_div = 1
        for ax in tup:
            if ax is not None:
                shard_div *= axis_sizes.get(ax, 1)

        total_param_bytes += p_bytes
        per_device_param_bytes += p_bytes if replicated_params else (p_bytes // shard_div)
        if include_optimizer:
            total_opt_bytes += opt_bytes
            per_device_opt_bytes += opt_bytes if eff_rep_opt else (opt_bytes // shard_div)

    return {
        "fsdp_size": float(fsdp_size),
        "mp_size": float(mp_size),
        "total_devices": float(fsdp_size * mp_size),
        "total_params_mb": total_param_bytes / (1024.0 * 1024.0),
        "per_device_params_mb": per_device_param_bytes / (1024.0 * 1024.0),
        "total_opt_mb": total_opt_bytes / (1024.0 * 1024.0),
        "per_device_opt_mb": per_device_opt_bytes / (1024.0 * 1024.0),
        "total_mb": (total_param_bytes + total_opt_bytes) / (1024.0 * 1024.0),
        "per_device_mb": (per_device_param_bytes + per_device_opt_bytes) / (1024.0 * 1024.0),
    }


def should_auto_use_spmd(
    total_params: int,
    num_devices: int,
    device_hbm_gb: float = 16.0,
    backend: str = "tpu",
    engram_params: int = 0,
) -> Tuple[bool, int]:
    """
    Decides whether `--multi_tpu auto` should automatically switch from replicated Local-SGD
    to single-controller SPMD (`dp` or FSDP `shells`) based on estimated model+optimizer memory
    vs single-accelerator memory and accelerator backend.

    On multi-GPU hosts (`backend` in gpu/cuda/rocm), single-controller SPMD (`jax.jit`)
    is preferred over multi-thread `jax.pmap` Local-SGD so per-device NCCL host-thread clique
    rendezvous stalls are avoided.

    When `engram_params > 0`, always enables sharded FSDP SPMD on multi-device setups while sizing
    tensor-parallel `mp_size` from the dense backbone (`total_params - engram_params`), since
    the packed Engram table already shards 100% cleanly across `fsdp` alone (`("fsdp", None)`).

    Returns:
        (use_spmd: bool, recommended_mp_size: int)
    """
    if num_devices <= 1:
        return False, 1
    eff_engram = max(0, int(engram_params))
    backbone_params = max(0, int(total_params) - eff_engram)
    # Weight (2B bf16) + master_p (4B) + m/v (~6B) + workspace (~4B) ≈ 16 bytes/param replicated
    est_replicated_gb = (float(backbone_params) * 16.0) / (1024.0 ** 3)
    if str(backend or "").lower() in ("gpu", "cuda", "rocm"):
        mp = 2 if (est_replicated_gb > 0.90 * float(device_hbm_gb) and num_devices >= 4) else 1
        if est_replicated_gb > 1.80 * float(device_hbm_gb) and num_devices >= 8:
            mp = 4
        return True, mp
    if eff_engram > 0 or est_replicated_gb > 0.20 * float(device_hbm_gb):
        # Medium & large models (e.g. v5_small 324M+ or Engram 1.5B-3.2B on 16GB TPU v5e): use
        # single-controller SPMD (DP-SPMD when dense weights fit easily, or FSDP for large/Engram).
        mp = 2 if (est_replicated_gb > 0.90 * float(device_hbm_gb) and num_devices >= 4) else 1
        if est_replicated_gb > 1.80 * float(device_hbm_gb) and num_devices >= 8:
            mp = 4
        return True, mp
    return False, 1


def _estimate_replicated_bytes_per_param(dtype_str: str, opt_memory_mode: str = "compact") -> float:
    dt_l = str(dtype_str or "").lower()
    eff_mode = str(opt_memory_mode or "compact").strip().lower()
    if "bfloat16" in dt_l or "bf16" in dt_l:
        if eff_mode == "compact":
            # BF16 compact: 2B weights + ~2.6B opt = ~4.6-4.8B/param
            return 4.8
        if eff_mode == "exact":
            return 6.8
        return 10.5
    if "float16" in dt_l or "fp16" in dt_l:
        # FP16: 2B weights + 4B master_p + 4B m + ~0.4B v = ~10.4B/param
        return 10.5
    # FP32 SPMD (redundant master_p stripped): 4B weights + 4B m + ~0.8B v = ~8.8B/param
    return 9.0


def should_auto_use_replicated_dp(
    total_params: int,
    num_devices: int,
    device_hbm_gb: float = 16.0,
    backend: str = "gpu",
    dtype_str: str = "float16",
    mp_size: int = 1,
    engram_params: int = 0,
    opt_memory_mode: str = "compact",
) -> bool:
    """
    Determines whether single-controller multi-device SPMD should replicate weights across
    devices (`split_by='dp'`, sharding only the batch across 'fsdp') instead of FSDP sharding.

    On both PCIe multi-GPU (e.g. 2x T4) and multi-TPU (e.g. 8x TPU v5e-8), running FSDP
    on small/medium dense models (like v5_small 324M) injects ~500-900 serialized shell-scan
    and Newton-Schulz collectives per step for tiny 2-4 MB slices. When `engram_params == 0`
    and replicated weights+opt fit comfortably (<=35-40% of device memory), Replicated DP-SPMD
    keeps single-controller `jax.jit` stability while eliminating all forward/backward FSDP collectives.
    """
    if num_devices <= 1 or mp_size > 1 or max(0, int(engram_params)) > 0:
        return False
    b_l = str(backend or "").lower()
    is_gpu = b_l in ("gpu", "cuda", "rocm")
    is_tpu = "tpu" in b_l
    if not (is_gpu or is_tpu):
        return False
    bytes_per_param = _estimate_replicated_bytes_per_param(dtype_str, opt_memory_mode=opt_memory_mode)
    replicated_gb = (float(total_params) * bytes_per_param) / (1024.0 ** 3)
    max_frac = 0.40 if is_gpu else 0.25
    return replicated_gb <= (max_frac * float(device_hbm_gb))


def should_auto_use_replicated_opt(
    total_params: int,
    num_devices: int,
    device_hbm_gb: float = 16.0,
    backend: str = "tpu",
    dtype_str: str = "bfloat16",
    mp_size: int = 1,
    engram_params: int = 0,
    opt_memory_mode: str = "compact",
) -> bool:
    """
    Determines whether DP-SPMD (`split_by='dp'`) should also replicate optimizer state (`replicated_opt=True`)
    instead of ZeRO-1 sharding.

    When replicated weights + optimizer state stay under 18% of per-device HBM (e.g. v5_small 324M
    BF16 compact ~1.45 GB on 15.7 GB TPU v5e = 9.2%), replicating `opt_state` reduces total
    per-step communication to ONE gradient AllReduce (`psum`) with ZERO Newton-Schulz AllGathers,
    while keeping 2x Tesla T4 FP16 (~24% HBM) on ZeRO-1 sharded optimizer state.
    """
    if not should_auto_use_replicated_dp(
        total_params=total_params,
        num_devices=num_devices,
        device_hbm_gb=device_hbm_gb,
        backend=backend,
        dtype_str=dtype_str,
        mp_size=mp_size,
        engram_params=engram_params,
        opt_memory_mode=opt_memory_mode,
    ):
        return False
    bytes_per_param = _estimate_replicated_bytes_per_param(dtype_str, opt_memory_mode=opt_memory_mode)
    replicated_gb = (float(total_params) * bytes_per_param) / (1024.0 ** 3)
    return replicated_gb <= (0.18 * float(device_hbm_gb))


