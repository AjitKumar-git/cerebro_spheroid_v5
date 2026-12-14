"""
Shared JAX / XLA OOM Recovery Helpers for TPU, SPMD, Single-Device, and SFT Trainers
====================================================================================

Centralizes donated-buffer liveness guards, XLA executable cache flushing,
host-backup state restoration, failed micro-batch stashing, and step-pair
recompilation so training loops never duplicate fragile OOM cleanup logic.
"""

from __future__ import annotations

import gc
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

try:
    import jax
except Exception:  # pragma: no cover - allows pure-Python unit testing without jax
    jax = None  # type: ignore[assignment]


def assert_live_donated_buffers(
    params: Any,
    opt_state: Any,
    orig_exc: BaseException,
    total_params: int,
    loop_label: str = "SPMD",
    *,
    jax_module: Any = None,
) -> None:
    """Raise an explicit RuntimeError when XLA buffer donation freed device buffers without a host backup."""
    _jax = jax_module if jax_module is not None else jax
    if _jax is None:
        return

    def _is_leaf_deleted(leaf: Any) -> bool:
        attr = getattr(leaf, "is_deleted", None)
        if attr is None:
            return False
        return bool(attr() if callable(attr) else attr)

    if any(_is_leaf_deleted(x) for x in _jax.tree_util.tree_leaves((params, opt_state))):
        raise RuntimeError(
            f"{loop_label} OOM occurred after donated input buffers were deleted and no host recovery backup "
            f"was captured (total_params={total_params:,}). Reduce --batch_size or pass "
            f"--remat True. Original OOM: {orig_exc}"
        ) from orig_exc


def clear_compiled_executables(
    *step_fns: Any,
    clear_jax_caches: bool = True,
    run_gc: bool = True,
    jax_module: Any = None,
) -> int:
    """Releases compiled XLA executables from step wrappers and optionally flushes JAX caches + GC."""
    cleared = 0
    seen_ids = set()
    for fn in step_fns:
        if fn is None or id(fn) in seen_ids:
            continue
        seen_ids.add(id(fn))
        clear_fn = getattr(fn, "clear_compiled", None)
        if callable(clear_fn):
            clear_fn()
            cleared += 1
    _jax = jax_module if jax_module is not None else jax
    if clear_jax_caches and _jax is not None and hasattr(_jax, "clear_caches"):
        _jax.clear_caches()
    if run_gc:
        gc.collect()
    return cleared


def restore_donated_state_or_assert(
    backup: Optional[Tuple[Any, Any]],
    params: Any,
    opt_state: Any,
    orig_exc: BaseException,
    total_param_count: int,
    *,
    restore_fn: Callable[[Any, Any], Tuple[Any, Any]],
    loop_label: str = "SPMD",
    jax_module: Any = None,
) -> Tuple[Any, Any]:
    """Restores params & opt_state from a host recovery backup or verifies donated buffers remain live."""
    _jax = jax_module if jax_module is not None else jax
    if backup is not None:
        bk_p, bk_opt = backup
        params = None
        opt_state = None
        if _jax is not None and hasattr(_jax, "clear_caches"):
            _jax.clear_caches()
        gc.collect()
        return restore_fn(bk_p, bk_opt)
    if _jax is not None and hasattr(_jax, "clear_caches"):
        _jax.clear_caches()
    gc.collect()
    assert_live_donated_buffers(
        params,
        opt_state,
        orig_exc,
        total_param_count,
        loop_label=loop_label,
        jax_module=_jax,
    )
    return params, opt_state


def build_oom_stash_payload(
    consumed_micro_batches: Optional[Sequence[Any]] = None,
    prompt_b: Any = None,
    target_b: Any = None,
    feedback_b: Any = None,
    weights_b: Any = None,
    memory_b: Any = None,
    *,
    as_list: bool = True,
) -> Any:
    """Packs failed micro-batches for TrainingOOMHandler.handle_oom without dropping tokens."""
    if consumed_micro_batches:
        return list(consumed_micro_batches) if as_list else consumed_micro_batches
    if prompt_b is None:
        return None
    if memory_b is not None:
        single = (prompt_b, target_b, feedback_b, memory_b)
    elif weights_b is not None:
        single = (prompt_b, target_b, feedback_b, weights_b)
    else:
        single = (prompt_b, target_b, feedback_b)
    return [single] if as_list else single


def rebuild_spmd_step_pair(
    build_spmd_fn: Callable[..., Any],
    *,
    config: Any,
    buffers: Any,
    mesh: Any,
    params: Any,
    opt_state: Any,
    phase2_param_masks: Optional[Dict[str, float]],
    param_masks: Optional[Dict[str, float]],
    **shared_kwargs: Any,
) -> Tuple[Any, Any]:
    """Builds the (anneal, frozen) SPMD train-step pair sharing identical optimizer/SCMER flags."""
    step_anneal = build_spmd_fn(
        config,
        buffers,
        mesh,
        params,
        opt_state,
        param_masks=phase2_param_masks,
        **shared_kwargs,
    )
    step_frozen = (
        build_spmd_fn(
            config,
            buffers,
            mesh,
            params,
            opt_state,
            param_masks=param_masks,
            **shared_kwargs,
        )
        if param_masks is not None
        else step_anneal
    )
    return step_anneal, step_frozen


def rebuild_single_device_step_pair(
    build_train_fn: Callable[..., Any],
    build_engine_fn: Optional[Callable[..., Tuple[Any, Any]]],
    *,
    compute_grad_step: Any,
    config: Any,
    buffers: Any,
    phase2_param_masks: Optional[Dict[str, float]],
    param_masks: Optional[Dict[str, float]],
    grad_accum: int,
    **shared_kwargs: Any,
) -> Tuple[Any, Any, Any, Any, Any]:
    """Rebuilds single-device fused train steps and optional split grad/apply engines after OOM."""
    apply_opt_anneal = None
    apply_opt_frozen = None
    new_compute_grad = compute_grad_step
    if compute_grad_step is not None and build_engine_fn is not None:
        new_compute_grad, apply_opt_anneal = build_engine_fn(
            config,
            buffers,
            param_masks=phase2_param_masks,
            **shared_kwargs,
        )
        _, apply_opt_frozen = (
            build_engine_fn(
                config,
                buffers,
                param_masks=param_masks,
                **shared_kwargs,
            )
            if param_masks is not None
            else (None, apply_opt_anneal)
        )
    train_anneal = build_train_fn(
        config,
        buffers,
        param_masks=phase2_param_masks,
        grad_accum=grad_accum,
        **shared_kwargs,
    )
    train_frozen = (
        build_train_fn(
            config,
            buffers,
            param_masks=param_masks,
            grad_accum=grad_accum,
            **shared_kwargs,
        )
        if param_masks is not None
        else train_anneal
    )
    return train_anneal, train_frozen, new_compute_grad, apply_opt_anneal, apply_opt_frozen
