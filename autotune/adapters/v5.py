"""
CerebroSpheroid V5 Architecture Adapter for Auto-Tuning.
=======================================================

Encapsulates all CerebroSpheroid V5 specific model creation, parameter
initialization, AOT XLA step compilation, and execution profiling.
Optimized with template caching, fast array generation, and zero-overhead execution.
"""

from __future__ import annotations

import gc
import math
import time
from typing import Any, Dict, Optional, Tuple

from ..hardware import get_hardware_info, resolve_jax_compute_dtype
from ..scoring import calculate_loss_reduction_velocity
from ..memory import estimate_v5_param_count, estimate_v5_peak_hbm, resolve_shell_splits

# Module-level template cache: avoids re-initializing identical random weight matrices
_V5_PARAM_TEMPLATE_CACHE: Dict[Tuple[Any, ...], Tuple[Any, Any, Any]] = {}
_V5_TRAIN_STEP_CACHE: Dict[Tuple[Any, ...], Any] = {}


def clear_v5_adapter_cache() -> None:
    """Clears cached parameter templates and step functions."""
    _V5_PARAM_TEMPLATE_CACHE.clear()
    _V5_TRAIN_STEP_CACHE.clear()


def _resolve_v5_split_strategy(
    split_by: str,
    *,
    is_tpu: bool,
    is_gpu: bool,
    num_devices: int,
    total_gb: float,
    config: Any,
    dtype_str: str,
    mp_size: int = 1,
    opt_memory_mode: str = "compact",
) -> str:
    """Resolves 'auto' split strategy across multi-TPU and multi-GPU ('dp' vs FSDP 'shells')."""
    raw_split = str(split_by or "auto").lower()
    if raw_split != "auto":
        return raw_split
    if num_devices <= 1:
        return "none"
    if is_tpu or is_gpu:
        try:
            from src.jax.sharding import should_auto_use_replicated_dp
            engram_params = 0
            if bool(getattr(config, "use_engram", False)):
                try:
                    from src.v5_config import resolve_engram_layout
                    engram_params = int(resolve_engram_layout(config)["total_params"])
                except Exception:
                    engram_params = 1
            if should_auto_use_replicated_dp(
                total_params=estimate_v5_param_count(config),
                num_devices=num_devices,
                device_hbm_gb=total_gb,
                backend=("tpu" if is_tpu else "gpu"),
                dtype_str=dtype_str,
                mp_size=mp_size,
                engram_params=engram_params,
                opt_memory_mode=opt_memory_mode,
            ):
                return "dp"
        except Exception:
            pass
        return "shells"
    return "none"


def benchmark_v5_model(
    preset: str = "v5_small",
    batch_size: int = 32,
    remat: bool = False,
    seq_len: int = 512,
    num_steps: int = 2,
    dtype: str = "auto",
    prompt_len: int = 256,
    model_config: Optional[Any] = None,
    config_overrides: Optional[Dict[str, Any]] = None,
    worst_case_seq_len: Optional[int] = None,
    num_devices: int = 1,
    split_by: str = "auto",
    mp_size: int = 1,
    opt_memory_mode: str = "compact",
    **kwargs: Any,
) -> Dict[str, Any]:
    """
    Benchmarks a single training configuration and returns step latency, steps/s,
    token throughput, loss reduction velocity, and memory metrics. Gracefully catches OOM.
    Enforces the worst-case envelope across distributed devices and elastic bucket sizes.
    """
    import jax
    import jax.numpy as jnp

    # Lazy import to prevent coupling the root library with v5 code
    from src.jax.v5_model import ModelConfigV5, PRESETS_V5, init_params_v5
    from src.jax.spheroid_optimizer import init_spheroid_opt_state, build_train_step_spheroid

    hw = get_hardware_info()
    is_tpu = hw["is_tpu"]
    is_gpu = hw["is_gpu"]
    total_mem_bytes = hw["total_memory_bytes"]
    total_gb = float(hw.get("total_gb") or ((total_mem_bytes / (1024**3)) if total_mem_bytes else 16.0))

    target_dtype, _ = resolve_jax_compute_dtype(dtype)
    dtype_str = str(target_dtype).replace("jax.numpy.", "")

    if model_config is not None:
        config = model_config
    else:
        cfg_dict = dict(PRESETS_V5.get(preset, PRESETS_V5.get("v5_small", {})))
        if config_overrides:
            cfg_dict.update(config_overrides)
        config = ModelConfigV5(**cfg_dict)

    params = buffers = opt_state = train_step_fn = None
    init_loss_val: Optional[float] = None
    final_loss_val: Optional[float] = None
    dummy_prompts = dummy_targets = prompt_b = target_b = None
    keep_cached_buffers = False

    eff_opt_mode = str(opt_memory_mode or "compact").strip().lower()
    eff_split_by = _resolve_v5_split_strategy(
        split_by,
        is_tpu=is_tpu,
        is_gpu=is_gpu,
        num_devices=num_devices,
        total_gb=total_gb,
        config=config,
        dtype_str=dtype_str,
        mp_size=mp_size,
        opt_memory_mode=eff_opt_mode,
    )
    num_shells_cfg = int(getattr(config, "num_shells", 16))
    shell_splits = resolve_shell_splits(num_shells_cfg, num_devices, eff_split_by)
    mem_label = "HBM" if is_tpu else ("VRAM" if is_gpu else "RAM")

    try:
        avail_devices = jax.devices()
        use_spmd = (
            num_devices > 1
            and eff_split_by in ("shells", "dp")
            and len(avail_devices) >= num_devices
        )
        replicated_params = (eff_split_by == "dp")
        replicated_opt = False
        if replicated_params and use_spmd:
            try:
                from src.jax.sharding import should_auto_use_replicated_opt
                engram_cnt = 0
                if bool(getattr(config, "use_engram", False)):
                    try:
                        from src.v5_config import resolve_engram_layout
                        engram_cnt = int(resolve_engram_layout(config)["total_params"])
                    except Exception:
                        engram_cnt = 1
                replicated_opt = should_auto_use_replicated_opt(
                    total_params=estimate_v5_param_count(config),
                    num_devices=num_devices,
                    device_hbm_gb=total_gb,
                    backend=("tpu" if is_tpu else "gpu"),
                    dtype_str=dtype_str,
                    mp_size=mp_size,
                    engram_params=engram_cnt,
                    opt_memory_mode=eff_opt_mode,
                )
            except Exception:
                replicated_opt = False
        mesh = None
        fsdp_size = 1

        cfg_sig = (
            tuple(sorted((k, str(v)) for k, v in config.__dict__.items()))
            if hasattr(config, "__dict__")
            else str(config)
        )
        cache_key = (
            preset,
            dtype_str,
            cfg_sig,
            eff_split_by,
            num_devices if use_spmd else 1,
            mp_size if use_spmd else 1,
            eff_opt_mode,
            replicated_opt,
        )

        # 0. Pre-Allocation Theoretical OOM Guard: prune guaranteed OOM candidates in 0ms
        # BEFORE allocating gigabytes of weights & optimizer states on GPU/TPU.
        if cache_key not in _V5_PARAM_TEMPLATE_CACHE and total_mem_bytes and total_mem_bytes > 0:
            pre_mem = estimate_v5_peak_hbm(
                config=config,
                params=None,
                batch_size=batch_size,
                prompt_len=prompt_len,
                seq_len=seq_len,
                remat=remat,
                dtype=target_dtype,
                total_memory_bytes=total_mem_bytes,
                num_devices=num_devices,
                worst_case_seq_len=worst_case_seq_len,
                split_by=eff_split_by,
                shell_splits=shell_splits,
                opt_memory_mode=eff_opt_mode,
                replicated_opt=replicated_opt,
            )
            if pre_mem.predicted_oom:
                return {
                    "preset": preset,
                    "batch_size": batch_size,
                    "remat": remat,
                    "seq_len": seq_len,
                    "prompt_len": prompt_len,
                    "dtype": dtype_str,
                    "split_by": eff_split_by,
                    "shell_splits": shell_splits,
                    "compile_time": 0.0,
                    "step_ms": None,
                    "steps_per_sec": 0.0,
                    "tok_per_sec": 0.0,
                    "memory_gb": pre_mem.peak_hbm_gb,
                    "memory_utilization_pct": pre_mem.hbm_utilization_pct,
                    "memory_type": mem_label,
                    "vram_gb": pre_mem.peak_hbm_gb,
                    "vram_utilization_pct": pre_mem.hbm_utilization_pct,
                    "initial_loss": None,
                    "final_loss": None,
                    "delta_loss": 0.0,
                    "loss_reduction_per_sec": 0.0,
                    "status": f"OOM (Theoretical Peak {pre_mem.peak_hbm_gb:.1f}GB exceeds {total_mem_bytes / (1024**3):.1f}GB {mem_label})",
                }

        # 1. Parameter & Step Function Retrieval / Initialization (with warm template caching)
        if cache_key in _V5_PARAM_TEMPLATE_CACHE:
            params, buffers, opt_state = _V5_PARAM_TEMPLATE_CACHE[cache_key]
            if use_spmd:
                from src.jax.sharding import create_v5_mesh, get_mesh_axis_sizes
                mesh = create_v5_mesh(devices=avail_devices[:num_devices], mp_size=(1 if replicated_params else mp_size), config=config)
                fsdp_size, _ = get_mesh_axis_sizes(mesh)
        else:
            key = jax.random.PRNGKey(42)
            key, init_key = jax.random.split(key)
            if use_spmd:
                from src.jax.sharding import (
                    create_v5_mesh,
                    get_mesh_axis_sizes,
                    init_sharded_params_and_opt_state,
                )
                mesh = create_v5_mesh(devices=avail_devices[:num_devices], mp_size=(1 if replicated_params else mp_size), config=config)
                fsdp_size, _ = get_mesh_axis_sizes(mesh)
                params, buffers, opt_state = init_sharded_params_and_opt_state(
                    lambda k: init_params_v5(k, config),
                    lambda p: init_spheroid_opt_state(p, memory_mode=eff_opt_mode),
                    init_key,
                    mesh,
                    target_dtype=target_dtype,
                    replicated_params=replicated_params,
                    replicated_opt=replicated_opt,
                )
            else:
                params, buffers = init_params_v5(init_key, config)
                if target_dtype != jnp.float32:
                    params = {
                        k: v.astype(target_dtype) if jnp.issubdtype(v.dtype, jnp.floating) else v
                        for k, v in params.items()
                    }
                opt_state = init_spheroid_opt_state(params, memory_mode=eff_opt_mode)
            _V5_PARAM_TEMPLATE_CACHE[cache_key] = (params, buffers, opt_state)

        step_fn_key = (
            preset,
            remat,
            dtype_str,
            cfg_sig,
            eff_split_by,
            num_devices if use_spmd else 1,
            mp_size if use_spmd else 1,
            eff_opt_mode,
            replicated_opt,
        )
        if step_fn_key in _V5_TRAIN_STEP_CACHE:
            train_step_fn = _V5_TRAIN_STEP_CACHE[step_fn_key]
        else:
            if use_spmd and mesh is not None:
                from src.jax.spheroid_optimizer import build_spmd_train_step_spheroid
                train_step_fn = build_spmd_train_step_spheroid(
                    config=config,
                    buffers=buffers,
                    mesh=mesh,
                    sample_params=params,
                    sample_opt_state=opt_state,
                    pad_id=0,
                    weight_decay=1e-4,
                    remat=remat,
                    donate=True,
                    replicated_params=replicated_params,
                    replicated_opt=replicated_opt,
                )
            else:
                train_step_fn = build_train_step_spheroid(
                    config=config,
                    buffers=buffers,
                    pad_id=0,
                    weight_decay=1e-4,
                    remat=remat,
                    donate=True,
                )
            _V5_TRAIN_STEP_CACHE[step_fn_key] = train_step_fn

        # 2. Exact Theoretical HBM/VRAM Memory Calculation using actual tensor shapes
        theo_mem = estimate_v5_peak_hbm(
            config=config,
            params=params,
            batch_size=batch_size,
            prompt_len=prompt_len,
            seq_len=seq_len,
            remat=remat,
            dtype=target_dtype,
            total_memory_bytes=total_mem_bytes,
            num_devices=num_devices,
            worst_case_seq_len=worst_case_seq_len,
            split_by=eff_split_by,
            shell_splits=shell_splits,
            opt_memory_mode=eff_opt_mode,
            replicated_opt=replicated_opt,
        )

        # Instant OOM Prediction: if mathematically guaranteed to exceed memory, prune in 0ms!
        if theo_mem.predicted_oom and total_mem_bytes and total_mem_bytes > 0:
            keep_cached_buffers = (cache_key in _V5_PARAM_TEMPLATE_CACHE)
            return {
                "preset": preset,
                "batch_size": batch_size,
                "remat": remat,
                "seq_len": seq_len,
                "prompt_len": prompt_len,
                "dtype": dtype_str,
                "split_by": eff_split_by,
                "shell_splits": shell_splits,
                "compile_time": 0.0,
                "step_ms": None,
                "steps_per_sec": 0.0,
                "tok_per_sec": 0.0,
                "memory_gb": theo_mem.peak_hbm_gb,
                "memory_utilization_pct": theo_mem.hbm_utilization_pct,
                "memory_type": mem_label,
                "vram_gb": theo_mem.peak_hbm_gb,
                "vram_utilization_pct": theo_mem.hbm_utilization_pct,
                "initial_loss": None,
                "final_loss": None,
                "delta_loss": 0.0,
                "loss_reduction_per_sec": 0.0,
                "status": f"OOM (Theoretical Peak {theo_mem.peak_hbm_gb:.1f}GB exceeds {total_mem_bytes / (1024**3):.1f}GB {mem_label})",
            }

        # 3. Ahead-Of-Time XLA Compilation & Warmup.
        # Both SPMD and single-device train_step_fn use donate=True; always release the template
        # cache reference before calling train_step_fn so donated buffers are freed in-place
        # without pinning duplicate weights+opt (live returned buffers are re-cached below).
        _V5_PARAM_TEMPLATE_CACHE.pop(cache_key, None)

        key = jax.random.PRNGKey(101)
        key, prompt_key, target_key = jax.random.split(key, 3)
        global_batch = batch_size * fsdp_size if use_spmd else batch_size
        bench_seq = max(seq_len, int(worst_case_seq_len)) if worst_case_seq_len else seq_len
        dummy_prompts = jax.random.randint(prompt_key, (global_batch, prompt_len), 0, config.vocab_size)
        dummy_targets = jax.random.randint(target_key, (global_batch, bench_seq), 0, config.vocab_size)
        if use_spmd and mesh is not None:
            from src.jax.sharding import get_batch_sharding
            b_shard = get_batch_sharding(mesh, ndim=2)
            dummy_prompts = jax.device_put(dummy_prompts, b_shard)
            dummy_targets = jax.device_put(dummy_targets, b_shard)

        t0_compile = time.time()
        params, opt_state, init_loss = train_step_fn(params, opt_state, dummy_prompts, dummy_targets, 5e-4)
        jax.block_until_ready(init_loss)
        compile_time = time.time() - t0_compile
        init_loss_val = float(init_loss)

        # 4. High-Speed Timed Benchmark Steps (zero host-allocation latency)
        prompt_b, target_b = dummy_prompts, dummy_targets
        jax.block_until_ready(target_b)

        # Training throughput is measured in target/loss-bearing tokens.
        tokens_per_step = global_batch * bench_seq
        step_times = []
        last_loss = init_loss
        steps_to_run = max(1, int(num_steps))

        for _ in range(steps_to_run):
            t0_step = time.time()
            params, opt_state, loss = train_step_fn(params, opt_state, prompt_b, target_b, 5e-4)
            jax.block_until_ready(loss)
            step_times.append(time.time() - t0_step)
            last_loss = loss

        # Re-cache live buffers for subsequent probes when utilization has comfortable headroom
        if theo_mem.hbm_utilization_pct < 70.0:
            _V5_PARAM_TEMPLATE_CACHE[cache_key] = (params, buffers, opt_state)
            keep_cached_buffers = True

        final_loss_val = float(last_loss)
        if not math.isfinite(init_loss_val) or not math.isfinite(final_loss_val):
            raise FloatingPointError(
                f"Non-finite benchmark loss (initial={init_loss_val}, final={final_loss_val})"
            )
        avg_step_sec = sum(step_times) / max(len(step_times), 1)
        steps_per_sec = 1.0 / max(avg_step_sec, 1e-6)
        tok_per_sec = tokens_per_step * steps_per_sec

        # Total executed steps = 1 warmup step (init_loss) + steps_to_run timed steps (final_loss)
        total_executed_steps = steps_to_run + 1
        delta_loss = max(0.0, (init_loss_val - final_loss_val) if init_loss_val is not None else 0.0)
        loss_red_sec = calculate_loss_reduction_velocity(
            initial_loss=init_loss_val,
            final_loss=final_loss_val,
            num_steps=total_executed_steps,
            steps_per_sec=steps_per_sec,
            batch_size=batch_size,
            tok_per_sec=tok_per_sec,
        )

        # 5. Memory Profiling: combine theoretical peak with live peak device memory_stats
        vram_gb = theo_mem.peak_hbm_gb
        vram_utilization_pct = theo_mem.hbm_utilization_pct

        dev = jax.devices()[0] if jax.devices() else None
        if dev and hasattr(dev, "memory_stats"):
            try:
                stats = dev.memory_stats()
                if stats:
                    live_bytes = stats.get("peak_bytes_in_use") or stats.get("bytes_in_use") or 0
                    if live_bytes > theo_mem.peak_hbm_bytes:
                        vram_gb = live_bytes / (1024**3)
                        limit = stats.get("bytes_limit", total_mem_bytes)
                        if limit and limit > 0:
                            vram_utilization_pct = min(100.0, (live_bytes / limit) * 100.0)
            except Exception:
                pass

        return {
            "preset": preset,
            "batch_size": batch_size,
            "remat": remat,
            "seq_len": seq_len,
            "bench_seq_len": bench_seq,
            "prompt_len": prompt_len,
            "dtype": dtype_str,
            "split_by": eff_split_by,
            "shell_splits": shell_splits,
            "compile_time": compile_time,
            "step_ms": avg_step_sec * 1000.0,
            "steps_per_sec": steps_per_sec,
            "tok_per_sec": tok_per_sec,
            "memory_gb": vram_gb,
            "memory_utilization_pct": vram_utilization_pct,
            "memory_type": mem_label,
            "vram_gb": vram_gb,
            "vram_utilization_pct": vram_utilization_pct,
            "initial_loss": init_loss_val,
            "final_loss": final_loss_val,
            "delta_loss": delta_loss,
            "loss_reduction_per_sec": loss_red_sec,
            "num_steps": total_executed_steps,
            "benchmark_steps": steps_to_run,
            "tokens_per_step": tokens_per_step,
            "status": "PASS",
        }

    except Exception as e:
        err_msg = str(e)
        if "RESOURCE_EXHAUSTED" in err_msg or "HbmOom" in err_msg or "out of memory" in err_msg.lower():
            status_desc = "OOM (Memory Exceeded)"
            keep_cached_buffers = False
            try:
                import jax
                clear_v5_adapter_cache()
                jax.clear_caches()
            except Exception:
                pass
        else:
            status_desc = f"FAIL ({type(e).__name__}: {err_msg[:40]})"

        return {
            "preset": preset,
            "batch_size": batch_size,
            "remat": remat,
            "seq_len": seq_len,
            "prompt_len": prompt_len,
            "dtype": dtype_str,
            "split_by": eff_split_by,
            "shell_splits": shell_splits,
            "compile_time": None,
            "step_ms": None,
            "steps_per_sec": 0.0,
            "tok_per_sec": 0.0,
            "memory_gb": 0.0,
            "memory_utilization_pct": 0.0,
            "memory_type": mem_label,
            "vram_gb": 0.0,
            "vram_utilization_pct": 0.0,
            "initial_loss": None,
            "final_loss": None,
            "delta_loss": 0.0,
            "loss_reduction_per_sec": 0.0,
            "status": status_desc,
        }
    finally:
        dummy_prompts = None
        dummy_targets = None
        prompt_b = None
        target_b = None
        if not keep_cached_buffers:
            params = None
            buffers = None
            opt_state = None
            train_step_fn = None
        gc.collect()
