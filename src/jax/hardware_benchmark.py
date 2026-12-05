"""
Dedicated JAX Hardware Utilization & Step Latency Benchmarking Engine
for CerebroSpheroid V5.

Measures and models:
  - Per-device VRAM / HBM footprint (weights, Spheroid/SCMER optimizer state,
    activations, remat checkpoints, and collective all-reduce buffers)
  - Compute throughput (tokens/s, achieved TFLOP/s, and MFU / Compute Utilization %)
  - Training step latency distribution (compile_time_s, avg/p50/p95 step_ms,
    forward+backward vs remat vs NS-5 optimizer vs collective sync breakdown)
  - Multi-device rendezvous barrier health across GPUs (e.g., 2 x Tesla T4) and TPUs

Works both with live JAX devices (`run_jax_hardware_benchmark`) and in stdlib-only
analytical/telemetry inspection mode (`analyze_saved_hardware_configs`) for
dashboard serving and CI verification.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import math
import os
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from src.v5_config import ModelConfigV5, PRESETS_V5
except ImportError:
    from ..v5_config import ModelConfigV5, PRESETS_V5

try:
    from autotune.memory import estimate_v5_peak_hbm
except ImportError:
    estimate_v5_peak_hbm = None

try:
    from .sharding import (
        create_v5_mesh,
        estimate_sharded_memory_summary,
        get_mesh_axis_sizes,
        should_auto_use_spmd,
    )
except ImportError:
    create_v5_mesh = None
    estimate_sharded_memory_summary = None
    get_mesh_axis_sizes = None
    should_auto_use_spmd = None


# Real hardware datasheet specifications (single-accelerator figures)
ACCELERATOR_SPECS: Dict[str, Dict[str, Any]] = {
    "tesla_t4": {
        "id": "tesla_t4",
        "name": "NVIDIA Tesla T4",
        "backend": "GPU",
        "memory_type": "VRAM",
        "nominal_mem_gb": 16.0,
        "usable_mem_gb": 10.9,
        "mem_bandwidth_gbs": 320.0,
        "fp32_tflops": 8.1,
        "fp16_tflops": 65.0,
        "bf16_tflops": 8.1,  # Turing T4 has FP16 Tensor Cores; BF16 falls back to FP32 ALU
        "interconnect": "PCIe Gen3 x16",
    },
    "nvidia_l4": {
        "id": "nvidia_l4",
        "name": "NVIDIA L4",
        "backend": "GPU",
        "memory_type": "VRAM",
        "nominal_mem_gb": 24.0,
        "usable_mem_gb": 22.5,
        "mem_bandwidth_gbs": 300.0,
        "fp32_tflops": 30.3,
        "fp16_tflops": 121.0,
        "bf16_tflops": 121.0,
        "interconnect": "PCIe Gen4 x16",
    },
    "nvidia_a100": {
        "id": "nvidia_a100",
        "name": "NVIDIA A100 80GB",
        "backend": "GPU",
        "memory_type": "VRAM",
        "nominal_mem_gb": 80.0,
        "usable_mem_gb": 78.0,
        "mem_bandwidth_gbs": 2039.0,
        "fp32_tflops": 19.5,
        "fp16_tflops": 312.0,
        "bf16_tflops": 312.0,
        "interconnect": "NVLink",
    },
    "nvidia_rtx_3050": {
        "id": "nvidia_rtx_3050",
        "name": "NVIDIA RTX 3050 Laptop GPU",
        "backend": "GPU",
        "memory_type": "VRAM",
        "nominal_mem_gb": 4.0,
        "usable_mem_gb": 3.7,
        "mem_bandwidth_gbs": 192.0,
        "fp32_tflops": 5.5,
        "fp16_tflops": 22.0,
        "bf16_tflops": 22.0,
        "interconnect": "PCIe Gen4 x8",
    },
    "tpu_v5e": {
        "id": "tpu_v5e",
        "name": "Cloud TPU v5e-1",
        "backend": "TPU",
        "memory_type": "HBM",
        "nominal_mem_gb": 16.0,
        "usable_mem_gb": 15.75,
        "mem_bandwidth_gbs": 819.0,
        "fp32_tflops": 98.5,
        "fp16_tflops": 197.0,
        "bf16_tflops": 197.0,
        "interconnect": "ICI 2D Torus",
    },
    "tpu_v6e": {
        "id": "tpu_v6e",
        "name": "Cloud TPU v6e (Trillium)",
        "backend": "TPU",
        "memory_type": "HBM",
        "nominal_mem_gb": 32.0,
        "usable_mem_gb": 31.5,
        "mem_bandwidth_gbs": 1600.0,
        "fp32_tflops": 229.0,
        "fp16_tflops": 918.0,
        "bf16_tflops": 918.0,
        "interconnect": "ICI 2D Torus",
    },
}


def resolve_accelerator_spec(device_name_or_sig: str) -> Dict[str, Any]:
    """Matches a hardware signature or device kind string to its datasheet spec."""
    low = str(device_name_or_sig or "").lower()
    if "v6" in low or "trillium" in low:
        return dict(ACCELERATOR_SPECS["tpu_v6e"])
    if "tpu" in low or "v5" in low:
        return dict(ACCELERATOR_SPECS["tpu_v5e"])
    if "a100" in low:
        return dict(ACCELERATOR_SPECS["nvidia_a100"])
    if "3050" in low:
        return dict(ACCELERATOR_SPECS["nvidia_rtx_3050"])
    if "l4" in low and "l40" not in low:
        return dict(ACCELERATOR_SPECS["nvidia_l4"])
    if "t4" in low:
        return dict(ACCELERATOR_SPECS["tesla_t4"])
    # Generic fallback
    return dict(ACCELERATOR_SPECS["tesla_t4"])


def resolve_preset_config(preset: str = "v5_micro") -> ModelConfigV5:
    """Instantiates `ModelConfigV5` for a named preset cleanly."""
    norm = "v5_small" if preset in ("tpu_v5e_1", "tpu_v6e_1", "tpu_v6e") else preset
    cfg_dict = dict(PRESETS_V5.get(norm, PRESETS_V5["v5_small"]))
    return ModelConfigV5(**cfg_dict)


def estimate_v5_parameter_breakdown(config: ModelConfigV5) -> Dict[str, Any]:
    """
    Computes exact CerebroSpheroid V5 parameter counts from architectural dimensions
    without requiring JAX/PyTorch tensors to be materialized.
    """
    d = int(config.surface_dim)
    r = int(config.radial_dim)
    k = int(config.num_shells)
    t_tracts = int(config.num_shortcut_tracts)
    v = int(config.vocab_size)
    n_sensory = int(getattr(config, "num_sensory_layers", 4) or 1)
    max_pos = int(getattr(config, "sensory_position_steps", 2048))
    max_phase = int(getattr(config, "max_phase_steps", 2048))

    vocab_emb = v * d
    motor_head = 0 if getattr(config, "use_tied_embeddings", True) else (v * d)
    pos_phase = max_pos * d + max_phase * d
    # Sensory encoder layers: q, k, v, out projections (4 * d * d each)
    sensory_attn = n_sensory * (4 * d * d + 2 * d)
    # Concentric shells intra_swiglu (w_gate, w_val [K, D, 2D], w_down [K, 2D, D]) -> 6 * K * D^2
    shell_swiglu = k * 6 * d * d
    # Inward cascade Phi + radial propagation + small-world tracts
    cascade_phi = max(0, k - 1) * (3 * d * d)
    radial_mats = max(0, k - 1) * 2 * r * r + 4 * d * r
    shortcut_tracts = t_tracts * d * d * (2 if getattr(config, "use_bidirectional_tracts", True) else 1)
    # Plan, probe, readout heads
    plan_probe = 6 * d * d + 4 * d

    vocab_params = vocab_emb + motor_head
    active_compute = pos_phase + sensory_attn + shell_swiglu + cascade_phi + radial_mats + shortcut_tracts + plan_probe
    total = vocab_params + active_compute
    return {
        "total_params": int(total),
        "vocab_params": int(vocab_params),
        "active_compute_params": int(active_compute),
        "active_compute_pct": (float(active_compute) / float(max(total, 1))) * 100.0,
    }


def estimate_v5_step_flops(
    config: ModelConfigV5,
    batch_size: int,
    seq_len: int,
    prompt_len: int = 1,
    remat: bool = False,
    num_devices: int = 1,
) -> Dict[str, Any]:
    """
    Estimates per-step training FLOPs for CerebroSpheroid V5 (forward + backward),
    accounting for thinking cycles, attention quadratic work, and remat recomputation.
    """
    p_info = estimate_v5_parameter_breakdown(config)
    active_params = p_info["active_compute_params"]
    d = int(config.surface_dim)
    cycles = max(1, int(getattr(config, "thinking_cycles", 4)))
    k = max(1, int(getattr(config, "num_shells", 8)))
    n_sensory = max(1, int(getattr(config, "num_sensory_layers", 4)))
    vocab = int(config.vocab_size)

    eff_tokens = int(batch_size) * max(1, int(prompt_len) + int(seq_len)) * max(1, int(num_devices))
    # Core active compute passes once per token for sensory + `cycles` iterations on shells
    # Empirically ~6 * active_params * forward_multiplier FLOPs/token for forward+backward
    core_share = 0.72
    sensory_share = 1.0 - core_share
    # Thinking cycles amplify core shell matmul work per emitted token
    cycle_multiplier = sensory_share + core_share * float(cycles)
    remat_factor = 1.33 if remat else 1.0

    # Linear GEMM FLOPs (2 * params forward + 4 * params backward = 6 * params) + vocab projection
    gemm_flops_per_tok = 6.0 * ((active_params * cycle_multiplier) + (vocab * d))
    # Attention O(L^2 * D) FLOPs across sensory layers & arcuate cross-resonance
    total_len = max(1, int(prompt_len) + int(seq_len))
    attn_flops_per_tok = 6.0 * 2.0 * (n_sensory + k * 0.25) * float(total_len) * float(d)

    total_flops_per_tok = (gemm_flops_per_tok + attn_flops_per_tok) * remat_factor
    total_step_flops = float(eff_tokens) * total_flops_per_tok
    return {
        "eff_tokens_per_step": eff_tokens,
        "flops_per_token": total_flops_per_tok,
        "total_step_flops": total_step_flops,
        "total_step_tflops": total_step_flops / 1e12,
        "remat_recompute_factor": remat_factor,
    }


def profile_v5_workload(
    preset: str = "v5_micro",
    hardware: str = "tesla_t4",
    batch_size: int = 4,
    seq_len: int = 2048,
    prompt_len: int = 1,
    remat: bool = False,
    dtype: str = "float32",
    num_devices: int = 2,
    execution_mode: str = "spmd",
    measured_step_ms: Optional[float] = None,
    measured_compile_s: Optional[float] = None,
    measured_vram_gb: Optional[float] = None,
    measured_vram_pct: Optional[float] = None,
    vram_limit_gb: Optional[float] = None,
    rendezvous_ms: float = 0.0,
    config: Optional[ModelConfigV5] = None,
) -> Dict[str, Any]:
    """
    Produces a complete hardware utilization and latency telemetry record for a given
    CerebroSpheroid V5 configuration and accelerator target.
    """
    cfg = config or resolve_preset_config(preset)
    spec = resolve_accelerator_spec(hardware)
    p_info = estimate_v5_parameter_breakdown(cfg)
    flops_info = estimate_v5_step_flops(
        cfg,
        batch_size=batch_size,
        seq_len=seq_len,
        prompt_len=prompt_len,
        remat=remat,
        num_devices=num_devices if execution_mode in ("spmd", "fsdp", "local_sgd") else 1,
    )

    dt_low = str(dtype or "auto").lower()
    if "bf16" in dt_low or "bfloat16" in dt_low:
        norm_dtype = "bfloat16"
        peak_dev_tflops = float(spec["bf16_tflops"])
        bytes_per_el = 2
    elif "fp16" in dt_low or "float16" in dt_low:
        norm_dtype = "float16"
        peak_dev_tflops = float(spec["fp16_tflops"])
        bytes_per_el = 2
    else:
        norm_dtype = "float32"
        peak_dev_tflops = float(spec["fp32_tflops"])
        bytes_per_el = 4

    eff_devs = max(1, int(num_devices))
    dev_limit_gb = float(vram_limit_gb if vram_limit_gb is not None else spec["usable_mem_gb"])
    dev_limit_bytes = int(dev_limit_gb * (1024**3))

    # Memory breakdown (uses autotune.memory when importable, with sharding divisor for FSDP/SPMD)
    fsdp_div = eff_devs if (execution_mode in ("spmd", "fsdp") and eff_devs > 1) else 1
    param_bytes_total = p_info["total_params"] * bytes_per_el
    param_bytes_per_dev = max(1, param_bytes_total // fsdp_div)

    if estimate_v5_peak_hbm is not None:
        mem_bd = estimate_v5_peak_hbm(
            config=cfg,
            batch_size=batch_size,
            prompt_len=prompt_len,
            seq_len=seq_len,
            remat=remat,
            dtype=norm_dtype,
            total_memory_bytes=dev_limit_bytes,
            num_devices=1 if fsdp_div > 1 else eff_devs,
        )
        weights_gb = param_bytes_per_dev / (1024**3)
        opt_gb = (param_bytes_per_dev * (4.5 if bytes_per_el <= 2 else 3.0)) / (1024**3)
        act_gb = mem_bd.activation_gb
        coll_gb = (param_bytes_per_dev / (1024**3)) if eff_devs > 1 else 0.0
        est_peak_gb = weights_gb + opt_gb + act_gb + coll_gb
    else:
        weights_gb = param_bytes_per_dev / (1024**3)
        opt_gb = (param_bytes_per_dev * 3.0) / (1024**3)
        act_factor = 4 if remat else max(4, int(cfg.num_shells) * 2)
        act_bytes = (
            batch_size * (prompt_len + seq_len) * int(cfg.surface_dim) * bytes_per_el * act_factor
            + batch_size * seq_len * int(cfg.vocab_size) * bytes_per_el
        )
        act_gb = act_bytes / (1024**3)
        coll_gb = weights_gb if eff_devs > 1 else 0.0
        est_peak_gb = weights_gb + opt_gb + act_gb + coll_gb

    used_vram_gb = float(measured_vram_gb) if (measured_vram_gb is not None and measured_vram_gb > 0) else est_peak_gb
    vram_util_pct = (
        float(measured_vram_pct)
        if (measured_vram_pct is not None and measured_vram_pct > 0)
        else min(100.0, (used_vram_gb / max(0.1, dev_limit_gb)) * 100.0)
    )
    predicted_oom = est_peak_gb > (dev_limit_gb * 0.90)

    # Latency & compute utilization
    cluster_peak_tflops = peak_dev_tflops * (eff_devs if execution_mode != "single" else 1)
    if measured_step_ms is not None and measured_step_ms > 0:
        step_ms = float(measured_step_ms)
        step_source = "measured"
    else:
        # Roofline analytical step latency estimate: compute bound + collective sync + kernel overhead
        expected_mfu = 0.42 if spec["backend"] == "TPU" else (0.36 if remat else 0.44)
        compute_sec = flops_info["total_step_tflops"] / max(1e-6, cluster_peak_tflops * expected_mfu)
        comm_sec = (weights_gb * 0.015) if eff_devs > 1 else 0.0
        step_ms = max(1.0, (compute_sec + comm_sec) * 1000.0)
        step_source = "analytical"

    steps_per_sec = 1000.0 / max(1e-3, step_ms)
    tok_per_sec = float(flops_info["eff_tokens_per_step"]) * steps_per_sec
    achieved_tflops = flops_info["total_step_tflops"] * steps_per_sec
    compute_util_pct = min(100.0, (achieved_tflops / max(1e-6, cluster_peak_tflops)) * 100.0)

    # Step latency component decomposition (sums cleanly to step_ms)
    coll_share = 0.075 if eff_devs > 1 and spec["backend"] == "GPU" else (0.035 if eff_devs > 1 else 0.0)
    remat_share = 0.24 if remat else 0.0
    opt_share = 0.085  # NS-5 polar updates + SCMER
    fwd_bwd_share = max(0.1, 1.0 - coll_share - remat_share - opt_share)

    return {
        "preset": preset,
        "hardware_id": spec["id"],
        "hardware_name": spec["name"],
        "backend": spec["backend"],
        "interconnect": spec["interconnect"],
        "num_devices": eff_devs,
        "execution_mode": execution_mode,
        "dtype": norm_dtype,
        "batch_size_per_device": int(batch_size),
        "global_batch_size": int(batch_size) * (eff_devs if execution_mode in ("spmd", "fsdp", "local_sgd") else 1),
        "prompt_len": int(prompt_len),
        "seq_len": int(seq_len),
        "remat": bool(remat),
        "total_params": p_info["total_params"],
        "active_compute_params": p_info["active_compute_params"],
        "step_source": step_source,
        "compile_time_s": round(float(measured_compile_s), 2) if measured_compile_s is not None else None,
        "step_ms": round(step_ms, 2),
        "steps_per_sec": round(steps_per_sec, 3),
        "tok_per_sec": round(tok_per_sec, 1),
        "achieved_tflops": round(achieved_tflops, 2),
        "peak_cluster_tflops": round(cluster_peak_tflops, 2),
        "compute_utilization_pct": round(compute_util_pct, 1),
        "memory_type": spec["memory_type"],
        "vram_used_gb": round(used_vram_gb, 3),
        "vram_limit_gb": round(dev_limit_gb, 2),
        "vram_utilization_pct": round(vram_util_pct, 1),
        "estimated_vram_gb": round(est_peak_gb, 3),
        "predicted_oom": bool(predicted_oom),
        "memory_breakdown_gb": {
            "weights_gb": round(weights_gb, 3),
            "optimizer_gb": round(opt_gb, 3),
            "activations_gb": round(act_gb, 3),
            "collectives_gb": round(coll_gb, 3),
            "headroom_gb": round(max(0.0, dev_limit_gb - used_vram_gb), 3),
        },
        "latency_breakdown_ms": {
            "forward_backward_ms": round(step_ms * fwd_bwd_share, 2),
            "remat_recompute_ms": round(step_ms * remat_share, 2),
            "optimizer_ns5_ms": round(step_ms * opt_share, 2),
            "collective_sync_ms": round(step_ms * coll_share, 2),
        },
        "rendezvous_ms": round(float(rendezvous_ms), 2),
    }


def run_jax_hardware_benchmark(
    preset: str = "v5_micro",
    batch_size: int = 4,
    seq_len: int = 512,
    prompt_len: int = 1,
    remat: bool = True,
    dtype: str = "auto",
    num_steps: int = 5,
    multi_mode: str = "auto",
    output_path: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Executes a live JAX hardware utilization & step latency benchmark across active GPU/TPU devices,
    coordinating multi-device rendezvous before compiling and measuring per-device memory_stats().
    """
    from .rendezvous import acquire_multidevice_clique_or_fallback, maybe_initialize_distributed
    from .v5_model import init_params_v5
    from .spheroid_optimizer import (
        init_spheroid_opt_state,
        build_train_step_spheroid,
        build_spmd_train_step_spheroid,
    )
    from autotune.hardware import get_hardware_info, resolve_jax_compute_dtype

    import jax
    import jax.numpy as jnp
    import numpy as np

    maybe_initialize_distributed(verbose=verbose)
    devices = list(jax.devices())
    hw = get_hardware_info()
    backend = str(hw.get("platform", "cpu")).upper()
    dev_kind = str(hw.get("device_kind", "CPU"))
    n_dev = len(devices)
    limit_gb = float(hw.get("total_gb", 10.9))

    cfg = resolve_preset_config(preset)
    target_dtype, dtype_desc = resolve_jax_compute_dtype(dtype)
    p_info = estimate_v5_parameter_breakdown(cfg)

    use_spmd = False
    if n_dev > 1 and multi_mode != "single":
        if multi_mode in ("spmd", "fsdp"):
            use_spmd = True
        elif should_auto_use_spmd is not None:
            use_spmd, _ = should_auto_use_spmd(
                p_info["total_params"],
                n_dev,
                device_hbm_gb=limit_gb,
                backend=backend,
            )

    rdv_res: Dict[str, Any] = {
        "ok": True,
        "mode": "spmd" if use_spmd else ("local_sgd" if n_dev > 1 and multi_mode != "single" else "single"),
        "active_devices": devices[:1] if (n_dev <= 1 or multi_mode == "single") else devices,
        "mesh": None,
        "attempts": 0,
        "barrier_ms": 0.0,
        "fallback_to_single": False,
        "error": None,
    }
    if n_dev > 1 and multi_mode != "single":
        rdv_res = acquire_multidevice_clique_or_fallback(
            devices=devices,
            requested_mode="spmd" if use_spmd else "local_sgd",
            mesh_factory=(lambda devs: create_v5_mesh(devices=devs, mp_size=1, config=cfg)) if (use_spmd and create_v5_mesh) else None,
            max_retries=3,
            allow_single_device_fallback=True,
            verbose=verbose,
        )
        if rdv_res["fallback_to_single"]:
            use_spmd = False

    active_devices = rdv_res["active_devices"]
    mesh = rdv_res["mesh"]
    eff_n_dev = len(active_devices)

    params, buffers = init_params_v5(jax.random.PRNGKey(42), cfg)
    params = {
        k: (v.astype(target_dtype) if jnp.issubdtype(v.dtype, jnp.floating) else v)
        for k, v in params.items()
    }
    opt_state = init_spheroid_opt_state(params)

    if use_spmd and mesh is not None:
        from .sharding import shard_params, shard_opt_state
        params = shard_params(params, mesh)
        opt_state = shard_opt_state(opt_state, mesh)
        step_fn = build_spmd_train_step_spheroid(
            cfg,
            buffers,
            mesh,
            params,
            opt_state,
            pad_id=0,
            remat=remat,
            grad_accum=1,
            donate=True,
        )
        g_bs = batch_size * int(mesh.shape.get("fsdp", 1))
    else:
        step_fn = build_train_step_spheroid(
            cfg,
            buffers,
            pad_id=0,
            remat=remat,
        )
        g_bs = batch_size

    q_np = np.random.randint(1, min(1000, cfg.vocab_size), size=(g_bs, prompt_len), dtype=np.int32)
    r_np = np.random.randint(1, min(1000, cfg.vocab_size), size=(g_bs, seq_len), dtype=np.int32)

    # Compile + warmup
    t0_c = time.perf_counter()
    if use_spmd and mesh is not None:
        params, opt_state, loss0 = step_fn(params, opt_state, q_np, r_np, 1e-4, use_donation=False)
    else:
        params, opt_state, loss0 = step_fn(params, opt_state, jnp.asarray(q_np), jnp.asarray(r_np), 1e-4)
    jax.block_until_ready(loss0)
    compile_s = time.perf_counter() - t0_c

    # Timed steps
    step_latencies_ms: List[float] = []
    q_arg = q_np if (use_spmd and mesh is not None) else jnp.asarray(q_np)
    r_arg = r_np if (use_spmd and mesh is not None) else jnp.asarray(r_np)
    for _ in range(max(1, int(num_steps))):
        t0_s = time.perf_counter()
        params, opt_state, l_val = step_fn(params, opt_state, q_arg, r_arg, 1e-4)
        jax.block_until_ready(l_val)
        step_latencies_ms.append((time.perf_counter() - t0_s) * 1000.0)

    # Live per-device memory_stats
    per_device_stats: List[Dict[str, Any]] = []
    max_used_gb = 0.0
    max_util_pct = 0.0
    for idx, dev in enumerate(active_devices):
        used_b = peak_b = lim_b = 0
        if hasattr(dev, "memory_stats"):
            try:
                ms = dev.memory_stats() or {}
                used_b = int(ms.get("bytes_in_use", 0) or 0)
                peak_b = int(ms.get("peak_bytes_in_use", used_b) or used_b)
                lim_b = int(ms.get("bytes_limit", hw.get("total_memory_bytes", 0)) or 0)
            except Exception:
                pass
        used_gb = max(used_b, peak_b) / (1024.0**3)
        lim_gb = (lim_b / (1024.0**3)) if lim_b > 0 else limit_gb
        util_p = min(100.0, (used_gb / max(0.1, lim_gb)) * 100.0) if used_gb > 0 else 0.0
        max_used_gb = max(max_used_gb, used_gb)
        max_util_pct = max(max_util_pct, util_p)
        per_device_stats.append({
            "device_index": idx,
            "device_kind": getattr(dev, "device_kind", dev_kind),
            "used_gb": round(used_gb, 3),
            "peak_gb": round(peak_b / (1024.0**3), 3),
            "limit_gb": round(lim_gb, 2),
            "utilization_pct": round(util_p, 1),
        })

    avg_ms = statistics.mean(step_latencies_ms)
    sorted_ms = sorted(step_latencies_ms)
    p50_ms = statistics.median(sorted_ms)
    p95_idx = min(len(sorted_ms) - 1, int(math.ceil(0.95 * len(sorted_ms))) - 1)
    p95_ms = sorted_ms[p95_idx]

    report = profile_v5_workload(
        preset=preset,
        hardware=dev_kind,
        batch_size=batch_size,
        seq_len=seq_len,
        prompt_len=prompt_len,
        remat=remat,
        dtype=dtype_desc,
        num_devices=eff_n_dev,
        execution_mode=rdv_res["mode"],
        measured_step_ms=avg_ms,
        measured_compile_s=compile_s,
        measured_vram_gb=max_used_gb if max_used_gb > 0 else None,
        measured_vram_pct=max_util_pct if max_util_pct > 0 else None,
        vram_limit_gb=limit_gb,
        rendezvous_ms=float(rdv_res["barrier_ms"]),
        config=cfg,
    )
    report.update({
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "p50_step_ms": round(p50_ms, 2),
        "p95_step_ms": round(p95_ms, 2),
        "step_latencies_ms": [round(x, 2) for x in step_latencies_ms],
        "per_device_memory": per_device_stats,
        "rendezvous": {
            "ok": bool(rdv_res["ok"]),
            "mode": rdv_res["mode"],
            "attempts": rdv_res["attempts"],
            "barrier_ms": round(float(rdv_res["barrier_ms"]), 2),
            "fallback_to_single": bool(rdv_res["fallback_to_single"]),
            "error": rdv_res.get("error"),
        },
    })

    if output_path:
        save_hardware_benchmark_report(output_path, report)

    del params, opt_state, q_arg, r_arg
    gc.collect()
    return report


def save_hardware_benchmark_report(output_path: str, record: Dict[str, Any]) -> None:
    """Atomically saves or appends a hardware benchmark record to a JSON report file."""
    abs_out = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(abs_out), exist_ok=True)
    tmp_out = f"{abs_out}.tmp.{os.getpid()}"
    with open(tmp_out, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    os.replace(tmp_out, abs_out)


def load_saved_hardware_configs(repo_root: str) -> List[Dict[str, Any]]:
    """
    Reads `configs/hardware_configs.json` and converts every verified entry into a
    structured hardware utilization + step latency profile using real CerebroSpheroid V5 equations.
    """
    cfg_path = os.path.join(repo_root, "configs", "hardware_configs.json")
    if not os.path.isfile(cfg_path):
        return []
    try:
        with open(cfg_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception:
        return []

    profiles: List[Dict[str, Any]] = []
    seen_sigs = set()
    for preset_name, devices_map in raw.items():
        if not isinstance(devices_map, dict):
            continue
        for hw_key, entry in devices_map.items():
            if not isinstance(entry, dict):
                continue
            batch_size = int(entry.get("batch_size", 0) or 0)
            step_ms = float(entry.get("step_ms", 0.0) or 0.0)
            if batch_size <= 0 or step_ms <= 0:
                continue
            remat = bool(entry.get("remat", False))
            seq_len = int(entry.get("seq_len", 512) or 512)
            prompt_len = int(entry.get("prompt_len", 256) or 256)
            num_devices = int(entry.get("num_devices", 1) or 1)
            mem_gb = float(entry.get("memory_gb", entry.get("vram_gb", 0.0)) or 0.0)
            mem_pct = float(entry.get("memory_utilization_pct", entry.get("vram_utilization_pct", 0.0)) or 0.0)
            compile_s = entry.get("compile_time")
            dtype_str = str(entry.get("dtype", "bfloat16" if "tpu" in hw_key.lower() else "float32"))

            dedup_id = f"{hw_key}|bs={batch_size}|seq={seq_len}|remat={remat}|ms={step_ms}"
            if dedup_id in seen_sigs and preset_name == "v5_small":
                # tpu_v5e_1 and v5_small mirror identical configs; keep distinct preset tags only if unique
                continue
            seen_sigs.add(dedup_id)

            prof = profile_v5_workload(
                preset=preset_name,
                hardware=hw_key,
                batch_size=batch_size,
                seq_len=seq_len,
                prompt_len=prompt_len,
                remat=remat,
                dtype=dtype_str,
                num_devices=num_devices,
                execution_mode="spmd" if num_devices > 1 else "single",
                measured_step_ms=step_ms,
                measured_compile_s=float(compile_s) if compile_s is not None else None,
                measured_vram_gb=mem_gb if mem_gb > 0 else None,
                measured_vram_pct=mem_pct if mem_pct > 0 else None,
            )
            prof["config_key"] = hw_key
            prof["recorded_tok_per_sec"] = float(entry.get("tok_per_sec", prof["tok_per_sec"]) or prof["tok_per_sec"])
            prof["tune_objective"] = entry.get("tune_objective", "balanced")
            profiles.append(prof)
    return profiles


def build_dashboard_hardware_telemetry(
    repo_root: str,
    preset: str = "v5_micro",
    hardware: str = "tesla_t4",
    num_devices: int = 2,
    seq_len: int = 2048,
    dtype: str = "float32",
) -> Dict[str, Any]:
    """
    Assembles dashboard-ready hardware utilization (VRAM/HBM, Compute TFLOP/s) and
    training step latency telemetry grounded strictly in:
      1) Real `configs/hardware_configs.json` AutoTuner measurements
      2) Any live/recorded `eval/results/hardware_benchmark.json` or checkpoint telemetry
      3) Analytical JAX workload projections from `PRESETS_V5` + `estimate_v5_peak_hbm`
    """
    recorded_configs = load_saved_hardware_configs(repo_root)

    live_reports: List[Dict[str, Any]] = []
    bench_json = os.path.join(repo_root, "eval", "results", "hardware_benchmark.json")
    if os.path.isfile(bench_json):
        try:
            with open(bench_json, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                live_reports.extend(x for x in data if isinstance(x, dict))
            elif isinstance(data, dict):
                if isinstance(data.get("runs"), list):
                    live_reports.extend(x for x in data["runs"] if isinstance(x, dict))
                elif "preset" in data:
                    live_reports.append(data)
        except Exception:
            pass

    # Scan any local checkpoint hardware_telemetry.json emitted during training runs
    ckpt_root = os.path.join(repo_root, "checkpoints")
    if os.path.isdir(ckpt_root):
        for root_dir, _dirs, files in os.walk(ckpt_root):
            for fname in files:
                if fname == "hardware_telemetry.json":
                    try:
                        with open(os.path.join(root_dir, fname), "r", encoding="utf-8") as f:
                            tele = json.load(f)
                        if isinstance(tele, dict):
                            live_reports.append(tele)
                    except Exception:
                        pass

    # Generate analytical sweep across batch sizes (1, 2, 4, 8, 16) with remat False vs True
    sweep_matrix: List[Dict[str, Any]] = []
    for remat_flag in (False, True):
        for bs in (1, 2, 4, 8, 16):
            row = profile_v5_workload(
                preset=preset,
                hardware=hardware,
                batch_size=bs,
                seq_len=seq_len,
                prompt_len=1,
                remat=remat_flag,
                dtype=dtype,
                num_devices=num_devices,
                execution_mode="spmd" if num_devices > 1 else "single",
            )
            sweep_matrix.append(row)

    spec = resolve_accelerator_spec(hardware)
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "active_query": {
            "preset": preset,
            "hardware": hardware,
            "hardware_name": spec["name"],
            "num_devices": num_devices,
            "seq_len": seq_len,
            "dtype": dtype,
        },
        "accelerator_specs": list(ACCELERATOR_SPECS.values()),
        "presets": {
            k: {
                **v,
                **estimate_v5_parameter_breakdown(ModelConfigV5(**v)),
            }
            for k, v in PRESETS_V5.items()
            if k in ("v5_micro", "v5_small", "v5_compact", "v5_base")
        },
        "recorded_configs": recorded_configs,
        "live_reports": live_reports,
        "analytical_sweep": sweep_matrix,
    }


def _main() -> None:
    parser = argparse.ArgumentParser(description="CerebroSpheroid V5 JAX Hardware & Latency Benchmarker")
    parser.add_argument("--preset", type=str, default="v5_micro")
    parser.add_argument("--hardware", type=str, default="tesla_t4")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--prompt-len", type=int, default=1)
    parser.add_argument("--num-devices", type=int, default=2)
    parser.add_argument("--dtype", type=str, default="auto")
    parser.add_argument("--remat", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--num-steps", type=int, default=5)
    parser.add_argument("--multi-mode", type=str, default="auto", choices=["auto", "spmd", "local_sgd", "single"])
    parser.add_argument("--analyze-configs", action="store_true", help="Emit analytical + saved config telemetry JSON without requiring local GPUs")
    parser.add_argument("--output", type=str, default=None, help="Output JSON path (e.g. eval/results/hardware_benchmark.json)")
    args = parser.parse_args()

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    if args.analyze_configs:
        payload = build_dashboard_hardware_telemetry(
            repo_root=repo_root,
            preset=args.preset,
            hardware=args.hardware,
            num_devices=args.num_devices,
            seq_len=args.seq_len,
            dtype="float32" if args.dtype == "auto" else args.dtype,
        )
        if args.output:
            save_hardware_benchmark_report(args.output, payload)
        print(json.dumps(payload, indent=2))
        return

    try:
        report = run_jax_hardware_benchmark(
            preset=args.preset,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            prompt_len=args.prompt_len,
            remat=args.remat,
            dtype=args.dtype,
            num_steps=args.num_steps,
            multi_mode=args.multi_mode,
            output_path=args.output,
            verbose=True,
        )
        print(json.dumps(report, indent=2))
    except ImportError as exc:
        print(f"JAX runtime not available ({exc}); falling back to analytical profile.", file=sys.stderr)
        report = profile_v5_workload(
            preset=args.preset,
            hardware=args.hardware,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            prompt_len=args.prompt_len,
            remat=args.remat,
            dtype="float32" if args.dtype == "auto" else args.dtype,
            num_devices=args.num_devices,
            execution_mode=args.multi_mode if args.multi_mode != "auto" else ("spmd" if args.num_devices > 1 else "single"),
        )
        if args.output:
            save_hardware_benchmark_report(args.output, report)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    _main()
