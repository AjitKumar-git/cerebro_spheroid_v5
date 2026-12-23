#!/usr/bin/env python3
"""
CerebroSpheroid V5: Pure JAX Cloud TPU High-Throughput Production Trainer
========================================================================

High-throughput CerebroSpheroid V5 production trainer:
- Pure JAX V5 Architecture: 3D SwiGLU tensor contractions, vectorized axonal shortcuts, affine-tied emission
- Native TPU BF16 MXU Systolic Acceleration (~50,000 to 120,000 tokens/sec on TPU v5e-1)
- Multi-Corpus Cognitive Streaming: Cosmopedia-v2, FineWeb-Edu, SmolTalk, OpenHermes-2.5, GSM8K, and offline local corpus
- Elastic Sliding Context Window Engine (ElasticBucketBatcher) with complementary prompt/target buckets
- Background Asynchronous Batch Prefetcher (PrefetchedBatcher) eliminating I/O starvation
- Continuous Scheduled Sampling Curriculum (Cosine annealing of sampling_p down to min_sampling_p)
- Fixed Clean Held-Out Validation Split (True held-out loss and perplexity evaluation)
- Zero-Stall Background Asynchronous Checkpoint Manager (AsyncCheckpointManager, 0ms TPU pause)
- SpheroidOptimizer (Quintic Newton-Schulz NS-5 polar updates + Contractive Spectral Norm Guard)
- Autonomous Checkpoint Discovery, Bi-directional Cloud Synchronization (bioflo.in), and 2D->3D tensor adaptation
- Graceful Signal Handling (SIGINT, SIGTERM, max_hours wall-clock budget, checkpoints/PAUSE)
"""

import argparse
from functools import partial
import gc
import glob
import json
import math
import dataclasses
import os
import random
import re
import shutil
import signal
import sys
import time
from typing import Any, Dict, List, Optional, Tuple, Iterator

import numpy as np

# Ensure workspace root is in sys.path
WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, WORKSPACE_ROOT)

# Kaggle / Python 3.12 compatibility shim: Newer pyarrow (>=19) deprecated and removed pa.PyExtensionType,
# which causes older HuggingFace datasets (<3.0.0) to raise AttributeError
try:
    import pyarrow as pa
    if not hasattr(pa, "PyExtensionType") and hasattr(pa, "ExtensionType"):
        pa.PyExtensionType = pa.ExtensionType
except Exception:
    pass

# Configure non-blocking NCCL async error handling before JAX initialization on multi-GPU hosts
os.environ.setdefault("NCCL_ASYNC_ERROR_HANDLING", "1")
os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
if (
    not os.environ.get("TPU_NAME")
    and not os.environ.get("COLAB_TPU_ADDR")
    and os.environ.get("PJRT_DEVICE", "").upper() != "TPU"
    and shutil.which("nvidia-smi")
):
    try:
        import subprocess as _subp
        _gpu_out = _subp.check_output(
            ["nvidia-smi", "-L"], stderr=_subp.DEVNULL, text=True, timeout=2.0
        )
        if _gpu_out.strip():
            # Unlock ~88% GPU VRAM (e.g. ~13.0 GB vs JAX default 10.9 GB on 15 GB T4) while leaving
            # ~1.8 GB headroom for CUDA driver / NCCL / cuBLAS workspace.
            os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.88")
        _t4_count = sum(1 for _ln in _gpu_out.splitlines() if "t4" in _ln.lower())
        if _t4_count >= 2:
            # Dual PCIe Tesla T4 nodes (no NVLink) can stall in NCCL Acquire clique unless P2P/IB are disabled
            os.environ.setdefault("NCCL_P2P_DISABLE", "1")
            os.environ.setdefault("NCCL_IB_DISABLE", "1")
    except Exception:
        pass

# Load rendezvous module directly before importing jax so src.jax.__init__ does not initialize PJRT early
try:
    import importlib.util as _imp_util
    _rdv_spec = _imp_util.spec_from_file_location(
        "cerebro_prejax_rendezvous",
        os.path.join(WORKSPACE_ROOT, "src", "jax", "rendezvous.py"),
    )
    if _rdv_spec and _rdv_spec.loader:
        _rdv_mod = _imp_util.module_from_spec(_rdv_spec)
        _rdv_spec.loader.exec_module(_rdv_mod)
        _rdv_mod.configure_multidevice_nccl_env(verbose=False)
except Exception:
    pass

# Initialize JAX runtime and accelerator devices
import jax
import jax.numpy as jnp
from jax import lax

try:
    _ = jax.devices()
except Exception:
    pass

os.environ.setdefault("PJRT_DEVICE", "CPU")

try:
    import optax
    HAS_OPTAX = True
except Exception:
    optax = None
    HAS_OPTAX = False

from src.jax.v5_model import (
    ModelConfigV5 as JAXConfigV5,
    PRESETS_V5,
    init_params_v5,
    training_rollout,
)
from src.jax.spheroid_optimizer import (
    init_spheroid_opt_state,
    build_spheroid_train_engine,
    build_train_step_spheroid,
    build_pmap_local_sgd_step_spheroid,
    build_spmd_train_step_spheroid,
    build_spmd_eval_step,
    replicate_for_pmap,
)
from src.jax.sharding import (
    create_v5_mesh,
    get_mesh_axis_sizes,
    shard_params,
    shard_opt_state,
    init_sharded_opt_state,
    unshard_to_host,
    estimate_sharded_memory_summary,
    should_auto_use_spmd,
    should_auto_use_replicated_dp,
    should_auto_use_replicated_opt,
)
from src.jax.rendezvous import (
    acquire_multidevice_clique_or_fallback,
    is_rendezvous_error,
    maybe_initialize_distributed,
)
from src.jax.hardware_benchmark import (
    profile_v5_workload,
    save_hardware_benchmark_report,
)
from src.jax.checkpoint import (
    save_jax_safetensors,
    save_jax_cloud_bundle,
    load_raw_checkpoint_dict,
    load_jax_checkpoint,
    adapt_and_load_checkpoint_weights,
    discover_latest_checkpoint,
    AsyncCheckpointManager,
    get_current_rss_gb,
)
from src.cloud_sync import (
    get_sync_token,
    check_remote_manifest,
    select_highest_step_slot,
    pull_checkpoint,
    push_checkpoint_async,
    push_remote_loss_history,
    push_remote_loss_history_async,
    push_remote_token_tracker,
    push_remote_token_tracker_async,
    fetch_remote_token_tracker,
    detect_source_environment,
    wait_for_in_flight_uploads,
    wait_for_telemetry_uploads,
)
from src.corpus import build_tokenizer
from src.elastic_window import (
    ElasticBucketBatcher,
    PrefetchedBatcher,
    build_online_dataset_iterator,
    get_default_elastic_buckets,
)
from src.jax.data_streamer import LinguisticDataStreamer
from src.jax.oom_recovery import (
    assert_live_donated_buffers as _assert_live_donated_buffers,
    build_oom_stash_payload,
    clear_compiled_executables,
    rebuild_single_device_step_pair,
    rebuild_spmd_step_pair,
    restore_donated_state_or_assert,
)
from autotune import (
    run_auto_tuner,
    resolve_jax_compute_dtype,
    is_oom_error,
    TrainingOOMHandler,
)


def _trim_host_ram() -> None:
    """Release freed Python, PyArrow, and glibc heap pages back to the OS."""
    try:
        import ctypes
        gc.collect()
        try:
            import pyarrow as pa
            pa.default_memory_pool().release_unused()
        except Exception:
            pass
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass
    except Exception:
        pass


def apply_from_scratch_arch_upgrades(cfg_kwargs: Dict[str, Any], args: Any) -> Dict[str, Any]:
    """Activates V5.1 architectural configuration (4 sensory layers, full-mantle readout, bidirectional tracts, inward cascade)."""
    explicit_layers = getattr(args, "num_sensory_layers", None)
    cfg_kwargs["num_sensory_layers"] = int(explicit_layers) if explicit_layers is not None else 4
    cfg_kwargs["use_centralized_readout"] = False
    cfg_kwargs["use_shell_tap"] = True
    cfg_kwargs["use_bidirectional_tracts"] = True
    cfg_kwargs["use_sensory_core_coupling"] = True
    cfg_kwargs["use_parallel_plan_scan"] = True
    cfg_kwargs["use_sequential_cascade"] = True
    cfg_kwargs["use_sync_inward_cascade"] = True
    cfg_kwargs["use_sparse_mot"] = True
    cfg_kwargs["top_k_resonance"] = 0
    cfg_kwargs["preserve_shell_norm_clamp"] = True
    cfg_kwargs["use_core_halting"] = True
    if getattr(args, "use_outward_only_tracts", None) is None:
        cfg_kwargs["use_outward_only_tracts"] = True
    return cfg_kwargs


def resolve_checkpoint_arch_overrides(ckpt: Dict[str, Any], cfg_kwargs: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
    """Resolves V5.1 architecture flags from checkpoint metadata, defaulting missing flags to V5.1 (no legacy V5 fallback)."""
    updated = dict(cfg_kwargs)
    changed = False
    raw_state = ckpt.get("model_state") or ckpt.get("params") or ckpt.get("state_dict") or {}
    saved_cfg = ckpt.get("config") if isinstance(ckpt.get("config"), dict) else {}

    extra_idx = -1
    if isinstance(raw_state, dict):
        for k in raw_state.keys():
            if k.startswith("sensory_dnn.extra_layers."):
                try:
                    idx = int(k.split(".")[2])
                    if idx > extra_idx:
                        extra_idx = idx
                except (IndexError, ValueError):
                    pass
    detected_layers = (extra_idx + 2) if extra_idx >= 0 else int(ckpt.get("num_sensory_layers", saved_cfg.get("num_sensory_layers", updated.get("num_sensory_layers", 4))))
    if detected_layers != updated.get("num_sensory_layers", 4):
        updated["num_sensory_layers"] = detected_layers
        changed = True

    for flag, v51_default in (
        ("use_centralized_readout", False),
        ("use_shell_tap", True),
        ("use_bidirectional_tracts", True),
        ("use_parallel_plan_scan", True),
        ("use_sensory_core_coupling", True),
        ("use_sequential_cascade", True),
        ("use_sync_inward_cascade", bool(isinstance(raw_state, dict) and ("volumetric_core.sync_inward_alpha" in raw_state or "core.sync_inward_alpha" in raw_state))),
        ("use_sparse_mot", True),
        ("preserve_shell_norm_clamp", True),
        ("use_core_halting", True),
    ):
        if flag in ckpt:
            val = bool(ckpt[flag])
            if val != updated.get(flag, v51_default):
                updated[flag] = val
                changed = True
        elif flag in saved_cfg:
            val = bool(saved_cfg[flag])
            if val != updated.get(flag, v51_default):
                updated[flag] = val
                changed = True
        elif updated.get(flag, v51_default) != v51_default:
            updated[flag] = v51_default
            changed = True

    if "top_k_resonance" in ckpt:
        tk_val = int(ckpt["top_k_resonance"])
        if tk_val != updated.get("top_k_resonance", 0):
            updated["top_k_resonance"] = tk_val
            changed = True
    elif "top_k_resonance" in saved_cfg:
        tk_val = int(saved_cfg["top_k_resonance"])
        if tk_val != updated.get("top_k_resonance", 0):
            updated["top_k_resonance"] = tk_val
            changed = True
    elif updated.get("top_k_resonance", 0) != 0:
        updated["top_k_resonance"] = 0
        changed = True

    # Auto-enable Engram when resuming a checkpoint containing Engram weights (never disables an explicit --engram warm-start)
    has_eg_tensor = isinstance(raw_state, dict) and ("engram.table.weight" in raw_state)
    if has_eg_tensor or ckpt.get("use_engram") or saved_cfg.get("use_engram"):
        if not updated.get("use_engram", False):
            updated["use_engram"] = True
            changed = True
        eg_preset_ckpt = ckpt.get("engram_preset") or saved_cfg.get("engram_preset")
        if has_eg_tensor and hasattr(raw_state["engram.table.weight"], "shape") and len(raw_state["engram.table.weight"].shape) == 2:
            eg_rows, eg_hd = int(raw_state["engram.table.weight"].shape[0]), int(raw_state["engram.table.weight"].shape[1])
            if updated.get("engram_head_dim", 64) != eg_hd:
                updated["engram_head_dim"] = eg_hd
                changed = True
            if not eg_preset_ckpt:
                from src.v5_config import ENGRAM_PRESETS_V5 as _EG_PRESETS_CHK, resolve_engram_layout as _res_eg_chk
                for p_cand in tuple(_EG_PRESETS_CHK.keys()):
                    lay_cand = _res_eg_chk(preset=p_cand, head_dim=eg_hd)
                    if eg_rows in (lay_cand["padded_rows"], lay_cand["total_prime_rows"]):
                        eg_preset_ckpt = p_cand
                        break
        if eg_preset_ckpt and updated.get("engram_preset") != eg_preset_ckpt:
            updated["engram_preset"] = eg_preset_ckpt
            changed = True
        if (isinstance(raw_state, dict) and "engram.proj.weight" in raw_state) or ckpt.get("engram_always_project") or saved_cfg.get("engram_always_project"):
            if not updated.get("engram_always_project", False):
                updated["engram_always_project"] = True
                changed = True

    return updated, changed


def parse_args(args_list=None):
    if args_list is None:
        args_list = sys.argv[1:]
    parser = argparse.ArgumentParser(description="CerebroSpheroid V5 Cloud TPU JAX Trainer")

    # Target steps & duration
    parser.add_argument("--total-steps", "--total_steps", "--steps", "--max-steps", "--max_steps", dest="total_steps", type=int, default=1_000_000, help="Total training steps")
    parser.add_argument("--max_hours", type=float, default=None, help="Maximum training wall-clock time in hours before graceful shutdown")
    parser.add_argument("--cloud_save_hours", type=float, default=None, help="Hours between asynchronous cloud checkpoint uploads to bioflo.in (overrides --cloud_save_minutes)")
    parser.add_argument("--cloud_save_minutes", "--cloud-save-minutes", dest="cloud_save_minutes", type=float, default=5.0, help="Minutes between asynchronous cloud checkpoint uploads to bioflo.in (default: 5.0; 0 disables)")

    # Batching & Dimensions
    parser.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=128, help="Per-device batch size (default: 128 for TPU v5e-1)")
    parser.add_argument("--max-batch-size", "--max_batch_size", dest="max_batch_size", type=int, default=None, help="Optional cap on auto-tuned per-TPU batch size (e.g., 64)")
    parser.add_argument("--grad-accum", "--grad_accum", dest="grad_accum", type=int, default=1, help="Gradient accumulation micro-steps per optimizer update")
    parser.add_argument("--multi-tpu", "--multi_tpu", dest="multi_tpu", type=str, default="spmd", choices=["auto", "local_sgd", "fsdp", "spmd", "single"], help="Multi-TPU execution mode: 'spmd' (default: 2D FSDP x Tensor Parallel), 'fsdp' (ZeRO-3 weight+opt sharding), 'local_sgd', 'auto', or 'single'")
    parser.add_argument("--mp-size", "--mp_size", dest="mp_size", type=int, default=0, help="Tensor/model-parallel shard count across 'mp' axis for --multi_tpu spmd (0=auto, 1=pure FSDP, 2/4/8=2D hybrid)")
    parser.add_argument("--local-steps", "--local_steps", dest="local_steps", type=int, default=2, help="Sequential local optimizer steps per TPU before pmean parameter merge (default: 2)")
    parser.add_argument("--seq-len", "--seq_len", "--target_len", dest="seq_len", type=int, default=2048, help="Target response sequence length (default: 2048; supports up to 1,048,576)")
    parser.add_argument("--target-seq-len", "--target_seq_len", dest="target_seq_len", type=int, default=None, help="Target sequence length to transition toward (e.g. 4096, 8192, 32768, 1048576)")
    parser.add_argument("--seq-transition-steps", "--seq_transition_steps", dest="seq_transition_steps", type=int, default=0, help="Steps over which to transition sequence length (0 = immediate transition to target_seq_len)")
    parser.add_argument("--prompt_len", "--prompt-len", dest="prompt_len", type=int, default=256, help="Prompt context length (default: 256)")
    parser.add_argument("--total_window", "--total-window", dest="total_window", type=int, default=2048, help="Total sequence budget (default: 2048; supports up to 1,048,576)")
    parser.add_argument("--max-seq-len", "--max_seq_len", dest="max_seq_len", type=int, default=None, help="Model rotary context horizon (defaults to >= total_window; supports up to 1,048,576)")
    parser.add_argument("--rope-theta", "--rope_theta", dest="rope_theta", type=float, default=None, help="Optional RoPE base frequency override (auto ABF-scales above 32k when omitted)")
    parser.add_argument("--elastic_window", action=argparse.BooleanOptionalAction, default=True, help="Enable complementary context/target buckets")
    parser.add_argument("--context-curriculum", action=argparse.BooleanOptionalAction, default=False, help="Grow context window through curriculum stages up to total_window (default: False)")
    parser.add_argument("--context-stage-steps", type=int, default=100000, help="Steps per context stage (default: 100,000 steps/stage)")
    parser.add_argument("--min-context-window", "--min_context_window", dest="min_context_window", type=int, default=2048, help="Minimum context window stage for curriculum (default: 2048)")
    parser.add_argument("--use-rope", "--use_rope", dest="use_rope", action=argparse.BooleanOptionalAction, default=True, help="Use rotary Q/K positions for long-context training runs (default: True)")
    parser.add_argument("--max-phase-steps", "--max_phase_steps", dest="max_phase_steps", type=int, default=2048, help="Learned output phase-clock table size (auto-grows up to 8192; RoPE covers >8k..1M)")
    parser.add_argument("--sensory-position-steps", "--sensory_position_steps", dest="sensory_position_steps", type=int, default=2048, help="Learned sensory positional embedding table size (auto-grows up to 8192; RoPE covers >8k..1M)")

    # Learning Rate & Optimization
    parser.add_argument("--lr", type=float, default=2e-3, help="Peak Spheroid learning rate (default: 2e-3)")
    parser.add_argument("--min_lr", type=float, default=1e-4, help="Final annealed learning rate floor (default: 1e-4)")
    parser.add_argument("--warmup_steps", type=int, default=500, help="Linear warmup steps (default: 500)")
    parser.add_argument("--resume_warmup_steps", "--resume-warmup-steps", dest="resume_warmup_steps", type=int, default=100, help="Smooth warmup steps upon checkpoint resumption (default: 100)")
    parser.add_argument("--lr_schedule", type=str, default="cosine", choices=["cosine", "warm_restart", "session", "anneal"], help="Learning rate schedule")
    parser.add_argument("--restart_steps", type=int, default=25000, help="Cycle period for warm_restart schedule")
    parser.add_argument("--optimizer", type=str, default="scmer", choices=["scmer", "spheroid", "adamw"], help="Optimizer choice (default: scmer)")
    parser.add_argument("--weight_decay", type=float, default=1e-5, help="Weight decay multiplier")
    parser.add_argument("--repetition_penalty", type=float, default=1.25, help="Two-tier refractory repetition penalty multiplier")
    parser.add_argument("--scmer-lambda", "--scmer_lambda", dest="scmer_lambda", type=float, default=0.05, help="Selective Cosine-Margin Embedding Regularization strength (0 disables it, default: 0.05)")
    parser.add_argument("--scmer-margin", "--scmer_margin", dest="scmer_margin", type=float, default=0.12, help="Cosine margin threshold m above which positive similarity is penalized (default: 0.12)")
    parser.add_argument("--scmer-subsample", "--scmer_subsample", dest="scmer_subsample", type=int, default=1024, help="Number of token embedding rows sampled per regularizer event (default: 1024)")
    parser.add_argument("--scmer-pair-samples", "--scmer_pair_samples", dest="scmer_pair_samples", type=int, default=8192, help="Number of unique unordered token pairs sampled without replacement")
    parser.add_argument("--scmer-interval", "--scmer_interval", dest="scmer_interval", type=int, default=4, help="Apply SCMER regularization every N optimizer updates (default: 4)")

    # Backward compatibility aliases for SCMER
    parser.add_argument("--neg-cov-lambda", "--neg_cov_lambda", dest="neg_cov_lambda", type=float, default=None, help="Alias for --scmer-lambda")
    parser.add_argument("--neg-cov-mode", "--neg_cov_mode", dest="neg_cov_mode", choices=["asymmetric", "full_decorr"], default="asymmetric", help="Compatibility flag")
    parser.add_argument("--neg-cov-subsample", "--neg_cov_subsample", dest="neg_cov_subsample", type=int, default=None, help="Alias for --scmer-subsample")
    parser.add_argument("--neg-cov-interval", "--neg_cov_interval", dest="neg_cov_interval", type=int, default=None, help="Alias for --scmer-interval")

    # Model & Precision
    parser.add_argument("--preset", type=str, default="auto", choices=["auto", "v5_micro", "v5_small", "v5_compact", "v5_base", "v5_large", "v5_test", "tpu_v5e_1", "tpu_v6e_1", "tpu_v6e"], help="Model preset (default: auto -> auto-detects tpu_v6e_1 / tpu_v5e_1)")
    parser.add_argument("--vocab-size", "--vocab_size", dest="vocab_size", type=int, default=None, help="Optional model vocabulary size override (default: preset vocab_size)")
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "bf16", "fp16", "fp32"], help="Matrix execution precision ('auto' selects bf16 on TPU)")
    parser.add_argument("--remat", type=str, default="false", choices=["true", "false", "selective", "auto"], help="Activation remat scan ('false', 'selective', 'true', 'auto'; default: false)")
    parser.add_argument("--auto_tune", "--auto-tune", dest="auto_tune", action=argparse.BooleanOptionalAction, default=True, help="Micro-benchmark candidate batch sizes at startup to maximize steps/s, tok/s, and HBM/VRAM utilization (default: True)")
    parser.add_argument("--force-tune", "--force_tune", dest="force_tune", action="store_true", default=False, help="Force re-running auto-tuner benchmarks even if cached config exists on bioflo.in")
    parser.add_argument(
        "--tune-objective",
        "--tune_objective",
        dest="tune_objective",
        type=str,
        default="balanced",
        choices=["balanced", "steps_per_sec", "steps/s", "tok_per_sec", "tokens/sec", "loss_reduction_per_sec", "loss_reduction_sec", "loss reduction/sec"],
        help="Auto-tuner selection objective: 'balanced', 'steps_per_sec' (steps/s), 'tok_per_sec' (tokens/sec), or 'loss_reduction_per_sec' (loss reduction/sec)",
    )

    # Scheduled Sampling & Deliberation Curriculum
    parser.add_argument("--deliberation_mode", type=str, default="teacher_forcing", choices=["teacher_forcing", "scheduled", "pitfall_recovery", "internal", "interleaved", "dual_pass", "predictive_coding"], help="Deliberation feedback mode: 'teacher_forcing' uses pure ground truth (peak 200k tok/s); 'scheduled' anneals sampling_p smoothly; 'interleaved' alternates deliberation and teacher forcing; 'dual_pass' runs twin resonance passes; 'predictive_coding' trains predictive state innovation; 'pitfall_recovery' trains model to recover from erroneous thoughts")
    parser.add_argument("--schedule_steps", type=int, default=0, help="Steps to anneal from teacher-forcing down to min_sampling_p (default: 0)")
    parser.add_argument("--min_sampling_p", type=float, default=0.95, help="Minimum teacher sampling floor (default: 0.95 so teacher forcing mixes 5%% model self-output feedback)")
    parser.add_argument("--pitfall_prob", type=float, default=0.15, help="Probability of exploring counterfactual/pitfall thoughts during deliberation (default: 0.15)")
    parser.add_argument("--loss_window_governor", action=argparse.BooleanOptionalAction, default=False, help="Automatically clamp deliberation and float sampling_p back to 1.0 if loss climbs above window ceiling (default: False)")
    parser.add_argument("--loss_ceiling", type=float, default=3.25, help="Upper loss boundary: if smoothed loss exceeds this, restore full (100%%) teacher forcing to prevent loss climb (default: 3.25)")
    parser.add_argument("--loss_floor", type=float, default=2.80, help="Lower loss boundary: if smoothed loss is at/below this, permit full deliberation at min_sampling_p (default: 2.80)")
    parser.add_argument("--loss_lr_damping", action=argparse.BooleanOptionalAction, default=True, help="Damp learning rate when loss is climbing towards ceiling to prevent optimizer overshoot")
    parser.add_argument("--selective_loss", "--selective-loss", dest="selective_loss", action=argparse.BooleanOptionalAction, default=False, help="Enable noise-capped selective token weighting to focus limited compute on learnable tokens")
    parser.add_argument("--selective_focal_gamma", "--selective-focal-gamma", dest="selective_focal_gamma", type=float, default=0.5, help="Mild focal exponent (1-p)^gamma for downweighting mastered tokens (default: 0.5)")
    parser.add_argument("--selective_noise_cap", "--selective-noise-cap", dest="selective_noise_cap", type=float, default=8.5, help="Per-token CE ceiling above which unlearnable web-noise spikes are attenuated (default: 8.5)")
    parser.add_argument("--z_loss_weight", "--z-loss-weight", dest="z_loss_weight", type=float, default=0.0, help="Logit Z-loss regularizer weight (e.g., 1e-4) to stabilize bf16 logits (default: 0.0)")
    parser.add_argument("--shortcut_dropout_rate", "--shortcut-dropout-rate", dest="shortcut_dropout_rate", type=float, default=0.25, help="Per-tract inverted dropout rate on axonal shortcuts during training to prevent middle-shell dormancy (default: 0.25)")
    parser.add_argument("--sync_inward_alpha_min", "--sync-inward-alpha-min", dest="sync_inward_alpha_min", type=float, default=-0.5, help="Minimum logit floor for core.sync_inward_alpha inward cascade gates (default: -0.5 => sigmoid ≈ 0.378)")
    parser.add_argument("--shortcut_mix_max", "--shortcut-mix-max", dest="shortcut_mix_max", type=float, default=0.20, help="Upper clip ceiling on core.shortcut_mix_scale so shortcuts cannot bypass middle shells (default: 0.20)")
    parser.add_argument("--shortcut_gate_min", "--shortcut-gate-min", dest="shortcut_gate_min", type=float, default=-2.5, help="Lower logit clamp on core.shortcut_gate (default: -2.5)")
    parser.add_argument("--shortcut_gate_max", "--shortcut-gate-max", dest="shortcut_gate_max", type=float, default=2.0, help="Upper logit clamp on core.shortcut_gate so static bias cannot overpower dynamic router (default: 2.0)")
    parser.add_argument("--shortcut_flux_cap", "--shortcut-flux-cap", dest="shortcut_flux_cap", type=float, default=4.0, help="Per-token sum cap on active shortcut tract conductances (default: 4.0; bounds s_mix*sum<=0.80)")
    parser.add_argument("--shell_gain_min", "--shell-gain-min", dest="shell_gain_min", type=float, default=0.20, help="Minimum floor for core.shell_gains so all shells stay active (default: 0.20)")
    parser.add_argument("--shell_balance_loss_weight", "--shell-balance-loss-weight", dest="shell_balance_loss_weight", type=float, default=0.01, help="Reverse-KL anti-starvation regularizer weight on motor.shell_score (default: 0.01; disabled at eval)")
    parser.add_argument("--use_dynamic_mot", "--use-dynamic-mot", dest="use_dynamic_mot", action=argparse.BooleanOptionalAction, default=None, help="Enable source-shell input-conditioned dynamic MoT routing (default: True)")
    parser.add_argument("--mot_token_top_k", "--mot-token-top-k", dest="mot_token_top_k", type=int, default=None, help="Per-token active shortcut tracts for dynamic MoT (default: preset/auto)")
    parser.add_argument("--mot_block_top_k", "--mot-block-top-k", dest="mot_block_top_k", type=int, default=None, help="Block-level dense MXU candidate tract pool for dynamic MoT (default: auto)")
    parser.add_argument("--mot_balance_loss_weight", "--mot-balance-loss-weight", dest="mot_balance_loss_weight", type=float, default=0.01, help="Switch-style load-balancing regularizer weight across all shortcut tracts (default: 0.01; disabled at eval)")
    parser.add_argument("--shortcut_rank", "--shortcut-rank", dest="shortcut_rank", type=int, default=None, help="Low-rank axonal tract bottleneck dimension (default: preset — 256/384/512 for compact/base/large, 0 full-rank for micro/small)")
    parser.add_argument("--shortcut_logit_softcap", "--shortcut-logit-softcap", dest="shortcut_logit_softcap", type=float, default=4.0, help="Smooth tanh soft-cap on dynamic MoT router logits (default: 4.0)")
    parser.add_argument("--shortcut_max_span", "--shortcut-max-span", dest="shortcut_max_span", type=int, default=None, help="Bounded-span dilated skip ceiling |src-dst| (default: preset — 4 on compact, 5 on base/large, 0 legacy on micro/small)")
    parser.add_argument("--use_outward_only_tracts", "--use-outward-only-tracts", dest="use_outward_only_tracts", action=argparse.BooleanOptionalAction, default=None, help="Use strictly outward (src < dst) 3-scale corticofugal feedback tracts with zero inward bypasses (default: preset — True on small/compact/base/large)")
    parser.add_argument("--use_convex_inward_cascade", "--use-convex-inward-cascade", dest="use_convex_inward_cascade", action=argparse.BooleanOptionalAction, default=None, help="Use O(1) variance-preserving convex inward cascade (default: preset — True on compact/base/large)")
    parser.add_argument("--use_balanced_shell_readout", "--use-balanced-shell-readout", dest="use_balanced_shell_readout", action=argparse.BooleanOptionalAction, default=None, help="Use unit-RMS balanced shell_pool projection into motor fusion (default: preset — True on compact/base/large)")
    parser.add_argument("--use_shortcut_fast_exit", "--use-shortcut-fast-exit", dest="use_shortcut_fast_exit", action=argparse.BooleanOptionalAction, default=None, help="Enable conditional axonal activation + easy-token 1-shell fast-exit reflex (default: preset — True on compact/base/large)")
    parser.add_argument("--shortcut_fast_exit_threshold", "--shortcut-fast-exit-threshold", dest="shortcut_fast_exit_threshold", type=float, default=0.75, help="Inference threshold p_easy >= thresh for 1-shell lax.cond fast output (default: 0.75; 0.0 disables hard skip)")
    parser.add_argument("--shortcut_fast_exit_ce_pivot", "--shortcut-fast-exit-ce-pivot", dest="shortcut_fast_exit_ce_pivot", type=float, default=1.5, help="Detached per-token CE pivot defining easy tokens for fast-exit calibration (default: 1.5)")
    parser.add_argument("--shortcut_fast_exit_loss_weight", "--shortcut-fast-exit-loss-weight", dest="shortcut_fast_exit_loss_weight", type=float, default=0.05, help="Self-calibrated token-ease BCE + anti-collapse budget loss weight (default: 0.05; 0.0 at eval)")
    parser.add_argument("--shortcut_fast_exit_max_rate", "--shortcut-fast-exit-max-rate", dest="shortcut_fast_exit_max_rate", type=float, default=0.50, help="Upper safety budget on batch-mean fast-exit probability during training (default: 0.50)")
    parser.add_argument("--use_bidirectional_tracts", "--use-bidirectional-tracts", dest="use_bidirectional_tracts", action=argparse.BooleanOptionalAction, default=False, help="Enable bidirectional corticofugal small-world shortcut tracts (for new from-scratch runs; default: False)")
    parser.add_argument("--num_sensory_layers", "--num-sensory-layers", dest="num_sensory_layers", type=int, default=None, help="Causal sensory self-attention layers before KV projection (default: 4 on --from_scratch, 1 on resume)")
    parser.add_argument(
        "--engram",
        type=str,
        default="off",
        choices=["off", "compact", "t4", "small", "micro", "250m", "preset_c", "c", "balanced", "high_capacity", "preset_a", "preset_b", "a", "b", "test"],
        help="Enable fused Engram N-gram conditional memory ('compact'/t4 ~246M for 2x T4 GPU, 'balanced'/preset_a ~1.50B, 'high_capacity'/preset_b ~3.20B, 'off' disabled)",
    )
    parser.add_argument("--engram_gate_init", "--engram-gate-init", dest="engram_gate_init", type=float, default=-4.0, help="Initial logit for Engram channel sigmoid gate (default: -4.0 -> sigmoid ≈ 0.018)")
    parser.add_argument(
        "--engram_freeze_backbone_steps",
        "--engram-freeze-backbone-steps",
        dest="engram_freeze_backbone_steps",
        type=int,
        default=0,
        help="Optional Phase-1 Engram graft warmup steps keeping pretrained backbone weights frozen while training only engram.* parameters (default: 0 = all trainable)",
    )
    parser.add_argument(
        "--engram_cartridge",
        "--engram-cartridge",
        dest="engram_cartridge",
        type=str,
        default=None,
        help="Path to a reusable modular Engram cartridge (.safetensors) OR any trained V5 Engram checkpoint to share engram.table.weight across models (v5_micro -> v5_small -> v5_compact -> v5_base -> v5_large)",
    )
    parser.add_argument(
        "--freeze_engram_table",
        "--freeze-engram-table",
        dest="freeze_engram_table",
        action="store_true",
        default=False,
        help="Keep engram.table.weight 100%% frozen across all steps so one shared modular Engram cartridge serves the entire V5 lineup while each model trains only its lightweight adapter + backbone",
    )
    parser.add_argument(
        "--engram_always_project",
        "--engram-always-project",
        dest="engram_always_project",
        action="store_true",
        default=False,
        help="Always attach [surface_dim, out_dim] engram.proj.weight adapter even when surface_dim == 1024 (auto-enabled by --engram_cartridge)",
    )
    parser.add_argument(
        "--export_engram_cartridge",
        "--export-engram-cartridge",
        dest="export_engram_cartridge",
        type=str,
        default=None,
        help="Optional destination .safetensors path to export ONLY engram.table.weight as a reusable modular cartridge at the end of training",
    )

    # Target Workload & Cognitive Steering Hyperparameters
    parser.add_argument("--num_mtp_heads", "--num-mtp-heads", dest="num_mtp_heads", type=int, default=1, choices=[1, 2, 3, 4], help="Multi-Token Prediction heads (1: standard single-token emission; 2 or 3: speculative decoding & future-token predictive training)")
    parser.add_argument("--persona_id", "--persona-id", dest="persona_id", type=int, default=None, choices=[0, 1, 2, 3], help="Cognitive Persona Steering basis (None: unbiased representation; 0: Reasoner, 1: Explorer, 2: Concise, 3: Verifier)")
    parser.add_argument("--use_adaptive_thinking", "--use-adaptive-thinking", dest="use_adaptive_thinking", action=argparse.BooleanOptionalAction, default=False, help="Toggle dynamic subconscious deliberation halting gate (default: False; True: adaptive thinking up to max cycles; False: fixed cycles)")
    parser.add_argument("--no_adaptive_thinking", "--no-adaptive-thinking", dest="use_adaptive_thinking", action="store_false", help="Disable adaptive thinking (use fast fixed cycles)")
    parser.add_argument("--thinking_cycles", "--thinking-cycles", dest="thinking_cycles", type=int, default=4, help="Subconscious deliberation iterations per token (default: 4)")
    parser.add_argument("--max_thinking_cycles", "--max-thinking-cycles", dest="max_thinking_cycles", type=int, default=4, help="Maximum thinking cycles when adaptive thinking is active (default: 4 for fast pretraining; raise to 8-16 for Stage 2 reasoning)")
    parser.add_argument("--thinking_bptt_cycles", "--thinking-bptt-cycles", dest="thinking_bptt_cycles", type=int, default=0, help="Truncated BPTT window over final thinking cycles (0: full BPTT through all cycles; 1: stop-gradient warmup over first C-1 cycles, backprop only final cycle; k: backprop final k cycles)")

    # Data Source & Tokenizer
    parser.add_argument("--hf-token", "--hf_token", dest="hf_token", type=str, default=None, help="Hugging Face API token for authenticated dataset streaming")
    parser.add_argument("--dataset_source", "--dataset-source", dest="dataset_source", type=str, default="pretrain",
                        help="Data stream: 'pretrain' (SmolLM2 4-stage mixture), 'midtrain', 'midtrain_phase2' (multi-token prompt continuation), 'rectified', 'clean_pretrain', 'local', or a Hugging Face dataset repo")
    parser.add_argument("--data-dir", "--data_dir", dest="data_dir", type=str, default=None, help="Optional local data directory override for '--dataset_source local'")
    parser.add_argument("--dataset-config", type=str, default=None, help="Optional Hugging Face dataset config (FineWeb defaults to sample-10BT)")
    parser.add_argument("--dataset-revision", type=str, default=None, help="Optional immutable Hugging Face commit/revision override")
    parser.add_argument("--retrieval-injection", action=argparse.BooleanOptionalAction, default=False, help="Mix curated retrieval examples into online streams (disabled by default for clean pretrain baseline)")
    parser.add_argument("--tokenizer_name", type=str, default="llama", help="Tokenizer model name or path (default: 'llama' -> data/tokenizer)")

    # Checkpoint & Cloud Sync
    parser.add_argument("--checkpoint-dir", "--ckpt-dir", dest="checkpoint_dir", type=str, default="/kaggle/working/checkpoints" if os.path.exists("/kaggle/working") else ("/content/checkpoints" if os.path.exists("/content") else "checkpoints/tpu_jax"), help="Checkpoint directory")
    parser.add_argument("--scratch_dir", type=str, default="/tmp/cerebro_v5_ckpts", help="Fast local disk for staging")
    parser.add_argument("--save-interval", "--save-every", dest="save_interval", type=int, default=250, help="Steps between local checkpoint saves (default: 250)")
    parser.add_argument("--periodic_every", type=int, default=5000, help="Steps between milestone archive saves (default: 5000)")
    parser.add_argument("--log-every", "--log_every", dest="log_every", type=int, default=50, help="Steps between console progress lines (default: 50)")
    parser.add_argument("--eval_interval", type=int, default=1000, help="Steps between held-out validation evaluations (default: 1000)")
    parser.add_argument("--cloud-sync", "--cloud_sync", dest="cloud_sync", action="store_true", default=True, help="Enable live sync with bioflo.in")
    parser.add_argument("--no-cloud-sync", "--no_cloud_sync", dest="cloud_sync", action="store_false", help="Disable live sync with bioflo.in")
    parser.add_argument("--cloud_sync_interval", "--cloud-sync-interval", dest="cloud_sync_interval", type=int, default=1000, help="Steps between cloud sync uploads (default: 1000)")
    parser.add_argument(
        "--cloud_weights_only",
        "--cloud-weights-only",
        dest="cloud_weights_only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Upload lightweight weights-only checkpoints (~229 MB) to cloud for rapid, non-blocking transfer (default: True)",
    )
    parser.add_argument(
        "--save_optimizer_state",
        "--save-optimizer-state",
        dest="save_optimizer_state",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save Spheroid optimizer moments (m, v, master_p, master_low16) in local checkpoints (default: True)",
    )
    parser.add_argument(
        "--opt_memory_mode",
        "--opt-memory-mode",
        dest="opt_memory_mode",
        type=str,
        default="compact",
        choices=["compact", "exact", "fp32"],
        help="Spheroid/SCMER BF16 optimizer state layout: 'compact' (default, BF16 m + stochastic rounding, ~70%% smaller), 'exact' (backup, BF16 m + uint16 low-bit master residual, bit-exact FP32, ~47%% smaller), or 'fp32' (legacy full FP32 states)",
    )
    parser.add_argument("--sync_model", "--sync-model", dest="sync_model", type=str, default=None, help="Explicit bioflo.in model namespace for cloud telemetry and checkpoints (overrides preset, e.g. v5_small_recovery)")
    parser.add_argument("--cloud_url", type=str, default="https://bioflo.in/api/cerebro/sync.php", help="bioflo.in sync endpoint")
    parser.add_argument(
        "--cloud_token",
        type=str,
        default=get_sync_token(),
        help="Secret sync token (defaults to BIOFLO_SYNC_TOKEN environment variable or website vault)",
    )
    parser.add_argument("--run_id", "--run-id", "--run", dest="run_id", type=str, default=None, help="Unique training run identifier linking token ingestion and telemetry to this specific session")
    parser.add_argument("--resume_target", type=str, default="latest", choices=["latest", "best"], help="Target checkpoint to pull from cloud ('latest' or 'best')")
    parser.add_argument("--reset_best", action="store_true", default=False, help="Reset best validation loss tracker")
    parser.add_argument("--from-scratch", "--from_scratch", dest="from_scratch", action="store_true", default=False, help="Start clean from Step 0 without loading any checkpoint")
    parser.add_argument("--effective-batch-size", "--effective_batch_size", dest="effective_batch_size", type=int, default=256, help="Target global effective batch size (default: 256 for TPU v5e-1, supports 128 / 126; automatically computes grad_accum)")
    parser.add_argument("--target-tokens", "--target_tokens", dest="target_tokens", type=int, default=41_400_000_000, help="Target token ingestion budget for campaign (default: 41,400,000,000 tokens)")
    parser.add_argument("--init_from_checkpoint", "--init-from-checkpoint", dest="init_from_checkpoint", type=str, default=None, help="Base foundation checkpoint to load weights from (e.g. step900k)")
    parser.add_argument("--reset_step_counter", "--reset-step-counter", dest="reset_step_counter", action="store_true", default=False, help="Reset step counter to 0 after loading base weights to start new campaign from scratch")
    parser.add_argument("--target-eval-loss", "--target_eval_loss", dest="target_eval_loss", type=float, default=1.60, help="Target held-out evaluation loss for convergence early stopping (default: 1.60)")
    parser.add_argument("--consistent-eval-threshold", "--consistent_eval_threshold", dest="consistent_eval_threshold", type=int, default=3, help="Consecutive evaluations required <= target-eval-loss to confirm convergence (default: 3)")
    parser.add_argument("--teacher_digest", "--teacher-digest", dest="teacher_digest", type=str, default="none", choices=["online", "heuristic", "none"], help="Enable Teacher Digestion & Dynamic Next-Token Loss Weighting (default: none)")
    parser.add_argument("--teacher_model", "--teacher-model", dest="teacher_model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct", help="HuggingFace teacher model for digestion")
    parser.add_argument("--teacher_scale", "--teacher-scale", dest="teacher_scale", type=float, default=1.5, help="Scaling factor alpha for dynamic next-token weights")
    parser.add_argument("--encephalization_warmup_steps", "--encephalization-warmup-steps", dest="encephalization_warmup_steps", type=int, default=1000, help="Steps to smoothly transition motor surface readout from core to outer mantle")
    parser.add_argument("--smart-mixture", "--smart_mixture", dest="smart_mixture", action=argparse.BooleanOptionalAction, default=True, help="Enable dynamic DoReMi & generalization-regularized dataset mixture controller (default: True)")
    parser.add_argument("--smart-mixture-eta", "--smart_mixture_eta", dest="smart_mixture_eta", type=float, default=0.08, help="Exponentiated gradient step size for smart mixture")
    parser.add_argument("--smart-mixture-prior-weight", "--smart_mixture_prior_weight", dest="smart_mixture_prior_weight", type=float, default=0.20, help="Dirichlet prior smoothing weight")
    parser.add_argument("--smart-mixture-overfit-thresh", "--smart_mixture_overfit_thresh", dest="smart_mixture_overfit_thresh", type=float, default=0.04, help="Validation loss threshold above best loss triggering overfit penalty")

    parsed = parser.parse_args(args_list)
    raw_args = args_list if args_list is not None else sys.argv[1:]
    parsed.local_steps_explicit = any(
        arg == "--local-steps" or arg == "--local_steps" or arg.startswith("--local-steps=") or arg.startswith("--local_steps=")
        for arg in raw_args
    )
    parsed.remat_explicit = any(
        arg == "--remat" or arg.startswith("--remat=")
        for arg in raw_args
    )
    parsed.batch_size_explicit = any(
        arg == "--batch-size" or arg == "--batch_size" or arg.startswith("--batch-size=") or arg.startswith("--batch_size=")
        for arg in raw_args
    )
    parsed.total_steps_explicit = any(
        arg in ("--total-steps", "--total_steps", "--steps", "--max-steps", "--max_steps")
        or arg.startswith(("--total-steps=", "--total_steps=", "--steps=", "--max-steps=", "--max_steps="))
        for arg in raw_args
    )
    parsed.effective_batch_size_explicit = any(
        arg == "--effective-batch-size" or arg == "--effective_batch_size" or arg.startswith("--effective-batch-size=") or arg.startswith("--effective_batch_size=")
        for arg in raw_args
    )
    parsed.seq_len_explicit = any(
        arg in ("--seq-len", "--seq_len", "--target_len")
        or arg.startswith(("--seq-len=", "--seq_len=", "--target_len="))
        for arg in raw_args
    )
    parsed.prompt_len_explicit = any(
        arg in ("--prompt_len", "--prompt-len")
        or arg.startswith(("--prompt_len=", "--prompt-len="))
        for arg in raw_args
    )
    parsed.total_window_explicit = any(
        arg in ("--total_window", "--total-window")
        or arg.startswith(("--total_window=", "--total-window="))
        for arg in raw_args
    )
    parsed.max_phase_steps_explicit = any(
        arg in ("--max-phase-steps", "--max_phase_steps")
        or arg.startswith(("--max-phase-steps=", "--max_phase_steps="))
        for arg in raw_args
    )
    parsed.sensory_position_steps_explicit = any(
        arg in ("--sensory-position-steps", "--sensory_position_steps")
        or arg.startswith(("--sensory-position-steps=", "--sensory_position_steps="))
        for arg in raw_args
    )
    parsed.target_tokens_explicit = any(
        arg in ("--target-tokens", "--target_tokens")
        or arg.startswith(("--target-tokens=", "--target_tokens="))
        for arg in raw_args
    )
    return _normalize_context_horizon_args(parsed)


def _normalize_context_horizon_args(args: Any) -> Any:
    """Normalizes sequence/context arguments up to 1M tokens without silently clamping at 2048."""
    from src.v5_config import MAX_AUTO_LEARNED_POS_STEPS, MAX_CONTEXT_LENGTH

    args.seq_len = max(1, min(int(args.seq_len), MAX_CONTEXT_LENGTH))
    args.prompt_len = max(1, min(int(args.prompt_len), MAX_CONTEXT_LENGTH))
    if args.total_window is None:
        args.total_window = args.seq_len if not getattr(args, "prompt_len_explicit", False) else (args.prompt_len + args.seq_len)
    elif not getattr(args, "total_window_explicit", False):
        if getattr(args, "prompt_len_explicit", False) and getattr(args, "seq_len_explicit", False):
            args.total_window = max(int(args.total_window), args.prompt_len + args.seq_len)
        elif getattr(args, "seq_len_explicit", False) and args.seq_len > int(args.total_window):
            args.total_window = args.seq_len
        elif getattr(args, "prompt_len_explicit", False) and (args.prompt_len + args.seq_len) > int(args.total_window):
            args.total_window = args.prompt_len + args.seq_len
    args.total_window = max(1, min(int(args.total_window), MAX_CONTEXT_LENGTH))

    active_window = max(args.total_window, args.seq_len)
    auto_pos_cap = min(active_window, MAX_AUTO_LEARNED_POS_STEPS)
    if not getattr(args, "max_phase_steps_explicit", False):
        args.max_phase_steps = max(int(args.max_phase_steps), auto_pos_cap)
    args.max_phase_steps = max(1, min(int(args.max_phase_steps), MAX_CONTEXT_LENGTH))

    if not getattr(args, "sensory_position_steps_explicit", False):
        args.sensory_position_steps = max(int(args.sensory_position_steps), auto_pos_cap)
    args.sensory_position_steps = max(1, min(int(args.sensory_position_steps), MAX_CONTEXT_LENGTH))

    req_max_seq = getattr(args, "max_seq_len", None)
    if req_max_seq is None:
        args.max_seq_len = max(active_window, args.max_phase_steps, args.sensory_position_steps)
    else:
        args.max_seq_len = max(active_window, min(int(req_max_seq), MAX_CONTEXT_LENGTH))
    return args


def build_data_stream(
    dataset_source: str,
    tokenizer,
    batch_size: int,
    prompt_len: int,
    target_len: int,
    total_window: int,
    use_elastic_window: bool,
    vocab_size: int = 32000,
    prefetch_queue_size: int = 16,
    step_getter: Optional[Any] = None,
    total_steps: int = 1_500_000,
    tokens_getter: Optional[Any] = None,
    target_tokens: int = 41_400_000_000,
    prefetch: bool = True,
    dataset_config: Optional[str] = None,
    dataset_revision: Optional[str] = None,
    retrieval_injection: bool = False,
    data_dir: Optional[str] = None,
):
    """Initializes multi-corpus streaming engine with background prefetching and offline fallback."""
    # Check if HuggingFace datasets library is available for online streaming
    HAS_DATASETS = False
    try:
        from datasets import load_dataset
        HAS_DATASETS = True
    except Exception:
        pass

    # 100% Loss-Bearing Rectified Contiguous Pretraining Streamer (AjitKumar-Bio Deep datasets)
    _single_deep_map = {
        "deepweb": ("edu_academic", "AjitKumar-Bio/DeepWeb"),
        "ajitkumar-bio/deepweb": ("edu_academic", "AjitKumar-Bio/DeepWeb"),
        "deepcode": ("code", "AjitKumar-Bio/DeepCode"),
        "ajitkumar-bio/deepcode": ("code", "AjitKumar-Bio/DeepCode"),
        "deepmath": ("math", "AjitKumar-Bio/DeepMath"),
        "ajitkumar-bio/deepmath": ("math", "AjitKumar-Bio/DeepMath"),
        "deepsynth": ("cosmopedia", "AjitKumar-Bio/DeepSynth"),
        "ajitkumar-bio/deepsynth": ("cosmopedia", "AjitKumar-Bio/DeepSynth"),
    }
    _ds_norm = dataset_source.lower()
    _mid_p2_aliases = ("midtrain_phase2", "midtrain_p2", "midtraining_phase2", "midtraining_p2")
    single_deep = _single_deep_map.get(_ds_norm)
    if single_deep is not None or _ds_norm in ("pretrain", "rectified", "rectified_pretrain", "clean_pretrain", "midtrain", "midtraining", "deep_reasoning") + _mid_p2_aliases:
        if not HAS_DATASETS:
            raise RuntimeError(
                f"❌ [DataStreamer Fatal] 'datasets' library is required for online pretraining dataset '{dataset_source}', "
                f"but is not installed. Please install it via: pip install datasets.\n"
                f"   Cleanly stopping training without falling back to mock data."
            )
        from src.rectified_streamer import RectifiedContiguousPretrainStreamer
        is_mid_p2 = _ds_norm in _mid_p2_aliases
        is_mid = _ds_norm in ("midtrain", "midtraining", "deep_reasoning")
        stage_name = "midtrain_phase2" if is_mid_p2 else ("midtrain" if is_mid else "pretrain")
        eff_prompt_len = max(2, min(int(prompt_len), int(total_window) - 128)) if is_mid_p2 else 1
        eff_block_size = (int(total_window) - eff_prompt_len) if is_mid_p2 else int(total_window)
        print(f"\n📦 Initializing {'Multi-Token Prompt Rectified Streamer' if is_mid_p2 else '100% Loss-Bearing Rectified Contiguous Streamer'} [{dataset_source.upper()}]...")
        if single_deep is not None:
            print(f"   • Data Mixture (Static)     : 100% {single_deep[1]} [Contiguous Pretraining]")
        elif is_mid_p2:
            print("   • Data Mixture (Midtrain P2): 15%->10% DeepWeb | 25% DeepMath | 20% DeepSynth | 15% DeepCode | 25%->30% DeepSFT (ChatML+<think>)")
            print(f"   • Multi-Token Prompt Split  : {eff_prompt_len} prompt (50% full / 50% left-padded 1..256) -> {eff_block_size} target ({total_window} total)")
        elif is_mid:
            print("   • Data Mixture (Midtrain)   : 20%->10% DeepWeb | 30% DeepMath | 25% DeepSynth | 15% DeepCode | 10%->20% DeepSFT (ChatML+<think>)")
        else:
            tgt_tok_val = float(target_tokens or 41_400_000_000)
            cur_tok_val = float(tokens_getter()) if tokens_getter is not None else 0.0
            cur_pct = min(100.0, max(0.0, (cur_tok_val / max(1.0, tgt_tok_val)) * 100.0))
            phases_summary, phase_str = RectifiedContiguousPretrainStreamer.describe_pretrain_phases(
                tgt_tok_val, cur_tok_val
            )
            print(f"   • Data Mixture (Token-Based): 4-phase Deep schedule ({tgt_tok_val/1e9:.2f}B token budget)")
            print(f"     - Phases: {phases_summary}")
            print(f"     - Active: {phase_str} @ {cur_tok_val/1e9:.3f}B/{tgt_tok_val/1e9:.2f}B tokens ({cur_pct:.1f}%)")
        if not is_mid_p2:
            print(f"   • Input Window (Step-Based) : {total_window} tokens (contiguous unbroken next-token loss)")
        print(f"   • Global Batch              : {batch_size} sequences/step")
        _is_colab_host = os.path.exists("/content")
        _shuffle_buf = 32 if _is_colab_host else 512
        streamer = RectifiedContiguousPretrainStreamer(
            tokenizer=tokenizer,
            batch_size=batch_size,
            block_size=eff_block_size,
            stage=stage_name,
            target_shares={single_deep[0]: 1.0} if single_deep is not None else None,
            queue_size=max(8 if _is_colab_host else 16, int(prefetch_queue_size)),
            progress_getter=step_getter,
            total_steps=total_steps,
            tokens_getter=tokens_getter,
            target_tokens=int(target_tokens or (4_000_000_000 if is_mid_p2 else 41_400_000_000)),
            shuffle_buffer=_shuffle_buf,
            prompt_len=eff_prompt_len,
            pad_token_id=(getattr(tokenizer, "pad_token_id", 0) or 0),
        )
        return streamer, None

    if dataset_source in ("local", "offline"):
        print(f"📦 Initializing background linguistic streaming queue (Local Corpus in {data_dir or 'data/'})...")
        streamer = LinguisticDataStreamer(
            batch_size=batch_size,
            prompt_len=prompt_len,
            target_len=target_len,
            vocab_size=vocab_size,
            data_dir=data_dir,
            queue_size=max(16, int(prefetch_queue_size)),
        )
        return streamer, None

    if not HAS_DATASETS:
        raise RuntimeError(
            f"❌ [DataStreamer Fatal] 'datasets' library is required for online streaming dataset '{dataset_source}', "
            f"but is not installed. Please install it via: pip install datasets.\n"
            f"   Cleanly stopping training without falling back to mock data."
        )

    # Multi-corpus online streaming
    print(f"\n📦 Initializing Online Streaming Dataset: [{dataset_source.upper()}]...")
    data_iter = None
    try:
        import itertools

        raw_iter = build_online_dataset_iterator(
            dataset_source=dataset_source,
            step_getter=step_getter,
            total_steps=total_steps,
            inject_retrieval=retrieval_injection,
            dataset_config=dataset_config,
            dataset_revision=dataset_revision,
        )
        first_row = next(raw_iter)
        data_iter = itertools.chain([first_row], raw_iter)

        # Build Elastic Context Batcher
        if use_elastic_window:
            buckets = get_default_elastic_buckets(total_window)
            print(f"🌊 Elastic Sliding Context Window Active (Budget: {total_window} tokens | Global Batch: {batch_size}):")
            for idx, (b_name, bp, bt) in enumerate(buckets):
                print(f"   Bucket {idx}: {b_name:<18} (Prompt: {bp:4d} tok -> Target: {bt:4d} tok)")
            batcher = ElasticBucketBatcher(
                tokenizer, data_iter, batch_size=batch_size, total_window=total_window, buckets=buckets, framework="numpy", return_feedback=True, target_pad_id=-100
            )
        else:
            buckets = [("static", prompt_len, target_len)]
            batcher = ElasticBucketBatcher(
                tokenizer, data_iter, batch_size=batch_size, total_window=prompt_len + target_len, buckets=buckets, framework="numpy", return_feedback=True, target_pad_id=-100
            )

        q_depth = max(16, int(prefetch_queue_size))
        if not prefetch:
            return None, batcher
        prefetched = PrefetchedBatcher(batcher, queue_size=q_depth)
        print(f"⚡ Background Asynchronous Batch Prefetcher Active (Queue Depth: {q_depth} batches)")
        return None, prefetched

    except Exception as e:
        raise RuntimeError(
            f"❌ [DataStreamer Fatal] Online dataset '{dataset_source}' failed to initialize: {e}.\n"
            f"   Cleanly stopping training without falling back to mock data."
        ) from e


def _iter_curriculum_stage_segments(
    start_step: int,
    eff_batch_size: float,
    base_prompt_len: int,
    base_seq_len: int,
    context_curriculum: bool = False,
    context_stages: Optional[List[int]] = None,
    context_stage_steps: int = 100_000,
):
    """Yield `(steps_in_segment, tok_per_step)` pairs across curriculum stages from `start_step`.

    `steps_in_segment` is `None` for the final open-ended stage.
    """
    eff_bs = float(eff_batch_size)
    if eff_bs <= 0.0:
        return

    if not context_curriculum or not context_stages:
        yield None, max(1.0, eff_bs * float(base_prompt_len + base_seq_len))
        return

    stage_len_steps = max(1, int(context_stage_steps))
    clamped_start = max(0, int(start_step))
    curr_stage_idx = min(len(context_stages) - 1, clamped_start // stage_len_steps)
    elapsed = 0

    for s_idx in range(curr_stage_idx, len(context_stages)):
        s_len = context_stages[s_idx]
        s_tok_per_step = max(1.0, eff_bs * float(base_prompt_len + s_len))
        if s_idx == len(context_stages) - 1:
            yield None, s_tok_per_step
            return
        steps_left_in_stage = stage_len_steps - ((clamped_start + elapsed) % stage_len_steps)
        yield steps_left_in_stage, s_tok_per_step
        elapsed += steps_left_in_stage


def calculate_curriculum_aware_target_steps(
    target_budget: float,
    eff_batch_size: float,
    base_prompt_len: int,
    base_seq_len: int,
    context_curriculum: bool = False,
    context_stages: Optional[List[int]] = None,
    context_stage_steps: int = 100_000,
    start_step: int = 0,
) -> int:
    """Calculates exact steps required to ingest a target token budget,

    accounting for BOS-only prompts in pretraining and expanding context
    windows across curriculum stages.
    """
    if target_budget <= 0.0 or float(eff_batch_size) <= 0.0:
        return 0

    rem = float(target_budget)
    tot_steps = 0

    for steps_cap, s_tok_per_step in _iter_curriculum_stage_segments(
        start_step=start_step,
        eff_batch_size=eff_batch_size,
        base_prompt_len=base_prompt_len,
        base_seq_len=base_seq_len,
        context_curriculum=context_curriculum,
        context_stages=context_stages,
        context_stage_steps=context_stage_steps,
    ):
        if steps_cap is None:
            tot_steps += int(math.ceil(rem / s_tok_per_step))
            break
        stage_cap_tok = float(steps_cap) * s_tok_per_step
        if rem <= stage_cap_tok:
            tot_steps += int(math.ceil(rem / s_tok_per_step))
            break
        tot_steps += steps_cap
        rem -= stage_cap_tok
    return tot_steps


def calculate_curriculum_window_tokens(
    start_step: int,
    end_step: int,
    eff_batch_size: float,
    base_prompt_len: int,
    base_seq_len: int,
    context_curriculum: bool = False,
    context_stages: Optional[List[int]] = None,
    context_stage_steps: int = 100_000,
) -> float:
    """Calculate nominal tokens ingested over `[start_step, end_step)` under the stage schedule."""
    steps_rem = max(0, int(end_step) - int(start_step))
    if steps_rem <= 0 or float(eff_batch_size) <= 0.0:
        return 0.0

    total_tokens = 0.0
    for steps_cap, s_tok_per_step in _iter_curriculum_stage_segments(
        start_step=start_step,
        eff_batch_size=eff_batch_size,
        base_prompt_len=base_prompt_len,
        base_seq_len=base_seq_len,
        context_curriculum=context_curriculum,
        context_stages=context_stages,
        context_stage_steps=context_stage_steps,
    ):
        take = steps_rem if steps_cap is None else min(steps_rem, steps_cap)
        total_tokens += float(take) * s_tok_per_step
        steps_rem -= take
        if steps_rem <= 0:
            break
    return total_tokens


def calibrate_curriculum_total_steps(
    step: int,
    start_step: int,
    cumulative_tokens: int,
    resumed_cum_tokens: int,
    target_token_budget: float,
    eff_batch_size: float,
    base_prompt_len: int,
    base_seq_len: int,
    context_curriculum: bool = False,
    context_stages: Optional[List[int]] = None,
    context_stage_steps: int = 100_000,
    min_empirical_steps: int = 20,
) -> int:
    """Recalibrate campaign `total_steps` at `step` across remaining curriculum stages.

    Scales the nominal effective batch size by `observed_tokens / nominal_tokens` over
    `[start_step, step)` once `min_empirical_steps` have elapsed, avoiding Stage-0 linear
    overestimation across upcoming longer-context curriculum stages.
    """
    toks_left = max(0.0, float(target_token_budget) - float(cumulative_tokens))
    if toks_left <= 0.0:
        return int(step)

    steps_done = max(0, int(step) - int(start_step))
    toks_done = max(0, int(cumulative_tokens) - int(resumed_cum_tokens))
    calibrated_eff_batch = float(eff_batch_size)

    if steps_done >= min_empirical_steps and toks_done > 0:
        nominal_done = calculate_curriculum_window_tokens(
            start_step=start_step,
            end_step=step,
            eff_batch_size=eff_batch_size,
            base_prompt_len=base_prompt_len,
            base_seq_len=base_seq_len,
            context_curriculum=context_curriculum,
            context_stages=context_stages,
            context_stage_steps=context_stage_steps,
        )
        if nominal_done > 0.0:
            calibrated_eff_batch *= float(toks_done) / nominal_done

    rem_steps = calculate_curriculum_aware_target_steps(
        target_budget=toks_left,
        eff_batch_size=calibrated_eff_batch,
        base_prompt_len=base_prompt_len,
        base_seq_len=base_seq_len,
        context_curriculum=context_curriculum,
        context_stages=context_stages,
        context_stage_steps=context_stage_steps,
        start_step=step,
    )
    return int(step) + rem_steps


def cap_micro_batch_for_seq(
    cur_bs: int,
    seq_val: int,
    autotuner_verified_batch: Optional[int] = None,
    autotuner_verified_seq: int = 0,
    remat_matches_verified: bool = False,
) -> int:
    """Caps micro-batch tokens for un-tuned or expanded-window safety without overriding an AutoTuner-verified winner."""
    cur_bs_i = max(1, int(cur_bs))
    seq_i = max(1, int(seq_val))
    if (
        remat_matches_verified
        and autotuner_verified_batch is not None
        and int(autotuner_verified_batch) > 0
        and cur_bs_i <= int(autotuner_verified_batch)
        and seq_i <= int(autotuner_verified_seq)
    ):
        return cur_bs_i
    max_toks = 16384 if seq_i >= 4096 else 65536
    if cur_bs_i * seq_i <= max_toks:
        return cur_bs_i
    capped = max(1, max_toks // seq_i)
    if capped >= 16:
        capped = (capped // 16) * 16
    elif capped >= 8:
        capped = (capped // 8) * 8
    return capped


def resolve_resumed_cumulative_tokens(
    ckpt_cum_tokens: int,
    start_step: int,
    tokens_per_step_index: int,
    remote_tracker: Optional[Dict[str, Any]] = None,
    tokens_per_opt_step: Optional[int] = None,
    ckpt_loss_tokens: int = 0,
    ckpt_prompt_tokens: int = 0,
    min_expected_tokens_per_step: Optional[int] = None,
) -> Tuple[int, str]:
    """Safely resolve cumulative ingested tokens on checkpoint resumption.

    Rules:
    1. Positive checkpoint token counts (`ckpt_cum_tokens > 0`) are ground truth
       measured by `_count_real_tokens`, UNLESS contaminated by the legacy Colab
       `< start_step * 32768` 8x inflation bug (detected when `ckpt_cum_tokens` exceeds
       authentic `ckpt_loss_tokens + ckpt_prompt_tokens` by >2x or has zero loss/prompt
       breakdown while sitting near the 8x-inflated `start_step * 131072` ceiling).
    2. Remote `bioflo.in` tracker only advances `ckpt_cum_tokens` when `ckpt_cum_tokens <= 0`
       OR when the remote value is plausibly consistent with step advancement beyond
       `start_step` (rejecting stale 8x-inflated remote entries at the same/earlier step).
    3. Step-based fallback (`start_step * tokens_per_step_index`) runs ONLY when neither
       the checkpoint nor the remote tracker has any recorded token count (`<= 0`).
    """
    ckpt_tok = max(0, int(ckpt_cum_tokens or 0))
    step_val = max(0, int(start_step or 0))
    per_idx = max(1, int(tokens_per_step_index or 1))
    per_opt = max(per_idx, int(tokens_per_opt_step or per_idx))
    loss_plus_prompt = max(0, int(ckpt_loss_tokens or 0)) + max(0, int(ckpt_prompt_tokens or 0))
    repaired_contamination = False

    # Detect and repair checkpoints/trackers contaminated by the legacy 8x Local-SGD->Colab inflation:
    # Authentic Kaggle Local-SGD checkpoints advance by ~16,392 tokens per step index (micro_bs=8 * 2049),
    # whereas the legacy Colab heuristic inflated `cumulative_tokens` ~8x to `start_step * 131,072`
    # while leaving `cumulative_loss_tokens` + `cumulative_prompt_tokens` at 0 (or at the small post-resume delta).
    if ckpt_tok > 0 and step_val > 0:
        local_sgd_est = step_val * 16_392
        inflated_floor = step_val * 65_536
        if loss_plus_prompt > 0 and ckpt_tok > int(loss_plus_prompt * 2.5) and ckpt_tok >= inflated_floor:
            if loss_plus_prompt >= int(local_sgd_est * 0.5):
                ckpt_tok = loss_plus_prompt
            else:
                # `loss_plus_prompt` only recorded tokens after a Colab resume from a bare bundle
                ckpt_tok = local_sgd_est + loss_plus_prompt
            repaired_contamination = True
        elif loss_plus_prompt > 0 and ckpt_tok > int(loss_plus_prompt * 1.10) and loss_plus_prompt >= int(local_sgd_est * 0.5):
            # Repair checkpoints whose cumulative_tokens was inflated >10% above Loss+Prompt
            # (e.g. from prior remote_tracker overrides on disconnected runs)
            ckpt_tok = loss_plus_prompt
            repaired_contamination = True
        elif loss_plus_prompt == 0 and ckpt_tok >= inflated_floor and per_idx > 32_768:
            ckpt_tok = local_sgd_est
            repaired_contamination = True

    remote_cum = 0
    remote_step = 0
    if isinstance(remote_tracker, dict):
        try:
            remote_cum = max(0, int(remote_tracker.get("cumulative_tokens", 0) or 0))
        except Exception:
            remote_cum = 0
        try:
            remote_step = max(0, int(remote_tracker.get("step", 0) or 0))
        except Exception:
            remote_step = 0

    resolved = ckpt_tok
    if repaired_contamination:
        source = "repaired_8x_contamination"
    else:
        source = "checkpoint" if ckpt_tok > 0 else "zero"

    if remote_cum > ckpt_tok and not repaired_contamination:
        if ckpt_tok <= 0:
            if step_val > 0 and remote_cum >= step_val * 65_536 and loss_plus_prompt < step_val * 32_768:
                resolved = (step_val * 16_392) + loss_plus_prompt
                source = "repaired_8x_contamination"
            else:
                resolved = remote_cum
                source = "remote"
        else:
            # Checkpoint has its own authentic cumulative_tokens matching the restored weights;
            # never inflate RealTok with un-checkpointed remote tracker pings from a lost/stuck run.
            source = "checkpoint_guarded"

    if (
        min_expected_tokens_per_step is not None
        and int(min_expected_tokens_per_step) > 0
        and step_val > 0
        and not repaired_contamination
    ):
        step_floor = int(step_val) * int(min_expected_tokens_per_step)
        if resolved < int(step_floor * 0.85):
            resolved = step_floor
            source = "recovered_under_count"

    if resolved <= 0 and step_val > 0:
        resolved = int(step_val) * int(per_idx)
        source = "step_fallback"

    return resolved, source


# Shared donated-buffer OOM guard imported from `src.jax.oom_recovery` as `_assert_live_donated_buffers`.


def main(args=None):
    if args is None:
        args = parse_args()

    # 0. Hugging Face Authentication & Token Resolution
    from src.hf_utils import setup_hf_token
    setup_hf_token(getattr(args, "hf_token", None), verbose=True)

    # Graceful shutdown handler
    shutdown_requested = False

    def sig_handler(sig, frame):
        nonlocal shutdown_requested
        print(f"\n⚠️ Caught signal {sig}. Requesting graceful shutdown...")
        shutdown_requested = True

    signal.signal(signal.SIGINT, sig_handler)
    signal.signal(signal.SIGTERM, sig_handler)

    # Sequence Length Transition & Context Budget Progression
    initial_seq_len = args.seq_len
    target_seq_len = getattr(args, "target_seq_len", None)
    seq_trans_steps = getattr(args, "seq_transition_steps", 0)

    if target_seq_len is not None and target_seq_len > args.seq_len:
        if seq_trans_steps <= 0:
            print(f"\n🔄 [Sequence Transition] Advancing target sequence length immediately from {args.seq_len} -> {target_seq_len} tokens for deep reasoning!")
            args.seq_len = target_seq_len
        else:
            print(f"\n🔄 [Sequence Transition Scheduled] Gradual transition planned from {args.seq_len} -> {target_seq_len} tokens over {seq_trans_steps:,} steps.")

    if args.total_window in (288, 768) and (args.seq_len != 512 or args.prompt_len != 256):
        args.total_window = args.prompt_len + args.seq_len

    # 1. Hardware Platform, Distributed Coordinator & Devices
    maybe_initialize_distributed(verbose=True)
    devices = jax.devices()
    backend = jax.default_backend().upper()
    dev_kind = devices[0].device_kind.lower() if devices else ""
    num_devices = len(devices)

    # Resolve 'auto' preset based on active hardware
    if getattr(args, "preset", "tpu_v5e_1") == "auto":
        dev_name = devices[0].device_kind.lower() if devices else ""
        if "v6" in dev_name or "trillium" in dev_name:
            args.preset = "tpu_v6e_1"
        elif "v5" in dev_name:
            args.preset = "tpu_v5e_1"
        else:
            args.preset = "v5_small"

    target_dtype, dtype_str = resolve_jax_compute_dtype(args.dtype)

    # Enable persistent XLA compilation cache so TPU/GPU restarts load compiled binaries in seconds
    xla_cache_dir = os.environ.get("JAX_COMPILATION_CACHE_DIR") or os.path.join(
        os.path.abspath(args.checkpoint_dir), ".xla_cache"
    )
    xla_cache_active = None
    try:
        os.makedirs(xla_cache_dir, exist_ok=True)
        jax.config.update("jax_compilation_cache_dir", xla_cache_dir)
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 2.0)
        xla_cache_active = xla_cache_dir
    except Exception:
        try:
            fallback_cache = "/tmp/cerebro_xla_cache"
            os.makedirs(fallback_cache, exist_ok=True)
            jax.config.update("jax_compilation_cache_dir", fallback_cache)
            jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
            jax.config.update("jax_persistent_cache_min_compile_time_secs", 2.0)
            xla_cache_active = fallback_cache
        except Exception:
            xla_cache_active = None

    print("=" * 80)
    print("⚡ CEREBROSPHEROID V5: PURE JAX HIGH-THROUGHPUT ENGINE")
    print("=" * 80)
    print(f"JAX Version     : {jax.__version__}")
    print(f"JAX Backend     : {backend}")
    print(f"Active Devices  : {num_devices} x {devices[0].device_kind}")
    print(f"Precision       : {dtype_str}")
    print(f"Preset Target   : {args.preset}")
    print(f"Destination Dir : {args.checkpoint_dir}")
    if xla_cache_active:
        print(f"XLA Disk Cache  : {xla_cache_active}")
    print("=" * 80)

    # 2. Model Configuration & Parameters
    config_preset = "v5_small" if args.preset in ("tpu_v5e_1", "tpu_v6e_1", "tpu_v6e") else args.preset
    if config_preset not in PRESETS_V5:
        config_preset = "v5_small"
    cfg_kwargs = PRESETS_V5[config_preset].copy()
    from src.v5_config import resolve_long_context_rope_theta
    cfg_kwargs["use_rope"] = bool(args.use_rope)
    cfg_kwargs["max_phase_steps"] = int(args.max_phase_steps)
    if getattr(args, "sensory_position_steps", None) is not None:
        cfg_kwargs["sensory_position_steps"] = int(args.sensory_position_steps)
    eff_max_seq = max(
        int(getattr(args, "max_seq_len", 2048) or 2048),
        int(args.total_window or 2048),
        int(args.seq_len or 2048),
        int(args.max_phase_steps),
        int(getattr(args, "sensory_position_steps", 2048) or 2048),
    )
    cfg_kwargs["max_seq_len"] = eff_max_seq
    if getattr(args, "rope_theta", None) is not None:
        cfg_kwargs["rope_theta"] = float(args.rope_theta)
    elif eff_max_seq > 32768:
        cfg_kwargs["rope_theta"] = max(
            float(cfg_kwargs.get("rope_theta", 500000.0)),
            resolve_long_context_rope_theta(eff_max_seq),
        )
    if getattr(args, "num_mtp_heads", None) is not None:
        cfg_kwargs["num_mtp_heads"] = args.num_mtp_heads
    if getattr(args, "use_adaptive_thinking", None) is not None:
        cfg_kwargs["use_adaptive_thinking"] = args.use_adaptive_thinking
    if getattr(args, "thinking_cycles", None) is not None:
        cfg_kwargs["thinking_cycles"] = args.thinking_cycles
    if getattr(args, "max_thinking_cycles", None) is not None:
        cfg_kwargs["max_thinking_cycles"] = args.max_thinking_cycles
    if getattr(args, "thinking_bptt_cycles", None) is not None:
        cfg_kwargs["thinking_bptt_cycles"] = max(0, int(args.thinking_bptt_cycles))
    if getattr(args, "vocab_size", None) is not None:
        cfg_kwargs["vocab_size"] = int(args.vocab_size)
    cfg_kwargs["use_selective_loss"] = bool(getattr(args, "selective_loss", False))
    cfg_kwargs["selective_focal_gamma"] = float(getattr(args, "selective_focal_gamma", 0.5))
    cfg_kwargs["selective_noise_cap"] = float(getattr(args, "selective_noise_cap", 8.5))
    cfg_kwargs["z_loss_weight"] = float(getattr(args, "z_loss_weight", 0.0))
    cfg_kwargs["shortcut_dropout_rate"] = float(getattr(args, "shortcut_dropout_rate", 0.25))
    cfg_kwargs["sync_inward_alpha_min"] = float(getattr(args, "sync_inward_alpha_min", -0.5))
    cfg_kwargs["shortcut_mix_max"] = float(getattr(args, "shortcut_mix_max", 0.20))
    cfg_kwargs["shortcut_gate_min"] = float(getattr(args, "shortcut_gate_min", -2.5))
    cfg_kwargs["shortcut_gate_max"] = float(getattr(args, "shortcut_gate_max", 2.0))
    cfg_kwargs["shortcut_flux_cap"] = float(getattr(args, "shortcut_flux_cap", 4.0))
    cfg_kwargs["shell_gain_min"] = float(getattr(args, "shell_gain_min", 0.20))
    cfg_kwargs["shell_balance_loss_weight"] = float(getattr(args, "shell_balance_loss_weight", 0.01))
    if getattr(args, "use_dynamic_mot", None) is not None:
        cfg_kwargs["use_dynamic_mot"] = bool(args.use_dynamic_mot)
    if getattr(args, "mot_token_top_k", None) is not None:
        cfg_kwargs["mot_token_top_k"] = int(args.mot_token_top_k)
    if getattr(args, "mot_block_top_k", None) is not None:
        cfg_kwargs["mot_block_top_k"] = int(args.mot_block_top_k)
    cfg_kwargs["mot_balance_loss_weight"] = float(getattr(args, "mot_balance_loss_weight", 0.01))
    if getattr(args, "shortcut_rank", None) is not None:
        cfg_kwargs["shortcut_rank"] = int(args.shortcut_rank)
    cfg_kwargs["shortcut_logit_softcap"] = float(getattr(args, "shortcut_logit_softcap", 4.0))
    if getattr(args, "shortcut_max_span", None) is not None:
        cfg_kwargs["shortcut_max_span"] = int(args.shortcut_max_span)
    if getattr(args, "use_outward_only_tracts", None) is not None:
        cfg_kwargs["use_outward_only_tracts"] = bool(args.use_outward_only_tracts)
    if getattr(args, "use_convex_inward_cascade", None) is not None:
        cfg_kwargs["use_convex_inward_cascade"] = bool(args.use_convex_inward_cascade)
    if getattr(args, "use_balanced_shell_readout", None) is not None:
        cfg_kwargs["use_balanced_shell_readout"] = bool(args.use_balanced_shell_readout)
    if getattr(args, "use_shortcut_fast_exit", None) is not None:
        cfg_kwargs["use_shortcut_fast_exit"] = bool(args.use_shortcut_fast_exit)
    cfg_kwargs["shortcut_fast_exit_threshold"] = float(getattr(args, "shortcut_fast_exit_threshold", 0.75))
    cfg_kwargs["shortcut_fast_exit_ce_pivot"] = float(getattr(args, "shortcut_fast_exit_ce_pivot", 1.5))
    cfg_kwargs["shortcut_fast_exit_loss_weight"] = float(getattr(args, "shortcut_fast_exit_loss_weight", 0.05))
    cfg_kwargs["shortcut_fast_exit_max_rate"] = float(getattr(args, "shortcut_fast_exit_max_rate", 0.50))
    engram_flag = str(getattr(args, "engram", "off") or "off").strip().lower()
    engram_cartridge_path = getattr(args, "engram_cartridge", None)
    if engram_cartridge_path:
        from src.jax.engram_cartridge import inspect_engram_cartridge
        _cart_info = inspect_engram_cartridge(engram_cartridge_path)
        cfg_kwargs["use_engram"] = True
        if _cart_info.get("engram_preset") and _cart_info["engram_preset"] != "custom":
            cfg_kwargs["engram_preset"] = _cart_info["engram_preset"]
        elif engram_flag not in ("off", "none", "false", "0"):
            from src.v5_config import normalize_engram_preset_name
            cfg_kwargs["engram_preset"] = normalize_engram_preset_name(engram_flag)
        cfg_kwargs["engram_head_dim"] = int(_cart_info.get("engram_head_dim", 64))
        cfg_kwargs["engram_gate_init"] = float(getattr(args, "engram_gate_init", -4.0))
        cfg_kwargs["engram_always_project"] = True
    elif engram_flag not in ("off", "none", "false", "0"):
        from src.v5_config import normalize_engram_preset_name, resolve_engram_layout
        cfg_kwargs["use_engram"] = True
        cfg_kwargs["engram_preset"] = normalize_engram_preset_name(engram_flag)
        cfg_kwargs["engram_gate_init"] = float(getattr(args, "engram_gate_init", -4.0))
        if bool(getattr(args, "engram_always_project", False)):
            cfg_kwargs["engram_always_project"] = True
    cfg_kwargs = apply_from_scratch_arch_upgrades(cfg_kwargs, args)
    config = JAXConfigV5(**cfg_kwargs)
    from src.jax.spheroid_optimizer import is_manifold_operator, VOCAB_KEYS

    def _init_params_host_safe(cfg_obj):
        # Allocate large packed Engram tables (1.5B–3.2B) on host CPU first so TPU 0 never OOMs
        # before 2D FSDP sharding places 1/N of the table on each chip.
        if getattr(cfg_obj, "use_engram", False) and backend.lower() != "cpu":
            cpu_devs = jax.devices("cpu")
            if cpu_devs:
                with jax.default_device(cpu_devs[0]):
                    p_raw, b_raw = init_params_v5(jax.random.PRNGKey(42), cfg_obj)
                    p_cast = {
                        k: (v.astype(target_dtype) if (is_manifold_operator(k, v) or k in VOCAB_KEYS) else v.astype(jnp.float32))
                        for k, v in p_raw.items()
                    }
                    return p_cast, b_raw
        p_raw, b_raw = init_params_v5(jax.random.PRNGKey(42), cfg_obj)
        p_cast = {
            k: (v.astype(target_dtype) if (is_manifold_operator(k, v) or k in VOCAB_KEYS) else v.astype(jnp.float32))
            for k, v in p_raw.items()
        }
        return p_cast, b_raw

    params, buffers = _init_params_host_safe(config)

    total_params = sum(p.size for p in params.values())
    engram_table_params = int(params["engram.table.weight"].size) if "engram.table.weight" in params else 0
    active_compute = sum(p.size for k, p in params.items() if ("embedding" not in k and k != "engram.table.weight"))
    _bptt_c = int(getattr(config, "thinking_bptt_cycles", 0))
    _bptt_str = f" (BPTT last {_bptt_c})" if _bptt_c > 0 else ""
    print(f"\nModel Config    : {args.preset} | Shells: {config.num_shells} | Surface Dim: {config.surface_dim} | Radial Dim: {config.radial_dim} | Thinking Cycles: {config.thinking_cycles}{_bptt_str}")
    _b_src_np = np.asarray(jax.device_get(buffers[0]))
    _b_dst_np = np.asarray(jax.device_get(buffers[1]))
    _b_inward = int(np.sum(_b_src_np >= _b_dst_np))
    _b_outward = int(np.sum(_b_src_np < _b_dst_np))
    print(f"Axonal Tracts   : {config.num_shortcut_tracts} total ({_b_outward} outward, {_b_inward} inward) | outward_only={bool(getattr(config, 'use_outward_only_tracts', False))}")
    print(f"Total Parameters: {total_params:,} (~{total_params/1e6:.1f}M)")
    print(f"Active Compute  : {active_compute:,} (~{active_compute/1e6:.1f}M) ({active_compute/total_params*100:.2f}%)")
    if getattr(config, "use_engram", False) and engram_table_params > 0:
        from src.v5_config import resolve_engram_layout as _res_eg_lay
        _eg_lay = _res_eg_lay(config)
        print(
            f"Engram Memory   : {_eg_lay['preset']} | {_eg_lay['num_heads']} heads x {_eg_lay['head_dim']} dim = {_eg_lay['out_dim']} "
            f"| {_eg_lay['total_prime_rows']:,} prime rows ({_eg_lay['padded_rows']:,} aligned) "
            f"| {engram_table_params/1e9:.3f}B sparse params | GateInit={config.engram_gate_init:.1f}"
        )
    opt_mem_mode = getattr(args, "opt_memory_mode", "compact")
    print(
        f"Optimizer       : {args.optimizer.upper()} ("
        f"{f'SCMER (Polar NS-5 + Spectral Clamp + Selective Cosine Margin) | MemMode={opt_mem_mode}' if args.optimizer in ('spheroid', 'scmer') else 'Optax AdamW'})"
    )

    # 3. Tokenizer (validate vocabulary compatibility upfront across all data paths)
    from src.jax.data_streamer import validate_tokenizer_vocab

    tokenizer = build_tokenizer(args.tokenizer_name)
    validate_tokenizer_vocab(tokenizer, config.vocab_size)
    pad_id = getattr(tokenizer, "pad_token_id", 0) or 0

    # 5. Checkpoint Manager & Resumption
    args.cloud_token = get_sync_token(args.cloud_token)
    os.environ["BIOFLO_SYNC_TOKEN"] = args.cloud_token
    os.environ["CEREBRO_SYNC_TOKEN"] = args.cloud_token
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.scratch_dir, exist_ok=True)
    os.environ.setdefault("CEREBRO_AUTOTUNE_CACHE_DIR", args.checkpoint_dir)

    cloud_save_interval_sec: Optional[float] = (
        float(args.cloud_save_hours) * 3600.0
        if getattr(args, "cloud_save_hours", None) is not None
        else (
            float(args.cloud_save_minutes) * 60.0
            if getattr(args, "cloud_save_minutes", 5.0) is not None and float(args.cloud_save_minutes) > 0.0
            else None
        )
    )
    ckpt_mgr = AsyncCheckpointManager(
        local_dir=args.scratch_dir,
        target_dir=args.checkpoint_dir,
        cloud_sync=args.cloud_sync,
        cloud_url=args.cloud_url,
        cloud_token=args.cloud_token,
        min_cloud_upload_interval_sec=float(cloud_save_interval_sec) if cloud_save_interval_sec is not None else 120.0,
        cloud_weights_only=args.cloud_weights_only,
        save_optimizer_state=args.save_optimizer_state,
    )

    start_step = 0
    best_eval_loss = float("inf")
    last_eval_loss = float("inf")
    initial_ema_loss: Optional[float] = None
    sync_model_name = getattr(args, "sync_model", None) or ("v5_small" if args.preset in ("tpu_v5e_1", "tpu_v6e_1", "tpu_v6e") else args.preset)
    local_latest = os.path.join(args.checkpoint_dir, f"{args.preset}_latest.safetensors")
    fallback_latest = os.path.join(args.checkpoint_dir, f"{sync_model_name}_latest.safetensors")
    legacy_local_latest = os.path.join(args.checkpoint_dir, f"{args.preset}_latest.pt")
    legacy_fallback_latest = os.path.join(args.checkpoint_dir, f"{sync_model_name}_latest.pt")

    # 5.1 Run Identification (strictly link token ingestion and telemetry to model and run)
    run_id_file = os.path.join(args.checkpoint_dir, "run_id.txt")
    if getattr(args, "run_id", None):
        run_id = str(args.run_id).strip()
    elif not args.from_scratch and os.path.exists(run_id_file):
        try:
            with open(run_id_file, "r") as rf:
                run_id = rf.read().strip()
        except Exception:
            run_id = f"run_{sync_model_name}_{int(time.time())}"
    else:
        run_id = f"run_{sync_model_name}_{int(time.time())}"

    try:
        with open(run_id_file, "w") as rf:
            rf.write(run_id)
    except Exception:
        pass
    print(f"Active Campaign : Model='{sync_model_name}', Run='{run_id}'")

    # Checkpoint Restoration or Clean Scratch Start
    if args.from_scratch:
        print("\n🌱 [from_scratch=True] Initializing clean Step 0 training with random orthogonal weights (zero foundation copying)!")
        start_step = 0
        best_eval_loss = float("inf")
        last_eval_loss = float("inf")
        # Clean local target checkpoints if present to prevent accidental mixing
        for old_f in [
            local_latest,
            fallback_latest,
            legacy_local_latest,
            legacy_fallback_latest,
            os.path.join(args.checkpoint_dir, f"{args.preset}_best.safetensors"),
            os.path.join(args.checkpoint_dir, f"{args.preset}_best.pt"),
        ]:
            for rem in (
                old_f,
                old_f.replace(".safetensors", ".opt.safetensors"),
                old_f.replace(".safetensors", ".json").replace(".pt", ".json"),
            ):
                if os.path.exists(rem):
                    try:
                        os.remove(rem)
                    except Exception:
                        pass

        # Fix starting model at Step 0 (native Safetensors)
        step0_meta = {
            "step": 0,
            "loss": float("inf"),
            "eval_loss": float("inf"),
            "use_bidirectional_tracts": False if getattr(config, "use_outward_only_tracts", False) else config.use_bidirectional_tracts,
            "use_outward_only_tracts": bool(getattr(config, "use_outward_only_tracts", False)),
            "config": dataclasses.asdict(config) if dataclasses.is_dataclass(config) else config,
            "tokens_by_dataset": {},
            "lifetime_tokens": 0,
            "sync_model": sync_model_name,
            "run_id": run_id,
        }
        step0_fname = f"{args.preset}_step0.safetensors"
        step0_path = os.path.join(args.checkpoint_dir, step0_fname)
        save_jax_safetensors(params, buffers, local_latest, meta=step0_meta)
        save_jax_safetensors(params, buffers, step0_path, meta=step0_meta)
        print(f"📦 [Starting Model Fixed] Clean base architecture saved at Step 0 (Safetensors):\n   ├─ {local_latest}\n   └─ {step0_path}")

        if args.cloud_sync:
            try:
                # 1. Reset remote token tracker online for this model & run
                push_remote_token_tracker(
                    model=sync_model_name,
                    cumulative_tokens=0,
                    target_tokens=getattr(args, "target_tokens", 41_400_000_000),
                    tokens_by_dataset={},
                    effective_batch_size=args.effective_batch_size,
                    step=0,
                    loss=0.0,
                    run_id=run_id,
                    url=args.cloud_url,
                    token=args.cloud_token,
                    force_reset=True,
                )
                print(f"🌐 [cloud_sync] Online token counter reset to 0 for Model='{sync_model_name}', Run='{run_id}'")
            except Exception as e_tok:
                print(f"⚠️ [cloud_sync] Notice on initial token counter reset: {e_tok}")

            try:
                step0_stage = f"{local_latest}.upload.{os.getpid()}.{time.time_ns()}.safetensors.zip"
                save_jax_cloud_bundle(params, buffers, step0_stage, meta=step0_meta)
                push_checkpoint_async(
                    step0_stage,
                    step=0,
                    loss=9.9999,
                    target_type="latest",
                    model=sync_model_name,
                    url=args.cloud_url,
                    token=args.cloud_token,
                )
                print(f"☁️ [cloud_sync] Fixed starting model registered on bioflo.in for model='{sync_model_name}' at Step 0.")
            except Exception as e_sync:
                print(f"⚠️ [cloud_sync] Notice on initial step 0 save: {e_sync}")
    else:
        # Cloud sync pull if active (pick whichever slot — named or root — has highest step)
        if args.cloud_sync:
            try:
                print(f"\n[cloud_sync] Checking remote manifest on bioflo.in for {args.preset}...")
                remote_manifest = check_remote_manifest(sync_model_name, url=args.cloud_url, token=args.cloud_token)
                if not remote_manifest and sync_model_name != args.preset:
                    remote_manifest = check_remote_manifest(args.preset, url=args.cloud_url, token=args.cloud_token)
                if remote_manifest:
                    slot_model, remote_step, remote_loss = select_highest_step_slot(
                        remote_manifest, sync_model_name, args.resume_target
                    )
                    if remote_step > 0:
                        # Safety Override: If 'best' was requested but 'latest' is significantly ahead,
                        # prevent accidental regression (e.g. starting back at 586k when 666k is available)
                        if args.resume_target == "best":
                            _, latest_step, _ = select_highest_step_slot(
                                remote_manifest, sync_model_name, "latest"
                            )
                            if latest_step > remote_step + 5000:
                                print(
                                    f"🛡️ [SAFETY OVERRIDE] 'best.pt' (Step {remote_step:,}) is >5,000 steps behind 'latest.pt' (Step {latest_step:,})!\n"
                                    f"   Automatically switching resumption to 'latest.pt' to prevent step regression."
                                )
                                args.resume_target = "latest"
                                slot_model, remote_step, remote_loss = select_highest_step_slot(
                                    remote_manifest, sync_model_name, "latest"
                                )

                        print(
                            f"🔎 [cloud_sync] Selected remote slot model={slot_model or 'root'} "
                            f"(Step {remote_step:,}, Loss {remote_loss:.4f}) for {args.resume_target}.pt"
                        )
                        target_dest = os.path.join(args.checkpoint_dir, f"{args.preset}_{args.resume_target}.pt")
                        pulled_ok = pull_checkpoint(
                            target_dest,
                            target_type=args.resume_target,
                            model=slot_model,
                            url=args.cloud_url,
                            token=args.cloud_token,
                        )
                        if pulled_ok and os.path.exists(target_dest):
                            local_latest = target_dest
                            print(f"✓ Restored latest checkpoint from cloud hub: {target_dest}")
                        else:
                            # Autonomous Fallback: If primary target fails or is corrupted, try the alternative slot ('best' vs 'latest')
                            alt_target = "best" if args.resume_target == "latest" else "latest"
                            alt_slot_model, alt_step, alt_loss = select_highest_step_slot(
                                remote_manifest, sync_model_name, alt_target
                            )
                            if alt_step > 0:
                                print(
                                    f"⚠️ [cloud_sync] Primary slot '{args.resume_target}.pt' failed verification. "
                                    f"Falling back to candidate '{alt_target}.pt' (Step {alt_step:,}, Loss {alt_loss:.4f})..."
                                )
                                alt_dest = os.path.join(args.checkpoint_dir, f"{args.preset}_{alt_target}.pt")
                                alt_ok = pull_checkpoint(
                                    alt_dest,
                                    target_type=alt_target,
                                    model=alt_slot_model,
                                    url=args.cloud_url,
                                    token=args.cloud_token,
                                )
                                if alt_ok and os.path.exists(alt_dest):
                                    local_latest = alt_dest
                                    dest_latest = os.path.join(args.checkpoint_dir, f"{args.preset}_latest.pt")
                                    if os.path.abspath(alt_dest) != os.path.abspath(dest_latest):
                                        try:
                                            shutil.copyfile(alt_dest, dest_latest)
                                            local_latest = dest_latest
                                        except Exception:
                                            pass
                                    print(f"✓ Restored alternative candidate checkpoint from cloud hub: {alt_dest}")
                    else:
                        print(f"ℹ️ [cloud_sync] No existing checkpoint on bioflo.in for {args.preset} (Step 0). Ready for clean training.")
            except Exception as e:
                print(f"⚠️ [cloud_sync] Notice: {e}")

        # Check if an existing checkpoint for THIS preset is already present (local or restored from cloud)
        # Priority: Always pick the checkpoint with the highest step number in checkpoint_dir
        discovered_ckpt = None
        existing_preset_step = 0
        found_ckpt, found_step, found_loss = discover_latest_checkpoint(args.checkpoint_dir, preset=args.preset)
        if found_ckpt and found_step > 0:
            discovered_ckpt = found_ckpt
            existing_preset_step = found_step

        target_local = next(
            (p for p in (local_latest, fallback_latest, legacy_local_latest, legacy_fallback_latest) if os.path.exists(p)),
            None,
        )
        if target_local and os.path.exists(target_local):
            try:
                chk_test = load_raw_checkpoint_dict(target_local)
                step_t = int(chk_test.get("step", 0))
                if step_t > existing_preset_step:
                    existing_preset_step = step_t
                    discovered_ckpt = target_local
            except Exception:
                pass

        if existing_preset_step > 0:
            print(
                f"✓ Found existing training checkpoint for {args.preset} at Step {existing_preset_step:,} ({discovered_ckpt}).\n"
                f"   Resuming directly (foundation core re-copying completely bypassed to preserve trained weights)."
            )
        else:
            # Only if no active preset checkpoint exists, check for explicit foundation checkpoint
            candidate_init = getattr(args, "init_from_checkpoint", None)
            if candidate_init:
                repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                parent_dir = os.path.dirname(repo_root)
                archive_dir = os.path.join(parent_dir, "cerebro_checkpoints_archive")
                candidate_paths = [
                    candidate_init,
                    os.path.join(args.checkpoint_dir, candidate_init),
                    os.path.join(args.checkpoint_dir, f"{candidate_init}.pt"),
                    os.path.join("checkpoints", candidate_init),
                    os.path.join("checkpoints", f"{candidate_init}.pt"),
                    os.path.join(repo_root, "checkpoints", candidate_init),
                    os.path.join(repo_root, "checkpoints", f"{candidate_init}.pt"),
                    os.path.join(archive_dir, candidate_init),
                    os.path.join(archive_dir, f"{candidate_init}.pt"),
                    os.path.join(archive_dir, "archived_v5_small_runs", candidate_init),
                    os.path.join(archive_dir, "archived_v5_small_runs", f"{candidate_init}.pt"),
                    os.path.join(archive_dir, "archived_v5_small_runs", "v5_small_latest_step900k.pt")
                    if ("900" in str(candidate_init)) else None,
                    os.path.join(repo_root, "checkpoints", "v5_small_latest_step900k.pt")
                    if ("900" in str(candidate_init)) else None,
                ]
                for p in candidate_paths:
                    if p and os.path.exists(p):
                        discovered_ckpt = p
                        break

                # If explicit foundation checkpoint not found locally, pull it from bioflo.in
                if not discovered_ckpt and args.cloud_sync:
                    c_str = str(candidate_init).lower()
                    if "v5_micro" in c_str or "micro" in c_str:
                        pull_model = "v5_micro"
                    elif "v5_small" in c_str or "step920" in c_str or "step900" in c_str or "foundation" in c_str:
                        pull_model = "v5_small"
                    else:
                        pull_model = "v5_small" if args.preset in ("tpu_v5e_1", "tpu_v6e_1", "tpu_v6e") else args.preset
                    dest_file = candidate_init if candidate_init.endswith((".pt", ".safetensors")) else f"{candidate_init}.pt"
                    dest_path = os.path.join(args.checkpoint_dir, dest_file)
                    print(f"🔄 [cloud_sync] Explicit foundation checkpoint '{candidate_init}' requested. Pulling model='{pull_model}' from bioflo.in...")
                    pulled_ok = pull_checkpoint(
                        dest_path,
                        target_type="best" if "best" in c_str else "latest",
                        model=pull_model,
                        url=args.cloud_url,
                        token=args.cloud_token,
                    )
                    if pulled_ok and os.path.exists(dest_path):
                        discovered_ckpt = dest_path
                        print(f"✓ Restored foundation checkpoint from cloud hub: {dest_path}")

                if discovered_ckpt:
                    print(f"📦 Loading base model weights from explicit checkpoint: {discovered_ckpt}")
                else:
                    print(f"⚠️ Explicit checkpoint '{candidate_init}' not found locally or on cloud hub. Searching default checkpoint paths...")

            if not discovered_ckpt:
                if not os.path.exists(local_latest) and os.path.exists(fallback_latest):
                    local_latest = fallback_latest
                if os.path.exists(local_latest):
                    discovered_ckpt = local_latest
                else:
                    found_ckpt, found_step, found_loss = discover_latest_checkpoint(args.checkpoint_dir, preset=args.preset)
                    if found_ckpt:
                        discovered_ckpt = found_ckpt

        if discovered_ckpt and os.path.exists(discovered_ckpt):
            try:
                ckpt = load_raw_checkpoint_dict(discovered_ckpt)
                start_step = int(ckpt.get("step", 0))
                saved_eval = float(ckpt.get("eval_loss", float("inf")))
                saved_train_loss = float(ckpt.get("loss", float("inf")))
                if saved_eval > 7.0 and saved_train_loss < 5.0:
                    best_eval_loss = float("inf")
                    last_eval_loss = float("inf")
                else:
                    best_eval_loss = saved_eval if math.isfinite(saved_eval) else saved_train_loss
                    last_eval_loss = best_eval_loss
                restored_ema = ckpt.get("ema_loss", ckpt.get("loss", ckpt.get("eval_loss", None)))
                if restored_ema is not None and math.isfinite(float(restored_ema)) and float(restored_ema) > 0.0:
                    initial_ema_loss = float(restored_ema)
                is_resuming_active = (existing_preset_step > 0 or not getattr(args, "from_scratch", False))
                if not getattr(args, "from_scratch", False):
                    cfg_kwargs, arch_changed = resolve_checkpoint_arch_overrides(ckpt, cfg_kwargs)
                    if getattr(args, "use_outward_only_tracts", None) is not None:
                        _cli_out = bool(args.use_outward_only_tracts)
                        if bool(cfg_kwargs.get("use_outward_only_tracts", False)) != _cli_out:
                            cfg_kwargs["use_outward_only_tracts"] = _cli_out
                            arch_changed = True
                    if arch_changed:
                        config = JAXConfigV5(**cfg_kwargs)
                        params, buffers = _init_params_host_safe(config)
                adapt_res = adapt_and_load_checkpoint_weights(
                    ckpt, params, target_dtype, config, buffers=buffers,
                    apply_net2net=False
                )
                if isinstance(adapt_res, tuple):
                    restored, buffers = adapt_res
                else:
                    restored = adapt_res
                # Rewire/verify axonal tract buffers: strip legacy inward bypasses (e.g. 14->3) when outward_only=True
                _ckpt_raw_st = ckpt.get("model_state") or ckpt.get("params") or ckpt.get("state_dict") or {}
                if bool(getattr(config, "use_outward_only_tracts", False)):
                    _cur_s = np.asarray(jax.device_get(buffers[0]))
                    _cur_d = np.asarray(jax.device_get(buffers[1]))
                    if int(np.sum(_cur_s >= _cur_d)) > 0:
                        from src.jax.v5_model import generate_small_world_indices as _gen_sw_out
                        buffers = _gen_sw_out(config.num_shells, config.num_shortcut_tracts, bidirectional=False, outward_only=True)
                    if isinstance(_ckpt_raw_st, dict) and "core.src_indices" in _ckpt_raw_st and "core.dst_indices" in _ckpt_raw_st:
                        _old_s = np.asarray(_ckpt_raw_st["core.src_indices"])
                        _old_d = np.asarray(_ckpt_raw_st["core.dst_indices"])
                        _old_inward = int(np.sum(_old_s >= _old_d))
                        if _old_inward > 0:
                            print(
                                f"✂️ [Outward-Only Rewire] Stripped {_old_inward}/{_old_s.size} legacy inward bypass tracts "
                                f"(e.g. 14->3) on resume -> strictly outward-only ({config.num_shortcut_tracts} outward, 0 inward)."
                            )
                            if "core.shortcut_gate" in params:
                                params["core.shortcut_gate"] = jnp.zeros_like(params["core.shortcut_gate"])
                params = {
                    k: (v.astype(target_dtype) if (is_manifold_operator(k, v) or k in VOCAB_KEYS) else v.astype(jnp.float32))
                    for k, v in params.items()
                }
                ema_info = f" (EMA: {initial_ema_loss:.4f})" if initial_ema_loss is not None else ""
                print(f"✓ Resumed from {os.path.basename(discovered_ckpt)} at Step {start_step:,} (Loss: {best_eval_loss:.4f}{ema_info})")
                if restored == len(params):
                    print(f"✅ Restored & adapted {restored}/{len(params)} parameter arrays into JAX engine (100% parity)!")
                else:
                    print(f"⚠️ Restored & adapted {restored}/{len(params)} parameter arrays into JAX engine ({len(params) - restored} missing).")
                
                # Campaign Reset: Keep weights, reset schedule & step counter when seeding from external foundation
                # model or from an earlier stage checkpoint whose sync_model differs from this campaign's sync_model.
                _ckpt_sync_model = str(ckpt.get("sync_model", "") or "").strip() if isinstance(ckpt, dict) else ""
                _is_cross_stage_seed = bool(_ckpt_sync_model and sync_model_name and (_ckpt_sync_model != sync_model_name))
                if getattr(args, "reset_step_counter", False):
                    if existing_preset_step > 0 and not _is_cross_stage_seed:
                        args.reset_step_counter = False
                        print(
                            f"ℹ️ [Resumption Safeguard] Preserving Step {start_step:,} and cumulative token budget "
                            f"for active {args.preset} run (reset_step_counter cleared on resumption)."
                        )
                    else:
                        start_step = 0
                        best_eval_loss = float("inf")
                        last_eval_loss = float("inf")
                        initial_ema_loss = None
                        print("🌱 [Campaign Reset Active] Step counter reset to 0! Calibrating fresh schedule from adapted base weights.")
                else:
                    pass
            except Exception as e:
                print(f"⚠️ Checkpoint load notice: {e}. Starting fresh.")

    if engram_cartridge_path:
        from src.jax.engram_cartridge import attach_engram_cartridge_to_params
        params, _cart_meta = attach_engram_cartridge_to_params(
            params,
            cartridge_path=engram_cartridge_path,
            config=config,
            target_dtype=target_dtype,
            ensure_adapter_proj=True,
            reset_adapter_if_missing_only=True,
        )
        _proj_shape = tuple(params["engram.proj.weight"].shape) if "engram.proj.weight" in params else None
        _freeze_tag = "FROZEN (shared immutable cartridge)" if getattr(args, "freeze_engram_table", False) else "TRAINABLE (warm-start refinement)"
        print(
            f"🔌 [Engram Cartridge Mounted] Loaded '{os.path.basename(engram_cartridge_path)}' "
            f"(preset={_cart_meta['engram_preset']}, {_cart_meta['total_params']/1e6:.1f}M params, source={_cart_meta['source_model']}) "
            f"-> Host {args.preset} adapter={_proj_shape} | Table: {_freeze_tag}"
        )

    if args.reset_best:
        best_eval_loss = float("inf")
        last_eval_loss = float("inf")
        print("🔄 [Benchmark Recalibration] Reset best_eval_loss tracker baseline.")

    # 5. Context Stage Curriculum & Horizon Sizing (2048 default; uncapped up to 1M tokens)
    from src.v5_config import MAX_CONTEXT_LENGTH as _MAX_CTX_LEN
    min_curriculum_window = min(_MAX_CTX_LEN, int(getattr(args, "min_context_window", 2048) or 2048))
    max_curriculum_window = min(_MAX_CTX_LEN, int(args.total_window or 2048))
    if getattr(args, "target_seq_len", None) is not None:
        _tgt_win = (
            int(args.target_seq_len)
            if not getattr(args, "prompt_len_explicit", False)
            else (int(args.prompt_len) + int(args.target_seq_len))
        )
        max_curriculum_window = min(_MAX_CTX_LEN, max(max_curriculum_window, _tgt_win))

    _candidate_stages = [512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576]
    context_stages = [w for w in _candidate_stages if w >= min_curriculum_window and w <= max_curriculum_window]
    if not context_stages:
        context_stages = [max_curriculum_window]

    if getattr(args, "context_curriculum", False):
        context_stage_steps = args.context_stage_steps if (getattr(args, "context_stage_steps", 0) and args.context_stage_steps > 0) else 100_000
        active_stage_idx = min(len(context_stages) - 1, start_step // context_stage_steps)
        args.total_window = context_stages[active_stage_idx]
        print(
            f"🌊 [Window Expansion Schedule (Step-Based)] Windows: {context_stages} tokens | {context_stage_steps:,} steps/window\n"
            f"   Initial Window Stage {active_stage_idx}: Input Window = {args.total_window} tokens"
        )
    else:
        context_stage_steps = max(1, args.total_steps)
        active_stage_idx = 0
        args.total_window = max(min_curriculum_window, min(_MAX_CTX_LEN, args.total_window or 2048))

    _single_deep_eval_map = {
        "deepweb": ("edu_academic", "DeepWeb 100% (AjitKumar-Bio/DeepWeb)"),
        "ajitkumar-bio/deepweb": ("edu_academic", "DeepWeb 100% (AjitKumar-Bio/DeepWeb)"),
        "deepcode": ("code", "DeepCode 100% (AjitKumar-Bio/DeepCode)"),
        "ajitkumar-bio/deepcode": ("code", "DeepCode 100% (AjitKumar-Bio/DeepCode)"),
        "deepmath": ("math", "DeepMath 100% (AjitKumar-Bio/DeepMath)"),
        "ajitkumar-bio/deepmath": ("math", "DeepMath 100% (AjitKumar-Bio/DeepMath)"),
        "deepsynth": ("cosmopedia", "DeepSynth 100% (AjitKumar-Bio/DeepSynth)"),
        "ajitkumar-bio/deepsynth": ("cosmopedia", "DeepSynth 100% (AjitKumar-Bio/DeepSynth)"),
    }
    _ds_lower = getattr(args, "dataset_source", "").lower()
    _mid_p2_aliases = ("midtrain_phase2", "midtrain_p2", "midtraining_phase2", "midtraining_p2")
    is_midtrain_p2 = _ds_lower in _mid_p2_aliases
    is_pretrain_source = (
        _ds_lower in ("pretrain", "rectified", "rectified_pretrain", "clean_pretrain", "midtrain", "midtraining", "deep_reasoning") + _mid_p2_aliases
        or (_ds_lower in _single_deep_eval_map)
    )
    if is_midtrain_p2:
        if not getattr(args, "prompt_len_explicit", False):
            args.prompt_len = min(512, max(64, int(args.total_window) // 8))
        args.prompt_len = max(2, min(int(args.prompt_len), int(args.total_window) - 128))
        args.seq_len = int(args.total_window) - int(args.prompt_len)
        if not getattr(args, "target_tokens_explicit", False):
            args.target_tokens = 4_000_000_000
    elif is_pretrain_source:
        args.seq_len = args.total_window

    # 6. Hardware Optimization & Auto-Tuning
    remat_arg = str(args.remat).lower()
    remat_choice: Union[bool, str] = "selective" if remat_arg == "selective" else (remat_arg == "true")
    max_bs = getattr(args, "max_batch_size", None)
    worst_case_seq = max(args.seq_len, args.total_window, getattr(args, "target_seq_len", 0) or 0)
    long_ctx_requires_remat = (worst_case_seq >= 4096)
    if long_ctx_requires_remat and remat_arg != "true":
        print(f"   🛡️ [Long-Context Safety Guard] worst_case_seq={worst_case_seq} >= 4096: enforcing full activation rematerialization (remat=True) over --remat={remat_arg}.")
        remat_choice = True
    require_tuned_remat = (remat_arg == "true") or long_ctx_requires_remat

    tuned_split_by: Optional[str] = None
    autotuner_verified_batch: Optional[int] = None
    autotuner_verified_seq: int = 0
    autotuner_verified_remat: bool = False
    if args.auto_tune:
        _pre_multi_mode = getattr(args, "multi_tpu", "spmd")
        _pre_total_params = sum(int(np.prod(v.shape)) for v in params.values())
        _pre_engram_params = int(np.prod(params["engram.table.weight"].shape)) if "engram.table.weight" in params else 0
        _pre_hw_dev_gb = 16.0
        try:
            if devices and hasattr(devices[0], "memory_stats"):
                _pre_dev_stats = devices[0].memory_stats()
                if _pre_dev_stats and _pre_dev_stats.get("bytes_limit", 0) > 0:
                    _pre_hw_dev_gb = float(_pre_dev_stats["bytes_limit"]) / (1024.0 ** 3)
        except Exception:
            pass
        _pre_auto_spmd, _pre_auto_mp = should_auto_use_spmd(
            _pre_total_params,
            num_devices,
            device_hbm_gb=_pre_hw_dev_gb,
            backend=backend,
            engram_params=_pre_engram_params,
        )
        _pre_use_spmd = (
            (num_devices > 1)
            and (args.optimizer in ("spheroid", "scmer"))
            and (_pre_multi_mode in ("fsdp", "spmd") or (_pre_multi_mode == "auto" and _pre_auto_spmd))
        )
        _pre_mp_size = (
            1
            if (not _pre_use_spmd or _pre_multi_mode == "fsdp")
            else (int(args.mp_size) if int(getattr(args, "mp_size", 0)) > 0 else (_pre_auto_mp if _pre_multi_mode == "auto" else 1))
        )
        _pre_opt_mem_mode = getattr(args, "opt_memory_mode", "compact")
        _pre_use_dp = (
            _pre_use_spmd
            and (_pre_multi_mode in ("auto", "spmd"))
            and should_auto_use_replicated_dp(
                _pre_total_params,
                num_devices,
                device_hbm_gb=_pre_hw_dev_gb,
                backend=backend,
                dtype_str=str(target_dtype),
                mp_size=_pre_mp_size,
                engram_params=_pre_engram_params,
                opt_memory_mode=_pre_opt_mem_mode,
            )
        )
        _pre_split_by = ("dp" if _pre_use_dp else "shells") if _pre_use_spmd else "none"
        _pre_dp_size = (
            max(1, num_devices // max(1, _pre_mp_size))
            if _pre_use_spmd
            else (
                num_devices
                if (num_devices > 1 and _pre_multi_mode != "single" and args.optimizer in ("spheroid", "scmer"))
                else 1
            )
        )
        _tune_eff_bs = (
            int(args.effective_batch_size)
            if (getattr(args, "effective_batch_size_explicit", False) and getattr(args, "effective_batch_size", 0) > 0)
            else None
        )
        # Offload unsharded outer `params` from accelerator 0 to host CPU while the autotuner
        # probes memory so neither single-GPU/TPU nor multi-device probes double-allocate weights.
        if backend.lower() != "cpu":
            try:
                _cpu_devs = jax.devices("cpu")
                if _cpu_devs:
                    params = jax.device_put(params, _cpu_devs[0])
                    import gc as _gc_pre
                    _gc_pre.collect()
            except Exception:
                pass
        best_cfg = run_auto_tuner(
            preset=args.preset,
            seq_len=args.seq_len,
            dtype=args.dtype,
            use_cached_config=not getattr(args, "force_tune", False),
            force_tune=getattr(args, "force_tune", False),
            upload_winner=True,
            cloud_url=args.cloud_url,
            cloud_token=args.cloud_token,
            verbose=True,
            tune_objective=getattr(args, "tune_objective", "balanced"),
            prompt_len=(args.prompt_len if is_midtrain_p2 else (1 if is_pretrain_source else args.prompt_len)),
            max_batch_size=max_bs,
            worst_case_seq_len=worst_case_seq,
            model_config=config,
            num_devices=num_devices,
            require_remat=require_tuned_remat,
            split_by=_pre_split_by,
            mp_size=_pre_mp_size,
            effective_batch_size=_tune_eff_bs,
            dp_size=_pre_dp_size,
            opt_memory_mode=getattr(args, "opt_memory_mode", "compact"),
        )
        if not getattr(args, "batch_size_explicit", False):
            args.batch_size = best_cfg["batch_size"]
        if best_cfg.get("tok_per_sec", 0) > 0 and int(best_cfg.get("batch_size", 0) or 0) > 0:
            autotuner_verified_batch = int(best_cfg["batch_size"])
            autotuner_verified_seq = max(int(args.seq_len), int(worst_case_seq or 0))
            autotuner_verified_remat = bool(best_cfg.get("remat", False))
        if best_cfg.get("split_by"):
            tuned_split_by = str(best_cfg["split_by"]).lower()
        if long_ctx_requires_remat:
            remat_choice = True
        elif remat_arg == "auto":
            remat_choice = bool(best_cfg["remat"])
        elif remat_arg == "selective":
            remat_choice = "selective"
        elif not getattr(args, "remat_explicit", False) and bool(best_cfg.get("remat", False)):
            remat_choice = True
            print("   🛡️ [AutoTuner Remat Guard] Applying activation rematerialization (remat=True) verified by AutoTuner to prevent OOM.")
        else:
            remat_choice = (remat_arg == "true")
        try:
            from autotune.adapters.v5 import clear_v5_adapter_cache
            clear_v5_adapter_cache()
            jax.clear_caches()
            _trim_host_ram()
        except Exception:
            pass
        split_tag = f", split_by={tuned_split_by}" if tuned_split_by else ""
        print(f"\n⚡ Applying Tuned Hyperparameters: batch_size={args.batch_size}, remat={remat_choice}, dtype={str(target_dtype).replace('jax.numpy.', '')}{split_tag}")
        if "tok_per_sec" in best_cfg and best_cfg["tok_per_sec"] > 0:
            m_type = best_cfg.get("memory_type", "HBM" if ("tpu" in dev_kind or "tpu" in backend.lower()) else "VRAM")
            v_gb = best_cfg.get("memory_gb", best_cfg.get("vram_gb", 0))
            v_pct = best_cfg.get("memory_utilization_pct", best_cfg.get("vram_utilization_pct", 0))
            sps = best_cfg.get("steps_per_sec", 0.0)
            sps_str = f"{sps:.2f} steps/s | " if sps and sps > 0 else ""
            print(f"⚡ Advisory Single-Device Benchmark Speed: {sps_str}{best_cfg['tok_per_sec']:,.0f} tok/s ({m_type}: {v_gb:.1f} GB, {v_pct:.1f}% utilization)")
            exec_desc = "Multi-GPU FSDP/SPMD" if ("gpu" in backend.lower() and num_devices > 1) else f"Multi-{backend} Local-SGD / SPMD"
            print(f"   ℹ️ [Notice] Throughput is an advisory single-device micro-benchmark proxy. Production multi-device rate is governed by {exec_desc} execution.")
            if getattr(args, "context_curriculum", False):
                print(f"   ℹ️ [Curriculum Notice] Benchmark measured initial stage ({args.seq_len} tokens). Worst-case memory ceiling was guarded at {worst_case_seq} tokens.")
    elif max_bs is not None:
        args.batch_size = min(int(args.batch_size), int(max_bs))

    if require_tuned_remat and not remat_choice:
        remat_choice = True

    # Scale micro-batch if necessary to keep micro-batch tokens bounded on un-tuned or expanded-window runs.
    # When AutoTuner has already verified (batch_size, seq_len, remat) on this exact accelerator, honor its winner.
    _remat_safe_for_tuned = bool(remat_choice) or (not autotuner_verified_remat)

    def _cap_batch_for_seq(cur_bs: int, seq_val: int) -> int:
        return cap_micro_batch_for_seq(
            cur_bs,
            seq_val,
            autotuner_verified_batch=autotuner_verified_batch,
            autotuner_verified_seq=autotuner_verified_seq,
            remat_matches_verified=_remat_safe_for_tuned,
        )

    capped_bs = _cap_batch_for_seq(args.batch_size, args.seq_len)
    if capped_bs < args.batch_size:
        old_bs = args.batch_size
        args.batch_size = capped_bs
        max_micro_tokens = 32768 if int(args.seq_len) >= 4096 else 65536
        print(f"🛡️ [HBM Safety Guard] Scaling micro batch size {old_bs} -> {args.batch_size} for sequence length {args.seq_len} (caps micro tokens at {args.batch_size * args.seq_len:,} <= {max_micro_tokens:,})")
    elif (
        _remat_safe_for_tuned
        and autotuner_verified_batch is not None
        and args.batch_size * int(args.seq_len) > (32768 if int(args.seq_len) >= 4096 else 65536)
    ):
        print(
            f"🛡️ [HBM Safety Guard] Preserving AutoTuner-verified micro batch size {args.batch_size} "
            f"(remat={remat_choice}, {args.batch_size * args.seq_len:,} micro tokens @ seq={args.seq_len})."
        )

    # Resolve multi-accelerator parallelism topology (2D FSDP/SPMD vs Local-SGD) BEFORE batch scaling
    # so effective batch size and grad_accum accurately account for FSDP data-parallel shard count.
    multi_mode = getattr(args, "multi_tpu", "spmd")
    total_param_count_spmd = sum(int(np.prod(v.shape)) for v in params.values())
    engram_param_count_spmd = int(np.prod(params["engram.table.weight"].shape)) if "engram.table.weight" in params else 0
    hw_dev_gb = 16.0
    try:
        if devices and hasattr(devices[0], "memory_stats"):
            _dev_stats = devices[0].memory_stats()
            if _dev_stats and _dev_stats.get("bytes_limit", 0) > 0:
                hw_dev_gb = float(_dev_stats["bytes_limit"]) / (1024.0 ** 3)
    except Exception:
        pass
    auto_spmd, auto_mp = should_auto_use_spmd(
        total_param_count_spmd,
        num_devices,
        device_hbm_gb=hw_dev_gb,
        backend=backend,
        engram_params=engram_param_count_spmd,
    )
    use_multi_tpu_spmd = (
        (num_devices > 1)
        and (args.optimizer in ("spheroid", "scmer"))
        and (
            multi_mode in ("fsdp", "spmd")
            or (multi_mode == "auto" and (auto_spmd or tuned_split_by in ("shells", "dp")))
        )
    )
    use_multi_tpu_local_sgd = (
        (num_devices > 1)
        and (args.optimizer in ("spheroid", "scmer"))
        and (not use_multi_tpu_spmd)
        and (multi_mode != "single")
    )
    if num_devices > 1 and args.optimizer not in ("spheroid", "scmer"):
        print(f"ℹ️ [Multi-Device Dispatch] Multi-device pmap Local-SGD / SPMD is specialized for the SCMER / Spheroid optimizer (polar NS-5 + spectral clamp). Running {args.optimizer.upper()} in standard single-accelerator JIT mode.")
    eff_num_devices = num_devices if (use_multi_tpu_local_sgd or use_multi_tpu_spmd) else 1

    spmd_mesh = None
    spmd_fsdp_size = 1
    spmd_mp_size = 1
    rendezvous_info: Dict[str, Any] = {
        "ok": True,
        "mode": "single",
        "attempts": 0,
        "barrier_ms": 0.0,
        "fallback_to_single": False,
    }
    if use_multi_tpu_spmd or use_multi_tpu_local_sgd:
        req_mode = "spmd" if use_multi_tpu_spmd else "local_sgd"
        req_mp = (
            1
            if multi_mode == "fsdp"
            else (int(args.mp_size) if int(getattr(args, "mp_size", 0)) > 0 else (auto_mp if multi_mode == "auto" else 1))
        )
        rendezvous_info = acquire_multidevice_clique_or_fallback(
            devices=devices,
            requested_mode=req_mode,
            mesh_factory=(lambda devs: create_v5_mesh(devices=devs, mp_size=req_mp, config=config)) if use_multi_tpu_spmd else None,
            max_retries=3,
            retry_delay_sec=1.5,
            allow_single_device_fallback=True,
            verbose=True,
        )
        if rendezvous_info.get("fallback_to_single"):
            use_multi_tpu_spmd = False
            use_multi_tpu_local_sgd = False
            spmd_mesh = None
            devices = list(rendezvous_info["active_devices"])
            num_devices = len(devices)
            eff_num_devices = 1
        elif use_multi_tpu_spmd:
            spmd_mesh = rendezvous_info.get("mesh") or create_v5_mesh(devices=devices, mp_size=req_mp, config=config)
            spmd_fsdp_size, spmd_mp_size = get_mesh_axis_sizes(spmd_mesh)
    spmd_dp = spmd_fsdp_size if use_multi_tpu_spmd else eff_num_devices
    opt_mem_mode = getattr(args, "opt_memory_mode", "compact")
    use_replicated_dp_spmd = (
        use_multi_tpu_spmd
        and spmd_mp_size == 1
        and (
            tuned_split_by == "dp"
            or (
                tuned_split_by in (None, "shells")
                and multi_mode in ("auto", "spmd")
                and should_auto_use_replicated_dp(
                    total_param_count_spmd,
                    num_devices,
                    device_hbm_gb=hw_dev_gb,
                    backend=backend,
                    dtype_str=str(target_dtype),
                    mp_size=spmd_mp_size,
                    engram_params=engram_param_count_spmd,
                    opt_memory_mode=opt_mem_mode,
                )
            )
        )
    )
    use_replicated_opt_spmd = (
        use_replicated_dp_spmd
        and should_auto_use_replicated_opt(
            total_param_count_spmd,
            num_devices,
            device_hbm_gb=hw_dev_gb,
            backend=backend,
            dtype_str=str(target_dtype),
            mp_size=spmd_mp_size,
            engram_params=engram_param_count_spmd,
            opt_memory_mode=opt_mem_mode,
        )
    )

    # 7. Effective Batch Size & Target Token Budget Scheduling
    if getattr(args, "effective_batch_size_explicit", False) and args.effective_batch_size > 0:
        eff_target = args.effective_batch_size
        if eff_target == 126 and spmd_dp == 1:
            if args.batch_size > 126:
                args.batch_size = 126
                args.grad_accum = 1
            elif 126 % args.batch_size == 0:
                args.grad_accum = 126 // args.batch_size
            else:
                args.batch_size = 126
                args.grad_accum = 1
        else:
            if (args.batch_size * spmd_dp) > eff_target:
                args.batch_size = max(1, eff_target // max(1, spmd_dp))
            args.grad_accum = max(1, eff_target // max(1, args.batch_size * spmd_dp))
        eff_bs = args.batch_size * spmd_dp * args.grad_accum
        if use_multi_tpu_spmd and spmd_dp > 1:
            print(f"⚡ [Batch Scaling] Target Effective Batch Size: {eff_bs} (Micro Batch: {args.batch_size}/FSDP-shard × FSDP: {spmd_dp} × Grad Accum: {args.grad_accum})")
        elif spmd_dp > 1:
            print(f"⚡ [Batch Scaling] Target Effective Batch Size: {eff_bs} (Micro Batch: {args.batch_size}/replica × Replicas: {spmd_dp} × Grad Accum: {args.grad_accum})")
        else:
            print(f"⚡ [Batch Scaling] Target Effective Batch Size: {eff_bs} (Micro Batch: {args.batch_size} × Grad Accum: {args.grad_accum})")

    eff_batch_size = args.batch_size * spmd_dp * getattr(args, "grad_accum", 1)
    # In Local-SGD, `step` increments by `step_stride = eff_num_devices * eff_local_steps`
    # (1 per single-device micro-batch of `args.batch_size`), whereas in SPMD / single-device
    # `step` increments by 1 per global optimizer step of `eff_batch_size`.
    step_index_batch_size = args.batch_size if use_multi_tpu_local_sgd else eff_batch_size

    # Honest token slot accounting:
    # In pretraining (RectifiedContiguousPretrainStreamer), prompts are 1 token (BOS seed)
    # and targets are 100% loss-bearing chunks of seq_len tokens.
    # In SFT / elastic mode, prompts are prompt_len and targets are seq_len.
    if is_pretrain_source and not is_midtrain_p2:
        real_prompt_slots = 1
        real_target_slots = args.seq_len
    else:
        real_prompt_slots = args.prompt_len
        real_target_slots = args.seq_len

    tokens_per_opt_step = eff_batch_size * (real_prompt_slots + real_target_slots)
    tokens_per_step_index = step_index_batch_size * (real_prompt_slots + real_target_slots)

    cached_remote_tracker: Optional[Dict[str, Any]] = None
    if args.cloud_sync and not getattr(args, "reset_step_counter", False) and "ckpt" in locals() and isinstance(ckpt, dict):
        try:
            rt = fetch_remote_token_tracker(sync_model_name or args.preset, run_id=run_id, url=args.cloud_url, token=args.cloud_token)
            rt_cum = int(rt.get("cumulative_tokens", 0)) if isinstance(rt, dict) else 0
            if rt_cum <= 0:
                rt = fetch_remote_token_tracker(sync_model_name or args.preset, run_id=None, url=args.cloud_url, token=args.cloud_token)
            if isinstance(rt, dict):
                cached_remote_tracker = rt
        except Exception:
            cached_remote_tracker = None

    if not getattr(args, "total_steps_explicit", False) and getattr(args, "target_tokens", None) is not None and args.target_tokens > 0:
        target_budget = float(args.target_tokens)
        resumed_cum_tokens = 0
        if "ckpt" in locals() and isinstance(ckpt, dict) and not getattr(args, "reset_step_counter", False):
            _ckpt_eff_bs_est = int(ckpt.get("effective_batch_size", 0) or 0)
            _min_win_slots_est = (
                int(min_curriculum_window)
                if getattr(args, "context_curriculum", False)
                else int(real_prompt_slots + real_target_slots)
            )
            _min_expected_tps_est = (
                _ckpt_eff_bs_est * _min_win_slots_est
                if (_ckpt_eff_bs_est > 0 and not getattr(args, "elastic_window", False))
                else None
            )
            resumed_cum_tokens, _ = resolve_resumed_cumulative_tokens(
                ckpt_cum_tokens=int(ckpt.get("cumulative_tokens", 0)),
                start_step=start_step,
                tokens_per_step_index=tokens_per_step_index,
                remote_tracker=cached_remote_tracker,
                tokens_per_opt_step=tokens_per_opt_step,
                ckpt_loss_tokens=int(ckpt.get("cumulative_loss_tokens", 0)),
                ckpt_prompt_tokens=int(ckpt.get("cumulative_prompt_tokens", 0)),
                min_expected_tokens_per_step=_min_expected_tps_est,
            )

        remaining_budget = max(0.0, target_budget - float(resumed_cum_tokens))

        calculated_steps = calculate_curriculum_aware_target_steps(
            target_budget=remaining_budget,
            eff_batch_size=step_index_batch_size,
            base_prompt_len=real_prompt_slots,
            base_seq_len=real_target_slots,
            context_curriculum=getattr(args, "context_curriculum", False),
            context_stages=context_stages if "context_stages" in locals() else None,
            context_stage_steps=getattr(args, "context_stage_steps", 100_000),
            start_step=start_step,
        )

        if start_step > 0:
            args.total_steps = start_step + calculated_steps
            print(
                f"🎯 [Target Token Budget Resumption] Target: {target_budget/1e9:.2f}B Tokens | "
                f"Already Ingested: {resumed_cum_tokens/1e9:.2f}B Tokens | "
                f"Remaining: {remaining_budget/1e9:.2f}B Tokens -> Initial Estimate: {calculated_steps:,} additional Steps "
                f"(Est. Campaign End: Step {args.total_steps:,} at ~{tokens_per_step_index:,} tok/step; pending telemetry sync)"
            )
        else:
            args.total_steps = calculated_steps
            print(
                f"🎯 [Target Token Budget] {target_budget/1e9:.2f} Billion Tokens -> "
                f"Scheduled for {args.total_steps:,} Steps (at ~{tokens_per_step_index:,} tok/step)"
            )

    # 6. Spheroid Optimizer & JIT / Multi-TPU Local-SGD Train Step Engine
    grad_accum = max(1, int(getattr(args, "grad_accum", 1)))
    oom_handler = TrainingOOMHandler(
        initial_batch_size=args.batch_size,
        effective_batch_size=max(1, eff_batch_size // max(1, spmd_dp)),
        initial_grad_accum=grad_accum,
        remat=remat_choice,
        min_batch_size=1,
        verbose=True,
    )
    base_local_steps = max(1, int(getattr(args, "local_steps", 4)))
    if use_multi_tpu_local_sgd and num_devices >= 8 and not getattr(args, "local_steps_explicit", False):
        base_local_steps = max(base_local_steps, 8)
    eff_local_steps = max(1, base_local_steps * grad_accum) if use_multi_tpu_local_sgd else 1
    step_stride = (eff_num_devices * eff_local_steps) if use_multi_tpu_local_sgd else 1

    # Multi-TPU rounds select a single elastic bucket and bypass the async
    # prefetch wrapper, which otherwise mixes shapes within a pmap scan.

    engram_freeze_steps = max(0, int(getattr(args, "engram_freeze_backbone_steps", 0) or 0))
    freeze_engram_table = bool(getattr(args, "freeze_engram_table", False)) and ("engram.table.weight" in params)
    phase2_param_masks = (
        {k: (0.0 if k == "engram.table.weight" else 1.0) for k in params.keys()}
        if freeze_engram_table
        else None
    )
    if freeze_engram_table:
        print(
            "🔒 [Modular Engram Cartridge] engram.table.weight is LOCKED across all steps; "
            "training per-model Engram adapter + backbone only."
        )
    if engram_freeze_steps > 0 and getattr(config, "use_engram", False) and any(k.startswith("engram.") for k in params.keys()):
        if start_step >= engram_freeze_steps:
            param_masks = None
            print(
                f"✅ [Engram Graft Warmup] Phase 1 freeze (Steps 0..{engram_freeze_steps:,}) already completed "
                f"(resuming at Step {start_step:,} in Phase 2 co-adaptation)."
            )
        else:
            if freeze_engram_table:
                param_masks = {
                    k: (1.0 if (k.startswith("engram.") and k != "engram.table.weight") else 0.0)
                    for k in params.keys()
                }
            else:
                param_masks = {k: (1.0 if k.startswith("engram.") else 0.0) for k in params.keys()}
            n_eg_keys = sum(1 for v in param_masks.values() if v > 0.0)
            n_bb_keys = len(param_masks) - n_eg_keys
            print(
                f"🧊 [Engram Graft Warmup] Freezing {n_bb_keys} tensors for Steps 0..{engram_freeze_steps:,} "
                f"(training {n_eg_keys} {'adapter' if freeze_engram_table else 'engram.*'} tensors first, then auto-unfreezing backbone)."
            )
    else:
        param_masks = None

    pmap_round_fn = None
    spmd_train_step_anneal = None
    spmd_train_step_frozen = None
    rep_params = None
    rep_opt_state = None
    apply_opt_step_frozen = None
    apply_opt_step_anneal = None
    train_step_fn_frozen = None
    train_step_fn_anneal = None

    eff_scmer_lambda = args.neg_cov_lambda if args.neg_cov_lambda is not None else args.scmer_lambda
    eff_scmer_subsample = args.neg_cov_subsample if args.neg_cov_subsample is not None else args.scmer_subsample
    eff_scmer_interval = args.neg_cov_interval if args.neg_cov_interval is not None else args.scmer_interval
    eff_scmer_margin = args.scmer_margin
    eff_scmer_pairs = args.scmer_pair_samples

    if args.optimizer in ("spheroid", "scmer"):
        opt_mem_mode = getattr(args, "opt_memory_mode", "compact")
        _is_resuming_opt = (
            start_step > 0
            and "discovered_ckpt" in locals()
            and discovered_ckpt
            and os.path.exists(discovered_ckpt)
        )
        if not use_multi_tpu_spmd:
            if devices:
                try:
                    params = jax.device_put(params, devices[0])
                except Exception:
                    pass
            if _is_resuming_opt:
                from src.jax.checkpoint import restore_spheroid_opt_state
                opt_state = restore_spheroid_opt_state(discovered_ckpt, params, memory_mode=opt_mem_mode)
            else:
                opt_state = init_spheroid_opt_state(params, memory_mode=opt_mem_mode)
        if use_multi_tpu_spmd:
            mem_info = estimate_sharded_memory_summary(
                params,
                spmd_mesh,
                opt_memory_mode=opt_mem_mode,
                replicated_params=use_replicated_dp_spmd,
                replicated_opt=use_replicated_opt_spmd,
            )
            spmd_layout_label = (
                "Replicated DP-SPMD (1-AllReduce)"
                if use_replicated_opt_spmd
                else (
                    "ZeRO-1 Replicated DP-SPMD (Zero-AllGather)"
                    if use_replicated_dp_spmd
                    else "2D FSDP/SPMD"
                )
            )
            active_mem_mb = mem_info["per_device_mb"]
            print(
                f"🧩 [Multi-{backend} {spmd_layout_label}] Active Mesh: (fsdp={spmd_fsdp_size}, mp={spmd_mp_size}) across {num_devices} devices | "
                f"OptMode={opt_mem_mode} | Per-Device Weights+Opt: {active_mem_mb:.1f} MB (vs {mem_info['total_mb']:.1f} MB replicated) | "
                f"Global Micro-Batch: {args.batch_size * spmd_fsdp_size} ({args.batch_size}/{'DP' if use_replicated_dp_spmd else 'FSDP'}-shard) x GradAccum: {grad_accum}"
            )
            if _is_resuming_opt:
                from src.jax.checkpoint import restore_spheroid_opt_state
                opt_state = restore_spheroid_opt_state(discovered_ckpt, params, memory_mode=opt_mem_mode)
                params = shard_params(params, spmd_mesh, replicated_params=use_replicated_dp_spmd)
                opt_state = shard_opt_state(opt_state, spmd_mesh, replicated_params=use_replicated_opt_spmd)
            else:
                params = shard_params(params, spmd_mesh, replicated_params=use_replicated_dp_spmd)
                opt_state = init_sharded_opt_state(
                    lambda p: init_spheroid_opt_state(p, memory_mode=opt_mem_mode),
                    params,
                    spmd_mesh,
                    replicated_params=use_replicated_dp_spmd,
                    replicated_opt=use_replicated_opt_spmd,
                )
            spmd_train_step_anneal = build_spmd_train_step_spheroid(
                config,
                buffers,
                spmd_mesh,
                params,
                opt_state,
                pad_id=pad_id,
                weight_decay=args.weight_decay,
                repetition_penalty=args.repetition_penalty,
                remat=remat_choice,
                grad_accum=grad_accum,
                deliberation_mode=args.deliberation_mode,
                param_masks=phase2_param_masks,
                scmer_lambda=eff_scmer_lambda,
                scmer_subsample=eff_scmer_subsample,
                scmer_interval=eff_scmer_interval,
                scmer_margin=eff_scmer_margin,
                scmer_pair_samples=eff_scmer_pairs,
                donate=True,
                replicated_params=use_replicated_dp_spmd,
                replicated_opt=use_replicated_opt_spmd,
            )
            spmd_train_step_frozen = build_spmd_train_step_spheroid(
                config,
                buffers,
                spmd_mesh,
                params,
                opt_state,
                pad_id=pad_id,
                weight_decay=args.weight_decay,
                repetition_penalty=args.repetition_penalty,
                remat=remat_choice,
                grad_accum=grad_accum,
                deliberation_mode=args.deliberation_mode,
                param_masks=param_masks,
                scmer_lambda=eff_scmer_lambda,
                scmer_subsample=eff_scmer_subsample,
                scmer_interval=eff_scmer_interval,
                scmer_margin=eff_scmer_margin,
                scmer_pair_samples=eff_scmer_pairs,
                donate=True,
                replicated_params=use_replicated_dp_spmd,
                replicated_opt=use_replicated_opt_spmd,
            ) if param_masks is not None else spmd_train_step_anneal
            compute_grad_step, apply_opt_step, train_step_fn = None, None, None
        elif use_multi_tpu_local_sgd:
            pmap_round_fn = build_pmap_local_sgd_step_spheroid(
                config,
                buffers,
                pad_id=pad_id,
                weight_decay=args.weight_decay,
                repetition_penalty=args.repetition_penalty,
                remat=remat_choice,
                local_steps=eff_local_steps,
                devices=devices,
                scmer_lambda=eff_scmer_lambda,
                scmer_subsample=eff_scmer_subsample,
                scmer_interval=eff_scmer_interval,
                scmer_margin=eff_scmer_margin,
                scmer_pair_samples=eff_scmer_pairs,
            )
            rep_params = replicate_for_pmap(params, devices)
            rep_opt_state = replicate_for_pmap(opt_state, devices)
            compute_grad_step, apply_opt_step, train_step_fn = None, None, None
        else:
            # Always use single fused XLA executable (lax.scan micro-batch accumulation when grad_accum > 1)
            # instead of 2*grad_accum+1 separate Python-dispatched XLA launches on single-device TPU/GPU.
            train_step_fn_anneal = build_train_step_spheroid(
                config,
                buffers,
                pad_id=pad_id,
                weight_decay=args.weight_decay,
                repetition_penalty=args.repetition_penalty,
                remat=remat_choice,
                deliberation_mode=args.deliberation_mode,
                param_masks=phase2_param_masks,
                scmer_lambda=eff_scmer_lambda,
                scmer_subsample=eff_scmer_subsample,
                scmer_interval=eff_scmer_interval,
                scmer_margin=eff_scmer_margin,
                scmer_pair_samples=eff_scmer_pairs,
                donate=True,
                grad_accum=grad_accum,
            )
            train_step_fn_frozen = build_train_step_spheroid(
                config,
                buffers,
                pad_id=pad_id,
                weight_decay=args.weight_decay,
                repetition_penalty=args.repetition_penalty,
                remat=remat_choice,
                deliberation_mode=args.deliberation_mode,
                param_masks=param_masks,
                scmer_lambda=eff_scmer_lambda,
                scmer_subsample=eff_scmer_subsample,
                scmer_interval=eff_scmer_interval,
                scmer_margin=eff_scmer_margin,
                scmer_pair_samples=eff_scmer_pairs,
                donate=True,
                grad_accum=grad_accum,
            ) if param_masks is not None else train_step_fn_anneal
            train_step_fn = train_step_fn_anneal
            compute_grad_step, apply_opt_step = None, None

    else:
        if not HAS_OPTAX:
            raise ImportError("optax is required for AdamW training. Install via: pip install optax")
        optimizer = optax.chain(
            optax.clip_by_global_norm(1.0),
            optax.scale_by_adam(b1=0.9, b2=0.95),
            optax.add_decayed_weights(weight_decay=args.weight_decay),
        )
        optax_init_state = optimizer.init(params)
        opt_state = {
            "optax": optax_init_state,
            "diag": {
                "grad_norm": jnp.array(0.0, dtype=jnp.float32),
                "was_clipped": jnp.array(0.0, dtype=jnp.float32),
                "was_skipped": jnp.array(0.0, dtype=jnp.float32),
                "u_ratio_manifold": jnp.array(0.0, dtype=jnp.float32),
                "u_ratio_vocab": jnp.array(0.0, dtype=jnp.float32),
                "u_ratio_1d": jnp.array(0.0, dtype=jnp.float32),
                "replica_drift": jnp.array(0.0, dtype=jnp.float32),
            },
        }

        @partial(jax.jit, static_argnames=("pure_tf", "deliberation_mode"))
        def _train_step_adamw_jit(p, opt_s, q_batch, r_batch, cur_lr, feedback_tokens, sampling_p, pure_tf: bool, deliberation_mode: str, encephalization_alpha: float = 1.0, target_weights: Optional[jnp.ndarray] = None):
            adamw_drop_key = (
                jax.random.PRNGKey(
                    jnp.sum(q_batch.astype(jnp.int32) * jnp.int32(31))
                    ^ jnp.sum(r_batch.astype(jnp.int32) * jnp.int32(131))
                )
                if float(getattr(config, "shortcut_dropout_rate", 0.0)) > 0.0
                else None
            )
            def loss_fn(param_dict):
                return training_rollout(
                    params=param_dict,
                    prompts=q_batch,
                    target_len=r_batch.shape[1],
                    buffers=buffers,
                    config=config,
                    feedback_tokens=feedback_tokens,
                    feedback_is_shifted=True,
                    pad_id=pad_id,
                    sampling_p=sampling_p,
                    repetition_penalty=args.repetition_penalty,
                    targets=r_batch,
                    remat=remat_choice,
                    pure_teacher_forcing=pure_tf,
                    deliberation_mode=deliberation_mode,
                    encephalization_alpha=encephalization_alpha,
                    target_weights=target_weights,
                    shortcut_dropout_key=adamw_drop_key,
                )
            loss_val, grads = jax.value_and_grad(loss_fn)(p)
            grad_norm = optax.global_norm(grads)
            is_grad_finite = jnp.isfinite(grad_norm)
            raw_updates, next_optax_s = optimizer.update(grads, opt_s["optax"], p)
            # Dynamically scale by scheduled cur_lr (negative for gradient descent in optax.apply_updates)
            updates = jax.tree_util.tree_map(lambda u: -cur_lr * u, raw_updates)
            next_p = optax.apply_updates(p, updates)

            params_finite = jnp.all(jnp.array([jnp.all(jnp.isfinite(np_)) for np_ in jax.tree_util.tree_leaves(next_p)]))
            is_step_valid = is_grad_finite & params_finite

            # Strict non-finite skip protection: restore previous parameters and optimizer state on NaN/Inf
            safe_p = jax.tree_util.tree_map(lambda np_, op_: jnp.where(is_step_valid, np_, op_), next_p, p)
            safe_optax_s = jax.tree_util.tree_map(lambda ns_, os_: jnp.where(is_step_valid, ns_, os_), next_optax_s, opt_s["optax"])

            sq_diff = sum(jnp.sum(jnp.square(u)) for u in jax.tree_util.tree_leaves(updates))
            sq_norm = sum(jnp.sum(jnp.square(p_i)) for p_i in jax.tree_util.tree_leaves(p))
            u_ratio = jnp.sqrt(sq_diff / (sq_norm + 1e-8))

            adamw_diag = {
                "grad_norm": grad_norm,
                "was_clipped": jnp.where(grad_norm > 1.0, 1.0, 0.0),
                "was_skipped": jnp.where(is_step_valid, 0.0, 1.0),
                "u_ratio_manifold": jnp.where(is_step_valid, u_ratio, 0.0),
                "u_ratio_vocab": jnp.where(is_step_valid, u_ratio, 0.0),
                "u_ratio_1d": jnp.where(is_step_valid, u_ratio, 0.0),
                "replica_drift": jnp.array(0.0, dtype=jnp.float32),
            }
            next_opt_s = {
                "optax": safe_optax_s,
                "diag": adamw_diag,
            }
            return safe_p, next_opt_s, loss_val

        def train_step_fn(p, opt_s, q_batch, r_batch, cur_lr, feedback_tokens=None, sampling_p=1.0, encephalization_alpha=1.0, target_weights=None):
            pure_tf = args.deliberation_mode in ("teacher_forcing", "pure_tf")
            return _train_step_adamw_jit(
                p, opt_s, q_batch, r_batch, cur_lr, feedback_tokens, sampling_p, pure_tf, args.deliberation_mode, encephalization_alpha, target_weights
            )

        @partial(jax.jit, static_argnames=("pure_tf", "deliberation_mode"))
        def _compute_grad_adamw_jit(p, q_batch, r_batch, feedback_tokens, sampling_p, pure_tf: bool, deliberation_mode: str, encephalization_alpha: float = 1.0, target_weights: Optional[jnp.ndarray] = None):
            adamw_grad_drop_key = (
                jax.random.PRNGKey(
                    jnp.sum(q_batch.astype(jnp.int32) * jnp.int32(31))
                    ^ jnp.sum(r_batch.astype(jnp.int32) * jnp.int32(131))
                )
                if float(getattr(config, "shortcut_dropout_rate", 0.0)) > 0.0
                else None
            )
            def loss_fn(param_dict):
                return training_rollout(
                    params=param_dict,
                    prompts=q_batch,
                    target_len=r_batch.shape[1],
                    buffers=buffers,
                    config=config,
                    feedback_tokens=feedback_tokens,
                    feedback_is_shifted=True,
                    pad_id=pad_id,
                    sampling_p=sampling_p,
                    repetition_penalty=args.repetition_penalty,
                    targets=r_batch,
                    remat=remat_choice,
                    pure_teacher_forcing=pure_tf,
                    deliberation_mode=deliberation_mode,
                    encephalization_alpha=encephalization_alpha,
                    target_weights=target_weights,
                    shortcut_dropout_key=adamw_grad_drop_key,
                )
            return jax.value_and_grad(loss_fn)(p)

        @jax.jit
        def _apply_opt_adamw_jit(p, opt_s, acc_grads, cur_lr):
            grad_norm = optax.global_norm(acc_grads)
            is_grad_finite = jnp.isfinite(grad_norm)
            raw_updates, next_optax_s = optimizer.update(acc_grads, opt_s["optax"], p)
            updates = jax.tree_util.tree_map(lambda u: -cur_lr * u, raw_updates)
            next_p = optax.apply_updates(p, updates)

            params_finite = jnp.all(jnp.array([jnp.all(jnp.isfinite(np_)) for np_ in jax.tree_util.tree_leaves(next_p)]))
            is_step_valid = is_grad_finite & params_finite

            # Strict non-finite skip protection: exactly mirrors Spheroid optimizer
            safe_p = jax.tree_util.tree_map(lambda np_, op_: jnp.where(is_step_valid, np_, op_), next_p, p)
            safe_optax_s = jax.tree_util.tree_map(lambda ns_, os_: jnp.where(is_step_valid, ns_, os_), next_optax_s, opt_s["optax"])

            sq_diff = sum(jnp.sum(jnp.square(u)) for u in jax.tree_util.tree_leaves(updates))
            sq_norm = sum(jnp.sum(jnp.square(p_i)) for p_i in jax.tree_util.tree_leaves(p))
            u_ratio = jnp.sqrt(sq_diff / (sq_norm + 1e-8))

            adamw_diag = {
                "grad_norm": grad_norm,
                "was_clipped": jnp.where(grad_norm > 1.0, 1.0, 0.0),
                "was_skipped": jnp.where(is_step_valid, 0.0, 1.0),
                "u_ratio_manifold": jnp.where(is_step_valid, u_ratio, 0.0),
                "u_ratio_vocab": jnp.where(is_step_valid, u_ratio, 0.0),
                "u_ratio_1d": jnp.where(is_step_valid, u_ratio, 0.0),
                "replica_drift": jnp.array(0.0, dtype=jnp.float32),
            }
            next_opt_s = {
                "optax": safe_optax_s,
                "diag": adamw_diag,
            }
            return safe_p, next_opt_s

        def compute_grad_step(p, q_batch, r_batch, feedback_tokens=None, sampling_p=1.0, deliberation_mode=args.deliberation_mode, encephalization_alpha=1.0, target_weights=None):
            pure_tf = deliberation_mode in ("teacher_forcing", "pure_tf")
            return _compute_grad_adamw_jit(p, q_batch, r_batch, feedback_tokens, sampling_p, pure_tf, deliberation_mode, encephalization_alpha, target_weights)

        apply_opt_step = _apply_opt_adamw_jit
        apply_opt_step_anneal = _apply_opt_adamw_jit
        apply_opt_step_frozen = _apply_opt_adamw_jit
        train_step_fn_anneal = train_step_fn
        train_step_fn_frozen = train_step_fn

    # 9. Multi-Stream Ingestion & Prefetched Data Stream
    # Restore persistent cumulative token accounting BEFORE initializing data streams & eval splits
    loaded_ckpt = ckpt if ("ckpt" in locals() and isinstance(ckpt, dict)) else {}
    if getattr(args, "reset_step_counter", False):
        cumulative_tokens = 0
        cumulative_prompt_tokens = 0
        cumulative_loss_tokens = 0
        cumulative_padded_tokens = 0
        initial_lifetime_tokens = int(loaded_ckpt.get("lifetime_tokens", 14_745_600_000))
    else:
        ckpt_cum_tokens = int(loaded_ckpt.get("cumulative_tokens", 0))
        cumulative_prompt_tokens = int(loaded_ckpt.get("cumulative_prompt_tokens", 0))
        cumulative_loss_tokens = int(loaded_ckpt.get("cumulative_loss_tokens", 0))
        cumulative_padded_tokens = int(loaded_ckpt.get("cumulative_padded_tokens", 0))
        initial_lifetime_tokens = int(loaded_ckpt.get("lifetime_tokens", 0))

        # Check website remote token tracker (reusing cached lookup) without inflating
        # valid checkpoint token counts across Local-SGD <-> SPMD hardware transitions.
        if args.cloud_sync and cached_remote_tracker is None and loaded_ckpt:
            try:
                rt = fetch_remote_token_tracker(sync_model_name or args.preset, run_id=run_id, url=args.cloud_url, token=args.cloud_token)
                rt_cum = int(rt.get("cumulative_tokens", 0)) if isinstance(rt, dict) else 0
                if rt_cum <= 0:
                    rt = fetch_remote_token_tracker(sync_model_name or args.preset, run_id=None, url=args.cloud_url, token=args.cloud_token)
                if isinstance(rt, dict):
                    cached_remote_tracker = rt
            except Exception:
                pass
        _ckpt_eff_bs = int(loaded_ckpt.get("effective_batch_size", 0) or 0)
        _min_win_slots = (
            int(min_curriculum_window)
            if getattr(args, "context_curriculum", False)
            else int(real_prompt_slots + real_target_slots)
        )
        _min_expected_tps = (
            _ckpt_eff_bs * _min_win_slots
            if (_ckpt_eff_bs > 0 and not getattr(args, "elastic_window", False))
            else None
        )
        cumulative_tokens, tok_src = resolve_resumed_cumulative_tokens(
            ckpt_cum_tokens=ckpt_cum_tokens,
            start_step=start_step,
            tokens_per_step_index=tokens_per_step_index,
            remote_tracker=cached_remote_tracker,
            tokens_per_opt_step=tokens_per_opt_step,
            ckpt_loss_tokens=cumulative_loss_tokens,
            ckpt_prompt_tokens=cumulative_prompt_tokens,
            min_expected_tokens_per_step=_min_expected_tps,
        )
        if tok_src == "repaired_8x_contamination":
            if cumulative_loss_tokens == 0 and is_pretrain_source and cumulative_tokens > 0:
                cumulative_loss_tokens = int(cumulative_tokens * (real_target_slots / max(1, real_prompt_slots + real_target_slots)))
                cumulative_prompt_tokens = max(0, cumulative_tokens - cumulative_loss_tokens)
            print(
                f"🛠️ [Token De-Contamination] Repaired 8x-inflated token counter ({ckpt_cum_tokens:,} -> {cumulative_tokens:,} / {cumulative_tokens/1e9:.3f}B) "
                f"at Step {start_step:,}."
            )
        elif tok_src == "recovered_under_count":
            if is_pretrain_source and cumulative_tokens > 0 and cumulative_loss_tokens < cumulative_tokens:
                cumulative_loss_tokens = int(cumulative_tokens * (real_target_slots / max(1, real_prompt_slots + real_target_slots)))
                cumulative_prompt_tokens = max(0, cumulative_tokens - cumulative_loss_tokens)
            print(
                f"🛠️ [Token Recovery] Repaired under-counted cumulative_tokens ({ckpt_cum_tokens:,} -> {cumulative_tokens:,} / {cumulative_tokens/1e9:.3f}B) "
                f"at Step {start_step:,} (consistent with effective_batch_size={_ckpt_eff_bs})."
            )
        elif tok_src == "remote":
            print(f"🌐 [cloud_sync] Restored persistent cumulative tokens from bioflo.in website: {cumulative_tokens:,} tokens")
        elif tok_src == "checkpoint_guarded":
            remote_bad = int((cached_remote_tracker or {}).get("cumulative_tokens", 0) or 0)
            print(
                f"🛡️ [Token Guard] Preserved authentic checkpoint cumulative_tokens ({cumulative_tokens:,}) "
                f"over mismatched remote tracker value ({remote_bad:,}) at Step {start_step:,}."
            )
        elif tok_src == "step_fallback":
            print(f"🎯 [Token Recovery] Restored step-consistent cumulative tokens: {cumulative_tokens:,} ({cumulative_tokens/1e9:.3f}B) from Step {start_step:,}")

    lifetime_tokens = initial_lifetime_tokens + cumulative_tokens
    resumed_cum_tokens = cumulative_tokens
    current_step_holder = [start_step]
    cumulative_tokens_holder = [cumulative_tokens]
    local_streamer = None
    elastic_batcher = None
    batcher = None
    is_champion = False
    save_latest = False
    tok_per_sec = 0.0

    _is_colab_env = os.path.exists("/content")
    _streamer_prefetch_depth = (
        max(16 if _is_colab_env else 64, int(spmd_fsdp_size) * max(1, int(grad_accum)) * (2 if _is_colab_env else 4))
        if use_multi_tpu_spmd
        else max(16 if _is_colab_env else 64, int(eff_num_devices) * max(1, int(eff_local_steps)) * (1 if _is_colab_env else 2))
    )
    local_streamer, elastic_batcher = build_data_stream(
        dataset_source=args.dataset_source,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        prompt_len=args.prompt_len,
        target_len=args.seq_len,
        total_window=args.total_window,
        use_elastic_window=args.elastic_window,
        vocab_size=config.vocab_size,
        prefetch_queue_size=_streamer_prefetch_depth,
        step_getter=lambda: current_step_holder[0],
        total_steps=args.total_steps,
        tokens_getter=lambda: cumulative_tokens_holder[0],
        target_tokens=int(getattr(args, "target_tokens", 41_400_000_000) or 41_400_000_000),
        prefetch=not (use_multi_tpu_local_sgd or use_multi_tpu_spmd),
        dataset_config=args.dataset_config,
        dataset_revision=args.dataset_revision,
        retrieval_injection=args.retrieval_injection,
        data_dir=getattr(args, "data_dir", None),
    )
    batcher = elastic_batcher

    def _unpack_batch(batch_tuple):
        if len(batch_tuple) == 6:
            return batch_tuple[2], batch_tuple[3], batch_tuple[4], batch_tuple[5]
        if len(batch_tuple) == 5:
            return batch_tuple[2], batch_tuple[3], batch_tuple[4], None
        if len(batch_tuple) == 4:
            if hasattr(batch_tuple[0], "shape") and hasattr(batch_tuple[1], "shape"):
                return batch_tuple[0], batch_tuple[1], batch_tuple[2], batch_tuple[3]
            return batch_tuple[2], batch_tuple[3], None, None
        if len(batch_tuple) == 3:
            return batch_tuple[0], batch_tuple[1], batch_tuple[2], None
        return batch_tuple[0], batch_tuple[1], None, None

    # 10. XLA Ahead-Of-Time Compilation (non-mutating warmup matching real feedback signature)
    print(f"\n⚡ Compiling XLA computation graph on {backend}...")
    t0_compile = time.time()
    dummy_prompt_len = args.prompt_len if is_midtrain_p2 else (1 if is_pretrain_source else args.prompt_len)
    dummy_target_len = args.seq_len if is_midtrain_p2 else (args.total_window if is_pretrain_source else args.seq_len)
    dummy_fb_fill = pad_id if is_pretrain_source else -100
    if use_multi_tpu_spmd:
        while True:
            spmd_bs = args.batch_size * spmd_fsdp_size
            if grad_accum > 1:
                dummy_prompts = np.zeros((grad_accum, spmd_bs, dummy_prompt_len), dtype=np.int32)
                dummy_targets = np.zeros((grad_accum, spmd_bs, dummy_target_len), dtype=np.int32)
                dummy_feedback = (
                    np.full((grad_accum, spmd_bs, dummy_target_len), dummy_fb_fill, dtype=np.int32)
                    if (elastic_batcher is not None)
                    else None
                )
                dummy_weights = (
                    np.ones((grad_accum, spmd_bs, dummy_target_len), dtype=np.float32)
                    if is_pretrain_source
                    else None
                )
            else:
                dummy_prompts = np.zeros((spmd_bs, dummy_prompt_len), dtype=np.int32)
                dummy_targets = np.zeros((spmd_bs, dummy_target_len), dtype=np.int32)
                dummy_feedback = (
                    np.full((spmd_bs, dummy_target_len), dummy_fb_fill, dtype=np.int32)
                    if (elastic_batcher is not None)
                    else None
                )
                dummy_weights = (
                    np.ones((spmd_bs, dummy_target_len), dtype=np.float32)
                    if is_pretrain_source
                    else None
                )
            try:
                _aot_spmd_step = (
                    spmd_train_step_frozen
                    if (param_masks is not None and engram_freeze_steps > 0 and start_step < engram_freeze_steps and spmd_train_step_frozen is not None)
                    else spmd_train_step_anneal
                )
                if hasattr(_aot_spmd_step, "aot_compile"):
                    # AOT-compile the exact donating production executable once — avoids compiling a
                    # throwaway non-donating warmup executable that doubles compile time and pins VRAM.
                    _aot_spmd_step.aot_compile(
                        params,
                        opt_state,
                        dummy_prompts,
                        dummy_targets,
                        args.lr,
                        feedback_tokens=dummy_feedback,
                        sampling_p=args.min_sampling_p,
                        target_weights=dummy_weights,
                    )
                    init_loss_val = float(best_eval_loss) if (start_step > 0 and math.isfinite(best_eval_loss)) else 0.0
                else:
                    _warm_p, _warm_opt, initial_loss = _aot_spmd_step(
                        params,
                        opt_state,
                        dummy_prompts,
                        dummy_targets,
                        args.lr,
                        feedback_tokens=dummy_feedback,
                        sampling_p=args.min_sampling_p,
                        target_weights=dummy_weights,
                        use_donation=False,
                    )
                    jax.block_until_ready(initial_loss)
                    init_loss_val = float(initial_loss)
                    del _warm_p, _warm_opt
                break
            except Exception as e_warm_spmd:
                if is_rendezvous_error(e_warm_spmd):
                    print(
                        f"🛡️ [Rendezvous Fallback] Multi-device XLA warmup hit clique timeout ({type(e_warm_spmd).__name__}). "
                        f"Switching cleanly to single-accelerator execution on {devices[0]}..."
                    )
                    jax.clear_caches()
                    use_multi_tpu_spmd = False
                    use_multi_tpu_local_sgd = False
                    spmd_mesh = None
                    spmd_fsdp_size, spmd_mp_size, spmd_dp, eff_num_devices = 1, 1, 1, 1
                    eff_batch_size = args.batch_size * spmd_dp * grad_accum
                    step_index_batch_size = eff_batch_size
                    params = jax.tree_util.tree_map(lambda x: jax.device_put(x, devices[0]), unshard_to_host(params))
                    opt_state = jax.tree_util.tree_map(lambda x: jax.device_put(x, devices[0]), unshard_to_host(opt_state))
                    train_step_fn_anneal = build_train_step_spheroid(
                        config, buffers, pad_id=pad_id, weight_decay=args.weight_decay,
                        repetition_penalty=args.repetition_penalty, remat=remat_choice,
                        deliberation_mode=args.deliberation_mode, param_masks=phase2_param_masks,
                        scmer_lambda=eff_scmer_lambda, scmer_subsample=eff_scmer_subsample,
                        scmer_interval=eff_scmer_interval, scmer_margin=eff_scmer_margin,
                        scmer_pair_samples=eff_scmer_pairs,
                        donate=True,
                    )
                    train_step_fn_frozen = train_step_fn_anneal
                    train_step_fn = train_step_fn_anneal
                    if grad_accum > 1:
                        compute_grad_step, apply_opt_step_anneal = build_spheroid_train_engine(
                            config, buffers, pad_id=pad_id, weight_decay=args.weight_decay,
                            repetition_penalty=args.repetition_penalty, remat=remat_choice,
                            deliberation_mode=args.deliberation_mode, param_masks=phase2_param_masks,
                            scmer_lambda=eff_scmer_lambda, scmer_subsample=eff_scmer_subsample,
                            scmer_interval=eff_scmer_interval, scmer_margin=eff_scmer_margin,
                            scmer_pair_samples=eff_scmer_pairs,
                            donate=True,
                        )
                        apply_opt_step_frozen = apply_opt_step_anneal
                        apply_opt_step = apply_opt_step_anneal
                    else:
                        compute_grad_step, apply_opt_step = None, None
                    _w_q = jnp.zeros((args.batch_size, dummy_prompt_len), dtype=jnp.int32)
                    _w_r = jnp.zeros((args.batch_size, dummy_target_len), dtype=jnp.int32)
                    _w_fb = jnp.full((args.batch_size, dummy_target_len), dummy_fb_fill, dtype=jnp.int32) if (elastic_batcher is not None) else None
                    _w_wt = jnp.ones((args.batch_size, dummy_target_len), dtype=jnp.float32) if is_pretrain_source else None
                    if hasattr(train_step_fn, "aot_compile"):
                        train_step_fn.aot_compile(
                            params, opt_state, _w_q, _w_r, args.lr, feedback_tokens=_w_fb, sampling_p=args.min_sampling_p, target_weights=_w_wt,
                        )
                        init_loss_val = float(best_eval_loss) if (start_step > 0 and math.isfinite(best_eval_loss)) else 0.0
                    else:
                        _warm_p, _warm_opt, initial_loss = train_step_fn(
                            params, opt_state, _w_q, _w_r, args.lr, feedback_tokens=_w_fb, target_weights=_w_wt,
                        )
                        jax.block_until_ready(initial_loss)
                        init_loss_val = float(initial_loss)
                        del _warm_p, _warm_opt
                    break
                if not is_oom_error(e_warm_spmd) or (args.batch_size <= 1 and remat_choice):
                    raise
                args.batch_size, grad_accum = oom_handler.handle_oom(
                    e_warm_spmd, step=0, current_remat=remat_choice
                )
                eff_batch_size = args.batch_size * spmd_dp * grad_accum
                step_index_batch_size = args.batch_size if use_multi_tpu_local_sgd else eff_batch_size
                remat_choice = oom_handler.remat
                oom_handler.update_streamer(elastic_batcher or local_streamer)
                clear_compiled_executables(spmd_train_step_anneal, spmd_train_step_frozen)
                spmd_train_step_anneal, spmd_train_step_frozen = rebuild_spmd_step_pair(
                    build_spmd_train_step_spheroid,
                    config=config,
                    buffers=buffers,
                    mesh=spmd_mesh,
                    params=params,
                    opt_state=opt_state,
                    phase2_param_masks=phase2_param_masks,
                    param_masks=param_masks,
                    pad_id=pad_id,
                    weight_decay=args.weight_decay,
                    repetition_penalty=args.repetition_penalty,
                    remat=remat_choice,
                    grad_accum=grad_accum,
                    deliberation_mode=args.deliberation_mode,
                    scmer_lambda=eff_scmer_lambda,
                    scmer_subsample=eff_scmer_subsample,
                    scmer_interval=eff_scmer_interval,
                    scmer_margin=eff_scmer_margin,
                    scmer_pair_samples=eff_scmer_pairs,
                    donate=True,
                    replicated_params=use_replicated_dp_spmd,
                    replicated_opt=use_replicated_opt_spmd,
                )
    elif use_multi_tpu_local_sgd:
        dummy_prompts = np.zeros((eff_num_devices, eff_local_steps, args.batch_size, dummy_prompt_len), dtype=np.int32)
        dummy_targets = np.zeros((eff_num_devices, eff_local_steps, args.batch_size, dummy_target_len), dtype=np.int32)
        dummy_feedback = (
            np.full((eff_num_devices, eff_local_steps, args.batch_size, dummy_target_len), dummy_fb_fill, dtype=np.int32)
            if (elastic_batcher is not None)
            else None
        )
        dummy_weights = (
            np.ones((eff_num_devices, eff_local_steps, args.batch_size, dummy_target_len), dtype=np.float32)
            if is_pretrain_source
            else None
        )
        try:
            _warm_p, _warm_opt, initial_loss = pmap_round_fn(
                rep_params,
                rep_opt_state,
                dummy_prompts,
                dummy_targets,
                args.lr,
                feedback_micro=dummy_feedback,
                target_weights_micro=dummy_weights,
            )
            jax.block_until_ready(initial_loss)
            init_loss_val = float(initial_loss[0])
            del _warm_p, _warm_opt
        except Exception as e_warm_pmap:
            if not is_rendezvous_error(e_warm_pmap):
                raise
            print(
                f"🛡️ [Rendezvous Fallback] pmap warmup hit clique timeout ({type(e_warm_pmap).__name__}). "
                f"Falling back cleanly to single-accelerator JIT on {devices[0]}..."
            )
            jax.clear_caches()
            use_multi_tpu_local_sgd = False
            eff_num_devices, eff_local_steps, step_stride = 1, 1, 1
            spmd_dp = 1
            eff_batch_size = args.batch_size * spmd_dp * grad_accum
            step_index_batch_size = eff_batch_size
            rep_params = None
            rep_opt_state = None
            train_step_fn_anneal = build_train_step_spheroid(
                config, buffers, pad_id=pad_id, weight_decay=args.weight_decay,
                repetition_penalty=args.repetition_penalty, remat=remat_choice,
                deliberation_mode=args.deliberation_mode, param_masks=phase2_param_masks,
                scmer_lambda=eff_scmer_lambda, scmer_subsample=eff_scmer_subsample,
                scmer_interval=eff_scmer_interval, scmer_margin=eff_scmer_margin,
                scmer_pair_samples=eff_scmer_pairs,
                donate=True,
            )
            train_step_fn_frozen = train_step_fn_anneal
            train_step_fn = train_step_fn_anneal
            _w_q = jnp.zeros((args.batch_size, dummy_prompt_len), dtype=jnp.int32)
            _w_r = jnp.zeros((args.batch_size, dummy_target_len), dtype=jnp.int32)
            _w_fb = jnp.full((args.batch_size, dummy_target_len), dummy_fb_fill, dtype=jnp.int32) if (elastic_batcher is not None) else None
            _w_wt = jnp.ones((args.batch_size, dummy_target_len), dtype=jnp.float32) if is_pretrain_source else None
            if hasattr(train_step_fn, "aot_compile"):
                train_step_fn.aot_compile(
                    params, opt_state, _w_q, _w_r, args.lr, feedback_tokens=_w_fb, sampling_p=args.min_sampling_p, target_weights=_w_wt,
                )
                init_loss_val = float(best_eval_loss) if (start_step > 0 and math.isfinite(best_eval_loss)) else 0.0
            else:
                _warm_p, _warm_opt, initial_loss = train_step_fn(
                    params, opt_state, _w_q, _w_r, args.lr, feedback_tokens=_w_fb, target_weights=_w_wt,
                )
                jax.block_until_ready(initial_loss)
                init_loss_val = float(initial_loss)
                del _warm_p, _warm_opt
    else:
        while True:
            _fused_single_accum = (compute_grad_step is None) and (grad_accum > 1)
            _dummy_lead = (grad_accum, args.batch_size) if _fused_single_accum else (args.batch_size,)
            dummy_prompts = jnp.zeros((*_dummy_lead, dummy_prompt_len), dtype=jnp.int32)
            dummy_targets = jnp.zeros((*_dummy_lead, dummy_target_len), dtype=jnp.int32)
            dummy_feedback = (
                jnp.full((*_dummy_lead, dummy_target_len), dummy_fb_fill, dtype=jnp.int32)
                if (elastic_batcher is not None)
                else None
            )
            dummy_weights = (
                jnp.ones((*_dummy_lead, dummy_target_len), dtype=jnp.float32)
                if is_pretrain_source
                else None
            )
            try:
                if compute_grad_step is not None and grad_accum > 1:
                    _warm_loss, _warm_grads = compute_grad_step(
                        params,
                        dummy_prompts,
                        dummy_targets,
                        feedback_tokens=dummy_feedback,
                        sampling_p=args.min_sampling_p,
                        target_weights=dummy_weights,
                    )
                    jax.block_until_ready(_warm_loss)
                    init_loss_val = float(_warm_loss)
                    del _warm_loss, _warm_grads
                else:
                    _aot_single_step = (
                        train_step_fn_frozen
                        if (param_masks is not None and engram_freeze_steps > 0 and start_step < engram_freeze_steps and train_step_fn_frozen is not None)
                        else train_step_fn
                    )
                    if hasattr(_aot_single_step, "aot_compile"):
                        # AOT-compile the exact single-device donating executable without mutating weights
                        _aot_single_step.aot_compile(
                            params,
                            opt_state,
                            dummy_prompts,
                            dummy_targets,
                            args.lr,
                            feedback_tokens=dummy_feedback,
                            sampling_p=args.min_sampling_p,
                            target_weights=dummy_weights,
                        )
                        init_loss_val = float(best_eval_loss) if (start_step > 0 and math.isfinite(best_eval_loss)) else 0.0
                    else:
                        _warm_p, _warm_opt, initial_loss = _aot_single_step(
                            params,
                            opt_state,
                            dummy_prompts,
                            dummy_targets,
                            args.lr,
                            feedback_tokens=dummy_feedback,
                            sampling_p=args.min_sampling_p,
                            target_weights=dummy_weights,
                        )
                        jax.block_until_ready(initial_loss)
                        init_loss_val = float(initial_loss)
                        del _warm_p, _warm_opt
                break
            except Exception as e_warm:
                if not is_oom_error(e_warm) or args.batch_size <= 1:
                    raise
                args.batch_size, grad_accum = oom_handler.handle_oom(e_warm, step=0)
                eff_batch_size = args.batch_size * spmd_dp * grad_accum
                step_index_batch_size = args.batch_size if use_multi_tpu_local_sgd else eff_batch_size
                oom_handler.update_streamer(elastic_batcher or local_streamer)
                if compute_grad_step is None:
                    clear_compiled_executables(train_step_fn_anneal, train_step_fn_frozen, clear_jax_caches=False, run_gc=False)
                    train_step_fn_anneal, train_step_fn_frozen, _, _, _ = rebuild_single_device_step_pair(
                        build_train_step_spheroid,
                        None,
                        compute_grad_step=None,
                        config=config,
                        buffers=buffers,
                        phase2_param_masks=phase2_param_masks,
                        param_masks=param_masks,
                        grad_accum=grad_accum,
                        pad_id=pad_id,
                        weight_decay=args.weight_decay,
                        repetition_penalty=args.repetition_penalty,
                        remat=remat_choice,
                        deliberation_mode=args.deliberation_mode,
                        scmer_lambda=eff_scmer_lambda,
                        scmer_subsample=eff_scmer_subsample,
                        scmer_interval=eff_scmer_interval,
                        scmer_margin=eff_scmer_margin,
                        scmer_pair_samples=eff_scmer_pairs,
                        donate=True,
                    )
                    train_step_fn = train_step_fn_anneal
    if start_step > 0 and math.isfinite(best_eval_loss):
        print(f"✓ XLA Compilation complete in {time.time() - t0_compile:.2f}s! Baseline Restored Loss: {best_eval_loss:.4f} (Tracer init: {init_loss_val:.2f})")
    else:
        print(f"✓ XLA Compilation complete in {time.time() - t0_compile:.2f}s! Initial Loss: {init_loss_val:.4f}")
    _trim_host_ram()

    # 9. Clean Multi-Domain Held-Out Validation Split (deferred lazily for pretrain/midtrain so startup isn't blocked)
    eval_batches = []
    eval_domains = []
    eval_weights = []
    eval_split_pending = False

    def generate_held_out_split(stage_name: str, target_length: int):
        nonlocal eval_batches, eval_domains, eval_weights
        if not is_pretrain_source:
            return
        try:
            from src.elastic_window import build_pretrain_eval_split
            eval_prompt_len = int(args.prompt_len) if is_midtrain_p2 else 1
            single_deep_eval = _single_deep_eval_map.get(getattr(args, "dataset_source", "").lower())
            is_mid_p2_eval = stage_name in _mid_p2_aliases or _ds_lower in _mid_p2_aliases
            is_mid = stage_name in ("midtrain", "midtraining") or getattr(args, "dataset_source", "") in ("midtrain", "midtraining")
            is_reasoning = stage_name in ("deep_reasoning", "reasoning", "stage2", "stage_2")
            if single_deep_eval is not None:
                weights_req = {single_deep_eval[0]: 1.0}
                desc = single_deep_eval[1]
            elif is_reasoning:
                weights_req = {"math": 0.35, "cosmopedia": 0.35, "code": 0.20, "edu_academic": 0.10}
                desc = "Stage 2: Deep Reasoning (DeepMath 35%, DeepSynth 35%, DeepCode 20%, DeepWeb 10%)"
            elif is_mid_p2_eval:
                weights_req = {"edu_academic": 0.20, "math": 0.35, "cosmopedia": 0.25, "code": 0.20}
                desc = f"Mid-Training Phase 2 Multi-Token Prompts (prompt_len={eval_prompt_len})"
            elif is_mid:
                weights_req = {"edu_academic": 0.40, "math": 0.30, "cosmopedia": 0.15, "code": 0.15}
                desc = "Mid-Training (DeepWeb 40%, DeepMath 30%, DeepSynth 15%, DeepCode 15%)"
            else:
                if local_streamer is not None and hasattr(local_streamer, "_refresh_curriculum_shares"):
                    try:
                        local_streamer._refresh_curriculum_shares()
                    except Exception:
                        pass
                if local_streamer is not None and hasattr(local_streamer, "shares") and local_streamer.shares:
                    weights_req = dict(local_streamer.shares)
                else:
                    cur_tok = float(cumulative_tokens_holder[0]) if "cumulative_tokens_holder" in locals() and cumulative_tokens_holder else 0.0
                    tgt_tok_budget = float(getattr(args, "target_tokens", 41_400_000_000) or 41_400_000_000)
                    prog = cur_tok / max(1.0, tgt_tok_budget)
                    if prog < 0.55:
                        weights_req = {"edu_academic": 0.90, "code": 0.10}
                    elif prog < 0.73:
                        weights_req = {"edu_academic": 0.75, "code": 0.20, "math": 0.05}
                    elif prog < 0.91:
                        weights_req = {"edu_academic": 0.70, "code": 0.20, "math": 0.10}
                    else:
                        weights_req = {"edu_academic": 0.58, "code": 0.24, "math": 0.14, "cosmopedia": 0.04}
                pct_str = ", ".join(f"{d} {w*100:.0f}%" for d, w in weights_req.items())
                desc = f"Pretrain Token-Based Mixture ({pct_str})"
            domains_req = list(weights_req.keys())
            eval_num_batches = max(
                1,
                int(getattr(args, "grad_accum", 1)),
                int(getattr(args, "effective_batch_size", args.batch_size) // max(1, args.batch_size)),
            )
            eval_bs = max(args.batch_size, spmd_fsdp_size if use_multi_tpu_spmd else 1)
            if use_multi_tpu_spmd and spmd_fsdp_size > 1 and (eval_bs % spmd_fsdp_size != 0):
                eval_bs = ((eval_bs + spmd_fsdp_size - 1) // spmd_fsdp_size) * spmd_fsdp_size
            new_batches, new_domains, new_weights = build_pretrain_eval_split(
                tokenizer=tokenizer,
                batch_size=eval_bs,
                prompt_len=eval_prompt_len,
                target_len=target_length,
                target_pad_id=pad_id,
                pad_id=pad_id,
                return_weights=True,
                domains=domains_req,
                domain_weights=weights_req,
                num_batches=eval_num_batches,
            )
            if new_batches:
                had_prev_eval = bool(eval_batches)
                eval_batches = new_batches
                eval_domains = new_domains
                eval_weights = new_weights
                if had_prev_eval:
                    _trim_host_ram()
                print(f"✅ Held-Out Validation [{desc}]: Prepared {len(eval_batches)} domains (Target Length: {target_length}):")
                for d_name, d_wt in zip(eval_domains, eval_weights):
                    print(f"   ├─ Domain: {d_name} (Weight: {d_wt*100:.0f}%)")
            else:
                print(f"⚠️ Held-Out Validation ({stage_name}): Online streams returned 0 batches. Keeping current validation set.")
        except Exception as e:
            print(f"⚠️ Pretrain validation setup notice ({stage_name}): {e}. Keeping current validation set.")

    if is_pretrain_source:
        if int(getattr(args, "eval_interval", 1000)) <= 10:
            _init_eval_stage = (
                "deep_reasoning" if _ds_lower in ("deep_reasoning", "reasoning")
                else ("midtrain_phase2" if is_midtrain_p2 else ("midtrain" if _ds_lower in ("midtrain", "midtraining") else "pretrain"))
            )
            generate_held_out_split(_init_eval_stage, args.seq_len if is_midtrain_p2 else args.total_window)
        else:
            eval_split_pending = True
            print(
                f"⏭️ [Validation] Deferring held-out split construction until first eval "
                f"(every {args.eval_interval:,} steps) to eliminate startup stalls."
            )
    else:
        try:
            from src.elastic_window import build_canonical_eval_split
            eval_batches, eval_domains = build_canonical_eval_split(
                tokenizer=tokenizer,
                batch_size=args.batch_size,
                prompt_len=(1 if is_pretrain_source else args.prompt_len),
                target_len=args.seq_len,
                target_pad_id=-100,
                pad_id=pad_id,
            )
            eval_weights = [1.0 / len(eval_domains)] * len(eval_domains)
            print(f"✅ Clean Benchmark Held-Out Validation: Prepared {len(eval_batches)} canonical evaluation domains:")
            for d_name in eval_domains:
                print(f"   ├─ Domain: {d_name}")
        except Exception as e:
            print(f"⚠️ Canonical validation setup notice: {e}. Falling back to active stream.")
            eval_batches = []

    if (not eval_batches) and (not eval_split_pending):
        try:
            if elastic_batcher is not None:
                for _ in range(4):
                    b_tup = (
                        elastic_batcher.get_batch()
                        if hasattr(elastic_batcher, "get_batch")
                        else elastic_batcher.next_batch()
                    )
                    eval_batches.append(_unpack_batch(b_tup))
            elif local_streamer is not None:
                for _ in range(4):
                    vp, vt = local_streamer.get_batch()
                    eval_batches.append((vp, vt, None))
            elif os.path.exists("data/tokenizer"):
                stream_val = LinguisticDataStreamer(
                    batch_size=args.batch_size,
                    prompt_len=(1 if is_pretrain_source else args.prompt_len),
                    target_len=args.seq_len,
                    vocab_size=config.vocab_size,
                    data_dir=getattr(args, "data_dir", None),
                    queue_size=4,
                    target_pad_id=pad_id if is_pretrain_source else -100,
                )
                try:
                    for _ in range(4):
                        vp, vt = stream_val.get_batch()
                        eval_batches.append((vp, vt, None))
                finally:
                    if hasattr(stream_val, "stop"):
                        stream_val.stop()
            eval_domains = [f"Domain_{i}" for i in range(len(eval_batches))]
            eval_weights = [1.0 / len(eval_batches)] * len(eval_batches)
            print(f"✅ Prepared {len(eval_batches)} fallback evaluation batches.")
        except Exception as e_inner:
            print(f"⚠️ Fallback validation setup notice: {e_inner}")

    # 9b. Smart Dynamic Multi-Domain Mixture Controller
    smart_mixture_controller = None
    if getattr(args, "smart_mixture", False) and hasattr(batcher, "update_shares"):
        try:
            from src.smart_mixture import SmartMixtureController
            smart_mixture_controller = SmartMixtureController(
                initial_shares=getattr(batcher, "shares", {}),
                eta=getattr(args, "smart_mixture_eta", 0.08),
                prior_weight=getattr(args, "smart_mixture_prior_weight", 0.20),
                overfit_threshold=getattr(args, "smart_mixture_overfit_thresh", 0.04),
            )
            print(f"⚖️ [Smart Mixture Engine] Initialized dynamic multi-domain mixture controller across {len(smart_mixture_controller.current_shares)} domains.")
        except Exception as e_mix:
            print(f"⚠️ [Smart Mixture Engine] Setup notice: {e_mix}")
            smart_mixture_controller = None

    eval_config = dataclasses.replace(config, use_selective_loss=False, z_loss_weight=0.0, shortcut_dropout_rate=0.0, shell_balance_loss_weight=0.0, mot_balance_loss_weight=0.0, shortcut_fast_exit_loss_weight=0.0) if dataclasses.is_dataclass(config) else config

    if use_multi_tpu_spmd and spmd_mesh is not None:
        eval_step_loss = build_spmd_eval_step(
            eval_config,
            buffers,
            spmd_mesh,
            params,
            pad_id=pad_id,
            deliberation_mode=args.deliberation_mode,
            replicated_params=use_replicated_dp_spmd,
        )
    else:
        @jax.jit
        def eval_step_loss(p, q_b, r_b, fb_b=None, enc_alpha: float = 1.0):
            return training_rollout(
                params=p,
                prompts=q_b,
                target_len=r_b.shape[1],
                buffers=buffers,
                config=eval_config,
                feedback_tokens=fb_b,
                feedback_is_shifted=True,
                pad_id=pad_id,
                targets=r_b,
                remat=False,
                pure_teacher_forcing=True,
                deliberation_mode=args.deliberation_mode,
                repetition_penalty=1.0,
                encephalization_alpha=enc_alpha,
            )

    # 10. Learning Rate & Scheduled Sampling Schedules
    def get_learning_rate(
        step_idx: int,
        total_s: int,
        peak_lr: float,
        min_lr: float,
        warmup_s: int,
        cur_tokens: Optional[float] = None,
        target_toks: Optional[float] = None,
    ) -> float:
        if step_idx <= warmup_s:
            return float(peak_lr * (float(step_idx) / max(1.0, float(warmup_s))))
        if args.lr_schedule == "warm_restart":
            # Relative to start_step on resumption so fresh cycles always start at peak_lr rather than arbitrary modulo offset
            ref_step = start_step if start_step > 0 else warmup_s
            cycle_step = max(0, step_idx - ref_step) % max(1, args.restart_steps)
            ratio = float(cycle_step) / float(args.restart_steps)
            coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
            return float(min_lr + (peak_lr - min_lr) * coeff)
        elif args.lr_schedule == "session":
            # Session-relative cosine decay across current resumption window
            elapsed = max(0, step_idx - start_step)
            session_len = max(1, total_s - start_step)
            ratio = min(1.0, float(elapsed) / float(session_len))
            coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
            return float(min_lr + (peak_lr - min_lr) * coeff)
        elif args.lr_schedule == "anneal":
            # 3-Phase Re-Warmup & Annealing Schedule:
            #   Phase 1 (0 .. warmup_s): Linear 0 -> peak_lr (handled above)
            #   Phase 2 (.. 75% budget): Gentle Cosine peak_lr -> min_lr
            #   Phase 3 (75% .. 100%):   Linear Decay min_lr -> 0.0
            if cur_tokens is not None and target_toks is not None and float(target_toks) > 0.0:
                prog = min(1.0, max(0.0, float(cur_tokens) / float(target_toks)))
            else:
                prog = min(1.0, max(0.0, float(step_idx - warmup_s) / max(1.0, float(total_s - warmup_s))))
            cooldown_start = 0.75
            if prog < cooldown_start:
                p2 = prog / cooldown_start
                coeff = 0.5 * (1.0 + math.cos(math.pi * p2))
                return float(min_lr + (peak_lr - min_lr) * coeff)
            else:
                p3 = (prog - cooldown_start) / (1.0 - cooldown_start)
                return float(max(0.0, min_lr * (1.0 - p3)))
        else:  # cosine (token-progress when token budget is active, step-progress fallback otherwise)
            if cur_tokens is not None and target_toks is not None and float(target_toks) > 0.0:
                ratio = min(1.0, max(0.0, float(cur_tokens) / float(target_toks)))
            else:
                ratio = min(1.0, float(step_idx - warmup_s) / max(1.0, float(total_s - warmup_s)))
            coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
            return float(min_lr + (peak_lr - min_lr) * coeff)

    def get_sampling_p(step_idx: int, sched_steps: int, min_p: float, nominal_pitfall: float = 0.0, current_loss: Optional[float] = None) -> Tuple[float, float, float]:
        if min_p >= 1.0 - 1e-4:
            return 1.0, 0.0, 0.0
        if args.deliberation_mode == "teacher_forcing":
            return float(min_p), 0.0, 0.0
        if sched_steps <= 0:
            nominal_p = min_p
        elif args.deliberation_mode == "internal":
            nominal_p = min_p
        else:
            # Relative annealing from start_step allows smooth curriculum transition on resumption without gradient shock
            elapsed = max(0, step_idx - start_step)
            ratio = min(1.0, float(elapsed) / float(sched_steps))
            coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
            nominal_p = float(min_p + (1.0 - min_p) * coeff)

        # Loss-Window Governor: automatically keeps loss within [loss_floor, loss_ceiling]
        alpha_gov = 0.0
        if getattr(args, "loss_window_governor", True) and current_loss is not None and math.isfinite(current_loss):
            c_floor = float(getattr(args, "loss_floor", 2.80))
            c_ceil = float(getattr(args, "loss_ceiling", 3.25))
            if c_ceil > c_floor:
                alpha_gov = max(0.0, min(1.0, (float(current_loss) - c_floor) / (c_ceil - c_floor)))

        # When alpha_gov -> 1.0 (loss climbing), sampling_p floats smoothly back to 1.0 (pure teacher forcing)
        # and pitfall perturbation is suppressed to 0.0 to stabilize the descent
        effective_p = nominal_p + alpha_gov * (1.0 - nominal_p)
        effective_pitfall = nominal_pitfall * (1.0 - alpha_gov)
        if effective_p >= 1.0 - 1e-4:
            effective_p = 1.0
        return float(effective_p), float(effective_pitfall), float(alpha_gov)

    # 11. High-Throughput Training Loop
    print("\n" + "=" * 80)
    print(f"🚀 Training {args.total_steps:,} Steps (Resuming Step {start_step:,})")
    print(f"   • Batch Size       : {args.batch_size} per {backend} shard")
    if use_multi_tpu_spmd:
        print(f"   • Multi-{backend} Engine: 2D SPMD (fsdp={spmd_fsdp_size}, mp={spmd_mp_size}, grad_accum={grad_accum})")
    elif use_multi_tpu_local_sgd:
        print(f"   • Multi-{backend} Engine: Local-SGD ({eff_num_devices} devices x {eff_local_steps} local steps = +{step_stride} steps/round)")
    print(f"   • Sequence Length  : {args.seq_len}")
    print(f"   • Deliberation Mode: {args.deliberation_mode} (Sampling P: {args.min_sampling_p})")
    print(f"   • Async Checkpoint : 0ms {backend} Pause (Latest: every {args.save_interval} steps)")
    print("=" * 80 + "\n")

    def _next_batch():
        if elastic_batcher is not None:
            batch_tuple = (
                elastic_batcher.get_batch()
                if hasattr(elastic_batcher, "get_batch")
                else elastic_batcher.next_batch()
            )
            return _unpack_batch(batch_tuple)
        if hasattr(local_streamer, "get_batch"):
            try:
                prompt_b, target_b, weights_b = local_streamer.get_batch(return_weights=True)
                return prompt_b, target_b, None, weights_b
            except Exception:
                prompt_b, target_b = local_streamer.get_batch()
                return prompt_b, target_b, None, None
        prompt_b, target_b = local_streamer.get_batch()
        return prompt_b, target_b, None, None

    _round_bucket_idx = 0

    def _build_multi_tpu_round():
        nonlocal _round_bucket_idx
        total_shards = eff_num_devices * eff_local_steps
        bucket_batcher = elastic_batcher
        if bucket_batcher is not None and hasattr(bucket_batcher, "batcher"):
            bucket_batcher = bucket_batcher.batcher
        bucket_idx = None
        if bucket_batcher is not None and hasattr(bucket_batcher, "buckets"):
            bucket_idx = _round_bucket_idx % len(bucket_batcher.buckets)
            _round_bucket_idx += 1
        qs, rs, fbs, wts = [], [], [], []
        for _ in range(total_shards):
            if bucket_idx is not None:
                batch_tuple = bucket_batcher.next_batch(bucket_idx=bucket_idx)
                b_unpack = _unpack_batch(batch_tuple)
            else:
                b_unpack = _next_batch()
            pb, tb = b_unpack[0], b_unpack[1]
            fb = b_unpack[2] if len(b_unpack) > 2 else None
            wb = b_unpack[3] if len(b_unpack) > 3 else None
            qs.append(np.asarray(pb, dtype=np.int32))
            rs.append(np.asarray(tb, dtype=np.int32))
            if fb is not None:
                fbs.append(np.asarray(fb, dtype=np.int32))
            if wb is not None:
                wts.append(np.asarray(wb, dtype=np.float32))
        b_p, l_p = qs[0].shape
        b_t, l_t = rs[0].shape
        q_arr = np.stack(qs, axis=0).reshape(eff_num_devices, eff_local_steps, b_p, l_p)
        r_arr = np.stack(rs, axis=0).reshape(eff_num_devices, eff_local_steps, b_t, l_t)
        fb_arr = (
            np.stack(fbs, axis=0).reshape(eff_num_devices, eff_local_steps, b_t, l_t)
            if len(fbs) == total_shards
            else None
        )
        if len(wts) == total_shards:
            w_stacked = np.stack(wts, axis=0)
            if wts[0].ndim == 2:
                wt_arr = w_stacked.reshape(eff_num_devices, eff_local_steps, b_t, l_t)
            else:
                wt_arr = w_stacked.reshape(eff_num_devices, eff_local_steps, b_t)
        else:
            wt_arr = None
        return q_arr, r_arr, fb_arr, wt_arr

    def _count_real_tokens(prompts: Any, targets: Any) -> Tuple[int, int, int, int]:
        """Count non-padding input and loss-bearing target tokens separately.

        Static TPU shapes are an implementation detail, not training-data
        volume. Reporting valid prompt and loss-bearing tokens separately ensures
        honest token accounting.
        """
        p = np.asarray(prompts)
        t = np.asarray(targets)
        valid_prompt = int(np.count_nonzero(p != pad_id))
        valid_loss = int(np.count_nonzero(t >= 0))
        total_slots = int(p.size + t.size)
        real_tokens = valid_prompt + valid_loss
        padded_slots = total_slots - real_tokens
        return real_tokens, valid_prompt, valid_loss, padded_slots

    _multi_tpu_queue = None
    _multi_tpu_stop = None
    _multi_tpu_thread = None
    _pmap_batch_sharding = None
    if use_multi_tpu_local_sgd:
        import queue as _py_queue
        import threading as _py_threading
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        _pmap_batch_sharding = (
            NamedSharding(Mesh(np.array(devices), ("_pmap_dev",)), P("_pmap_dev"))
            if len(devices) == eff_num_devices
            else None
        )
        _multi_tpu_queue = _py_queue.Queue(maxsize=3)
        _multi_tpu_stop = _py_threading.Event()

        def _multi_tpu_prefetch_worker():
            # Keep background worker strictly host-side (NumPy assembly + token counting) so
            # jax.device_put runs on the main thread with zero cross-thread PJRT lock contention
            # and zero synchronous device-to-host token-counting copies on TPU.
            while not _multi_tpu_stop.is_set():
                try:
                    q_a, r_a, fb_a, wt_a = _build_multi_tpu_round()
                    tok_counts = _count_real_tokens(q_a, r_a)
                    item = (q_a, r_a, fb_a, wt_a, tok_counts)
                    while not _multi_tpu_stop.is_set():
                        try:
                            _multi_tpu_queue.put(item, timeout=0.2)
                            break
                        except _py_queue.Full:
                            continue
                except Exception as exc:
                    if not _multi_tpu_stop.is_set():
                        _multi_tpu_queue.put(exc)
                    break

        _multi_tpu_thread = _py_threading.Thread(
            target=_multi_tpu_prefetch_worker, name="MultiTpuRoundPrefetcher", daemon=True
        )
        _multi_tpu_thread.start()

    def _next_multi_tpu_round():
        if _multi_tpu_queue is not None:
            t_wait = time.perf_counter()
            item = _multi_tpu_queue.get()
            wait_s = time.perf_counter() - t_wait
            if wait_s >= 5.0:
                print(f"⏱️ [Multi-TPU Stall Notice] Local-SGD data prefetch waited {wait_s:.1f}s for host round assembly.", flush=True)
            if isinstance(item, Exception):
                raise item
            q_a, r_a, fb_a, wt_a, tok_counts = item
            if _pmap_batch_sharding is not None:
                q_a = jax.device_put(q_a, _pmap_batch_sharding)
                r_a = jax.device_put(r_a, _pmap_batch_sharding)
                if fb_a is not None:
                    fb_a = jax.device_put(fb_a, _pmap_batch_sharding)
                if wt_a is not None:
                    wt_a = jax.device_put(wt_a, _pmap_batch_sharding)
            return q_a, r_a, fb_a, wt_a, tok_counts
        q_a, r_a, fb_a, wt_a = _build_multi_tpu_round()
        tok_counts = _count_real_tokens(q_a, r_a)
        if _pmap_batch_sharding is not None:
            q_a = jax.device_put(q_a, _pmap_batch_sharding)
            r_a = jax.device_put(r_a, _pmap_batch_sharding)
            if fb_a is not None:
                fb_a = jax.device_put(fb_a, _pmap_batch_sharding)
            if wt_a is not None:
                wt_a = jax.device_put(wt_a, _pmap_batch_sharding)
        return q_a, r_a, fb_a, wt_a, tok_counts

    import queue as _spmd_py_queue
    import threading as _spmd_py_threading
    _spmd_queue = None
    _spmd_stop = None
    _spmd_thread = None
    _spmd_shape_gen = [0]
    _spmd_build_lock = _spmd_py_threading.Lock()

    def _build_spmd_batch():
        """Assembles a host NumPy global batch [B*fsdp, L] (or [grad_accum, B*fsdp, L]) + precomputed token counts."""
        with _spmd_build_lock:
            cur_bs = int(args.batch_size)
            cur_ga = int(grad_accum)
            forced_bucket = None
            if elastic_batcher is not None and hasattr(elastic_batcher, "sample_bucket"):
                forced_bucket = elastic_batcher.sample_bucket()

            def _fetch_one_global_micro():
                q_parts, r_parts, fb_parts, wt_parts = [], [], [], []
                for _ in range(spmd_fsdp_size):
                    if forced_bucket is not None and elastic_batcher is not None and hasattr(elastic_batcher, "get_batch_for_bucket"):
                        raw_b = elastic_batcher.get_batch_for_bucket(forced_bucket)
                    else:
                        raw_b = oom_handler.slicer.get_micro_batch(cur_bs, _next_batch)
                    qb, rb, fbb, wtb = _unpack_batch(raw_b)
                    q_parts.append(np.asarray(qb))
                    r_parts.append(np.asarray(rb))
                    if fbb is not None:
                        fb_parts.append(np.asarray(fbb))
                    if wtb is not None:
                        wt_parts.append(np.asarray(wtb))
                q_g = np.concatenate(q_parts, axis=0)
                r_g = np.concatenate(r_parts, axis=0)
                fb_g = np.concatenate(fb_parts, axis=0) if len(fb_parts) == spmd_fsdp_size else None
                wt_g = np.concatenate(wt_parts, axis=0) if len(wt_parts) == spmd_fsdp_size else None
                return q_g, r_g, fb_g, wt_g

            if cur_ga <= 1:
                q_out, r_out, fb_out, wt_out = _fetch_one_global_micro()
            else:
                qs, rs, fbs, wts = [], [], [], []
                for _ in range(cur_ga):
                    qg, rg, fbg, wtg = _fetch_one_global_micro()
                    qs.append(qg)
                    rs.append(rg)
                    if fbg is not None:
                        fbs.append(fbg)
                    if wtg is not None:
                        wts.append(wtg)
                q_out = np.stack(qs, axis=0)
                r_out = np.stack(rs, axis=0)
                fb_out = np.stack(fbs, axis=0) if len(fbs) == cur_ga else None
                wt_out = np.stack(wts, axis=0) if len(wts) == cur_ga else None
            tok_counts = _count_real_tokens(q_out, r_out)
            return q_out, r_out, fb_out, wt_out, tok_counts

    def _flush_spmd_prefetch():
        _spmd_shape_gen[0] += 1
        if _spmd_queue is not None:
            while True:
                try:
                    _spmd_queue.get_nowait()
                except Exception:
                    break

    if use_multi_tpu_spmd:
        # Cap device-resident prefetch queue at 1 (true double-buffer: 1 executing + 1 H2D)
        # so async device_put never holds 3x extra sharded global batches live in TPU HBM.
        _spmd_queue = _spmd_py_queue.Queue(maxsize=1 if spmd_mesh is not None else 3)
        _spmd_stop = _spmd_py_threading.Event()
        _spmd_put_warned = [False]

        def _spmd_prefetch_worker():
            # Background host-only NumPy assembler for multi-TPU SPMD/FSDP steps so all 8 TPUs
            # never stall synchronously waiting for up to fsdp_size * grad_accum micro-batches.
            while not _spmd_stop.is_set():
                try:
                    gen_before = _spmd_shape_gen[0]
                    q_out, r_out, fb_out, wt_out, tok_counts = _build_spmd_batch()
                    if gen_before != _spmd_shape_gen[0]:
                        continue
                    # Double-buffered async jax.device_put overlap so host->TPU DMA runs
                    # concurrently with the active XLA training step.
                    if spmd_mesh is not None and jax.sharding is not None:
                        try:
                            from jax.sharding import NamedSharding as _NS, PartitionSpec as _PS
                            _sh_2d = _NS(spmd_mesh, _PS("fsdp", None))
                            _sh_3d = _NS(spmd_mesh, _PS(None, "fsdp", None))

                            def _put_sharded(arr):
                                if arr is None:
                                    return None
                                if arr.ndim == 3:
                                    return jax.device_put(arr, _sh_3d)
                                if arr.ndim == 2:
                                    return jax.device_put(arr, _sh_2d)
                                return arr

                            if gen_before == _spmd_shape_gen[0]:
                                q_out = _put_sharded(q_out)
                                r_out = _put_sharded(r_out)
                                fb_out = _put_sharded(fb_out)
                                wt_out = _put_sharded(wt_out)
                        except Exception as _put_exc:
                            if not _spmd_put_warned[0]:
                                _spmd_put_warned[0] = True
                                print(f"⚠️ [SPMD Prefetch] Async device_put fallback to host array: {_put_exc}", flush=True)
                    item = (gen_before, q_out, r_out, fb_out, wt_out, tok_counts)
                    while not _spmd_stop.is_set():
                        if gen_before != _spmd_shape_gen[0]:
                            break
                        try:
                            _spmd_queue.put(item, timeout=0.2)
                            break
                        except _spmd_py_queue.Full:
                            continue
                except Exception as exc:
                    if not _spmd_stop.is_set():
                        _spmd_queue.put(exc)
                    break

        _spmd_thread = _spmd_py_threading.Thread(
            target=_spmd_prefetch_worker, name="SpmdBatchPrefetcher", daemon=True
        )
        _spmd_thread.start()

    def _next_spmd_batch():
        if _spmd_queue is not None:
            while True:
                t_wait = time.perf_counter()
                item = _spmd_queue.get()
                wait_s = time.perf_counter() - t_wait
                if wait_s >= 5.0:
                    print(f"⏱️ [Multi-TPU Stall Notice] SPMD data prefetch waited {wait_s:.1f}s for host batch assembly.", flush=True)
                if isinstance(item, Exception):
                    raise item
                gen_id, q_out, r_out, fb_out, wt_out, tok_counts = item
                if gen_id != _spmd_shape_gen[0]:
                    continue
                exp_global_bs = int(args.batch_size) * int(spmd_fsdp_size)
                if grad_accum > 1:
                    if q_out.ndim != 3 or q_out.shape[0] != grad_accum or q_out.shape[1] != exp_global_bs:
                        continue
                else:
                    if q_out.ndim != 2 or q_out.shape[0] != exp_global_bs:
                        continue
                return q_out, r_out, fb_out, wt_out, tok_counts
        return _build_spmd_batch()

    def _get_host_params():
        if use_multi_tpu_local_sgd:
            return jax.device_get(jax.tree_util.tree_map(lambda x: x[0], rep_params))
        if use_multi_tpu_spmd:
            return unshard_to_host(params)
        return params

    def _get_host_opt_state():
        if use_multi_tpu_local_sgd and rep_opt_state is not None:
            return jax.device_get(jax.tree_util.tree_map(lambda x: x[0], rep_opt_state))
        if use_multi_tpu_spmd and opt_state is not None:
            return unshard_to_host(opt_state)
        return opt_state

    step = start_step
    t_start = time.time()
    t_last_log = t_start
    t_steady_start: Optional[float] = None
    steady_start_tokens: int = 0
    wall_avg_tok_per_sec: float = 0.0
    last_cloud_save_time = t_start
    last_latest_dispatch_time: float = 0.0
    # Prevent continuous multi-GB disk writeback thrashing when step_stride >= save_interval
    # (e.g. Local-SGD +512 steps/round vs save_interval=250 triggering every 33s).
    min_latest_save_interval_sec: float = 120.0 if (step_stride >= max(1, args.save_interval)) else 30.0
    step_window_tokens = 0
    step_window_count = 0

    # Non-blocking coalescing background writer for hardware_telemetry.json so main-thread
    # training NEVER stalls on kernel dirty-page writeback / filesystem locks during logging.
    import threading as _hw_threading
    _hw_tel_lock = _hw_threading.Lock()
    _hw_tel_event = _hw_threading.Event()
    _hw_tel_pending: List[Optional[Tuple[str, Dict[str, Any]]]] = [None]
    _hw_tel_last_submit: List[float] = [0.0]

    def _hw_telemetry_worker():
        while True:
            _hw_tel_event.wait()
            _hw_tel_event.clear()
            with _hw_tel_lock:
                item = _hw_tel_pending[0]
                _hw_tel_pending[0] = None
            if item is None:
                continue
            out_path, payload = item
            try:
                save_hardware_benchmark_report(out_path, payload)
            except Exception:
                pass

    _hw_tel_thread = _hw_threading.Thread(
        target=_hw_telemetry_worker, name="HardwareTelemetryWriter", daemon=True
    )
    _hw_tel_thread.start()

    def _dispatch_hw_telemetry_async(out_path: str, payload: Dict[str, Any], min_interval_sec: float = 30.0) -> None:
        now_tel = time.time()
        with _hw_tel_lock:
            if _hw_tel_last_submit[0] > 0.0 and (now_tel - _hw_tel_last_submit[0]) < min_interval_sec:
                return
            _hw_tel_last_submit[0] = now_tel
            _hw_tel_pending[0] = (out_path, payload)
        _hw_tel_event.set()

    def _sanitize_rendezvous_for_json(rdv: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "ok": bool(rdv.get("ok", True)),
            "mode": str(rdv.get("mode", "single")),
            "attempts": int(rdv.get("attempts", 0)),
            "barrier_ms": round(float(rdv.get("barrier_ms", 0.0)), 2),
            "fallback_to_single": bool(rdv.get("fallback_to_single", False)),
            "error": str(rdv["error"]) if rdv.get("error") is not None else None,
        }

    ema_loss: Optional[float] = initial_ema_loss
    last_synced_loss_val: float = float(initial_ema_loss) if initial_ema_loss is not None else 3.0
    steps_since_shape_change: int = 0
    consistent_target_count = 0
    _spmd_recovery_backup: Optional[Tuple[Any, Any]] = None
    _single_recovery_backup: Optional[Tuple[Any, Any]] = None

    # Diagnostic Tracking for Optimizer Health & Stability
    cumulative_skips = 0
    window_clipped_count = 0
    window_step_count = 0
    last_scmer_loss = 0.0

    # Restore per-dataset token attribution if present
    if not getattr(args, "reset_step_counter", False):
        loaded_ds_tokens = loaded_ckpt.get("tokens_by_dataset", {})
        if loaded_ds_tokens and hasattr(batcher, "set_tokens_by_dataset"):
            batcher.set_tokens_by_dataset(loaded_ds_tokens)
            print(f"📦 [Checkpoint Restore] Restored per-dataset token stats: {loaded_ds_tokens}")

    last_successful_step = step
    training_error: Optional[Exception] = None
    target_token_budget = getattr(args, "target_tokens", None)

    # Recalibrate total_steps schedule on resumption if remote/checkpoint token counter was updated
    if not getattr(args, "total_steps_explicit", False) and target_token_budget is not None and target_token_budget > 0:
        rem_budget = max(0.0, float(target_token_budget) - float(cumulative_tokens))
        if rem_budget <= 0.0:
            print(f"🎯 [Target Token Budget Satisfied] Cumulative tokens ({cumulative_tokens:,}) >= budget ({int(target_token_budget):,}).")
        else:
            recal_steps = calculate_curriculum_aware_target_steps(
                target_budget=rem_budget,
                eff_batch_size=step_index_batch_size,
                base_prompt_len=real_prompt_slots,
                base_seq_len=real_target_slots,
                context_curriculum=getattr(args, "context_curriculum", False),
                context_stages=context_stages if "context_stages" in locals() else None,
                context_stage_steps=getattr(args, "context_stage_steps", 100_000),
                start_step=step,
            )
            args.total_steps = step + recal_steps
            print(
                f"🎯 [Schedule Alignment] Adjusted campaign schedule to Step {args.total_steps:,} "
                f"(+{recal_steps:,} remaining steps) to ingest {rem_budget/1e9:.2f}B remaining tokens."
            )

    budget_active = (target_token_budget is not None and not getattr(args, "total_steps_explicit", False))
    try:
        while not shutdown_requested:
            if budget_active:
                if cumulative_tokens >= target_token_budget:
                    print(
                        f"\n🎯 [Budget Target Reached] Cumulative tokens ({cumulative_tokens:,}) "
                        f"reached configured target budget ({target_token_budget:,}). Cleanly stopping training."
                    )
                    break
            else:
                if step >= args.total_steps:
                    break
            if target_token_budget is not None and cumulative_tokens >= target_token_budget:
                print(
                    f"\n🎯 [Budget Target Reached] Cumulative tokens ({cumulative_tokens:,}) "
                    f"reached configured target budget ({target_token_budget:,}). Cleanly stopping training."
                )
                break

            prev_step = step
            step += step_stride
            current_step_holder[0] = step
            is_champion = False
            save_latest = False

            # Context Stage Curriculum Transition Check
            if getattr(args, "context_curriculum", False):
                cur_stage_idx = min(len(context_stages) - 1, step // context_stage_steps)
                if cur_stage_idx != active_stage_idx:
                    active_stage_idx = cur_stage_idx
                    active_window = context_stages[active_stage_idx]
                    args.total_window = active_window
                    if is_midtrain_p2:
                        args.seq_len = max(128, active_window - int(args.prompt_len))
                    elif is_pretrain_source:
                        args.seq_len = active_window
                    new_buckets = get_default_elastic_buckets(active_window)
                    print(
                        f"\n🔄 [Window Expansion Transition (Step-Based)] Step {step:,}: Advancing to Window Stage {active_stage_idx} ({active_window} tokens)!\n"
                        f"   Active Buckets: {new_buckets}\n"
                    )
                    new_bs = _cap_batch_for_seq(args.batch_size, active_window)
                    if new_bs < args.batch_size:
                        print(f"🛡️ [Phase HBM Guard] Scaling micro batch_size {args.batch_size} -> {new_bs} for {active_window}-token phase.")
                        args.batch_size = new_bs
                        eff_batch_size = args.batch_size * spmd_dp * grad_accum
                        step_index_batch_size = args.batch_size if use_multi_tpu_local_sgd else eff_batch_size
                        if local_streamer is not None and hasattr(local_streamer, "batch_size"):
                            local_streamer.batch_size = new_bs
                        if elastic_batcher is not None:
                            if hasattr(elastic_batcher, "batch_size"):
                                elastic_batcher.batch_size = new_bs
                            if hasattr(elastic_batcher, "batcher") and hasattr(elastic_batcher.batcher, "batch_size"):
                                elastic_batcher.batcher.batch_size = new_bs
                    if "_multi_tpu_queue" in locals() and _multi_tpu_queue is not None:
                        while not _multi_tpu_queue.empty():
                            try:
                                _multi_tpu_queue.get_nowait()
                            except Exception:
                                break
                    _flush_spmd_prefetch()
                    if local_streamer is not None and hasattr(local_streamer, "update_block_size"):
                        local_streamer.update_block_size(args.seq_len if is_midtrain_p2 else active_window)
                    b_target = elastic_batcher
                    if b_target is not None:
                        if hasattr(b_target, "update_buckets"):
                            b_target.update_buckets(new_buckets, new_total_window=active_window)
                        elif hasattr(b_target, "batcher") and hasattr(b_target.batcher, "update_buckets"):
                            b_target.batcher.update_buckets(new_buckets, new_total_window=active_window)
                    generate_held_out_split(
                        "midtrain_phase2" if is_midtrain_p2 else "pretrain",
                        args.seq_len if is_midtrain_p2 else active_window,
                    )
                    steps_since_shape_change = 0

            # Dynamic Sequence Length Transition Check (if seq_transition_steps > 0)
            if target_seq_len is not None and target_seq_len > initial_seq_len and seq_trans_steps > 0:
                elapsed_trans = max(0, step - start_step)
                trans_frac = min(1.0, float(elapsed_trans) / float(seq_trans_steps))
                cur_target_len = initial_seq_len + int((target_seq_len - initial_seq_len) * trans_frac)
                cur_target_len = min(target_seq_len, max(initial_seq_len, (cur_target_len // 64) * 64))
                if cur_target_len != args.seq_len:
                    old_len = args.seq_len
                    args.seq_len = cur_target_len
                    if "_multi_tpu_queue" in locals() and _multi_tpu_queue is not None:
                        while not _multi_tpu_queue.empty():
                            try:
                                _multi_tpu_queue.get_nowait()
                            except Exception:
                                break
                    _flush_spmd_prefetch()
                    if is_pretrain_source:
                        args.total_window = (cur_target_len + int(args.prompt_len)) if is_midtrain_p2 else cur_target_len
                        if local_streamer is not None and hasattr(local_streamer, "update_block_size"):
                            local_streamer.update_block_size(cur_target_len)
                    print(f"\n🔄 [Sequence Transition] Step {step:,}: Progressing target sequence length {old_len} -> {args.seq_len} (Final Target: {target_seq_len})")
                    if elastic_batcher is not None and hasattr(elastic_batcher, "update_target_len"):
                        elastic_batcher.update_target_len(args.seq_len)
                    generate_held_out_split(
                        "midtrain_phase2" if is_midtrain_p2 else "pretrain",
                        args.seq_len if is_midtrain_p2 else (args.total_window if is_pretrain_source else args.seq_len),
                    )

            cur_lr = get_learning_rate(
                step, args.total_steps, args.lr, args.min_lr, args.warmup_steps,
                cur_tokens=cumulative_tokens if budget_active else None,
                target_toks=target_token_budget if budget_active else None,
            )

            # Smooth resumption warmup: prevents cold-optimizer momentum shock on resume
            resume_warm_steps = int(getattr(args, "resume_warmup_steps", 100))
            if start_step > 0 and resume_warm_steps > 0:
                elapsed_resume = step - start_step
                if elapsed_resume < resume_warm_steps:
                    warmup_factor = 0.10 + 0.90 * (float(elapsed_resume) / float(max(1, resume_warm_steps)))
                    cur_lr = cur_lr * warmup_factor

            cur_sampling_p, cur_pitfall_prob, alpha_gov = get_sampling_p(
                step, args.schedule_steps, args.min_sampling_p, args.pitfall_prob, current_loss=ema_loss
            )
            # Resumption protection: smoothly ramp governor during cold resumption to prevent early jerks
            if start_step > 0 and resume_warm_steps > 0 and (step - start_step) < resume_warm_steps:
                warm_frac = float(step - start_step) / float(max(1, resume_warm_steps))
                alpha_gov = alpha_gov * warm_frac

            if getattr(args, "loss_lr_damping", True) and alpha_gov > 0.0:
                cur_lr = cur_lr * (1.0 - 0.4 * alpha_gov)

            # Training Step
            # Progressive Encephalization Warmup Alpha
            enc_warmup = max(1, getattr(args, "encephalization_warmup_steps", 1000))
            if config.num_shells > 16 and (step - start_step) < enc_warmup:
                enc_alpha = float(min(1.0, max(0.0, (step - start_step) / float(enc_warmup))))
            else:
                enc_alpha = 1.0

            is_past_freeze_limit = (engram_freeze_steps <= 0) or (step > engram_freeze_steps)
            is_frozen_active = (param_masks is not None) and (not is_past_freeze_limit)
            is_anneal = False
            if param_masks is not None and engram_freeze_steps > 0 and prev_step <= engram_freeze_steps < step:
                print(
                    f"\n🔓 [Engram Graft Transition @ Step {step:,}] Engram warmup complete! "
                    f"Unfreezing pretrained backbone for full joint co-adaptation (100-step smooth LR ramp)."
                )
                if (
                    spmd_train_step_frozen is not None
                    and spmd_train_step_frozen is not spmd_train_step_anneal
                    and hasattr(spmd_train_step_frozen, "clear_compiled")
                ):
                    spmd_train_step_frozen.clear_compiled()
            if param_masks is not None and engram_freeze_steps > 0 and step > engram_freeze_steps:
                unfreeze_elapsed = step - engram_freeze_steps
                if unfreeze_elapsed <= 100:
                    unfreeze_ramp = 0.20 + 0.80 * (float(unfreeze_elapsed) / 100.0)
                    cur_lr = cur_lr * unfreeze_ramp

            crossed_log_step = (prev_step == start_step) or ((step // max(1, args.log_every)) > (prev_step // max(1, args.log_every)))
            crossed_eval_step = (bool(eval_batches) or eval_split_pending) and ((step // max(1, args.eval_interval)) > (prev_step // max(1, args.eval_interval)))
            crossed_save_step = ((step // max(1, args.save_interval)) > (prev_step // max(1, args.save_interval))) or (
                cloud_save_interval_sec is not None and (time.time() - last_cloud_save_time) >= cloud_save_interval_sec
            )
            crossed_sync_step = (step % max(1, getattr(args, "cloud_sync_interval", 100)) == 0) or (
                cloud_save_interval_sec is not None and (time.time() - last_cloud_save_time) >= cloud_save_interval_sec
            )
            crossed_periodic_step = (step // max(1, args.periodic_every)) > (prev_step // max(1, args.periodic_every))
            need_host_sync = (
                steps_since_shape_change < 3
                or crossed_log_step
                or crossed_eval_step
                or crossed_save_step
                or crossed_sync_step
                or crossed_periodic_step
            )

            step_executed = False
            while not step_executed:
                prompt_b, target_b, feedback_b, weights_b = None, None, None, None
                consumed_micro_batches: List[Tuple[Any, ...]] = []
                next_params, next_opt_state, next_loss = None, None, None
                try:
                    if use_multi_tpu_spmd:
                        # On smaller GPU runs (without multi-GB Engram tables), keep a clean host
                        # snapshot on step 0 of a new shape for async OOM retry. On TPU, AOT compile
                        # already verified HBM layout and pulling multi-GB states to host stalls chips.
                        if (
                            steps_since_shape_change == 0
                            and _spmd_recovery_backup is None
                            and params is not None
                            and ("TPU" not in backend)
                            and (total_param_count_spmd <= 500_000_000)
                        ):
                            _spmd_recovery_backup = (unshard_to_host(params), unshard_to_host(opt_state))
                        q_spmd, r_spmd, fb_spmd, wt_spmd, (step_tokens, step_prompt, step_loss, step_pad) = _next_spmd_batch()
                        cur_spmd_step = spmd_train_step_anneal if (not is_frozen_active or is_anneal or param_masks is None) else (spmd_train_step_frozen or spmd_train_step_anneal)
                        next_params, next_opt_state, next_loss = cur_spmd_step(
                            params,
                            opt_state,
                            q_spmd,
                            r_spmd,
                            cur_lr,
                            feedback_tokens=fb_spmd,
                            sampling_p=cur_sampling_p,
                            encephalization_alpha=enc_alpha,
                            target_weights=wt_spmd,
                        )
                        if need_host_sync:
                            loss_val = float(next_loss)
                            last_synced_loss_val = loss_val
                        else:
                            loss_val = last_synced_loss_val
                        params, opt_state, loss = next_params, next_opt_state, next_loss
                        next_params, next_opt_state, next_loss = None, None, None
                        _spmd_recovery_backup = None
                        step_executed = True
                    elif use_multi_tpu_local_sgd:
                        q_shard, r_shard, fb_shard, wt_shard, (step_tokens, step_prompt, step_loss, step_pad) = _next_multi_tpu_round()
                        rep_params, rep_opt_state, loss_rep = pmap_round_fn(
                            rep_params,
                            rep_opt_state,
                            q_shard,
                            r_shard,
                            cur_lr,
                            feedback_micro=fb_shard,
                            sampling_p=cur_sampling_p,
                            target_weights_micro=wt_shard,
                        )
                        loss = loss_rep[0]
                        step_executed = True
                    else:
                        if (
                            steps_since_shape_change == 0
                            and _single_recovery_backup is None
                            and params is not None
                            and ("TPU" not in backend)
                            and (total_param_count_spmd <= 500_000_000)
                        ):
                            _single_recovery_backup = (jax.device_get(params), jax.device_get(opt_state))
                        consumed_micro_batches: List[Tuple[Any, ...]] = []
                        if compute_grad_step is not None and grad_accum > 1:
                            if "_accum_grads_in_place" not in locals():
                                @partial(jax.jit, donate_argnums=(0,))
                                def _accum_grads_in_place(acc_g, micro_g):
                                    return jax.tree_util.tree_map(lambda a, b: a + b, acc_g, micro_g)

                                @partial(jax.jit, donate_argnums=(0,))
                                def _scale_grads_in_place(acc_g, scale_f32):
                                    return jax.tree_util.tree_map(
                                        lambda a: (a * scale_f32.astype(a.dtype)) if jnp.issubdtype(a.dtype, jnp.inexact) else a,
                                        acc_g,
                                    )
                            acc_grads = None
                            loss_acc = 0.0
                            step_tokens, step_prompt, step_loss, step_pad = 0, 0, 0, 0
                            inv_accum = 1.0 / float(grad_accum)
                            for _ in range(grad_accum):
                                batch_data = oom_handler.slicer.get_micro_batch(args.batch_size, _next_batch)
                                consumed_micro_batches.append(batch_data)
                                if len(batch_data) == 4:
                                    prompt_b, target_b, feedback_b, weights_b = batch_data
                                else:
                                    prompt_b, target_b, feedback_b = batch_data
                                    weights_b = None
                                g_loss, micro_grads = compute_grad_step(
                                    params, prompt_b, target_b, feedback_tokens=feedback_b, sampling_p=cur_sampling_p, deliberation_mode=args.deliberation_mode, encephalization_alpha=enc_alpha, target_weights=weights_b
                                )
                                if acc_grads is None:
                                    acc_grads = micro_grads
                                else:
                                    acc_grads = _accum_grads_in_place(acc_grads, micro_grads)
                                del micro_grads
                                loss_acc = loss_acc + g_loss
                                m_tok, m_p, m_l, m_pad = _count_real_tokens(prompt_b, target_b)
                                step_tokens += m_tok
                                step_prompt += m_p
                                step_loss += m_l
                                step_pad += m_pad
                            acc_grads = _scale_grads_in_place(acc_grads, jnp.asarray(inv_accum, dtype=jnp.float32))
                            loss = loss_acc * inv_accum
                            cur_apply_opt = apply_opt_step_anneal if (not is_frozen_active or is_anneal or param_masks is None) else (apply_opt_step_frozen or apply_opt_step_anneal)
                            params, opt_state = cur_apply_opt(params, opt_state, acc_grads, cur_lr)
                            del acc_grads
                        else:
                            if grad_accum > 1:
                                q_mbs, r_mbs, fb_mbs, wt_mbs = [], [], [], []
                                step_tokens, step_prompt, step_loss, step_pad = 0, 0, 0, 0
                                for _ in range(grad_accum):
                                    batch_data = oom_handler.slicer.get_micro_batch(args.batch_size, _next_batch)
                                    consumed_micro_batches.append(batch_data)
                                    if len(batch_data) == 4:
                                        pq, pr, pfb, pwt = batch_data
                                    else:
                                        pq, pr, pfb = batch_data
                                        pwt = None
                                    q_mbs.append(np.asarray(pq))
                                    r_mbs.append(np.asarray(pr))
                                    if pfb is not None:
                                        fb_mbs.append(np.asarray(pfb))
                                    if pwt is not None:
                                        wt_mbs.append(np.asarray(pwt))
                                    m_tok, m_p, m_l, m_pad = _count_real_tokens(pq, pr)
                                    step_tokens += m_tok
                                    step_prompt += m_p
                                    step_loss += m_l
                                    step_pad += m_pad
                                prompt_b = np.stack(q_mbs, axis=0)
                                target_b = np.stack(r_mbs, axis=0)
                                feedback_b = np.stack(fb_mbs, axis=0) if len(fb_mbs) == grad_accum else None
                                weights_b = np.stack(wt_mbs, axis=0) if len(wt_mbs) == grad_accum else None
                            else:
                                batch_data = oom_handler.slicer.get_micro_batch(args.batch_size, _next_batch)
                                consumed_micro_batches.append(batch_data)
                                if len(batch_data) == 4:
                                    prompt_b, target_b, feedback_b, weights_b = batch_data
                                else:
                                    prompt_b, target_b, feedback_b = batch_data
                                    weights_b = None
                                step_tokens, step_prompt, step_loss, step_pad = _count_real_tokens(prompt_b, target_b)
                            cur_train_step = train_step_fn_anneal if (not is_frozen_active or is_anneal or param_masks is None) else (train_step_fn_frozen or train_step_fn_anneal)
                            params, opt_state, loss = cur_train_step(
                                params,
                                opt_state,
                                prompt_b,
                                target_b,
                                cur_lr,
                                feedback_tokens=feedback_b,
                                sampling_p=cur_sampling_p,
                                encephalization_alpha=enc_alpha,
                                target_weights=weights_b,
                            )
                        # Synchronize device execution on initial shape steps (for OOM catching) and log/eval/save steps;
                        # otherwise allow XLA async dispatch to overlap TPU execution with host batch prep.
                        if need_host_sync:
                            loss_val = float(loss)
                            last_synced_loss_val = loss_val
                        else:
                            loss_val = last_synced_loss_val
                        _single_recovery_backup = None
                        step_executed = True
                except Exception as e_step:
                    if not is_oom_error(e_step) or (args.batch_size <= 1 and remat_choice):
                        raise
                    failed_batches_to_stash = build_oom_stash_payload(
                        consumed_micro_batches,
                        prompt_b=prompt_b,
                        target_b=target_b,
                        feedback_b=feedback_b,
                        weights_b=weights_b,
                        as_list=True,
                    )
                    with _spmd_build_lock:
                        args.batch_size, grad_accum = oom_handler.handle_oom(
                            e_step, step=step, failed_batch=failed_batches_to_stash, current_remat=remat_choice
                        )
                        eff_batch_size = args.batch_size * spmd_dp * grad_accum
                        step_index_batch_size = args.batch_size if use_multi_tpu_local_sgd else eff_batch_size
                        remat_changed = (oom_handler.remat != remat_choice)
                        remat_choice = oom_handler.remat
                        steps_since_shape_change = 0
                        oom_handler.update_streamer(elastic_batcher or local_streamer)
                        _flush_spmd_prefetch()
                    if use_multi_tpu_spmd:
                        # Release failed donated buffers & old XLA executables before restoring clean state
                        clear_compiled_executables(
                            spmd_train_step_anneal,
                            spmd_train_step_frozen,
                            clear_jax_caches=False,
                            run_gc=False,
                        )
                        spmd_train_step_anneal = None
                        spmd_train_step_frozen = None
                        next_params, next_opt_state, next_loss = None, None, None
                        params, opt_state = restore_donated_state_or_assert(
                            _spmd_recovery_backup,
                            params,
                            opt_state,
                            e_step,
                            total_param_count_spmd,
                            restore_fn=lambda _bk_p, _bk_opt: (
                                shard_params(_bk_p, spmd_mesh, replicated_params=use_replicated_dp_spmd),
                                shard_opt_state(_bk_opt, spmd_mesh, replicated_params=use_replicated_opt_spmd),
                            ),
                            loop_label="SPMD",
                        )
                        spmd_train_step_anneal, spmd_train_step_frozen = rebuild_spmd_step_pair(
                            build_spmd_train_step_spheroid,
                            config=config,
                            buffers=buffers,
                            mesh=spmd_mesh,
                            params=params,
                            opt_state=opt_state,
                            phase2_param_masks=phase2_param_masks,
                            param_masks=param_masks,
                            pad_id=pad_id,
                            weight_decay=args.weight_decay,
                            repetition_penalty=args.repetition_penalty,
                            remat=remat_choice,
                            grad_accum=grad_accum,
                            deliberation_mode=args.deliberation_mode,
                            scmer_lambda=eff_scmer_lambda,
                            scmer_subsample=eff_scmer_subsample,
                            scmer_interval=eff_scmer_interval,
                            scmer_margin=eff_scmer_margin,
                            scmer_pair_samples=eff_scmer_pairs,
                            donate=True,
                            replicated_params=use_replicated_dp_spmd,
                            replicated_opt=use_replicated_opt_spmd,
                        )
                    elif use_multi_tpu_local_sgd:
                        if "_multi_tpu_queue" in locals() and _multi_tpu_queue is not None:
                            while not _multi_tpu_queue.empty():
                                try:
                                    _multi_tpu_queue.get_nowait()
                                except Exception:
                                    break
                        eff_local_steps = max(1, int(getattr(args, "local_steps", 4)) * grad_accum)
                        step_stride = eff_num_devices * eff_local_steps
                        pmap_round_fn = build_pmap_local_sgd_step_spheroid(
                            config,
                            buffers,
                            pad_id=pad_id,
                            weight_decay=args.weight_decay,
                            repetition_penalty=args.repetition_penalty,
                            remat=remat_choice,
                            local_steps=eff_local_steps,
                            devices=devices,
                            scmer_lambda=eff_scmer_lambda,
                            scmer_subsample=eff_scmer_subsample,
                            scmer_interval=eff_scmer_interval,
                            scmer_margin=eff_scmer_margin,
                            scmer_pair_samples=eff_scmer_pairs,
                        )
                        host_p = _get_host_params()
                        host_opt = _get_host_opt_state()
                        rep_params = replicate_for_pmap(host_p, devices)
                        if host_opt is not None:
                            rep_opt_state = replicate_for_pmap(host_opt, devices)
                    else:
                        params, opt_state = restore_donated_state_or_assert(
                            _single_recovery_backup,
                            params,
                            opt_state,
                            e_step,
                            total_param_count_spmd,
                            restore_fn=lambda _bk_p, _bk_opt: (
                                jax.tree_util.tree_map(lambda x: jax.device_put(x, devices[0]), _bk_p),
                                jax.tree_util.tree_map(lambda x: jax.device_put(x, devices[0]), _bk_opt),
                            ),
                            loop_label="Single-device",
                        )
                        if compute_grad_step is None or remat_changed:
                            clear_compiled_executables(
                                train_step_fn_anneal,
                                train_step_fn_frozen,
                                apply_opt_step_anneal,
                                apply_opt_step_frozen,
                            )
                            (
                                train_step_fn_anneal,
                                train_step_fn_frozen,
                                compute_grad_step,
                                _new_apply_anneal,
                                _new_apply_frozen,
                            ) = rebuild_single_device_step_pair(
                                build_train_step_spheroid,
                                build_spheroid_train_engine,
                                compute_grad_step=compute_grad_step,
                                config=config,
                                buffers=buffers,
                                phase2_param_masks=phase2_param_masks,
                                param_masks=param_masks,
                                grad_accum=grad_accum,
                                pad_id=pad_id,
                                weight_decay=args.weight_decay,
                                repetition_penalty=args.repetition_penalty,
                                remat=remat_choice,
                                deliberation_mode=args.deliberation_mode,
                                scmer_lambda=eff_scmer_lambda,
                                scmer_subsample=eff_scmer_subsample,
                                scmer_interval=eff_scmer_interval,
                                scmer_margin=eff_scmer_margin,
                                scmer_pair_samples=eff_scmer_pairs,
                                donate=True,
                            )
                            if _new_apply_anneal is not None:
                                apply_opt_step_anneal = _new_apply_anneal
                                apply_opt_step_frozen = _new_apply_frozen
                            train_step_fn = train_step_fn_anneal

            steps_since_shape_change += 1
            if need_host_sync:
                loss_val = float(loss)
                last_synced_loss_val = loss_val
                if math.isfinite(loss_val):
                    # Smooth 0.96 / 0.04 EMA update to prevent single-batch spikes from oscillating the governor
                    ema_loss = loss_val if ema_loss is None else (0.96 * ema_loss + 0.04 * loss_val)
                else:
                    print(f"\n⚠️ [Divergence Watchdog] Non-finite loss ({loss_val}) detected at Step {step:,}! Stabilizing optimizer momentum...")
                    ema_loss = last_eval_loss if math.isfinite(last_eval_loss) else 3.00
                    cur_lr = cur_lr * 0.75
            else:
                loss_val = last_synced_loss_val

            # Extract optimizer diagnostics only on host-sync steps in one batched device_get
            cur_diag = None
            if need_host_sync:
                if use_multi_tpu_local_sgd and rep_opt_state is not None:
                    raw_diag = rep_opt_state.get("diag")
                    if raw_diag is not None:
                        host_diag = jax.device_get(raw_diag)
                        cur_diag = {k: float(v[0]) for k, v in host_diag.items()}
                elif opt_state is not None and isinstance(opt_state, dict) and "diag" in opt_state:
                    raw_diag = opt_state["diag"]
                    host_diag = jax.device_get(raw_diag)
                    cur_diag = {k: float(v) for k, v in host_diag.items()}

            if cur_diag is not None:
                was_skip = cur_diag.get("was_skipped", 0.0)
                if was_skip > 0.0:
                    cumulative_skips += 1
                    print(
                        f"\n⚠️ [Optimizer Skip @ Step {step:,}] Step was SKIPPED by optimizer! "
                        f"(Non-finite gradient or parameters detected. Total skips: {cumulative_skips})"
                    )
                was_clip = cur_diag.get("was_clipped", 0.0)
                if was_clip > 0.0:
                    window_clipped_count += 1
                scmer_val = cur_diag.get("scmer_loss", 0.0)
                if scmer_val > 0.0:
                    last_scmer_loss = scmer_val
            window_step_count += step_stride

            # Step & token throughput accounting
            step_window_tokens += step_tokens
            step_window_count += step_stride
            cumulative_tokens += step_tokens
            cumulative_tokens_holder[0] = cumulative_tokens
            cumulative_prompt_tokens += step_prompt
            cumulative_loss_tokens += step_loss
            cumulative_padded_tokens += step_pad
            lifetime_tokens = initial_lifetime_tokens + cumulative_tokens

            # Console Progress Logging
            crossed_log = (prev_step == start_step) or ((step // max(1, args.log_every)) > (prev_step // max(1, args.log_every)))
            if crossed_log:
                # Capture wall-clock timestamp ONCE and immediately advance `t_last_log = now_log`
                # so ZERO seconds spent in logging, telemetry, eval, or checkpoint dispatch can
                # ever fall into an unmeasured blind spot between consecutive log windows.
                now_log = time.time()
                elapsed_log = max(now_log - t_last_log, 1e-6)
                t_last_log = now_log
                steps_per_sec = step_window_count / elapsed_log
                tok_per_sec = step_window_tokens / elapsed_log

                # Track true steady-state cumulative wall-clock throughput (excluding one-time
                # first-step XLA compilation) so ETA accurately reflects end-to-end wall time
                # including periodic evals and checkpoint dispatches.
                if t_steady_start is None:
                    t_steady_start = now_log
                    steady_start_tokens = cumulative_tokens
                    wall_avg_tok_per_sec = 0.0
                    # Anchor periodic cloud-upload timer to steady-state start so a slow
                    # first step doesn't immediately re-upload the checkpoint we just resumed.
                    if last_latest_dispatch_time == 0.0:
                        last_cloud_save_time = now_log
                else:
                    steady_elapsed = now_log - t_steady_start
                    steady_tokens = cumulative_tokens - steady_start_tokens
                    if steady_elapsed > 0.0 and steady_tokens > 0:
                        wall_avg_tok_per_sec = steady_tokens / steady_elapsed
                eta_tok_per_sec = wall_avg_tok_per_sec if wall_avg_tok_per_sec > 0.0 else tok_per_sec

                # Dynamic Step Schedule Calibration: project remaining tokens across curriculum stages
                # using empirical token density rather than extrapolating Stage-0 tokens/step linearly.
                if budget_active and not getattr(args, "total_steps_explicit", False) and step > start_step:
                    prev_total_steps = args.total_steps
                    args.total_steps = calibrate_curriculum_total_steps(
                        step=step,
                        start_step=start_step,
                        cumulative_tokens=cumulative_tokens,
                        resumed_cum_tokens=resumed_cum_tokens,
                        target_token_budget=target_token_budget,
                        eff_batch_size=step_index_batch_size,
                        base_prompt_len=real_prompt_slots,
                        base_seq_len=real_target_slots,
                        context_curriculum=getattr(args, "context_curriculum", False),
                        context_stages=context_stages if "context_stages" in locals() else None,
                        context_stage_steps=getattr(args, "context_stage_steps", 100_000),
                    )
                    if prev_total_steps > 0 and abs(args.total_steps - prev_total_steps) / float(prev_total_steps) > 0.01:
                        print(
                            f"📐 [Schedule Calibration @ Step {step:,}] Adjusted campaign target "
                            f"{prev_total_steps:,} -> {args.total_steps:,} based on empirical token density."
                        )

                gov_str = f" | Gov: {alpha_gov:.2f}" if getattr(args, "loss_window_governor", True) and alpha_gov > 0.01 else ""

                pad_ratio = (cumulative_padded_tokens / max(cumulative_tokens + cumulative_padded_tokens, 1)) * 100.0
                tgt_tok = getattr(args, "target_tokens", 200_000_000_000)
                if tgt_tok and tgt_tok > 0:
                    pct = (cumulative_tokens / tgt_tok) * 100.0
                    eta_sec = max(0.0, tgt_tok - cumulative_tokens) / max(eta_tok_per_sec, 1e-6)
                    eta_h = eta_sec / 3600.0
                    tok_str = (
                        f"RealTok: {cumulative_tokens/1e9:5.3f}B/{tgt_tok/1e9:4.2f}B ({pct:5.2f}%) "
                        f"[Loss: {cumulative_loss_tokens/1e9:5.3f}B, Prompt: {cumulative_prompt_tokens/1e9:5.3f}B | Pad: {pad_ratio:4.1f}%] | "
                        f"ETA: {eta_h:4.1f}h | "
                    )
                else:
                    tok_str = (
                        f"RealTok: {cumulative_tokens/1e9:5.3f}B "
                        f"[Loss: {cumulative_loss_tokens/1e9:5.3f}B, Prompt: {cumulative_prompt_tokens/1e9:5.3f}B | Pad: {pad_ratio:4.1f}%] | "
                    )

                if is_frozen_active:
                    phase_tag = " [ENGRAM_ADAPTER_WARMUP]" if freeze_engram_table else " [ENGRAM_WARMUP]"
                else:
                    phase_tag = " [CARTRIDGE_FROZEN]" if freeze_engram_table else " [ALL_TRAINABLE]"

                clip_pct = (window_clipped_count / max(1, window_step_count)) * 100.0
                diag_info = ""
                if cur_diag is not None:
                    gn = cur_diag.get("grad_norm", 0.0)
                    u_m = cur_diag.get("u_ratio_manifold", 0.0)
                    u_v = cur_diag.get("u_ratio_vocab", 0.0)
                    u_1d = cur_diag.get("u_ratio_1d", 0.0)
                    drift = cur_diag.get("replica_drift", 0.0)
                    drift_str = f" | Drift: {drift:.2e}" if use_multi_tpu_local_sgd else ""
                    scmer_updates = step // max(1, eff_scmer_interval)
                    scmer_disp = cur_diag.get("scmer_loss", 0.0) or last_scmer_loss
                    scmer_str = (
                        f" | SCMER: {scmer_disp:.4f} (λ={eff_scmer_lambda}, m={eff_scmer_margin}, "
                        f"every {eff_scmer_interval} st, updates: {scmer_updates:,})"
                        if eff_scmer_lambda > 0.0
                        else " | SCMER: OFF"
                    )
                    wall_avg_str = (
                        f" | WallAvg: {wall_avg_tok_per_sec:,.0f} tok/s"
                        if wall_avg_tok_per_sec > 0.0
                        else ""
                    )
                    diag_info = (
                        f"\n       ↳ [Optimizer Diag] GradNorm: {gn:5.2f} (Clip: {clip_pct:4.1f}%) | "
                        f"Skips: {cumulative_skips} | U/W [M: {u_m:.2e}, Vocab: {u_v:.2e}, 1D: {u_1d:.2e}]{drift_str}{scmer_str}{wall_avg_str}"
                    )

                rss_gb = get_current_rss_gb()
                mem_str = f"Host RSS: {rss_gb:.2f} GB | "
                used_hbm = 0.0
                limit_hbm = 0.0
                devs = jax.devices()
                if devs and hasattr(devs[0], "memory_stats"):
                    stats = devs[0].memory_stats()
                    if stats and "bytes_in_use" in stats:
                        used_hbm = stats["bytes_in_use"] / (1024.0 ** 3)
                        limit_hbm = stats.get("bytes_limit", 0) / (1024.0 ** 3)
                        mem_str = f"Host RSS: {rss_gb:.2f} GB | HBM: {used_hbm:.1f}/{limit_hbm:.1f} GB | "

                step_ms_avg = (elapsed_log / max(1, step_window_count)) * 1000.0
                print(
                    f"[Step {step:6d}/{args.total_steps}]{phase_tag} "
                    f"{tok_str}"
                    f"Loss: {loss_val:6.4f} | "
                    f"Steps/s: {steps_per_sec:5.2f} ({step_ms_avg:6.1f} ms) | "
                    f"Tok/s: {tok_per_sec:7,.0f} | "
                    f"{mem_str}"
                    f"LR: {cur_lr:.2e} | "
                    f"Samp_p: {cur_sampling_p:.2f}{gov_str}"
                    f"{diag_info}"
                )
                try:
                    hw_prof = profile_v5_workload(
                        preset=args.preset,
                        hardware=devs[0].device_kind if devs else backend,
                        batch_size=args.batch_size,
                        seq_len=args.seq_len,
                        prompt_len=real_prompt_slots,
                        remat=remat_choice,
                        dtype=dtype_str,
                        num_devices=eff_num_devices,
                        execution_mode="spmd" if use_multi_tpu_spmd else ("local_sgd" if use_multi_tpu_local_sgd else "single"),
                        measured_step_ms=step_ms_avg,
                        measured_vram_gb=used_hbm if used_hbm > 0 else None,
                        vram_limit_gb=limit_hbm if limit_hbm > 0 else None,
                        rendezvous_ms=float(rendezvous_info.get("barrier_ms", 0.0)),
                        config=config,
                    )
                    hw_prof["step"] = int(step)
                    hw_prof["loss"] = float(loss_val)
                    hw_prof["wall_avg_tok_per_sec"] = round(float(eta_tok_per_sec), 1)
                    hw_prof["rendezvous"] = _sanitize_rendezvous_for_json(rendezvous_info)
                    _dispatch_hw_telemetry_async(
                        os.path.join(args.checkpoint_dir, "hardware_telemetry.json"),
                        hw_prof,
                    )
                except Exception:
                    pass
                step_window_tokens = 0
                step_window_count = 0
                window_step_count = 0
                window_clipped_count = 0

            # Held-Out Validation Evaluation (fixed anchor split across curriculum stages)
            crossed_eval = (bool(eval_batches) or eval_split_pending) and ((step // max(1, args.eval_interval)) > (prev_step // max(1, args.eval_interval)))
            if crossed_eval:
                expected_eval_len = args.seq_len if is_midtrain_p2 else (args.total_window if is_pretrain_source else args.seq_len)
                _ds_eval_lower = str(getattr(args, "dataset_source", "") or "").lower()
                cur_stage_name = (
                    "deep_reasoning" if _ds_eval_lower in ("deep_reasoning", "reasoning")
                    else ("midtrain_phase2" if is_midtrain_p2 else ("midtrain" if _ds_eval_lower in ("midtrain", "midtraining") else "pretrain"))
                )
                if eval_split_pending and not eval_batches:
                    if is_pretrain_source:
                        generate_held_out_split(cur_stage_name, expected_eval_len)
                        if eval_batches:
                            eval_split_pending = False
                    else:
                        eval_split_pending = False

                if eval_batches:
                    first_mb = eval_batches[0][0] if isinstance(eval_batches[0], list) else eval_batches[0]
                    shares_drifted = False
                    if (
                        is_pretrain_source
                        and cur_stage_name not in ("midtrain", "midtrain_phase2")
                        and local_streamer is not None
                        and hasattr(local_streamer, "shares")
                        and local_streamer.shares
                    ):
                        from src.smart_mixture import map_domain_label_to_tag
                        active_shares = dict(local_streamer.shares)
                        if len(eval_domains) != len(active_shares) or any(
                            abs(float(w) - float(active_shares.get(map_domain_label_to_tag(d), active_shares.get(d, -1.0)))) > 0.01
                            for d, w in zip(eval_domains, eval_weights)
                        ):
                            shares_drifted = True
                    if first_mb[1].shape[1] != expected_eval_len or shares_drifted:
                        if is_pretrain_source:
                            generate_held_out_split(cur_stage_name, expected_eval_len)
                            _trim_host_ram()
                        if eval_batches:
                            first_mb = eval_batches[0][0] if isinstance(eval_batches[0], list) else eval_batches[0]
                            if first_mb[1].shape[1] > expected_eval_len:
                                def _slice_mb(mb, _len=expected_eval_len):
                                    return (mb[0], mb[1][:, :_len], mb[2][:, :_len] if len(mb) > 2 and mb[2] is not None else None)
                                eval_batches = [
                                    [_slice_mb(mb) for mb in b] if isinstance(b, list) else _slice_mb(b)
                                    for b in eval_batches
                                ]
                        else:
                            crossed_eval = False
                else:
                    crossed_eval = False
            if crossed_eval:
                # Zero-copy slice of replica 0 directly on device 0 (avoids TPU->host->TPU round-trip)
                eval_p = jax.tree_util.tree_map(lambda x: x[0], rep_params) if use_multi_tpu_local_sgd else params
                val_losses = []
                for b in eval_batches:
                    if isinstance(b, list):
                        mb_losses = [
                            float(eval_step_loss(eval_p, mb[0], mb[1], mb[2] if len(mb) > 2 else None, enc_alpha=enc_alpha))
                            for mb in b
                        ]
                        val_losses.append(float(np.mean(mb_losses)) if mb_losses else float("inf"))
                    else:
                        val_losses.append(
                            float(eval_step_loss(eval_p, b[0], b[1], b[2] if len(b) > 2 else None, enc_alpha=enc_alpha))
                        )
                if eval_weights and len(eval_weights) == len(val_losses):
                    eval_loss = float(sum(w * l for w, l in zip(eval_weights, val_losses)) / sum(eval_weights))
                else:
                    eval_loss = float(np.mean(val_losses)) if val_losses else float("inf")
                last_eval_loss = eval_loss
                eval_ppl = math.exp(min(eval_loss, 20.0))
                is_champion = eval_loss < best_eval_loss

                champ_tag = "🏆 (NEW CHAMPION RECORD)" if is_champion else ""
                print(f"📊 [Eval @ Step {step:,}] Composite Held-Out Loss: {eval_loss:.4f} | PPL: {eval_ppl:.2f} {champ_tag}")
                if len(val_losses) == len(eval_domains):
                    for idx, (d_name, d_val) in enumerate(zip(eval_domains, val_losses)):
                        d_ppl = math.exp(min(d_val, 20.0))
                        wt_str = f" ({eval_weights[idx]*100:.0f}%)" if (eval_weights and idx < len(eval_weights)) else ""
                        print(f"   ├─ {d_name + wt_str:<44}: Loss {d_val:.4f} (PPL: {d_ppl:.2f})")
                if hasattr(batcher, "get_tokens_by_dataset"):
                    ds_stats = batcher.get_tokens_by_dataset()
                    if ds_stats:
                        parts = [f"{k}: {v/1e9:.3f}B" for k, v in sorted(ds_stats.items())]
                        print(f"   └─ Ingested Tokens Breakdown: " + " | ".join(parts))

                # Dynamic Smart Mixture Rebalancing
                if smart_mixture_controller is not None and len(val_losses) == len(eval_domains):
                    try:
                        from src.smart_mixture import map_domain_label_to_tag
                        dom_losses = {map_domain_label_to_tag(d_name): float(d_val) for d_name, d_val in zip(eval_domains, val_losses)}
                        dom_toks = {}
                        if hasattr(batcher, "quota_mgr"):
                            snap = batcher.quota_mgr.get_snapshot()
                            for k, v in snap.items():
                                if isinstance(v, dict) and "tokens" in v:
                                    dom_toks[k] = v["tokens"]
                        elif hasattr(batcher, "get_tokens_by_dataset"):
                            dom_toks = batcher.get_tokens_by_dataset()

                        new_shares, mix_metrics = smart_mixture_controller.step(
                            step=step,
                            domain_val_losses=dom_losses,
                            domain_tokens=dom_toks,
                        )
                        if hasattr(batcher, "update_shares"):
                            batcher.update_shares(new_shares)

                        print(smart_mixture_controller.format_status_report(mix_metrics))
                    except Exception as e_mix_step:
                        print(f"⚠️ [Smart Mixture Engine] Dynamic step update notice: {e_mix_step}")

                # Convergence Early Stopping Check
                target_eval_loss = getattr(args, "target_eval_loss", None)
                consistent_eval_threshold = max(1, int(getattr(args, "consistent_eval_threshold", 3)))
                converged_target_met = False

                if target_eval_loss is not None and math.isfinite(eval_loss):
                    if eval_loss <= target_eval_loss:
                        consistent_target_count += 1
                        print(
                            f"🎯 [Convergence Target] Held-out loss {eval_loss:.4f} <= {target_eval_loss:.4f} "
                            f"({consistent_target_count}/{consistent_eval_threshold} consecutive checks)"
                        )
                        if consistent_target_count >= consistent_eval_threshold:
                            converged_target_met = True
                            print(
                                f"\n"
                                f"================================================================================\n"
                                f"🏆 [CONVERGENCE ACHIEVED & VERIFIED CONSISTENT]\n"
                                f"Held-out composite loss has reached {eval_loss:.4f} (Target <= {target_eval_loss:.4f})\n"
                                f"Consistently sustained across {consistent_eval_threshold} consecutive evaluation cycles!\n"
                                f"Final Step: {step:,} | Held-Out Loss: {eval_loss:.4f} | PPL: {eval_ppl:.2f}\n"
                                f"================================================================================\n"
                            )
                    else:
                        if consistent_target_count > 0:
                            print(
                                f"ℹ️ [Convergence Notice] Held-out loss {eval_loss:.4f} > target {target_eval_loss:.4f}. "
                                f"Resetting consistent counter ({consistent_target_count} -> 0)."
                            )
                        consistent_target_count = 0

                _step_host_params = None

                if is_champion or converged_target_met:
                    best_eval_loss = eval_loss
                    best_fname = f"{args.preset}_best.safetensors"
                    meta_best = {
                        "step": step,
                        "eval_loss": eval_loss,
                        "loss": float(loss),
                        "ema_loss": ema_loss if ema_loss is not None else float(loss),
                        "ppl": eval_ppl,
                        "preset": args.preset,
                        "use_rope": config.use_rope,
                        "rope_theta": config.rope_theta,
                        "max_seq_len": config.max_seq_len,
                        "sensory_position_steps": config.sensory_position_steps,
                        "max_phase_steps": config.max_phase_steps,
                        "num_sensory_layers": config.num_sensory_layers,
                        "use_centralized_readout": config.use_centralized_readout,
                        "use_shell_tap": config.use_shell_tap,
                        "use_bidirectional_tracts": False if getattr(config, "use_outward_only_tracts", False) else config.use_bidirectional_tracts,
                        "use_outward_only_tracts": bool(getattr(config, "use_outward_only_tracts", False)),
                        "shortcut_max_span": int(getattr(config, "shortcut_max_span", 0) or 0),
                        "use_dynamic_mot": bool(getattr(config, "use_dynamic_mot", False)),
                        "mot_token_top_k": int(getattr(config, "mot_token_top_k", 0) or 0),
                        "use_convex_inward_cascade": bool(getattr(config, "use_convex_inward_cascade", False)),
                        "use_balanced_shell_readout": bool(getattr(config, "use_balanced_shell_readout", False)),
                        "use_shortcut_fast_exit": bool(getattr(config, "use_shortcut_fast_exit", False)),
                        "use_sensory_core_coupling": config.use_sensory_core_coupling,
                        "use_parallel_plan_scan": config.use_parallel_plan_scan,
                        "use_sequential_cascade": config.use_sequential_cascade,
                        "use_sync_inward_cascade": config.use_sync_inward_cascade,
                        "use_sparse_mot": config.use_sparse_mot,
                        "preserve_shell_norm_clamp": config.preserve_shell_norm_clamp,
                        "use_core_halting": config.use_core_halting,
                        "top_k_resonance": config.top_k_resonance,
                        "use_engram": getattr(config, "use_engram", False),
                        "engram_preset": getattr(config, "engram_preset", "balanced"),
                        "engram_head_dim": getattr(config, "engram_head_dim", 64),
                        "engram_gate_init": getattr(config, "engram_gate_init", -4.0),
                        "sync_model": sync_model_name,
                        "cumulative_tokens": cumulative_tokens,
                        "cumulative_prompt_tokens": cumulative_prompt_tokens,
                        "cumulative_loss_tokens": cumulative_loss_tokens,
                        "cumulative_padded_tokens": cumulative_padded_tokens,
                        "lifetime_tokens": lifetime_tokens,
                        "target_tokens": getattr(args, "target_tokens", 200_000_000_000),
                        "effective_batch_size": args.batch_size * spmd_dp * grad_accum,
                        "tokens_by_dataset": batcher.get_tokens_by_dataset() if hasattr(batcher, "get_tokens_by_dataset") else {},
                        "converged": bool(converged_target_met),
                        "timestamp": time.time(),
                    }
                    # Weights-only champion snapshot (only `latest` carries multi-GB opt_state for resume),
                    # and share one single host params snapshot across any dispatches on this step.
                    if _step_host_params is None:
                        _step_host_params = _get_host_params()
                    ckpt_mgr.dispatch(_step_host_params, buffers, best_fname, meta_dict=meta_best, block_if_busy=False, opt_state=None)
                    if converged_target_met:
                        converged_fname = f"{args.preset}_converged_1.6.safetensors"
                        ckpt_mgr.dispatch(_step_host_params, buffers, converged_fname, meta_dict=meta_best, block_if_busy=False, opt_state=None)

                    if args.cloud_sync:
                        try:
                            import datetime
                            status_tag = "CONVERGED_1.6" if converged_target_met else "NEW_CHAMPION"
                            champ_rec = {
                                "step": step,
                                "loss": float(loss),
                                "eval_loss": eval_loss,
                                "status": status_tag,
                                "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                                "source": detect_source_environment(),
                            }
                            push_remote_loss_history_async(
                                model=sync_model_name or args.preset,
                                records=[champ_rec],
                                url=args.cloud_url,
                                token=args.cloud_token,
                            )
                        except Exception:
                            pass

                    if converged_target_met:
                        print("🏁 Gracefully completing training session as convergence target has been achieved!")
                        break
            else:
                _step_host_params = None

            # Asynchronous Checkpoint Saving (5-minute time-based cloud upload by default)
            save_latest = False
            cloud_save_due = False
            if cloud_save_interval_sec is not None:
                if (time.time() - last_cloud_save_time) >= cloud_save_interval_sec and not ckpt_mgr.is_busy():
                    save_latest = True
                    cloud_save_due = True
                    last_cloud_save_time = time.time()

            if (step // max(1, args.save_interval)) > (prev_step // max(1, args.save_interval)):
                save_latest = True

            # Skip redundant routine `latest` dispatches when the background checkpoint worker is
            # still flushing an earlier write or within the minimum disk cooldown, avoiding
            # unnecessary multi-GB device-to-host copies and continuous disk writeback saturation.
            if save_latest and not cloud_save_due:
                now_save = time.time()
                if ckpt_mgr.is_busy() or (
                    last_latest_dispatch_time > 0.0
                    and (now_save - last_latest_dispatch_time) < min_latest_save_interval_sec
                ):
                    save_latest = False

            if save_latest:
                last_latest_dispatch_time = time.time()
                latest_fname = f"{args.preset}_latest.safetensors"
                meta_latest = {
                    "step": step,
                    "loss": float(loss),
                    "ema_loss": ema_loss if ema_loss is not None else float(loss),
                    "eval_loss": last_eval_loss if math.isfinite(last_eval_loss) else float(loss),
                    "best_eval_loss": best_eval_loss,
                    "preset": args.preset,
                    "use_rope": config.use_rope,
                    "rope_theta": config.rope_theta,
                    "max_seq_len": config.max_seq_len,
                    "sensory_position_steps": config.sensory_position_steps,
                    "max_phase_steps": config.max_phase_steps,
                    "num_sensory_layers": config.num_sensory_layers,
                    "use_centralized_readout": config.use_centralized_readout,
                    "use_shell_tap": config.use_shell_tap,
                    "use_bidirectional_tracts": False if getattr(config, "use_outward_only_tracts", False) else config.use_bidirectional_tracts,
                    "use_outward_only_tracts": bool(getattr(config, "use_outward_only_tracts", False)),
                    "shortcut_max_span": int(getattr(config, "shortcut_max_span", 0) or 0),
                    "use_dynamic_mot": bool(getattr(config, "use_dynamic_mot", False)),
                    "mot_token_top_k": int(getattr(config, "mot_token_top_k", 0) or 0),
                    "use_convex_inward_cascade": bool(getattr(config, "use_convex_inward_cascade", False)),
                    "use_balanced_shell_readout": bool(getattr(config, "use_balanced_shell_readout", False)),
                    "use_shortcut_fast_exit": bool(getattr(config, "use_shortcut_fast_exit", False)),
                    "use_sensory_core_coupling": config.use_sensory_core_coupling,
                    "use_parallel_plan_scan": config.use_parallel_plan_scan,
                    "use_sequential_cascade": config.use_sequential_cascade,
                    "use_sync_inward_cascade": config.use_sync_inward_cascade,
                    "use_sparse_mot": config.use_sparse_mot,
                    "preserve_shell_norm_clamp": config.preserve_shell_norm_clamp,
                    "use_core_halting": config.use_core_halting,
                    "top_k_resonance": config.top_k_resonance,
                    "use_engram": getattr(config, "use_engram", False),
                    "engram_preset": getattr(config, "engram_preset", "balanced"),
                    "engram_head_dim": getattr(config, "engram_head_dim", 64),
                    "engram_gate_init": getattr(config, "engram_gate_init", -4.0),
                    "sync_model": sync_model_name,
                    "cumulative_tokens": cumulative_tokens,
                    "cumulative_prompt_tokens": cumulative_prompt_tokens,
                    "cumulative_loss_tokens": cumulative_loss_tokens,
                    "cumulative_padded_tokens": cumulative_padded_tokens,
                    "lifetime_tokens": lifetime_tokens,
                    "target_tokens": getattr(args, "target_tokens", 200_000_000_000),
                    "effective_batch_size": args.batch_size * spmd_dp * grad_accum,
                    "tokens_by_dataset": batcher.get_tokens_by_dataset() if hasattr(batcher, "get_tokens_by_dataset") else {},
                    "timestamp": time.time(),
                }
                if _step_host_params is None:
                    _step_host_params = _get_host_params()
                ckpt_mgr.dispatch(_step_host_params, buffers, latest_fname, meta_dict=meta_latest, block_if_busy=False, opt_state=_get_host_opt_state())
                _trim_host_ram()

                if args.cloud_sync:
                    try:
                        import datetime
                        latest_rec = {
                            "step": step,
                            "loss": float(loss),
                            "eval_loss": last_eval_loss if math.isfinite(last_eval_loss) else None,
                            "status": "SMOOTH_DESCENT",
                            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                            "source": detect_source_environment(),
                        }
                        push_remote_loss_history_async(
                            model=sync_model_name or args.preset,
                            records=[latest_rec],
                            url=args.cloud_url,
                            token=args.cloud_token,
                        )
                    except Exception:
                        pass

            # Live Cloud Token Tracker Sync (Periodic & on Milestones)
            crossed_sync = (step % max(1, getattr(args, "cloud_sync_interval", 100)) == 0) or save_latest or is_champion
            if args.cloud_sync and crossed_sync:
                try:
                    ds_stats = batcher.get_tokens_by_dataset() if hasattr(batcher, "get_tokens_by_dataset") else {}
                    reported_tps = float(wall_avg_tok_per_sec) if wall_avg_tok_per_sec > 0.0 else (float(tok_per_sec) if 'tok_per_sec' in locals() else 0.0)
                    push_remote_token_tracker_async(
                        model=sync_model_name or args.preset,
                        cumulative_tokens=cumulative_tokens,
                        target_tokens=getattr(args, "target_tokens", 200_000_000_000),
                        tokens_by_dataset=ds_stats,
                        effective_batch_size=args.batch_size * spmd_dp * grad_accum,
                        step=step,
                        loss=float(loss_val),
                        tok_per_sec=reported_tps,
                        run_id=run_id,
                        url=args.cloud_url,
                        token=args.cloud_token,
                    )
                except Exception:
                    pass

            # Periodic Milestone Archive Saving (weights-only archive; reuses step host snapshot)
            if (step // max(1, args.periodic_every)) > (prev_step // max(1, args.periodic_every)):
                periodic_fname = f"{args.preset}_step_{step}.safetensors"
                if _step_host_params is None:
                    _step_host_params = _get_host_params()
                ckpt_mgr.dispatch(
                    _step_host_params,
                    buffers,
                    periodic_fname,
                    meta_dict={
                        "step": step,
                        "loss": float(loss),
                        "ema_loss": ema_loss if ema_loss is not None else float(loss),
                        "eval_loss": last_eval_loss if math.isfinite(last_eval_loss) else float(loss),
                        "sync_model": sync_model_name,
                    },
                    block_if_busy=False,
                    opt_state=None,
                )

            # Sentinel file pause check
            if os.path.exists(os.path.join(args.checkpoint_dir, "PAUSE")):
                print("\n🛑 Found checkpoints/PAUSE sentinel file. Gracefully halting...")
                break

            # Wall-clock budget limit check
            if args.max_hours is not None:
                if (time.time() - t_start) >= (args.max_hours * 3600.0):
                    print(f"\n⏰ Reached maximum training time limit of {args.max_hours:.2f} hours.")
                    break

            # Record step as fully verified and completed
            last_successful_step = step

    except KeyboardInterrupt:
        print("\n⚠️ Training interrupted by user.")
    except Exception as e:
        training_error = e
        print(f"\n❌ [Fatal Error] Training encountered exception: {e}")
        import traceback
        traceback.print_exc()
    finally:
        step_val = last_successful_step if "last_successful_step" in locals() else (step if "step" in locals() else start_step)
        print(f"\n💾 Flushing final checkpoint state for last verified Step {step_val:,}...")
        final_fname = f"{args.preset}_latest.safetensors"
        b_ref = batcher if ("batcher" in locals() and batcher is not None) else (elastic_batcher if ("elastic_batcher" in locals() and elastic_batcher is not None) else None)
        ds_stats = b_ref.get_tokens_by_dataset() if (b_ref is not None and hasattr(b_ref, "get_tokens_by_dataset")) else {}
        safe_final_loss = 0.0
        if "loss" in locals() and loss is not None:
            try:
                safe_final_loss = float(loss)
            except Exception:
                safe_final_loss = float(last_synced_loss_val) if ("last_synced_loss_val" in locals() and last_synced_loss_val is not None) else (float(best_eval_loss) if ("best_eval_loss" in locals() and math.isfinite(best_eval_loss)) else 0.0)
        elif "last_synced_loss_val" in locals() and last_synced_loss_val is not None:
            safe_final_loss = float(last_synced_loss_val)
        final_meta = {
            "step": step_val,
            "loss": safe_final_loss,
            "ema_loss": ema_loss if ("ema_loss" in locals() and ema_loss is not None) else safe_final_loss,
            "eval_loss": best_eval_loss if "best_eval_loss" in locals() else float("inf"),
            "preset": args.preset,
            "use_rope": config.use_rope,
            "rope_theta": config.rope_theta,
            "max_seq_len": config.max_seq_len,
            "sensory_position_steps": config.sensory_position_steps,
            "max_phase_steps": config.max_phase_steps,
            "use_engram": getattr(config, "use_engram", False),
            "engram_preset": getattr(config, "engram_preset", "balanced"),
            "engram_head_dim": getattr(config, "engram_head_dim", 64),
            "engram_gate_init": getattr(config, "engram_gate_init", -4.0),
            "sync_model": sync_model_name if "sync_model_name" in locals() else args.preset,
            "cumulative_tokens": cumulative_tokens if "cumulative_tokens" in locals() else 0,
            "cumulative_prompt_tokens": cumulative_prompt_tokens if "cumulative_prompt_tokens" in locals() else 0,
            "cumulative_loss_tokens": cumulative_loss_tokens if "cumulative_loss_tokens" in locals() else 0,
            "cumulative_padded_tokens": cumulative_padded_tokens if "cumulative_padded_tokens" in locals() else 0,
            "lifetime_tokens": lifetime_tokens if "lifetime_tokens" in locals() else 0,
            "target_tokens": getattr(args, "target_tokens", 200_000_000_000),
            "effective_batch_size": args.batch_size * (spmd_dp if "spmd_dp" in locals() else 1) * (grad_accum if "grad_accum" in locals() else 1),
            "tokens_by_dataset": ds_stats,
            "timestamp": time.time(),
        }
        if "ckpt_mgr" in locals() and ckpt_mgr is not None:
            try:
                if "training_error" in locals() and training_error is not None and step_val <= start_step:
                    print(f"ℹ️ [Checkpoint Guard] Skipping final flush because no new step completed past Step {start_step:,}.")
                else:
                    _active_backup = (
                        _spmd_recovery_backup
                        if ("_spmd_recovery_backup" in locals() and _spmd_recovery_backup is not None)
                        else (_single_recovery_backup if ("_single_recovery_backup" in locals() and _single_recovery_backup is not None) else None)
                    )
                    _final_p = _active_backup[0] if (_active_backup is not None and "training_error" in locals() and training_error is not None) else _get_host_params()
                    _final_opt = _active_backup[1] if (_active_backup is not None and "training_error" in locals() and training_error is not None) else _get_host_opt_state()
                    ckpt_mgr.flush(_final_p, buffers, final_fname, meta_dict=final_meta, opt_state=_final_opt)
                    _exp_cart = getattr(args, "export_engram_cartridge", None)
                    if _exp_cart and isinstance(_final_p, dict) and "engram.table.weight" in _final_p:
                        try:
                            from src.jax.engram_cartridge import export_engram_cartridge
                            _exp_info = export_engram_cartridge(_final_p, _exp_cart, meta=final_meta, force_bf16=True)
                            print(
                                f"🧩 [Engram Cartridge Exported] Saved portable {_exp_info['engram_preset']} table "
                                f"({_exp_info['total_params']/1e6:.1f}M params, {_exp_info['file_size_bytes']/(1024**2):.1f} MB) -> {_exp_cart}"
                            )
                        except Exception as e_cart:
                            print(f"⚠️ [Engram Cartridge Export Notice] Could not export cartridge: {e_cart}")
            except Exception as e_flush:
                print(f"⚠️ [Checkpoint Flush Notice] Skipped final flush after device error: {e_flush}")
            ckpt_mgr.shutdown(wait=True)

        if args.cloud_sync:
            wait_for_telemetry_uploads(timeout=10.0)

        if args.cloud_sync:
            try:
                push_remote_token_tracker(
                    model=(sync_model_name if "sync_model_name" in locals() else None) or args.preset,
                    cumulative_tokens=cumulative_tokens if "cumulative_tokens" in locals() else 0,
                    target_tokens=getattr(args, "target_tokens", 200_000_000_000),
                    tokens_by_dataset=ds_stats,
                    effective_batch_size=args.batch_size * (spmd_dp if "spmd_dp" in locals() else 1) * (grad_accum if "grad_accum" in locals() else 1),
                    step=step_val,
                    loss=safe_final_loss,
                    tok_per_sec=(
                        float(wall_avg_tok_per_sec)
                        if ('wall_avg_tok_per_sec' in locals() and wall_avg_tok_per_sec > 0.0)
                        else (float(tok_per_sec) if 'tok_per_sec' in locals() else 0.0)
                    ),
                    run_id=run_id if "run_id" in locals() else None,
                    url=args.cloud_url,
                    token=args.cloud_token,
                )
            except Exception:
                pass
        if "_multi_tpu_stop" in locals() and _multi_tpu_stop is not None:
            _multi_tpu_stop.set()
            if "_multi_tpu_queue" in locals() and _multi_tpu_queue is not None:
                while True:
                    try:
                        _multi_tpu_queue.get_nowait()
                    except Exception:
                        break
            if "_multi_tpu_thread" in locals() and _multi_tpu_thread is not None:
                _multi_tpu_thread.join(timeout=2.0)
        if "_spmd_stop" in locals() and _spmd_stop is not None:
            _spmd_stop.set()
            _flush_spmd_prefetch()
            if "_spmd_thread" in locals() and _spmd_thread is not None:
                _spmd_thread.join(timeout=2.0)
        if "local_streamer" in locals() and local_streamer is not None:
            local_streamer.stop()
        if b_ref is not None:
            if hasattr(b_ref, "stop"):
                b_ref.stop()
            elif hasattr(b_ref, "shutdown"):
                b_ref.shutdown()
        if "training_error" in locals() and training_error is not None:
            print(f"❌ Training aborted due to fatal error at Step {step_val:,}: {training_error}")
            raise training_error
        else:
            print(f"🎉 Training session completed at Step {step_val:,}!")


def run_training(**kwargs):
    """Programmatic entrypoint for Jupyter / Colab notebooks."""
    args = parse_args([])
    for k, v in kwargs.items():
        attr = k.replace("-", "_")
        if attr in ("effective_batch_size", "effective_batch"):
            args.effective_batch_size_explicit = True
        elif attr == "batch_size":
            args.batch_size_explicit = True
        elif attr == "local_steps":
            args.local_steps_explicit = True
        elif attr == "remat":
            args.remat_explicit = True
        elif attr in ("seq_len", "target_len"):
            args.seq_len_explicit = True
        elif attr == "prompt_len":
            args.prompt_len_explicit = True
        elif attr == "total_window":
            args.total_window_explicit = True
        elif attr == "target_tokens":
            args.target_tokens_explicit = True
        elif attr == "max_phase_steps":
            args.max_phase_steps_explicit = True
        elif attr == "sensory_position_steps":
            args.sensory_position_steps_explicit = True
        if attr == "remat":
            setattr(args, "remat", str(v).lower())
        elif attr == "target_len":
            setattr(args, "seq_len", v)
        elif hasattr(args, attr):
            setattr(args, attr, v)
        elif hasattr(args, k):
            setattr(args, k, v)
        elif k in ("checkpoint_dir", "ckpt_dir"):
            setattr(args, "checkpoint_dir", v)
        elif k in ("max_steps", "total_steps", "steps"):
            setattr(args, "total_steps", v)
            args.total_steps_explicit = True
        elif k == "remat":
            setattr(args, "remat", str(v).lower())
    _normalize_context_horizon_args(args)
    return main(args)


if __name__ == "__main__":
    main()
