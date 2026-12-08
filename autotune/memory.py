"""
Accurate Theoretical HBM & VRAM Analytical Memory Estimator.
============================================================

Calculates theoretical peak accelerator memory (HBM on TPU / VRAM on GPU)
based on tensor shapes, parameter counts, optimizer state buffers, and
activation memory footprints:

    Peak HBM ≈ Static Weights + Opt State + (Batch × SeqLen × Shells × BytesPerTok)

Provides instant, zero-delay theoretical memory profiling and pre-execution
OOM prediction without relying on delayed post-step `dev.memory_stats()`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union


@dataclass
class MemoryBreakdown:
    static_weights_bytes: int
    static_weights_gb: float
    opt_state_bytes: int
    opt_state_gb: float
    activation_bytes: int
    activation_gb: float
    peak_hbm_bytes: int
    peak_hbm_gb: float
    hbm_utilization_pct: float
    predicted_oom: bool
    collective_bytes: int = 0
    collective_gb: float = 0.0
    headroom_gb: float = 0.0
    is_greedy_safe: bool = False
    split_by: str = "none"
    shell_splits: int = 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "static_weights_bytes": self.static_weights_bytes,
            "static_weights_gb": self.static_weights_gb,
            "opt_state_bytes": self.opt_state_bytes,
            "opt_state_gb": self.opt_state_gb,
            "activation_bytes": self.activation_bytes,
            "activation_gb": self.activation_gb,
            "collective_bytes": self.collective_bytes,
            "collective_gb": self.collective_gb,
            "peak_hbm_bytes": self.peak_hbm_bytes,
            "peak_hbm_gb": self.peak_hbm_gb,
            "headroom_gb": self.headroom_gb,
            "hbm_utilization_pct": self.hbm_utilization_pct,
            "predicted_oom": self.predicted_oom,
            "is_greedy_safe": self.is_greedy_safe,
            "split_by": self.split_by,
            "shell_splits": self.shell_splits,
        }


def resolve_shell_splits(
    num_shells: int,
    num_devices: int,
    split_by: str = "shells",
) -> int:
    """
    Resolves how many multi-TPU devices split the concentric shells.

    When `split_by` is `"shells"` (or `"auto"` with `num_devices > 1`), returns
    the largest clean divisor of `num_shells` and `num_devices` (i.e. `num_devices`
    when `num_shells % num_devices == 0`, otherwise `gcd(num_shells, num_devices)`).
    """
    n_dev = max(1, int(num_devices))
    n_shells = max(1, int(num_shells))
    mode = str(split_by or "none").lower()
    if n_dev <= 1 or n_shells <= 1 or mode in ("none", "replicated", "off"):
        return 1
    if mode in ("shells", "auto"):
        if n_shells % n_dev == 0:
            return n_dev
        g = math.gcd(n_shells, n_dev)
        return g if g > 1 else 1
    if mode == "layers":
        return 1
    return 1


def estimate_peak_hbm(
    param_bytes: int,
    batch_size: int,
    seq_len: int,
    prompt_len: int = 0,
    num_shells: int = 12,
    surface_dim: int = 768,
    remat: bool = False,
    bytes_per_tok: int = 2,
    opt_multiplier: Optional[float] = None,
    total_memory_bytes: Optional[int] = None,
    safety_margin: float = 0.90,
    vocab_size: int = 0,
    num_devices: int = 1,
    split_by: str = "auto",
    shell_splits: Optional[int] = None,
    opt_memory_mode: str = "compact",
) -> MemoryBreakdown:
    """
    Computes exact theoretical peak accelerator memory based on tensor shapes:

    1. Static Weights:
       W_bytes = sum(size * itemsize) (divided across shell_splits when split_by="shells")

    2. Optimizer State:
       O_bytes = W_bytes * opt_multiplier (calibrated for Spheroid in BF16):
       - opt_memory_mode='compact' (default): ~1.3x (BF16 m + stochastic rounding, FP32 vocab/1D)
       - opt_memory_mode='exact' (backup):    ~2.3x (BF16 m + uint16 low-bit residual, FP32 vocab/1D)
       - opt_memory_mode='fp32' (legacy):     ~4.5x (FP32 master_p + FP32 m + FP32 v)

    3. Activation Footprint:
       - remat=False: all num_shells intermediate activations held simultaneously
       - remat=True: only chunked boundary & residual checkpoints stored

    4. Distributed Collective & Replica Buffers:
       - num_devices > 1: reserves cross-device pmean / all-reduce / all-gather buffer capacity
    """
    eff_split_mode = str(split_by or "auto").lower()
    if eff_split_mode == "auto":
        eff_split_mode = "shells" if (num_devices > 1 and num_shells > 1) else "none"

    eff_shell_splits = (
        max(1, int(shell_splits))
        if shell_splits is not None
        else resolve_shell_splits(num_shells=num_shells, num_devices=num_devices, split_by=eff_split_mode)
    )

    # 1. Static weights and optimizer state (calibrated for Spheroid memory modes)
    total_static_bytes = int(param_bytes)
    if eff_shell_splits > 1:
        # In 2D FSDP/shell sharding, 1D norms/biases (~5%) remain replicated while multi-D weights shard.
        replicated_floor = int(total_static_bytes * 0.05)
        sharded_part = max(0, total_static_bytes - replicated_floor)
        static_bytes = max(1, replicated_floor + (sharded_part // eff_shell_splits))
    else:
        static_bytes = total_static_bytes

    eff_opt_mode = str(opt_memory_mode or "compact").strip().lower()
    if bytes_per_tok <= 2:
        mode_floor = {"compact": 1.3, "exact": 2.3, "fp32": 4.5}.get(eff_opt_mode, 1.3)
        effective_opt_multiplier = mode_floor if opt_multiplier is None else max(float(opt_multiplier), mode_floor)
    else:
        # FP32 Spheroid still stores master_p (1x) + first moment m (1x) + partial second moment v (~0.5x).
        effective_opt_multiplier = 2.5 if opt_multiplier is None else max(float(opt_multiplier), 2.5)
    opt_bytes = int(static_bytes * effective_opt_multiplier)

    # 2. Total sequence tokens per batch element
    total_tokens = max(1, prompt_len + seq_len)

    # 3. Activation multiplier:
    # Under 2D FSDP/MP ("shells" splitting), weights and global batch B are sharded across devices,
    # NOT the sequential K shell activations for each device's local micro-batch `batch_size`.
    # Every device still executes all `num_shells` sequentially for its local batch:
    # - remat=False saves SwiGLU + inward-phi intermediates across all `num_shells` (~10 tensors/shell)
    # - remat=True keeps only chunked boundary & motor/sensory residuals (~10 tensors total)
    if remat:
        act_factor = 10
    else:
        act_factor = max(4, num_shells * 10)

    # 4. Activation bytes & chunked cross-entropy logits projection (_ce_loss_chunk caps at 4096 tokens)
    logits_tokens = min(batch_size * seq_len, 4096) if remat else min(batch_size * seq_len, 8192)
    logits_bytes = int(logits_tokens * vocab_size * bytes_per_tok) if vocab_size > 0 else 0
    activation_bytes = int(
        batch_size * total_tokens * surface_dim * bytes_per_tok * act_factor + logits_bytes
    )

    # 5. Distributed collective communication headroom (cross-replica pmean / all-reduce / all-gather buffers)
    if num_devices > 1:
        collective_bytes = max(int(static_bytes), int(total_static_bytes // max(1, int(num_devices))))
    else:
        collective_bytes = 0

    peak_bytes = static_bytes + opt_bytes + activation_bytes + collective_bytes
    peak_gb = peak_bytes / (1024**3)

    util_pct = 0.0
    predicted_oom = False
    headroom_gb = 0.0
    is_greedy_safe = False
    if total_memory_bytes and total_memory_bytes > 0:
        util_pct = min(100.0, (peak_bytes / total_memory_bytes) * 100.0)
        predicted_oom = peak_bytes > (total_memory_bytes * safety_margin)
        headroom_bytes = max(0, total_memory_bytes - peak_bytes)
        headroom_gb = headroom_bytes / (1024**3)
        # Optimal greedy saturation envelope: 60% to 90% utilization
        is_greedy_safe = (util_pct >= 60.0) and (not predicted_oom)

    return MemoryBreakdown(
        static_weights_bytes=static_bytes,
        static_weights_gb=static_bytes / (1024**3),
        opt_state_bytes=opt_bytes,
        opt_state_gb=opt_bytes / (1024**3),
        activation_bytes=activation_bytes,
        activation_gb=activation_bytes / (1024**3),
        collective_bytes=collective_bytes,
        collective_gb=collective_bytes / (1024**3),
        peak_hbm_bytes=peak_bytes,
        peak_hbm_gb=peak_gb,
        headroom_gb=headroom_gb,
        hbm_utilization_pct=util_pct,
        predicted_oom=predicted_oom,
        is_greedy_safe=is_greedy_safe,
        split_by=eff_split_mode if eff_shell_splits > 1 else "none",
        shell_splits=eff_shell_splits,
    )


def estimate_v5_peak_hbm(
    config: Any,
    params: Optional[Dict[str, Any]] = None,
    batch_size: int = 32,
    prompt_len: int = 256,
    seq_len: int = 256,
    remat: bool = False,
    dtype: str = "bfloat16",
    total_memory_bytes: Optional[int] = None,
    num_devices: int = 1,
    worst_case_seq_len: Optional[int] = None,
    split_by: str = "auto",
    shell_splits: Optional[int] = None,
    opt_memory_mode: str = "compact",
) -> MemoryBreakdown:
    """Convenience wrapper tailored for CerebroSpheroid V5 configurations."""
    # Determine bytes per token / element
    dt_str = str(dtype).lower()
    bytes_per_tok = 2 if ("16" in dt_str or "bf16" in dt_str or "fp16" in dt_str) else 4

    # Extract model structural hyperparameters
    num_shells = getattr(config, "num_shells", 12)
    surface_dim = getattr(config, "surface_dim", getattr(config, "hidden_dim", 768))
    vocab = getattr(config, "vocab_size", 32000)

    # Calculate parameter bytes
    if params:
        param_bytes = sum(p.size * p.itemsize for p in params.values())
    else:
        est_params = (vocab * surface_dim) + (num_shells * 4 * surface_dim * surface_dim) + (surface_dim * vocab)
        param_bytes = est_params * bytes_per_tok

    target_seq = seq_len
    if worst_case_seq_len is not None and worst_case_seq_len > seq_len:
        target_seq = worst_case_seq_len

    return estimate_peak_hbm(
        param_bytes=param_bytes,
        batch_size=batch_size,
        seq_len=target_seq,
        prompt_len=prompt_len,
        num_shells=num_shells,
        surface_dim=surface_dim,
        remat=remat,
        bytes_per_tok=bytes_per_tok,
        opt_multiplier=None,
        total_memory_bytes=total_memory_bytes,
        vocab_size=vocab,
        num_devices=num_devices,
        split_by=split_by,
        shell_splits=shell_splits,
        opt_memory_mode=opt_memory_mode,
    )
