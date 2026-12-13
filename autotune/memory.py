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
    Resolves how many multi-accelerator devices shard the model weights.

    When `split_by` is `"shells"` (or `"auto"` with `num_devices > 1`), returns
    the largest clean divisor of `num_shells` and `num_devices` (i.e. `num_devices`
    when `num_shells % num_devices == 0`, otherwise `gcd(num_shells, num_devices)`).
    When `split_by` is `"dp"` (replicated data-parallel SPMD), weights stay replicated (1).
    """
    n_dev = max(1, int(num_devices))
    n_shells = max(1, int(num_shells))
    mode = str(split_by or "none").lower()
    if n_dev <= 1 or n_shells <= 1 or mode in ("none", "replicated", "off", "dp"):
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
    use_sensory_core_coupling: bool = True,
    num_sensory_layers: int = 4,
    dtype_is_fp16: bool = False,
    engram_param_bytes: int = 0,
    replicated_opt: Optional[bool] = None,
) -> MemoryBreakdown:
    """
    Computes accurate theoretical peak accelerator memory based on tensor shapes:

    1. Static Weights:
       W_bytes = sum(size * itemsize) (divided across shell_splits when split_by="shells";
       kept replicated when split_by="dp" or "none").

    2. Optimizer State:
       - BF16 Spheroid:
         * opt_memory_mode='compact' (default): ~1.3x (BF16 m + stochastic rounding, FP32 vocab/1D)
         * opt_memory_mode='exact' (backup):    ~2.3x (BF16 m + uint16 low-bit residual, FP32 vocab/1D)
         * opt_memory_mode='fp32' (legacy):     ~4.5x (FP32 master_p + FP32 m + FP32 v)
       - FP16 Spheroid: ~4.2x of FP16 weights (FP32 master_p 2x + FP32 m 2x + partial FP32 v 0.2x)
       - FP32 Spheroid: ~1.3x under SPMD shell sharding (redundant FP32 master_p is stripped)
         or ~2.5x unsharded.

    3. Activation Footprint:
       - remat=True: chunked boundary & residual checkpoints (~10 tensors total)
       - remat=False with use_sensory_core_coupling=True: all num_shells intermediates held simultaneously
       - remat=False with use_sensory_core_coupling=False: shells run at sequence level, only sensory layers per-token

    4. Distributed Collective Buffers:
       - num_devices > 1: reserves streamed AllGather / gradient AllReduce scratch headroom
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
    replicated_floor = int(total_static_bytes * 0.05)
    sharded_part = max(0, total_static_bytes - replicated_floor)
    if eff_shell_splits > 1:
        # In 2D FSDP/shell sharding, 1D norms/biases (~5%) remain replicated while multi-D weights shard.
        static_bytes = max(1, replicated_floor + (sharded_part // eff_shell_splits))
        opt_base_bytes = static_bytes
    elif eff_split_mode == "dp" and num_devices > 1:
        # Replicated DP-SPMD: weights stay replicated (zero forward/backward collectives).
        # Optimizer state stays replicated when `replicated_opt=True` (1 gradient AllReduce total),
        # or shards across `fsdp` (ZeRO-1) when HBM/VRAM is tight.
        static_bytes = total_static_bytes
        if replicated_opt:
            opt_base_bytes = total_static_bytes
        else:
            opt_base_bytes = max(1, replicated_floor + (sharded_part // max(1, int(num_devices))))
    else:
        static_bytes = total_static_bytes
        opt_base_bytes = total_static_bytes

    eff_opt_mode = str(opt_memory_mode or "compact").strip().lower()
    if bytes_per_tok <= 2:
        if dtype_is_fp16:
            # FP16 keeps full FP32 master_p (2x) + FP32 m (2x) + partial FP32 v (~0.2x) of 2B params
            mode_floor = 4.2
        else:
            mode_floor = {"compact": 1.3, "exact": 2.3, "fp32": 4.5}.get(eff_opt_mode, 1.3)
        effective_opt_multiplier = mode_floor if opt_multiplier is None else max(float(opt_multiplier), mode_floor)
    else:
        # Under SPMD (split_by="shells" or "dp"), _strip_redundant_f32_master_p eliminates duplicate FP32 master_p,
        # leaving only FP32 m (1.0x) + partial FP32 v (~0.2x). Unsharded non-SPMD keeps master_p + m + v (~2.5x).
        fp32_floor = 1.3 if (num_devices > 1 and eff_split_mode in ("shells", "dp")) else 2.5
        effective_opt_multiplier = fp32_floor if opt_multiplier is None else max(float(opt_multiplier), fp32_floor)
    opt_bytes = int(opt_base_bytes * effective_opt_multiplier)

    # 1b. Optional Engram packed table: always row-sharded across all devices under SPMD.
    #     BF16 compact: weights (2B) + BF16 m (2B) + BF16 v (2B) = 6B/param (2.0x opt mult).
    #     BF16 exact:   weights (2B) + BF16 m (2B) + BF16 v (2B) + uint16 low16 (2B) = 8B/param (3.0x opt mult).
    #     FP16 / FP32-opt: weights (2B) + FP32 master_p + m + v (12B) = 14B/param (6.0x opt mult).
    if engram_param_bytes > 0:
        eg_shard_div = max(1, int(num_devices)) if (eff_shell_splits > 1 or (eff_split_mode == "dp" and num_devices > 1)) else 1
        eg_static_per_dev = max(1, int(engram_param_bytes) // eg_shard_div)
        if bytes_per_tok <= 2:
            if dtype_is_fp16 or eff_opt_mode == "fp32":
                eg_opt_mult = 6.0  # 12B/2B
            elif eff_opt_mode == "exact":
                eg_opt_mult = 3.0  # 6B/2B
            else:
                eg_opt_mult = 2.0  # 4B/2B (compact BF16)
        else:
            eg_opt_mult = 2.0  # 8B/4B for fp32 weights
        eg_opt_per_dev = int(eg_static_per_dev * eg_opt_mult)
        static_bytes += eg_static_per_dev
        opt_bytes += eg_opt_per_dev

    # 2. Total sequence tokens per batch element
    total_tokens = max(1, prompt_len + seq_len)

    # 3. Activation multiplier:
    # Under 2D FSDP/MP ("shells" splitting) or DP ("dp"), weights and global batch B are distributed
    # across devices, while each device executes all `num_shells` sequentially for its local micro-batch.
    if remat:
        act_factor = 10
    elif use_sensory_core_coupling:
        act_factor = max(4, num_shells * 10)
    else:
        act_factor = max(4, max(1, int(num_sensory_layers)) * 8)

    # 4. Activation bytes & chunked cross-entropy logits projection (_ce_loss_chunk caps at 4096 tokens)
    logits_tokens = min(batch_size * seq_len, 4096) if remat else min(batch_size * seq_len, 8192)
    logits_bytes = int(logits_tokens * vocab_size * bytes_per_tok) if vocab_size > 0 else 0
    activation_bytes = int(
        batch_size * total_tokens * surface_dim * bytes_per_tok * act_factor + logits_bytes
    )

    # 5. Distributed collective communication headroom:
    # Streamed lax.scan shell FSDP all-gathers one shell slice at a time (~25% of sharded static weights),
    # whereas replicated DP all-reduces gradients in bucketed passes (~25% of static weights).
    if num_devices > 1:
        collective_bytes = max(int(static_bytes * 0.25), int(total_static_bytes // max(1, int(num_devices) * 4)))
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

    resolved_split_label = eff_split_mode if (eff_shell_splits > 1 or eff_split_mode == "dp") else "none"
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
        split_by=resolved_split_label,
        shell_splits=eff_shell_splits,
    )


def _cfg_field(config: Any, name: str, default: Any = None) -> Any:
    if isinstance(config, dict):
        return config.get(name, default)
    return getattr(config, name, default)


def estimate_v5_param_count(config: Any) -> int:
    """Fast pure-Python parameter count estimate for ModelConfigV5 without allocating tensors."""
    vocab = int(_cfg_field(config, "vocab_size", 32000) or 32000)
    d = int(_cfg_field(config, "surface_dim", None) or _cfg_field(config, "hidden_dim", 768) or 768)
    k = int(_cfg_field(config, "num_shells", 16) or 16)
    n_sens = int(_cfg_field(config, "num_sensory_layers", 4) or 4)
    n_tracts = int(_cfg_field(config, "num_shortcut_tracts", 48) or 48)
    tied = bool(_cfg_field(config, "use_tied_embeddings", True))
    emb_params = (vocab * d) * (1 if tied else 2)
    sensory_params = max(1, n_sens) * (10 * d * d)
    shortcut_rank = int(_cfg_field(config, "shortcut_rank", 0) or 0)
    tract_params = (n_tracts * 2 * d * shortcut_rank) if shortcut_rank > 0 else (n_tracts * d * d)
    if bool(_cfg_field(config, "use_dynamic_mot", True)):
        tract_params += n_tracts * d
    core_params = (k * 9 * d * d) + tract_params
    motor_params = 8 * d * d
    engram_params = 0
    if bool(_cfg_field(config, "use_engram", False)):
        try:
            from src.v5_config import resolve_engram_layout
            engram_params = int(resolve_engram_layout(config)["total_params"])
        except Exception:
            engram_params = 0
    return int(emb_params + sensory_params + core_params + motor_params + engram_params)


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
    replicated_opt: Optional[bool] = None,
) -> MemoryBreakdown:
    """Convenience wrapper tailored for CerebroSpheroid V5 configurations."""
    # Determine bytes per token / element
    dt_str = str(dtype).lower()
    is_bf16 = "bfloat16" in dt_str or "bf16" in dt_str
    is_fp16 = (not is_bf16) and ("float16" in dt_str or "fp16" in dt_str)
    bytes_per_tok = 2 if (is_bf16 or is_fp16 or "16" in dt_str) else 4

    # Extract model structural hyperparameters
    num_shells = int(getattr(config, "num_shells", 12))
    surface_dim = int(getattr(config, "surface_dim", getattr(config, "hidden_dim", 768)))
    vocab = int(getattr(config, "vocab_size", 32000))
    use_coupling = bool(getattr(config, "use_sensory_core_coupling", True))
    num_sensory_layers = int(getattr(config, "num_sensory_layers", 4))

    # Calculate parameter bytes (split Engram packed table so it uses exact 14B/param AdamW sharded accounting)
    engram_param_bytes = 0
    if params:
        eg_arr = params.get("engram.table.weight")
        if eg_arr is not None:
            engram_param_bytes = int(eg_arr.size * eg_arr.itemsize)
        param_bytes = sum(
            int(p.size * p.itemsize) for k, p in params.items() if k != "engram.table.weight"
        )
    else:
        if bool(getattr(config, "use_engram", False)):
            try:
                from src.v5_config import resolve_engram_layout
                engram_param_bytes = int(resolve_engram_layout(config)["total_params"]) * bytes_per_tok
            except Exception:
                engram_param_bytes = 0
        total_est_bytes = estimate_v5_param_count(config) * bytes_per_tok
        param_bytes = max(0, total_est_bytes - engram_param_bytes)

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
        use_sensory_core_coupling=use_coupling,
        num_sensory_layers=num_sensory_layers,
        dtype_is_fp16=is_fp16,
        engram_param_bytes=engram_param_bytes,
        replicated_opt=replicated_opt,
    )
