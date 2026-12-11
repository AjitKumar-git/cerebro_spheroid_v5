"""
Multi-Objective Pareto Scoring Engine.
=====================================

Evaluates benchmarked configurations against target training criteria:
- tokens/sec (throughput maximization)
- steps/s (parameter update frequency)
- loss reduction/sec (rate of convergence per second, dLoss/dt)
- balanced (Pareto efficiency)
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional
from .objectives import TuneObjective


def calculate_loss_reduction_velocity(
    initial_loss: Optional[float],
    final_loss: Optional[float],
    num_steps: int,
    steps_per_sec: float,
    batch_size: int = 32,
    tok_per_sec: float = 0.0,
    global_batch_size: Optional[int] = None,
) -> float:
    """
    Computes empirical and estimated rate of loss descent per wall-clock second:
        dLoss/dt = (delta_loss / step) * (steps / second)

    When loss delta is observed during micro-benchmarking steps, uses the measured
    velocity. If loss change is unmeasurable (e.g. synthetic data with 0 lr or frozen weights),
    falls back to the theoretical scaling law of loss descent velocity with critical batch size.
    """
    if steps_per_sec <= 0.0:
        return 0.0

    measured_velocity = 0.0
    if initial_loss is not None and final_loss is not None:
        delta_loss = max(0.0, float(initial_loss) - float(final_loss))
        effective_steps = max(1, num_steps - 1) if num_steps > 1 else 1
        delta_per_step = delta_loss / effective_steps
        measured_velocity = delta_per_step * steps_per_sec

    if measured_velocity > 1e-6:
        return measured_velocity

    # Theoretical convergence velocity under noise-scale law:
    # Convergence rate per second is proportional to tok_per_sec / (1 + B / B_crit)
    # where B_crit is the critical batch size (typical ~128 to 256 for small/medium models)
    b_crit = 128.0
    eff_bs = (
        int(global_batch_size)
        if (global_batch_size is not None and int(global_batch_size) > 0)
        else max(1, int(batch_size or 32))
    )
    efficiency_factor = 1.0 / (1.0 + (eff_bs / b_crit))
    theoretical_velocity = (tok_per_sec * 1e-4) * efficiency_factor * (steps_per_sec ** 0.25)
    return max(0.0, theoretical_velocity)


def score_benchmark_result(
    res: Dict[str, Any],
    tune_objective: str = "balanced",
    greedy: bool = True,
    target_global_batch: Optional[int] = None,
    dp_size: Optional[int] = None,
) -> float:
    """
    Scores a passing benchmark result based on the requested optimization objective.
    When `target_global_batch` (or `res["effective_batch_size"]`) is provided, converts
    micro-step rate (`steps_per_sec`) into true global optimizer update rate via
    `grad_accum = max(1, target_global_batch // (batch_size * dp_size))`, penalizing
    excessive gradient-accumulation overhead and oversized micro-batches.
    When `greedy=True`, applies a hardware saturation bonus for safely utilizing
    65% to 92% of accelerator HBM/VRAM and prioritizing remat=False when memory permits.
    """
    tok_s = max(0.0, float(res.get("tok_per_sec", 0.0)))
    steps_s = max(0.0, float(res.get("steps_per_sec", 0.0)))
    if steps_s <= 0.0 and res.get("step_ms"):
        steps_s = 1000.0 / max(float(res["step_ms"]), 1e-6)

    if tok_s <= 0.0 or steps_s <= 0.0:
        return 0.0

    raw_eff_bs = target_global_batch if target_global_batch is not None else res.get("effective_batch_size")
    target_eff_bs = int(raw_eff_bs) if (raw_eff_bs is not None and int(raw_eff_bs) > 0) else None
    raw_dp = dp_size if dp_size is not None else res.get("dp_size")
    eff_dp = max(1, int(raw_dp)) if (raw_dp is not None and int(raw_dp) > 0) else 1
    micro_bs = max(1, int(res.get("batch_size", 32) or 32))
    global_micro_bs = max(1, micro_bs * eff_dp)

    if target_eff_bs is not None:
        if target_global_batch is None and dp_size is None and res.get("grad_accum") is not None:
            grad_accum = max(1, int(res["grad_accum"]))
        else:
            grad_accum = max(1, target_eff_bs // global_micro_bs)
        eff_steps_s = steps_s / float(grad_accum)
        oversize_mult = (float(target_eff_bs) / float(global_micro_bs)) if global_micro_bs > target_eff_bs else 1.0
        # Penalize excessive gradient-accumulation micro-steps (carry/dispatch/collective overhead)
        accum_mult = 1.0 / (1.0 + 0.005 * max(0, grad_accum - 1))
        achieved_global_bs = global_micro_bs * grad_accum
    else:
        grad_accum = 1
        eff_steps_s = steps_s
        oversize_mult = 1.0
        accum_mult = 1.0
        achieved_global_bs = global_micro_bs

    obj = TuneObjective.from_str(tune_objective)

    if obj == TuneObjective.TOKENS_PER_SEC:
        base_score = tok_s * oversize_mult
    elif obj == TuneObjective.STEPS_PER_SEC:
        base_score = (tok_s ** 0.25) * eff_steps_s * oversize_mult
    elif obj == TuneObjective.LOSS_REDUCTION_PER_SEC:
        init_loss = res.get("initial_loss")
        fin_loss = res.get("final_loss")
        if res.get("num_steps") is not None:
            num_steps = int(res["num_steps"])
        elif res.get("benchmark_steps") is not None:
            num_steps = int(res["benchmark_steps"]) + 1
        else:
            num_steps = 4
        base_score = calculate_loss_reduction_velocity(
            initial_loss=init_loss,
            final_loss=fin_loss,
            num_steps=num_steps,
            steps_per_sec=eff_steps_s,
            batch_size=micro_bs,
            tok_per_sec=tok_s,
            global_batch_size=achieved_global_bs,
        ) * oversize_mult
    else:
        # "balanced": Pareto efficiency balancing token throughput and global optimizer updates/sec
        base_score = tok_s * (eff_steps_s ** 0.25) * oversize_mult

    if not greedy:
        return base_score * accum_mult

    # Greedy accelerator saturation bonus:
    # 1. Incentivize utilizing 65% to 92% of hardware capacity
    mem_pct = float(res.get("memory_utilization_pct", res.get("vram_utilization_pct", 0.0)))
    sat_mult = 1.0
    if 65.0 <= mem_pct <= 92.0:
        sat_mult += 0.08 * ((mem_pct - 65.0) / 27.0)
    elif mem_pct > 95.0:
        sat_mult *= 0.85  # Penalize precarious boundary allocations exceeding 95%

    # 2. Prefer remat=False when memory permits (avoids ~30% forward recomputation overhead)
    remat_bonus = 1.05 if not res.get("remat", False) else 1.0

    return base_score * sat_mult * remat_bonus * accum_mult

# Backward-compatible alias
_score_benchmark_result = score_benchmark_result
