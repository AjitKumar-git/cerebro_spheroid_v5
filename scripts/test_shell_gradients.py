#!/usr/bin/env python3
"""Simple per-shell gradient diagnostic to detect bypassed, starved, or shortcut-dominated shells.

Works with zero tokenizer download on any CerebroSpheroid V5 preset (fresh init) or any saved
checkpoint (`.safetensors`, `.safetensors.zip`, `.pt`).

Examples:
    # Quick gradient check on outward-only v5_small (fresh init)
    python3 scripts/test_shell_gradients.py --preset v5_small

    # Side-by-side comparison: outward-only tracts vs legacy bidirectional tracts
    python3 scripts/test_shell_gradients.py --preset v5_small --compare-legacy

    # Check an actual trained checkpoint
    python3 scripts/test_shell_gradients.py --checkpoint checkpoints/v5_small_latest.safetensors

    # CI / pre-launch gate (exits non-zero if any shell is BYPASSED or NAN/INF)
    python3 scripts/test_shell_gradients.py --preset v5_small --fail-on-bypass
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import statistics
import sys
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def classify_shell_gradients(
    grad_norms: Sequence[float],
    *,
    weak_ratio: float = 0.15,
    bypass_ratio: float = 0.02,
    dominant_ratio: float = 6.0,
    zero_floor: float = 1e-12,
) -> Dict[str, Any]:
    """Classifies per-shell gradient norms to flag bypassed, starved, dominant, or non-finite shells.

    Pure-Python (zero JAX dependency) so unit tests and log analyzers can call it anywhere.
    """
    vals = [float(v) for v in grad_norms]
    k_shells = len(vals)
    if k_shells == 0:
        return {
            "num_shells": 0,
            "statuses": [],
            "rel_to_median": [],
            "min_norm": 0.0,
            "max_norm": 0.0,
            "median_norm": 0.0,
            "max_min_ratio": float("inf"),
            "mid_to_edge_ratio": 0.0,
            "bypassed_shells": [],
            "weak_shells": [],
            "dominant_shells": [],
            "non_finite_shells": [],
            "verdict": "FAIL",
        }

    non_finite_shells = [i for i, v in enumerate(vals) if not math.isfinite(v)]
    finite_pos = [v for v in vals if math.isfinite(v) and v > zero_floor]
    finite_all = [v for v in vals if math.isfinite(v)]

    median_norm = float(statistics.median(finite_pos)) if finite_pos else 0.0
    min_norm = min(finite_all) if finite_all else float("nan")
    max_norm = max(finite_all) if finite_all else float("nan")
    max_min_ratio = (
        (max_norm / min_norm)
        if (math.isfinite(min_norm) and math.isfinite(max_norm) and min_norm > zero_floor)
        else float("inf")
    )

    # Interior ("middle") shells vs edge shells (inner core + outer mantle quarters)
    q = max(1, k_shells // 4)
    if k_shells >= 4:
        mid_vals = [vals[i] for i in range(q, k_shells - q) if math.isfinite(vals[i])]
        edge_vals = [vals[i] for i in list(range(0, q)) + list(range(k_shells - q, k_shells)) if math.isfinite(vals[i])]
    else:
        mid_vals = list(finite_all)
        edge_vals = list(finite_all)
    mid_mean = (sum(mid_vals) / len(mid_vals)) if mid_vals else 0.0
    edge_mean = (sum(edge_vals) / len(edge_vals)) if edge_vals else 0.0
    edge_median = float(statistics.median(edge_vals)) if edge_vals else 0.0
    mid_to_edge_ratio = (mid_mean / edge_mean) if edge_mean > zero_floor else 0.0
    # Guard against >50% middle-shell bypass collapsing median_norm while staying immune to single dominant outliers
    ref_norm = max(median_norm, edge_median) if (k_shells >= 4 and edge_median > zero_floor) else median_norm

    statuses: List[str] = []
    rel_to_median: List[float] = []
    bypassed_shells: List[int] = []
    weak_shells: List[int] = []
    dominant_shells: List[int] = []

    for idx, v in enumerate(vals):
        if not math.isfinite(v):
            statuses.append("NAN/INF")
            rel_to_median.append(float("nan"))
            continue
        rel = (v / ref_norm) if ref_norm > zero_floor else 0.0
        rel_to_median.append(rel)
        if v <= zero_floor or ref_norm <= zero_floor or rel < bypass_ratio:
            statuses.append("BYPASSED")
            bypassed_shells.append(idx)
        elif rel < weak_ratio:
            statuses.append("WEAK")
            weak_shells.append(idx)
        elif rel > dominant_ratio:
            statuses.append("DOMINANT")
            dominant_shells.append(idx)
        else:
            statuses.append("OK")

    if non_finite_shells or bypassed_shells:
        verdict = "FAIL"
    elif weak_shells or dominant_shells or (k_shells >= 4 and mid_to_edge_ratio < 0.20):
        verdict = "WARN"
    else:
        verdict = "PASS"

    return {
        "num_shells": k_shells,
        "statuses": statuses,
        "rel_to_median": rel_to_median,
        "min_norm": min_norm,
        "max_norm": max_norm,
        "median_norm": median_norm,
        "max_min_ratio": max_min_ratio,
        "mid_to_edge_ratio": mid_to_edge_ratio,
        "bypassed_shells": bypassed_shells,
        "weak_shells": weak_shells,
        "dominant_shells": dominant_shells,
        "non_finite_shells": non_finite_shells,
        "verdict": verdict,
    }


def _slice_l2_norms(arr: Any) -> List[float]:
    import jax.numpy as jnp

    f32 = arr.astype(jnp.float32)
    axes = tuple(range(1, f32.ndim))
    norms = jnp.sqrt(jnp.sum(jnp.square(f32), axis=axes))
    return [float(x) for x in norms]


def run_shell_gradient_test(
    *,
    preset: str = "v5_small",
    checkpoint: Optional[str] = None,
    config_override: Optional[Any] = None,
    outward_only: Optional[bool] = None,
    thinking_cycles: Optional[int] = None,
    batch_size: int = 2,
    prompt_len: int = 16,
    seq_len: int = 32,
    dtype_name: str = "float32",
    seed: int = 42,
    weak_ratio: float = 0.15,
    bypass_ratio: float = 0.02,
    dominant_ratio: float = 6.0,
) -> Dict[str, Any]:
    """Runs a real JAX forward+backward pass via training_rollout and audits every shell's gradients."""
    import jax
    import jax.numpy as jnp
    from src.v5_config import ModelConfigV5, PRESETS_V5
    from src.jax.v5_model import init_params_v5, training_rollout

    target_dtype = jnp.bfloat16 if dtype_name == "bfloat16" else jnp.float32

    if config_override is not None:
        cfg = config_override
        params, buffers = init_params_v5(jax.random.PRNGKey(seed), cfg)
        if target_dtype != jnp.float32:
            params = jax.tree_util.tree_map(
                lambda x: x.astype(target_dtype) if jnp.issubdtype(x.dtype, jnp.floating) else x,
                params,
            )
        source_label = f"custom(K={cfg.num_shells},D={cfg.surface_dim})"
    elif checkpoint is not None:
        from src.jax.checkpoint import load_jax_checkpoint

        params, buffers, cfg, meta = load_jax_checkpoint(
            checkpoint, config=None, target_dtype=target_dtype, seed=seed, default_preset=preset
        )
        source_label = f"{os.path.basename(checkpoint)} (step={meta.get('step', '?')})"
    else:
        if preset not in PRESETS_V5:
            raise ValueError(f"Unknown preset '{preset}'. Available: {sorted(PRESETS_V5.keys())}")
        cfg = ModelConfigV5(**PRESETS_V5[preset])
        if outward_only is not None:
            cfg = dataclasses.replace(cfg, use_outward_only_tracts=bool(outward_only))
        if thinking_cycles is not None:
            cfg = dataclasses.replace(cfg, thinking_cycles=int(thinking_cycles))
        params, buffers = init_params_v5(jax.random.PRNGKey(seed), cfg)
        if target_dtype != jnp.float32:
            params = jax.tree_util.tree_map(
                lambda x: x.astype(target_dtype) if jnp.issubdtype(x.dtype, jnp.floating) else x,
                params,
            )
        source_label = f"fresh-init({preset})"

    if checkpoint is not None:
        if outward_only is not None:
            cfg = dataclasses.replace(cfg, use_outward_only_tracts=bool(outward_only))
        if thinking_cycles is not None:
            cfg = dataclasses.replace(cfg, thinking_cycles=int(thinking_cycles))

    key = jax.random.PRNGKey(seed + 1337)
    k_q, k_t = jax.random.split(key)
    v_hi = max(8, int(cfg.vocab_size) - 1)
    q_batch = jax.random.randint(k_q, (batch_size, prompt_len), minval=2, maxval=v_hi, dtype=jnp.int32)
    t_batch = jax.random.randint(k_t, (batch_size, seq_len), minval=2, maxval=v_hi, dtype=jnp.int32)

    # Zero auxiliary losses so we measure pure next-token cross-entropy gradient flow into every shell
    eval_cfg = dataclasses.replace(
        cfg,
        use_selective_loss=False,
        z_loss_weight=0.0,
        shortcut_dropout_rate=0.0,
        shell_balance_loss_weight=0.0,
        mot_balance_loss_weight=0.0,
        shortcut_fast_exit_loss_weight=0.0,
    )

    def _loss_fn(p_in):
        return training_rollout(
            p_in,
            q_batch,
            target_len=seq_len,
            buffers=buffers,
            config=eval_cfg,
            targets=t_batch,
            pad_id=0,
            pure_teacher_forcing=True,
            repetition_penalty=1.0,
        )

    loss_val, grads = jax.jit(jax.value_and_grad(_loss_fn))(params)
    loss_f = float(loss_val)

    g_down = _slice_l2_norms(grads["core.intra_swiglu.w_down"])
    g_gate = _slice_l2_norms(grads["core.intra_swiglu.w_gate"])
    g_norm = _slice_l2_norms(grads["core.intra_norms.weight"])
    g_phi = (
        _slice_l2_norms(grads["core.sync_inward_phi.w_down"])
        if "core.sync_inward_phi.w_down" in grads
        else [float("nan")] * max(0, int(cfg.num_shells) - 1)
    )

    tract_grad_norm = (
        float(jnp.linalg.norm(grads["core.shortcut_down"].astype(jnp.float32)))
        if "core.shortcut_down" in grads
        else 0.0
    )

    summary = classify_shell_gradients(
        g_down,
        weak_ratio=weak_ratio,
        bypass_ratio=bypass_ratio,
        dominant_ratio=dominant_ratio,
    )
    gate_summary = classify_shell_gradients(
        g_gate,
        weak_ratio=weak_ratio,
        bypass_ratio=bypass_ratio,
        dominant_ratio=dominant_ratio,
    )

    per_shell = []
    for k in range(int(cfg.num_shells)):
        per_shell.append(
            {
                "shell": k,
                "grad_w_down": g_down[k],
                "grad_w_gate": g_gate[k],
                "grad_norm": g_norm[k],
                "grad_inward_phi": g_phi[k] if k < len(g_phi) else None,
                "rel_to_median": summary["rel_to_median"][k],
                "status": summary["statuses"][k],
            }
        )

    return {
        "source": source_label,
        "preset": preset,
        "num_shells": int(cfg.num_shells),
        "surface_dim": int(cfg.surface_dim),
        "thinking_cycles": int(cfg.thinking_cycles),
        "use_outward_only_tracts": bool(getattr(cfg, "use_outward_only_tracts", False)),
        "num_shortcut_tracts": int(cfg.num_shortcut_tracts),
        "loss": loss_f,
        "tract_grad_norm": tract_grad_norm,
        "summary": summary,
        "gate_summary": gate_summary,
        "per_shell": per_shell,
    }


def print_report(result: Dict[str, Any]) -> None:
    s = result["summary"]
    k_shells = result["num_shells"]
    print("\n" + "=" * 96)
    print(
        f"SHELL GRADIENT BYPASS TEST | {result['source']} | K={k_shells}, D={result['surface_dim']}, "
        f"cycles={result['thinking_cycles']}, outward_only={result['use_outward_only_tracts']}"
    )
    print(
        f"Loss: {result['loss']:.4f} | Axonal Tract ||grad||: {result['tract_grad_norm']:.4e} | "
        f"Verdict: {s['verdict']}"
    )
    print("=" * 96)
    print(
        f"{'Shell':<6} | {'||grad w_down||':<15} | {'||grad w_gate||':<15} | "
        f"{'||grad norm||':<13} | {'||grad phi||':<13} | {'Rel/Med':<8} | {'Status'}"
    )
    print("-" * 96)
    for row in result["per_shell"]:
        k = row["shell"]
        phi_str = f"{row['grad_inward_phi']:<13.4e}" if row["grad_inward_phi"] is not None else f"{'— (mantle)':<13}"
        rel_str = f"{row['rel_to_median']:.2f}x" if math.isfinite(row["rel_to_median"]) else "NaN"
        tag = " [CORE]" if k == 0 else (" [MANTLE]" if k == k_shells - 1 else "")
        print(
            f"S{k:<5} | {row['grad_w_down']:<15.4e} | {row['grad_w_gate']:<15.4e} | "
            f"{row['grad_norm']:<13.4e} | {phi_str} | {rel_str:<8} | {row['status']}{tag}"
        )
    print("-" * 96)
    print(
        f"Summary: min={s['min_norm']:.4e} | median={s['median_norm']:.4e} | max={s['max_norm']:.4e} | "
        f"max/min={s['max_min_ratio']:.2f}x | mid/edge={s['mid_to_edge_ratio']:.2f}x"
    )
    if s["non_finite_shells"]:
        print(f"  NON-FINITE shells : {s['non_finite_shells']}")
    if s["bypassed_shells"]:
        print(f"  BYPASSED shells   : {s['bypassed_shells']}")
    if s["weak_shells"]:
        print(f"  WEAK shells       : {s['weak_shells']}")
    if s["dominant_shells"]:
        print(f"  DOMINANT shells   : {s['dominant_shells']}")
    if not (s["non_finite_shells"] or s["bypassed_shells"] or s["weak_shells"] or s["dominant_shells"]):
        print("  All shells are receiving healthy, non-bypassed gradients.")
    print("=" * 96)


def main() -> int:
    parser = argparse.ArgumentParser(description="Simple per-shell gradient bypass test for CerebroSpheroid V5")
    parser.add_argument("--preset", type=str, default="v5_small", help="Model preset (default: v5_small)")
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional checkpoint path (.safetensors/.zip/.pt)")
    parser.add_argument("--outward-only", dest="outward_only", action=argparse.BooleanOptionalAction, default=None, help="Override use_outward_only_tracts")
    parser.add_argument("--compare-legacy", action="store_true", help="Run side-by-side outward-only=True vs outward-only=False")
    parser.add_argument("--thinking-cycles", type=int, default=None, help="Override thinking_cycles")
    parser.add_argument("--batch-size", type=int, default=2, help="Synthetic batch size (default: 2)")
    parser.add_argument("--prompt-len", type=int, default=16, help="Synthetic prompt length (default: 16)")
    parser.add_argument("--seq-len", type=int, default=32, help="Synthetic target length (default: 32)")
    parser.add_argument("--dtype", type=str, choices=("float32", "bfloat16"), default="float32", help="Compute dtype (default: float32)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--weak-ratio", type=float, default=0.15, help="Threshold below median to flag WEAK (default: 0.15)")
    parser.add_argument("--bypass-ratio", type=float, default=0.02, help="Threshold below median to flag BYPASSED (default: 0.02)")
    parser.add_argument("--dominant-ratio", type=float, default=6.0, help="Threshold above median to flag DOMINANT (default: 6.0)")
    parser.add_argument("--fail-on-bypass", action="store_true", help="Exit with code 1 if any shell is BYPASSED or NAN/INF")
    parser.add_argument("--json-out", type=str, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    common_kwargs = dict(
        preset=args.preset,
        checkpoint=args.checkpoint,
        thinking_cycles=args.thinking_cycles,
        batch_size=args.batch_size,
        prompt_len=args.prompt_len,
        seq_len=args.seq_len,
        dtype_name=args.dtype,
        seed=args.seed,
        weak_ratio=args.weak_ratio,
        bypass_ratio=args.bypass_ratio,
        dominant_ratio=args.dominant_ratio,
    )

    if args.compare_legacy:
        res_out = run_shell_gradient_test(outward_only=True, **common_kwargs)
        res_leg = run_shell_gradient_test(outward_only=False, **common_kwargs)
        print_report(res_out)
        print_report(res_leg)
        s_o, s_l = res_out["summary"], res_leg["summary"]
        print("\nCOMPARISON (outward_only=True vs legacy bidirectional=False):")
        print(f"  max/min ratio  : {s_o['max_min_ratio']:.2f}x  vs  {s_l['max_min_ratio']:.2f}x")
        print(f"  mid/edge ratio : {s_o['mid_to_edge_ratio']:.2f}x  vs  {s_l['mid_to_edge_ratio']:.2f}x")
        print(f"  verdict        : {s_o['verdict']}  vs  {s_l['verdict']}")
        payload: Any = {"outward_only": res_out, "legacy": res_leg}
        failed = (s_o["verdict"] == "FAIL")
    else:
        res = run_shell_gradient_test(outward_only=args.outward_only, **common_kwargs)
        print_report(res)
        payload = res
        failed = (res["summary"]["verdict"] == "FAIL")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        print(f"Saved JSON report to {args.json_out}")

    return 1 if (args.fail_on_bypass and failed) else 0


if __name__ == "__main__":
    raise SystemExit(main())
