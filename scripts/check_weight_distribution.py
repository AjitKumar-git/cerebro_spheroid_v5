#!/usr/bin/env python3
"""
Audit weight distributions, spectral capacity (stable rank & top-10% energy),
and axonal shell topology for CerebroSpheroid V5 checkpoints.

Usage:
    python3 scripts/check_weight_distribution.py checkpoints/v5_small_bioflo_latest.pt
    python3 scripts/check_weight_distribution.py  # checks default v5_small & v5_compact
"""

import argparse
import os
import sys
import numpy as np
import torch


WORKSPACE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def analyze_checkpoint(path: str) -> None:
    if not os.path.exists(path):
        print(f"Skipping missing checkpoint: {path}")
        return

    print("\n" + "=" * 80)
    print(f"WEIGHT DISTRIBUTION & SHELL TOPOLOGY: {path}")
    print("=" * 80)

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt.get("model_state", ckpt.get("model", ckpt))
    step = ckpt.get("step", "?")
    loss = ckpt.get("loss", "?")
    eval_loss = ckpt.get("eval_loss", "?")
    print(f"Step: {step:,}" if isinstance(step, int) else f"Step: {step}", end="")
    print(f" | train_loss={loss} | eval_loss={eval_loss}")

    # 1. Component-level weight distribution
    groups = {"sensory": [], "core": [], "motor": [], "other": []}
    for k, v in state.items():
        t = v if isinstance(v, torch.Tensor) else torch.as_tensor(v)
        if not t.is_floating_point():
            continue
        if k.startswith("sensory"):
            groups["sensory"].append(t)
        elif k.startswith("core"):
            groups["core"].append(t)
        elif k.startswith("motor"):
            groups["motor"].append(t)
        else:
            groups["other"].append(t)

    print("\n--- Component Weight Distributions ---")
    for gname, tensors in groups.items():
        if not tensors:
            continue
        flat = torch.cat([t.float().reshape(-1) for t in tensors])
        print(
            f"  {gname:8s}: {flat.numel():11,d} params | "
            f"mean={flat.mean().item():+.5f} | std={flat.std().item():.5f} | "
            f"abs_max={flat.abs().max().item():.4f} | "
            f"|w|<1e-4: {(flat.abs() < 1e-4).float().mean().item() * 100.0:5.2f}% | "
            f"L2={flat.norm().item():.2f}"
        )

    # 2. Per-shell spectral capacity (stable rank & top-10% energy vs random-init)
    w_down = state.get("core.intra_swiglu.w_down")
    if w_down is not None:
        wd = w_down.float()
        K, m, n = wd.shape
        rng = torch.Generator().manual_seed(42)
        s_rand = torch.linalg.svdvals(torch.randn(m, n, generator=rng))
        sr_rand = float((s_rand ** 2).sum() / (s_rand[0] ** 2))
        k10 = max(1, n // 10)
        e10_rand = float((s_rand[:k10] ** 2).sum() / (s_rand ** 2).sum()) * 100.0

        print(f"\n--- Per-Shell Spectral Capacity (K={K}, shape=({m}, {n})) ---")
        print(f"  Random-init baseline: stable_rank={sr_rand:.1f}/{n} | top-10% energy={e10_rand:.1f}%")
        sample = set([0, 1, 2, K // 4, K // 2, (3 * K) // 4, K - 1])
        used_list = []
        for i in range(K):
            s = torch.linalg.svdvals(wd[i])
            sr = float((s ** 2).sum() / (s[0] ** 2))
            e10 = float((s[:k10] ** 2).sum() / (s ** 2).sum()) * 100.0
            used_pct = max(0.0, min(100.0, (e10 - e10_rand) / (100.0 - e10_rand) * 100.0))
            used_list.append(used_pct)
            if i in sample:
                print(
                    f"  Shell {i:2d}: stable_rank={sr:5.1f}/{n} | "
                    f"top-10% energy={e10:5.1f}% | used={used_pct:5.1f}% | free={100.0 - used_pct:5.1f}%"
                )
        avg_used = sum(used_list) / len(used_list)
        print(f"  OVERALL ({K} shells): avg_used={avg_used:.1f}% | avg_free={100.0 - avg_used:.1f}%")

    # 3. Axonal shortcut topology
    src = state.get("core.src_indices")
    dst = state.get("core.dst_indices")
    sc_w = state.get("core.shortcut_weight")
    if src is not None and dst is not None:
        src_np = src.cpu().numpy().astype(int)
        dst_np = dst.cpu().numpy().astype(int)
        K = w_down.shape[0] if w_down is not None else int(max(src_np.max(), dst_np.max()) + 1)
        hops = np.abs(src_np - dst_np)
        in_deg = np.bincount(dst_np, minlength=K)
        out_deg = np.bincount(src_np, minlength=K)
        print(f"\n--- Axonal Shortcut Topology ({len(src_np)} tracts across {K} shells) ---")
        print(
            f"  Directionality: inward (src>dst)={int((src_np > dst_np).sum())}, "
            f"outward (src<dst)={int((src_np < dst_np).sum())}, self={int((src_np == dst_np).sum())}"
        )
        print(f"  Hop distance |src-dst|: min={hops.min()}, mean={hops.mean():.2f}, median={np.median(hops):.1f}, max={hops.max()}")
        print(f"  In-degree  per shell: min={in_deg.min()}, mean={in_deg.mean():.2f}, max={in_deg.max()} (hub: Shell {int(in_deg.argmax())})")
        print(f"  Out-degree per shell: min={out_deg.min()}, mean={out_deg.mean():.2f}, max={out_deg.max()} (hub: Shell {int(out_deg.argmax())})")
        if sc_w is not None:
            sc_f = sc_w.float()
            print(f"  Shortcut weights: shape={tuple(sc_f.shape)}, std={sc_f.std().item():.5f}, abs_max={sc_f.abs().max().item():.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Check weight distribution and shell topology of V5 checkpoints.")
    parser.add_argument("checkpoints", nargs="*", help="Checkpoint paths to inspect")
    args = parser.parse_args()

    targets = args.checkpoints or [
        os.path.join(WORKSPACE, "checkpoints", "v5_small_bioflo_latest.pt"),
        os.path.join(WORKSPACE, "checkpoints", "v5_compact_bioflo_latest.pt"),
    ]
    for path in targets:
        analyze_checkpoint(path)


if __name__ == "__main__":
    main()
