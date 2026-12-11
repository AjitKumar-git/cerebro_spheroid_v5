#!/usr/bin/env python3
"""
CerebroSpheroid V5: Modular Engram Cartridge Manager CLI
=========================================================

Train ONE 246M `compact` Engram table (e.g. on `v5_micro`), export it once as a
portable ~493 MB BF16 `.safetensors` cartridge, and plug it into EVERY model in
the V5 lineup (`v5_micro`, `v5_small`, `v5_compact`, `v5_base`, `v5_large`):

  1. Export reusable cartridge from a trained checkpoint:
       python scripts/engram_cartridge.py export \
         --from-ckpt checkpoints/v5_micro_engram_t4/v5_micro_latest.safetensors \
         --out checkpoints/engram_compact_246m.safetensors

  2. Inspect a cartridge's preset, prime layout, and source metadata:
       python scripts/engram_cartridge.py inspect checkpoints/engram_compact_246m.safetensors

  3. Plug the shared cartridge into ANY V5 model (zero re-training of the 246M table):
       python scripts/engram_cartridge.py attach \
         --preset v5_small \
         --cartridge checkpoints/engram_compact_246m.safetensors \
         --base-ckpt v5_small_latest \
         --freeze-table \
         --adapter-warmup-steps 500
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Optional

WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, WORKSPACE_ROOT)


def attach_and_train(
    preset: str,
    cartridge: str,
    base_ckpt: Optional[str] = None,
    freeze_table: bool = True,
    adapter_warmup_steps: int = 500,
    target_tokens: int = 10_000_000_000,
    lr: float = 6e-4,
    min_lr: float = 5e-5,
    sync_model: Optional[str] = None,
    checkpoint_dir: Optional[str] = None,
    cloud_sync: bool = True,
    max_hours: Optional[float] = None,
    **extra_kwargs: Any,
):
    """Attaches a shared Engram cartridge to any V5 lineup model and runs adapter alignment + continuation."""
    from training.train_v5_tpu_jax import run_training

    eff_sync = sync_model or f"{preset}_engram_modular"
    base_work_dir = "/kaggle/working/checkpoints" if os.path.exists("/kaggle/working") else (
        "/content/checkpoints" if os.path.exists("/content") else os.path.join(WORKSPACE_ROOT, "checkpoints")
    )
    eff_dir = checkpoint_dir or os.path.join(base_work_dir, eff_sync)
    os.makedirs(eff_dir, exist_ok=True)

    train_kwargs = dict(
        preset=preset,
        engram_cartridge=cartridge,
        freeze_engram_table=bool(freeze_table),
        engram_always_project=True,
        engram_freeze_backbone_steps=max(0, int(adapter_warmup_steps)),
        init_from_checkpoint=base_ckpt,
        reset_step_counter=bool(base_ckpt),
        sync_model=eff_sync,
        checkpoint_dir=eff_dir,
        scratch_dir=eff_dir,
        multi_tpu="auto",
        opt_memory_mode="compact",
        auto_tune=True,
        lr=lr,
        min_lr=min_lr,
        warmup_steps=200,
        lr_schedule="cosine",
        target_tokens=target_tokens,
        dataset_source="pretrain",
        smart_mixture=True,
        cloud_sync=cloud_sync,
        cloud_weights_only=True,
        max_hours=max_hours,
    )
    train_kwargs.update(extra_kwargs)
    return run_training(**train_kwargs)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Manage portable cross-lineup CerebroSpheroid V5 Engram memory cartridges."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_exp = sub.add_parser("export", help="Extract engram.table.weight from a checkpoint into a portable .safetensors cartridge")
    p_exp.add_argument("--from-ckpt", "--from_ckpt", dest="from_ckpt", required=True, help="Source V5 checkpoint (.safetensors, .safetensors.zip, or .pt)")
    p_exp.add_argument("--out", required=True, help="Output cartridge path (e.g., engram_compact_246m.safetensors)")
    p_exp.add_argument("--source-model", "--source_model", dest="source_model", default=None, help="Optional label for source model")
    p_exp.add_argument("--fp32", action="store_true", default=False, help="Keep FP32 instead of compact BF16")

    p_ins = sub.add_parser("inspect", help="Inspect a portable Engram cartridge or V5 Engram checkpoint")
    p_ins.add_argument("path", help="Path to .safetensors cartridge or V5 checkpoint")

    p_att = sub.add_parser("attach", help="Plug a shared Engram cartridge into ANY V5 model preset and train its lightweight adapter + backbone")
    p_att.add_argument("--preset", required=True, choices=["v5_micro", "v5_small", "v5_compact", "v5_base", "v5_large"], help="Host V5 lineup model")
    p_att.add_argument("--cartridge", required=True, help="Path to shared Engram cartridge (.safetensors) or trained V5 Engram checkpoint")
    p_att.add_argument("--base-ckpt", "--base_ckpt", dest="base_ckpt", default=None, help="Optional pretrained host checkpoint to upgrade")
    p_att.add_argument("--freeze-table", "--freeze_table", dest="freeze_table", action="store_true", default=True, help="Keep shared Engram table immutable (default: True)")
    p_att.add_argument("--unfreeze-table", "--unfreeze_table", dest="freeze_table", action="store_false", help="Warm-start from cartridge and continue updating table weights")
    p_att.add_argument("--adapter-warmup-steps", "--adapter_warmup_steps", dest="adapter_warmup_steps", type=int, default=500, help="Phase-1 steps training ONLY the lightweight [surface_dim, 1024] adapter before unfreezing backbone (default: 500)")
    p_att.add_argument("--target-tokens", "--target_tokens", dest="target_tokens", type=int, default=10_000_000_000)
    p_att.add_argument("--lr", type=float, default=6e-4)
    p_att.add_argument("--min-lr", "--min_lr", dest="min_lr", type=float, default=5e-5)
    p_att.add_argument("--sync-model", "--sync_model", dest="sync_model", default=None)
    p_att.add_argument("--checkpoint-dir", "--checkpoint_dir", dest="checkpoint_dir", default=None)
    p_att.add_argument("--no-cloud-sync", "--no_cloud_sync", dest="cloud_sync", action="store_false", default=True)
    p_att.add_argument("--max-hours", "--max_hours", dest="max_hours", type=float, default=None)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "export":
        from src.jax.engram_cartridge import export_engram_cartridge
        extra_meta = {"source_model": args.source_model} if args.source_model else None
        info = export_engram_cartridge(args.from_ckpt, args.out, meta=extra_meta, force_bf16=not args.fp32)
        print(json.dumps(info, indent=2))
        return info

    if args.command == "inspect":
        from src.jax.engram_cartridge import inspect_engram_cartridge
        info = inspect_engram_cartridge(args.path)
        print(json.dumps(info, indent=2))
        return info

    if args.command == "attach":
        return attach_and_train(
            preset=args.preset,
            cartridge=args.cartridge,
            base_ckpt=args.base_ckpt,
            freeze_table=args.freeze_table,
            adapter_warmup_steps=args.adapter_warmup_steps,
            target_tokens=args.target_tokens,
            lr=args.lr,
            min_lr=args.min_lr,
            sync_model=args.sync_model,
            checkpoint_dir=args.checkpoint_dir,
            cloud_sync=args.cloud_sync,
            max_hours=args.max_hours,
        )


if __name__ == "__main__":
    main()
