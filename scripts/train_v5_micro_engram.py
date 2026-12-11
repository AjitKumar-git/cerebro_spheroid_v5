#!/usr/bin/env python3
"""
CerebroSpheroid V5 Micro -> Engram Intelligence Upgrade Trainer
===============================================================

Grafts a fused strict-prime Engram N-gram conditional memory table onto your
fully trained 10B-token `v5_micro` (~41M dense / ~38M active) checkpoint so it
can absorb tens of billions of additional factual/lexical tokens without
forgetting its existing 10B-token knowledge, freeing its 8 concentric shells
for deeper reasoning, math, and code.

Two-Phase Intelligence-Preserving Graft Schedule:
  Phase 1 — Engram Absorption Warmup (default: Steps 0..1,500):
    Freezes all 41M pretrained `v5_micro` weights bit-for-bit (`param_masks`)
    while training ONLY `engram.table.weight`, `engram.proj.weight` (1024->384),
    `engram.norm.weight`, and `engram.gate` (initialized to -4.0 -> sigmoid 0.018).
    This aligns the new sparse memory directly into `v5_micro`'s converged
    384-d representation space with zero catastrophic forgetting.

  Phase 2 — Joint Co-Adaptation & Knowledge Expansion (Steps 1,500+):
    Smoothly unfreezes the full model (100-step LR ramp) with a gentle
    continuation learning rate (`lr=6e-4` -> `min_lr=5e-5`) so the dense
    concentric shells offload static lexical/factual recall into the Engram
    table and reallocate dense capacity toward reasoning and generalization.

Hardware Auto-Sizing (`--engram auto`):
  - 8x TPU v5e-8 (>=4 TPUs) : `balanced` (~1.50B sparse params, ~2.44 GiB/chip, BF16)
  - 2x Tesla T4 / 1-2 GPUs  : `t4` / `compact` (~246.4M sparse params, ~1.61 GiB/GPU, FP16)
  - Single 16GB TPU/GPU     : `t4` / `compact` (~246.4M sparse params, ~3.22 GiB total)

Usage (CLI):
  python scripts/train_v5_micro_engram.py
  python scripts/train_v5_micro_engram.py --engram balanced --target-tokens 20000000000
  python scripts/train_v5_micro_engram.py --engram t4 --base-ckpt /path/to/v5_micro_best.pt

Usage (Kaggle / Colab Notebook):
  from scripts.train_v5_micro_engram import run_v5_micro_engram
  run_v5_micro_engram()
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Dict, Optional

WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, WORKSPACE_ROOT)


def detect_hardware_profile() -> Dict[str, Any]:
    """Detects active JAX accelerator topology and recommends optimal Engram + precision settings."""
    try:
        import jax
        devices = jax.devices()
        backend = jax.default_backend().lower()
    except Exception:
        devices = []
        backend = "cpu"

    num_devices = max(1, len(devices))
    dev_kind = devices[0].device_kind.lower() if devices else "cpu"
    is_tpu = "tpu" in backend or "tpu" in dev_kind
    is_gpu = backend in ("gpu", "cuda", "rocm") or any(g in dev_kind for g in ("tesla", "t4", "p100", "v100", "a100", "l4", "h100", "rtx"))

    if is_tpu and num_devices >= 4:
        return {
            "backend": backend.upper(),
            "num_devices": num_devices,
            "device_kind": dev_kind,
            "engram_preset": "balanced",       # 1.50B sparse params (~2.44 GiB/chip on 8x TPU v5e-8)
            "dtype": "bf16",
            "effective_batch_size": 256,
            "save_optimizer_state": False,     # Protects Kaggle 20 GB disk from 21 GB FP32 AdamW table dump
            "cloud_sync_interval": 5000,
            "max_hours": 8.5,
        }
    if is_gpu and num_devices >= 2:
        return {
            "backend": backend.upper(),
            "num_devices": num_devices,
            "device_kind": dev_kind,
            "engram_preset": "t4",             # 246.4M sparse params (~1.61 GiB/GPU on 2x T4)
            "dtype": "fp16" if ("t4" in dev_kind or "v100" in dev_kind or "p100" in dev_kind) else "bf16",
            "effective_batch_size": 128,
            "save_optimizer_state": True,      # ~3.4 GB local opt state fits cleanly on Kaggle disk
            "cloud_sync_interval": 1000,
            "max_hours": 11.5,
        }
    return {
        "backend": backend.upper(),
        "num_devices": num_devices,
        "device_kind": dev_kind,
        "engram_preset": "t4",                 # 246.4M sparse params (~3.22 GiB on single 16 GB chip)
        "dtype": "bf16" if is_tpu else ("fp16" if is_gpu else "fp32"),
        "effective_batch_size": 64,
        "save_optimizer_state": True,
        "cloud_sync_interval": 1000,
        "max_hours": 8.5 if is_tpu else 11.5,
    }


def resolve_base_v5_micro_checkpoint(
    base_ckpt: Optional[str],
    checkpoint_dir: str,
    cloud_url: str,
    cloud_token: str,
    cloud_sync: bool = True,
) -> Optional[str]:
    """Locates local 10B-trained v5_micro foundation checkpoint or pulls it cleanly from bioflo.in."""
    if base_ckpt and os.path.exists(base_ckpt):
        return base_ckpt

    cache_path = os.path.join(os.path.dirname(os.path.abspath(checkpoint_dir)), "v5_micro_foundation_10B.pt")
    if os.path.exists(cache_path):
        return cache_path

    if not cloud_sync:
        return base_ckpt

    from src.cloud_sync import pull_checkpoint
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    print("🌐 [v5_micro Engram] Fetching trained 10B-token v5_micro foundation checkpoint from bioflo.in...")
    if pull_checkpoint(cache_path, target_type="best", model="v5_micro", url=cloud_url, token=cloud_token) and os.path.exists(cache_path):
        print(f"✓ Pulled v5_micro best checkpoint -> {cache_path}")
        return cache_path
    print("⚠️ [v5_micro Engram] 'best' slot unavailable; falling back to 'latest' slot for v5_micro...")
    if pull_checkpoint(cache_path, target_type="latest", model="v5_micro", url=cloud_url, token=cloud_token) and os.path.exists(cache_path):
        print(f"✓ Pulled v5_micro latest checkpoint -> {cache_path}")
        return cache_path
    return base_ckpt


def run_v5_micro_engram(
    engram: str = "t4",
    base_ckpt: Optional[str] = None,
    engram_cartridge: Optional[str] = None,
    freeze_engram_table: bool = False,
    export_cartridge: Optional[str] = "auto",
    target_tokens: int = 15_000_000_000,
    freeze_backbone_steps: int = 1500,
    lr: float = 6e-4,
    min_lr: float = 5e-5,
    engram_gate_init: float = -4.0,
    effective_batch_size: Optional[int] = None,
    dtype: Optional[str] = None,
    sync_model: Optional[str] = None,
    checkpoint_dir: Optional[str] = None,
    cloud_sync: bool = True,
    cloud_url: str = "https://bioflo.in/api/cerebro/sync.php",
    cloud_token: Optional[str] = None,
    max_hours: Optional[float] = None,
    save_optimizer_state: Optional[bool] = None,
    cloud_sync_interval: Optional[int] = None,
    dataset_source: str = "pretrain",
    **extra_kwargs: Any,
):
    """Launches the 2-phase Engram upgrade on top of your 10B-trained v5_micro checkpoint
    and exports a portable cross-lineup Engram cartridge (.safetensors) reusable across
    v5_micro, v5_small, v5_compact, v5_base, and v5_large."""
    from src.cloud_sync import get_sync_token
    from training.train_v5_tpu_jax import run_training

    hw = detect_hardware_profile()
    eff_engram = hw["engram_preset"] if str(engram).strip().lower() == "auto" else str(engram).strip().lower()
    eff_dtype = dtype or hw["dtype"]
    eff_bs = int(effective_batch_size or hw["effective_batch_size"])
    eff_save_opt = hw["save_optimizer_state"] if save_optimizer_state is None else bool(save_optimizer_state)
    eff_sync_interval = int(cloud_sync_interval or hw["cloud_sync_interval"])
    eff_max_hours = hw["max_hours"] if max_hours is None else max_hours

    default_sync_name = "v5_micro_engram_t4" if eff_engram in ("t4", "compact", "c", "preset_c", "250m", "small", "micro") else "v5_micro_engram"
    eff_sync_model = sync_model or default_sync_name
    base_work_dir = "/kaggle/working/checkpoints" if os.path.exists("/kaggle/working") else (
        "/content/checkpoints" if os.path.exists("/content") else os.path.join(WORKSPACE_ROOT, "checkpoints")
    )
    eff_ckpt_dir = checkpoint_dir or os.path.join(base_work_dir, eff_sync_model)
    os.makedirs(eff_ckpt_dir, exist_ok=True)
    eff_export_cartridge = (
        os.path.join(eff_ckpt_dir, f"engram_{'compact_246m' if eff_engram in ('t4', 'compact', 'c', 'preset_c', '250m', 'small', 'micro') else eff_engram}.safetensors")
        if str(export_cartridge).strip().lower() == "auto"
        else export_cartridge
    )

    eff_token = get_sync_token(cloud_token)
    if eff_token:
        os.environ["BIOFLO_SYNC_TOKEN"] = eff_token
        os.environ["CEREBRO_SYNC_TOKEN"] = eff_token

    resolved_base = resolve_base_v5_micro_checkpoint(
        base_ckpt=base_ckpt,
        checkpoint_dir=eff_ckpt_dir,
        cloud_url=cloud_url,
        cloud_token=eff_token,
        cloud_sync=cloud_sync,
    )

    print("=" * 80)
    print("🧠 CEREBROSPHEROID V5 MICRO -> MODULAR ENGRAM INTELLIGENCE UPGRADE")
    print("=" * 80)
    print(f"Hardware Detected     : {hw['num_devices']}x {hw['device_kind']} ({hw['backend']})")
    print(f"Engram Memory Preset  : {eff_engram} (GateInit={engram_gate_init:.1f})")
    print(f"Base 10B Checkpoint   : {resolved_base or 'v5_micro_best (auto-pull)'}")
    print(f"Phase 1 Freeze Warmup : {freeze_backbone_steps:,} steps (engram.* only, 10B backbone locked)")
    print(f"Phase 2 Co-Adaptation : LR {lr:.1e} -> {min_lr:.1e} over {target_tokens / 1e9:.1f}B new tokens")
    if eff_export_cartridge:
        print(f"Cartridge Auto-Export : {eff_export_cartridge} (reusable across v5_micro..v5_large)")
    print(f"Sync Namespace        : {eff_sync_model} | Dir: {eff_ckpt_dir}")
    print("=" * 80)

    train_kwargs: Dict[str, Any] = dict(
        preset="v5_micro",
        engram=eff_engram,
        engram_cartridge=engram_cartridge,
        freeze_engram_table=bool(freeze_engram_table),
        engram_always_project=True,
        export_engram_cartridge=eff_export_cartridge,
        engram_gate_init=engram_gate_init,
        engram_freeze_backbone_steps=freeze_backbone_steps,
        dtype=eff_dtype,
        from_scratch=False,
        init_from_checkpoint=resolved_base or "v5_micro_best",
        reset_step_counter=True,
        sync_model=eff_sync_model,
        multi_tpu="auto",
        opt_memory_mode="compact",
        auto_tune=True,
        force_tune=False,
        effective_batch_size=eff_bs,
        lr=lr,
        min_lr=min_lr,
        warmup_steps=300,
        resume_warmup_steps=100,
        lr_schedule="cosine",
        weight_decay=1e-5,
        dataset_source=dataset_source,
        target_tokens=target_tokens,
        total_window=2048,
        min_context_window=2048,
        sensory_position_steps=2048,
        max_phase_steps=2048,
        context_curriculum=False,
        elastic_window=False,
        thinking_cycles=4,
        max_thinking_cycles=4,
        checkpoint_dir=eff_ckpt_dir,
        scratch_dir=eff_ckpt_dir,
        save_interval=500,
        eval_interval=2000,
        cloud_sync=cloud_sync,
        cloud_sync_interval=eff_sync_interval,
        cloud_weights_only=True,
        save_optimizer_state=eff_save_opt,
        cloud_url=cloud_url,
        cloud_token=eff_token,
        resume_target="latest",
        scmer_lambda=0.05,
        scmer_margin=0.12,
        scmer_subsample=512,
        scmer_pair_samples=8192,
        scmer_interval=8,
        smart_mixture=True,
        log_every=50,
        max_hours=eff_max_hours,
    )
    train_kwargs.update(extra_kwargs)
    return run_training(**train_kwargs)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Graft Engram conditional memory onto 10B-trained v5_micro for expanded knowledge & intelligence."
    )
    parser.add_argument(
        "--engram",
        type=str,
        default="t4",
        choices=["auto", "t4", "compact", "balanced", "high_capacity", "preset_a", "preset_b", "preset_c"],
        help="Engram table size (default: 't4'/'compact' 246.4M modular cartridge reusable across v5_micro..v5_large)",
    )
    parser.add_argument("--base-ckpt", "--base_ckpt", dest="base_ckpt", type=str, default=None, help="Local path to 10B-trained v5_micro checkpoint (auto-pulls from bioflo.in if omitted)")
    parser.add_argument("--engram-cartridge", "--engram_cartridge", dest="engram_cartridge", type=str, default=None, help="Optional existing modular Engram cartridge (.safetensors) to mount")
    parser.add_argument("--freeze-engram-table", "--freeze_engram_table", dest="freeze_engram_table", action="store_true", default=False, help="Keep mounted Engram cartridge table frozen while training only adapter + backbone")
    parser.add_argument("--export-cartridge", "--export_cartridge", dest="export_cartridge", type=str, default="auto", help="Destination path to export portable engram.table.weight cartridge at end of training (default: auto)")
    parser.add_argument("--target-tokens", "--target_tokens", dest="target_tokens", type=int, default=15_000_000_000, help="Additional tokens to absorb into Engram + v5_micro (default: 15B)")
    parser.add_argument("--freeze-backbone-steps", "--freeze_backbone_steps", dest="freeze_backbone_steps", type=int, default=1500, help="Phase-1 steps freezing 10B backbone while warming up Engram memory (default: 1500)")
    parser.add_argument("--lr", type=float, default=6e-4, help="Gentle continuation peak LR for co-adaptation (default: 6e-4)")
    parser.add_argument("--min-lr", "--min_lr", dest="min_lr", type=float, default=5e-5, help="Final cosine LR floor (default: 5e-5)")
    parser.add_argument("--engram-gate-init", "--engram_gate_init", dest="engram_gate_init", type=float, default=-4.0, help="Initial Engram sigmoid gate logit (default: -4.0)")
    parser.add_argument("--effective-batch-size", "--effective_batch_size", dest="effective_batch_size", type=int, default=None, help="Override global effective batch size")
    parser.add_argument("--dtype", type=str, default=None, choices=["bf16", "fp16", "fp32"], help="Override compute precision")
    parser.add_argument("--sync-model", "--sync_model", dest="sync_model", type=str, default=None, help="Dedicated bioflo.in model slot")
    parser.add_argument("--checkpoint-dir", "--checkpoint_dir", dest="checkpoint_dir", type=str, default=None, help="Local checkpoint directory")
    parser.add_argument("--dataset-source", "--dataset_source", dest="dataset_source", type=str, default="pretrain", help="Pretraining mixture stream (default: pretrain)")
    parser.add_argument("--no-cloud-sync", "--no_cloud_sync", dest="cloud_sync", action="store_false", default=True, help="Disable bioflo.in sync")
    parser.add_argument("--max-hours", "--max_hours", dest="max_hours", type=float, default=None, help="Graceful session timeout in hours")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    return run_v5_micro_engram(
        engram=args.engram,
        base_ckpt=args.base_ckpt,
        engram_cartridge=args.engram_cartridge,
        freeze_engram_table=args.freeze_engram_table,
        export_cartridge=args.export_cartridge,
        target_tokens=args.target_tokens,
        freeze_backbone_steps=args.freeze_backbone_steps,
        lr=args.lr,
        min_lr=args.min_lr,
        engram_gate_init=args.engram_gate_init,
        effective_batch_size=args.effective_batch_size,
        dtype=args.dtype,
        sync_model=args.sync_model,
        checkpoint_dir=args.checkpoint_dir,
        cloud_sync=args.cloud_sync,
        max_hours=args.max_hours,
        dataset_source=args.dataset_source,
    )


if __name__ == "__main__":
    main()
