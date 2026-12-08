#!/usr/bin/env python3
"""
Quantize a CerebroSpheroid V5 checkpoint to INT8 for lightweight local inference & SFT loading.

Usage:
  python3 scripts/quantize_v5.py \
    --checkpoint checkpoints/v5_micro_bioflo_latest.pt \
    --output checkpoints/v5_micro_int8.safetensors.zip
"""

from __future__ import annotations

import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.jax.quantize import save_int8_checkpoint


def main():
    parser = argparse.ArgumentParser(description="Quantize CerebroSpheroid V5 checkpoint to symmetric INT8.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Input .pt, .safetensors, or .safetensors.zip checkpoint")
    parser.add_argument("--output", type=str, required=True, help="Output INT8 .safetensors.zip path")
    parser.add_argument("--compresslevel", type=int, default=6, help="ZIP deflate level (1-9)")
    args = parser.parse_args()

    stats = save_int8_checkpoint(args.checkpoint, args.output, compresslevel=args.compresslevel)
    raw_mb = stats["raw_bytes"] / (1024 * 1024)
    q_mb = stats["quantized_bytes"] / (1024 * 1024)
    disk_mb = stats["disk_bytes"] / (1024 * 1024)
    print(f"Quantized {stats['quantized_tensors']}/{stats['total_tensors']} tensors -> {args.output}")
    print(f"  Uncompressed weights: {raw_mb:.2f} MiB -> {q_mb:.2f} MiB ({stats['compression_ratio']:.2f}x)")
    print(f"  Disk bundle size    : {disk_mb:.2f} MiB")


if __name__ == "__main__":
    main()
