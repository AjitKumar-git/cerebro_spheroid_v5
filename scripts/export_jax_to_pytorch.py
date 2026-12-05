#!/usr/bin/env python3
"""
🔄 CerebroSpheroid V5: JAX -> PyTorch Compatibility & Inference Exporter
========================================================================
Converts any JAX-native checkpoint (`.safetensors`, compressed `.safetensors.zip`
cloud bundle, or JAX-keyed `.pt`) into a PyTorch-ready inference checkpoint:
  - `--format pt`          -> PyTorch `.pt` checkpoint (canonical BF16 zip)
  - `--format safetensors` -> PyTorch-keyed `.safetensors` (for Safetensors-native PyTorch inference)

PyTorch is only required when exporting `.pt` or running `--verify`.

Usage:
  python3 scripts/export_jax_to_pytorch.py \
      --input checkpoints/v5_micro_latest.safetensors \
      --output checkpoints/v5_micro_pytorch.pt \
      --dtype bf16 --verify
"""

import argparse
import json
import os
import sys

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.jax.checkpoint import (
    adapt_jax_to_torch_state_dict,
    canonicalize_pt_zip,
    encode_safetensors_bytes,
    infer_v5_config_from_checkpoint,
    load_raw_checkpoint_dict,
)


def export_checkpoint(
    input_path: str,
    output_path: str,
    fmt: str = "pt",
    dtype: str = "bf16",
    preset: str = "v5_small",
    verify: bool = False,
) -> str:
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input checkpoint not found: {input_path}")

    print(f"📦 Loading JAX checkpoint: {input_path}")
    raw = load_raw_checkpoint_dict(input_path)
    cfg = infer_v5_config_from_checkpoint(raw, default_preset=preset)
    jax_state = raw.get("model_state", raw.get("model", raw))
    step = int(raw.get("step", 0) or 0)
    loss = float(raw.get("loss", 0.0) or 0.0)

    is_jax_keys = any(k.startswith(("sensory.", "core.", "motor.")) for k in jax_state.keys())
    if is_jax_keys:
        print("🔄 Adapting JAX parameter keys & transposed linear weights -> PyTorch layout...")
        torch_state = adapt_jax_to_torch_state_dict(jax_state, cfg)
    else:
        print("ℹ️ Input already uses PyTorch key naming; normalizing dtype/format...")
        torch_state = dict(jax_state)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    cfg_dict = {f.name: getattr(cfg, f.name) for f in cfg.__dataclass_fields__.values()}

    if fmt == "safetensors":
        meta = {
            "format": "cerebro_v5_pytorch_safetensors",
            "step": str(step),
            "loss": f"{loss:.6f}",
            "config_json": json.dumps(cfg_dict, sort_keys=True),
        }
        if dtype in ("fp16", "fp32"):
            target_np = np.float16 if dtype == "fp16" else np.float32
            converted = {}
            for k, v in torch_state.items():
                if hasattr(v, "dtype"):
                    arr = np.asarray(v)
                    if np.issubdtype(arr.dtype, np.floating) or "bfloat16" in str(arr.dtype):
                        converted[k] = arr.astype(target_np)
                        continue
                converted[k] = v
            torch_state = converted
        raw_bytes = encode_safetensors_bytes(torch_state, metadata=meta, force_bf16=(dtype == "bf16"))
        with open(output_path, "wb") as f:
            f.write(raw_bytes)
        size_mb = os.path.getsize(output_path) / (1024 * 1024)
        print(f"✅ Exported PyTorch-keyed Safetensors: {output_path} ({size_mb:.2f} MB, dtype={st_dtype})")
    else:
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("Exporting to `.pt` requires PyTorch (`pip install torch`). Use `--format safetensors` for a PyTorch-free export.") from exc

        target_torch_dtype = {
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
            "fp32": torch.float32,
        }[dtype]

        cast_state = {}
        for k, v in torch_state.items():
            t = v if isinstance(v, torch.Tensor) else torch.as_tensor(v)
            if t.is_floating_point():
                t = t.to(dtype=target_torch_dtype)
            cast_state[k] = t.cpu().contiguous()

        payload = {
            "model_state": cast_state,
            "step": step,
            "loss": loss,
            "config": cfg_dict,
            "exported_from": os.path.basename(input_path),
        }
        tmp_path = output_path + ".tmp"
        torch.save(payload, tmp_path)
        canonicalize_pt_zip(tmp_path)
        os.replace(tmp_path, output_path)
        size_mb = os.path.getsize(output_path) / (1024 * 1024)
        print(f"✅ Exported PyTorch `.pt` checkpoint: {output_path} ({size_mb:.2f} MB, dtype={dtype})")

    if verify:
        import torch
        from src.spheroid_v5 import CerebroSpheroidV5, load_v5_checkpoint_into_torch

        print("🔬 Verifying exported checkpoint loads cleanly into PyTorch CerebroSpheroidV5...")
        model_pt = CerebroSpheroidV5(cfg).eval()
        loaded, total = load_v5_checkpoint_into_torch(model_pt, output_path, verbose=True)
        x = torch.randint(1, min(cfg.vocab_size, 1000), (1, 8))
        with torch.no_grad():
            out = model_pt.generate(x, max_new_tokens=4, temperature=0.7, thinking_cycles=1)
        print(f"✅ PyTorch inference verification PASSED ({loaded}/{total} tensors, generated shape={tuple(out.shape)})")

    return output_path


def main():
    parser = argparse.ArgumentParser(description="Export JAX CerebroSpheroid V5 Safetensors checkpoint to PyTorch.")
    parser.add_argument("--input", "-i", type=str, required=True, help="Input JAX checkpoint (.safetensors, .safetensors.zip, or .pt)")
    parser.add_argument("--output", "-o", type=str, required=True, help="Output path (.pt or .safetensors)")
    parser.add_argument("--format", type=str, default="auto", choices=["auto", "pt", "safetensors"], help="Output format")
    parser.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"], help="Weight storage dtype")
    parser.add_argument("--preset", type=str, default="v5_small", help="Fallback architecture preset if config missing")
    parser.add_argument("--verify", action="store_true", help="Load exported checkpoint into PyTorch CerebroSpheroidV5 and run smoke test")
    args = parser.parse_args()

    fmt = args.format
    if fmt == "auto":
        fmt = "safetensors" if args.output.endswith(".safetensors") else "pt"

    export_checkpoint(
        input_path=args.input,
        output_path=args.output,
        fmt=fmt,
        dtype=args.dtype,
        preset=args.preset,
        verify=args.verify,
    )


if __name__ == "__main__":
    main()
