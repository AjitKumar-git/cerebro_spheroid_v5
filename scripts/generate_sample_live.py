#!/usr/bin/env python3
"""
Quick pure-JAX inference and sample generation runner for CerebroSpheroid V5.
Loads a native `.safetensors`, compressed `.safetensors.zip`, or legacy `.pt`
checkpoint and tests text generation across pedagogical, logical, and
conversational stimuli with zero PyTorch dependency.
"""

import argparse
import os
import sys

WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, WORKSPACE_ROOT)

import jax
from src.corpus import build_tokenizer
from src.jax.checkpoint import discover_latest_checkpoint
from src.jax.eval_runtime import JAXCerebroEngine


def run_sample_generation(
    checkpoint_path: str,
    preset: str = "v5_micro",
    dtype: str = "auto",
    mp_size: int = 1,
    max_new_tokens: int = 64,
):
    print(f"📦 Loading checkpoint from {checkpoint_path} (JAX backend: {jax.default_backend().upper()})...")
    tok_dir = os.path.join(WORKSPACE_ROOT, "data", "tokenizer")
    tokenizer = build_tokenizer(tok_dir if os.path.exists(tok_dir) else "llama")

    engine = JAXCerebroEngine.from_checkpoint(
        checkpoint_path,
        default_preset=preset,
        dtype=dtype,
        mp_size=mp_size,
    )
    step = engine.meta.get("step", "unknown")
    loss = engine.meta.get("loss", "unknown")
    step_str = f"{step:,}" if isinstance(step, (int, float)) else str(step)
    print(f"✓ Checkpoint loaded: Step {step_str} (Loss: {loss})")

    prompts = [
        "What is an atom?",
        "What is gravity and how does it work?",
        "Question: If 2 + 2 = 4, then 4 + 4 equals what? Answer:",
        "Explain the importance of water for living organisms:",
    ]

    print("\n" + "=" * 80)
    print(f"🧠 CEREBRO-SPHEROID V5 JAX SAMPLE OUTPUTS (Step {step_str} | Loss {loss})")
    print("   [Mode: Strict output inside <act> ... </act>]")
    print("=" * 80)

    for p in prompts:
        print(f"\n[Stimulus Prompt]: {p}")
        out = engine.generate_text(
            prompt=p,
            tokenizer=tokenizer,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            repetition_penalty=1.2,
            strict_act=True,
        )
        print(f"[Strict Motor Action Output]:\n{str(out).strip()}\n" + "-" * 60)


def main():
    parser = argparse.ArgumentParser(description="Pure-JAX sample generation for CerebroSpheroid V5.")
    parser.add_argument("checkpoint", nargs="?", default=None, help="Path to .safetensors, .safetensors.zip, or .pt checkpoint")
    parser.add_argument("--preset", type=str, default="v5_micro", help="Fallback architecture preset")
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "bf16", "fp16", "fp32"], help="Compute dtype")
    parser.add_argument("--mp-size", type=int, default=1, help="Tensor parallel shards across multiple TPUs/GPUs")
    parser.add_argument("--max-new-tokens", type=int, default=64, help="Maximum new tokens per prompt")
    args = parser.parse_args()

    ckpt = args.checkpoint
    if not ckpt:
        ckpt = discover_latest_checkpoint(os.path.join(WORKSPACE_ROOT, "checkpoints"))[0] or os.path.join(
            WORKSPACE_ROOT, "checkpoints", "v5_micro_latest.safetensors"
        )
    run_sample_generation(
        ckpt,
        preset=args.preset,
        dtype=args.dtype,
        mp_size=args.mp_size,
        max_new_tokens=args.max_new_tokens,
    )


if __name__ == "__main__":
    main()
