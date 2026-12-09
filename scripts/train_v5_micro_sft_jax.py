#!/usr/bin/env python3
"""
Pure-JAX Local SFT Warmup for `v5_micro` (40.7M) on GPU/CPU.
Uses `openai/gsm8k` (concise <think>...</think> + final answer) +
`HuggingFaceTB/smol-smoltalk` (no_think conversational turns) with fixed
bucket shapes (`prompt_len=256`, `target_len=192`) so XLA compiles once.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import re
import sys
import time
from typing import Any, List, Tuple

import jax
import jax.numpy as jnp
import numpy as np

WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, WORKSPACE_ROOT)

from src.corpus import build_tokenizer, encode_no_special
from src.jax.checkpoint import (
    adapt_and_load_checkpoint_weights,
    load_raw_checkpoint_dict,
    save_jax_safetensors,
)
from src.jax.spheroid_optimizer import (
    build_spheroid_train_engine,
    init_spheroid_opt_state,
)
from src.jax.v5_model import (
    ModelConfigV5,
    PRESETS_V5,
    init_params_v5,
    training_rollout,
)


def _clean_gsm8k_steps(answer_text: str) -> Tuple[str, str]:
    m = re.search(r"####\s*([^\n]+)", answer_text)
    final_ans = m.group(1).strip().replace(",", "").lstrip("$").strip() if m else ""
    steps = re.sub(r"####\s*[^\n]+", "", answer_text)
    steps = re.sub(r"<<[^>]*>>", "", steps).strip()
    return steps, final_ans


def build_sft_examples(
    tokenizer: Any,
    max_gsm8k: int = 7473,
    max_smoltalk: int = 8000,
    max_prompt_len: int = 256,
    max_target_len: int = 192,
    seed: int = 42,
) -> List[Tuple[List[int], List[int]]]:
    from datasets import load_dataset

    eos_id = getattr(tokenizer, "eos_token_id", 2) or 2
    examples: List[Tuple[List[int], List[int]]] = []

    print("📖 Loading openai/gsm8k (train)...")
    gsm = load_dataset("openai/gsm8k", "main", split="train")
    gsm_kept = 0
    for row in gsm:
        if gsm_kept >= max_gsm8k:
            break
        q = str(row.get("question", "")).strip()
        a = str(row.get("answer", "")).strip()
        steps, final_ans = _clean_gsm8k_steps(a)
        if not q or not final_ans:
            continue
        p_str = f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
        t_str = f"<think>\n{steps}\n</think>\n{final_ans}" if steps else final_ans
        p_ids = encode_no_special(tokenizer, p_str)
        t_ids = encode_no_special(tokenizer, t_str) + [eos_id]
        if 4 <= len(p_ids) <= max_prompt_len and 2 <= len(t_ids) <= max_target_len:
            examples.append((p_ids, t_ids))
            gsm_kept += 1

    print("📖 Loading HuggingFaceTB/smol-smoltalk (train, no_think)...")
    smol_kept = 0
    try:
        smol = load_dataset("HuggingFaceTB/smol-smoltalk", split="train", streaming=True)
        for row in smol:
            if smol_kept >= max_smoltalk:
                break
            msgs = row.get("messages") or []
            if len(msgs) < 2:
                continue
            user_msg, asst_msg = "", ""
            for m in msgs:
                role = str(m.get("role", "")).lower()
                content = str(m.get("content", "")).strip()
                if role == "user" and not user_msg:
                    user_msg = content
                elif role == "assistant" and user_msg and not asst_msg:
                    asst_msg = content
                    break
            if not user_msg or not asst_msg or "<think>" in asst_msg.lower():
                continue
            p_str = f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n"
            p_ids = encode_no_special(tokenizer, p_str)
            t_ids = encode_no_special(tokenizer, asst_msg) + [eos_id]
            if 4 <= len(p_ids) <= max_prompt_len and 2 <= len(t_ids) <= max_target_len:
                examples.append((p_ids, t_ids))
                smol_kept += 1
    except Exception as e:
        print(f"⚠️ smol-smoltalk streaming skipped ({e}); continuing with GSM8K only.")

    random.Random(seed).shuffle(examples)
    print(f"✓ Prepared {len(examples):,} SFT examples (GSM8K={gsm_kept:,}, SmolTalk={smol_kept:,})")
    return examples


def collate_fixed(
    batch: List[Tuple[List[int], List[int]]],
    prompt_len: int,
    target_len: int,
    pad_id: int,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    B = len(batch)
    p_arr = np.full((B, prompt_len), pad_id, dtype=np.int32)
    t_arr = np.full((B, target_len), -100, dtype=np.int32)
    fb_arr = np.full((B, target_len), -100, dtype=np.int32)
    for i, (p, t) in enumerate(batch):
        if p:
            p_arr[i, :len(p)] = np.asarray(p, dtype=np.int32)
        if t:
            t_arr[i, :len(t)] = np.asarray(t, dtype=np.int32)
        if len(t) > 1:
            fb_arr[i, 1:len(t)] = np.asarray(t[:-1], dtype=np.int32)
    return jnp.asarray(p_arr), jnp.asarray(t_arr), jnp.asarray(fb_arr)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pure-JAX local SFT warmup for v5_micro")
    parser.add_argument("--base_ckpt", type=str, default="checkpoints/v5_micro_bioflo_latest.pt")
    parser.add_argument("--out_ckpt", type=str, default="checkpoints/v5_micro_sft/v5_micro_gsm8k_sft_jax.safetensors")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--prompt_len", type=int, default=256)
    parser.add_argument("--target_len", type=int, default=192)
    parser.add_argument("--max_gsm8k", type=int, default=7473)
    parser.add_argument("--max_smoltalk", type=int, default=8000)
    parser.add_argument("--save_interval", type=int, default=500)
    parser.add_argument("--opt_memory_mode", type=str, default="compact", choices=["compact", "exact", "fp32"])
    parser.add_argument("--num_mtp_heads", "--num-mtp-heads", dest="num_mtp_heads", type=int, default=1, help="Multi-Token Prediction heads for native speculative decoding (default: 1 = off; set 2..4 for SFT)")
    parser.add_argument("--mtp_loss_weight", "--mtp-loss-weight", dest="mtp_loss_weight", type=float, default=0.3, help="Auxiliary loss weight for MTP speculative heads (default: 0.3)")
    args = parser.parse_args()

    tok_dir = os.path.join(WORKSPACE_ROOT, "data", "tokenizer")
    tokenizer = build_tokenizer(tok_dir if os.path.exists(tok_dir) else "llama")
    pad_id = getattr(tokenizer, "pad_token_id", 0) or 0

    cfg = ModelConfigV5(**{
        **PRESETS_V5["v5_micro"],
        "use_adaptive_thinking": True,
        "sensory_position_steps": 2048,
        "max_phase_steps": 2048,
        "max_seq_len": 2048,
        "num_mtp_heads": max(1, int(args.num_mtp_heads)),
        "mtp_loss_weight": float(args.mtp_loss_weight),
    })

    print(f"⏳ Loading {args.base_ckpt} into JAX ({jax.default_backend().upper()})...")
    ckpt = load_raw_checkpoint_dict(args.base_ckpt)
    params, buffers = init_params_v5(jax.random.PRNGKey(0), cfg)
    loaded, buffers = adapt_and_load_checkpoint_weights(ckpt, params, jnp.bfloat16, cfg, buffers=buffers)
    params = jax.tree_util.tree_map(lambda x: x.astype(jnp.bfloat16) if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating) else x, params)
    print(f"✓ Loaded {loaded} JAX parameter arrays.")

    examples = build_sft_examples(
        tokenizer,
        max_gsm8k=args.max_gsm8k,
        max_smoltalk=args.max_smoltalk,
        max_prompt_len=args.prompt_len,
        max_target_len=args.target_len,
    )
    if not examples:
        raise RuntimeError("No SFT examples built!")

    warmup = max(10, int(0.08 * args.steps))

    def get_lr(step_idx: int) -> float:
        if step_idx < warmup:
            return float(args.lr * (float(step_idx) / float(warmup)))
        prog = float(step_idx - warmup) / float(max(1, args.steps - warmup))
        coeff = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        return float(args.lr * 0.1 + (args.lr - args.lr * 0.1) * coeff)

    opt_state = init_spheroid_opt_state(params, key=jax.random.PRNGKey(42), memory_mode=args.opt_memory_mode)
    compute_grad_step, apply_opt_step = build_spheroid_train_engine(
        config=cfg,
        buffers=buffers,
        pad_id=pad_id,
        weight_decay=0.01,
        repetition_penalty=1.0,
        remat=True,
        deliberation_mode="teacher_forcing",
        scmer_lambda=0.05,
        scmer_margin=0.12,
        grad_clip_norm=1.0,
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out_ckpt)), exist_ok=True)
    idx = 0
    t0 = time.time()
    running = 0.0

    for step in range(1, args.steps + 1):
        acc_grads = None
        step_loss = 0.0
        for _ in range(args.grad_accum):
            if idx + args.batch_size > len(examples):
                random.shuffle(examples)
                idx = 0
            batch = examples[idx: idx + args.batch_size]
            idx += args.batch_size
            q_b, r_b, fb_b = collate_fixed(batch, args.prompt_len, args.target_len, pad_id)
            loss_val, g = compute_grad_step(
                params,
                q_b,
                r_b,
                feedback_tokens=fb_b,
                sampling_p=1.0,
                deliberation_mode="teacher_forcing",
            )
            step_loss += float(loss_val) / float(args.grad_accum)
            acc_grads = g if acc_grads is None else jax.tree_util.tree_map(jnp.add, acc_grads, g)

        scaled_grads = jax.tree_util.tree_map(lambda g: g / float(args.grad_accum), acc_grads)
        params, opt_state = apply_opt_step(params, opt_state, scaled_grads, jnp.asarray(get_lr(step), dtype=jnp.float32))
        running += step_loss
        if step % 25 == 0 or step == 1 or step == args.steps:
            avg_l = running / (25.0 if step > 1 and step % 25 == 0 else (step % 25 or 1))
            if step % 25 == 0:
                running = 0.0
            print(f"Step {step:04d}/{args.steps} | Loss: {step_loss:.4f} (avg {avg_l:.4f}) | {time.time() - t0:.1f}s", flush=True)
        if args.save_interval > 0 and step % args.save_interval == 0 and step < args.steps:
            save_jax_safetensors(
                params=params,
                buffers=buffers,
                save_path=args.out_ckpt,
                meta={"step": step, "loss": step_loss, "preset": "v5_micro", "model": "v5_micro_sft", "config": cfg},
                bare_bf16=True,
            )
            print(f"💾 Checkpoint saved at step {step} -> {args.out_ckpt}", flush=True)

    # Probe post-SFT generation in JAX
    probe_p = "<|im_start|>user\nNatalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?<|im_end|>\n<|im_start|>assistant\n"
    p_arr = jnp.asarray([encode_no_special(tokenizer, probe_p)], dtype=jnp.int32)
    logits_out = training_rollout(
        params=params,
        prompts=p_arr,
        target_len=64,
        buffers=buffers,
        config=cfg,
        pad_id=pad_id,
        pure_teacher_forcing=False,
        deliberation_mode="teacher_forcing",
        repetition_penalty=1.15,
    )
    gen_ids = np.asarray(jnp.argmax(logits_out[0], axis=-1)).tolist()
    print("\n🔍 Post-SFT JAX Probe:", tokenizer.decode(gen_ids, skip_special_tokens=False))

    save_jax_safetensors(
        params=params,
        buffers=buffers,
        save_path=args.out_ckpt,
        meta={"step": args.steps, "loss": step_loss, "preset": "v5_micro", "model": "v5_micro_sft", "config": cfg},
        bare_bf16=True,
    )
    print(f"💾 Saved bare bf16 JAX SFT checkpoint to {args.out_ckpt}")


if __name__ == "__main__":
    main()
