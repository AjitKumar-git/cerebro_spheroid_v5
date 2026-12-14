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


def build_jsonl_sft_examples(
    tokenizer: Any,
    jsonl_path: str,
    max_prompt_len: int = 256,
    max_target_len: int = 320,
    seed: int = 42,
    shuffle: bool = True,
) -> List[Tuple[List[int], List[int]]]:
    import json

    eos_id = getattr(tokenizer, "eos_token_id", 2) or 2
    examples: List[Tuple[List[int], List[int]]] = []
    skipped = 0
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            prompt = str(row.get("prompt", "")).strip()
            response = str(row.get("response", "")).strip()
            if not prompt or not response:
                skipped += 1
                continue
            p_str = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
            p_ids = encode_no_special(tokenizer, p_str)
            t_ids = encode_no_special(tokenizer, response) + [eos_id]
            if 2 <= len(p_ids) <= max_prompt_len and 2 <= len(t_ids) <= max_target_len:
                examples.append((p_ids, t_ids))
            else:
                skipped += 1
    if shuffle:
        random.Random(seed).shuffle(examples)
    print(f"✓ Loaded {len(examples):,} JSONL SFT examples from {jsonl_path} (skipped={skipped})")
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
    parser.add_argument("--num_mtp_heads", "--num-mtp-heads", dest="num_mtp_heads", type=int, default=1, choices=[1, 2, 3, 4], help="Multi-Token Prediction heads (1: standard, 2-4: speculative decoding)")
    parser.add_argument("--mtp_loss_weight", "--mtp-loss-weight", dest="mtp_loss_weight", type=float, default=0.3, help="Auxiliary loss weight for MTP speculative heads (default: 0.3)")
    parser.add_argument("--data_jsonl", type=str, default=None, help="Optional custom JSONL SFT dataset ({prompt, response})")
    parser.add_argument("--val_jsonl", type=str, default=None, help="Optional held-out JSONL validation dataset")
    parser.add_argument("--probe_prompt", type=str, default=None, help="Optional custom user prompt for post-SFT probe")
    parser.add_argument("--bucket_prompts", type=str, default=None, help="Comma-separated prompt length buckets (e.g. '48,72,104') to minimize pad_id offset")
    parser.add_argument("--confidence_thinking", "--confidence-thinking", dest="confidence_thinking", action=argparse.BooleanOptionalAction, default=False, help="Enable calibrated confidence-gated adaptive thinking cycles for SFT (default: False)")
    parser.add_argument("--min_thinking_cycles", "--min-thinking-cycles", dest="min_thinking_cycles", type=int, default=1, help="Minimum deliberation cycles before confidence early-exit (default: 1)")
    parser.add_argument("--max_thinking_cycles", "--max-thinking-cycles", dest="max_thinking_cycles", type=int, default=6, help="Maximum deliberation cycles for confidence-gated SFT (default: 6)")
    parser.add_argument("--thinking_halt_threshold", "--thinking-halt-threshold", dest="thinking_halt_threshold", type=float, default=0.80, help="Confidence threshold for early exit during inference (default: 0.80)")
    parser.add_argument("--thinking_confidence_weight", "--thinking-confidence-weight", dest="thinking_confidence_weight", type=float, default=0.15, help="Calibrated BCE weight for core.halting_gate (default: 0.15)")
    parser.add_argument("--thinking_target_cycles", "--thinking-target-cycles", dest="thinking_target_cycles", type=float, default=2.5, help="PonderNet geometric prior mean cycle target (default: 2.5)")
    parser.add_argument("--thinking_cost_weight", "--thinking-cost-weight", dest="thinking_cost_weight", type=float, default=0.005, help="PonderNet geometric KL weight (default: 0.005)")
    args = parser.parse_args()

    tok_dir = os.path.join(WORKSPACE_ROOT, "data", "tokenizer")
    tokenizer = build_tokenizer(tok_dir if os.path.exists(tok_dir) else "llama")
    pad_id = getattr(tokenizer, "pad_token_id", 0) or 0

    cfg_kwargs = {
        **PRESETS_V5["v5_micro"],
        "num_mtp_heads": max(1, int(args.num_mtp_heads)),
    }
    if getattr(args, "confidence_thinking", False):
        min_c = max(1, int(args.min_thinking_cycles))
        max_c = max(min_c, int(args.max_thinking_cycles))
        cfg_kwargs.update({
            "use_adaptive_thinking": True,
            "use_confidence_thinking": True,
            "min_thinking_cycles": min_c,
            "max_thinking_cycles": max_c,
            "thinking_halt_threshold": float(args.thinking_halt_threshold),
            "thinking_confidence_loss_weight": float(args.thinking_confidence_weight),
            "thinking_target_avg_cycles": float(args.thinking_target_cycles),
            "thinking_cost_weight": float(args.thinking_cost_weight),
        })
    cfg = ModelConfigV5(**cfg_kwargs)

    print(f"⏳ Loading {args.base_ckpt} into JAX ({jax.default_backend().upper()}, num_mtp_heads={args.num_mtp_heads})...")
    ckpt = load_raw_checkpoint_dict(args.base_ckpt)
    params, buffers = init_params_v5(jax.random.PRNGKey(0), cfg)
    loaded, buffers = adapt_and_load_checkpoint_weights(ckpt, params, jnp.bfloat16, cfg, buffers=buffers)
    params = jax.tree_util.tree_map(lambda x: x.astype(jnp.bfloat16) if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating) else x, params)
    print(f"✓ Loaded {loaded} JAX parameter arrays.")

    if args.data_jsonl:
        examples = build_jsonl_sft_examples(
            tokenizer,
            jsonl_path=args.data_jsonl,
            max_prompt_len=args.prompt_len,
            max_target_len=args.target_len,
        )
    else:
        examples = build_sft_examples(
            tokenizer,
            max_gsm8k=args.max_gsm8k,
            max_smoltalk=args.max_smoltalk,
            max_prompt_len=args.prompt_len,
            max_target_len=args.target_len,
        )
    if not examples:
        raise RuntimeError("No SFT examples built!")

    val_examples = (
        build_jsonl_sft_examples(
            tokenizer,
            jsonl_path=args.val_jsonl,
            max_prompt_len=args.prompt_len,
            max_target_len=args.target_len,
            shuffle=False,
        )
        if args.val_jsonl
        else []
    )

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

    def _eval_val_loss() -> float | None:
        if not val_examples:
            return None
        total_l = 0.0
        n_batches = 0
        for v_idx in range(0, len(val_examples), args.batch_size):
            v_batch = val_examples[v_idx: v_idx + args.batch_size]
            if not v_batch:
                continue
            q_v, r_v, fb_v = collate_fixed(v_batch, args.prompt_len, args.target_len, pad_id)
            l_v, _ = compute_grad_step(
                params,
                q_v,
                r_v,
                feedback_tokens=None,
                sampling_p=1.0,
                deliberation_mode="teacher_forcing",
            )
            total_l += float(l_v)
            n_batches += 1
        return total_l / max(1, n_batches)

    pre_val = _eval_val_loss()
    if pre_val is not None:
        print(f"📊 Pre-SFT Val Loss: {pre_val:.4f}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_ckpt)), exist_ok=True)
    idx = 0
    t0 = time.time()
    running = 0.0

    prompt_buckets = (
        sorted(int(x.strip()) for x in args.bucket_prompts.split(",") if x.strip())
        if args.bucket_prompts
        else [args.prompt_len]
    )

    def _pick_prompt_len(batch: List[Tuple[List[int], List[int]]]) -> int:
        max_p = max((len(p) for p, _ in batch), default=1)
        for b_len in prompt_buckets:
            if max_p <= b_len:
                return b_len
        return prompt_buckets[-1]

    for step in range(1, args.steps + 1):
        acc_grads = None
        step_loss = 0.0
        for _ in range(args.grad_accum):
            if idx + args.batch_size > len(examples):
                random.shuffle(examples)
                idx = 0
            batch = examples[idx: idx + args.batch_size]
            idx += args.batch_size
            cur_p_len = _pick_prompt_len(batch)
            q_b, r_b, fb_b = collate_fixed(batch, cur_p_len, args.target_len, pad_id)
            loss_val, g = compute_grad_step(
                params,
                q_b,
                r_b,
                feedback_tokens=None,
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

    post_val = _eval_val_loss()
    if post_val is not None:
        print(f"📊 Post-SFT Val Loss: {post_val:.4f} (pre={pre_val:.4f})", flush=True)

    # Probe post-SFT generation using unified JAXCerebroEngine.generate_text
    from src.jax.eval_runtime import JAXCerebroEngine

    default_probe = (
        "Host 8-core load average is 18.4, 15.2, 11.0. top shows 85% us, 2% wa. python3 PID 4412 is at 680% CPU. How do I stabilize?"
        if args.data_jsonl
        else "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?"
    )
    user_probe = args.probe_prompt or default_probe
    eval_engine = JAXCerebroEngine(
        params=params,
        buffers=buffers,
        config=cfg,
        meta={"stage": "sft", "preset": "v5_micro", "model": "v5_micro_sft"},
    )
    probe_text = eval_engine.generate_text(
        prompt=user_probe,
        tokenizer=tokenizer,
        max_new_tokens=128,
        temperature=0.0,
        repetition_penalty=1.15,
    )
    print(f"\n🔍 Post-SFT JAX Probe:\n{probe_text}", flush=True)

    save_jax_safetensors(
        params=params,
        buffers=buffers,
        save_path=args.out_ckpt,
        meta={"step": args.steps, "loss": step_loss, "val_loss": post_val, "preset": "v5_micro", "model": "v5_micro_sft", "num_mtp_heads": args.num_mtp_heads, "config": cfg},
        bare_bf16=True,
    )
    print(f"💾 Saved bare bf16 JAX SFT checkpoint to {args.out_ckpt}")


if __name__ == "__main__":
    main()
