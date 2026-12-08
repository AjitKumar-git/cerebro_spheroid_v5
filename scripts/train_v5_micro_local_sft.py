#!/usr/bin/env python3
"""
Local SFT warmup for `v5_micro` (40.7M) on 4GB CUDA GPUs.
Mixes `openai/gsm8k` (concise <think>...</think> + final answer) with
`HuggingFaceTB/smol-smoltalk` (no_think conversational turns) so the
10B-pretrained base checkpoint learns ChatML and `<stim>/<act>` motor decoding
before GRPO/RLFT.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import math
import os
import random
import re
import sys
import time
from typing import Any, Dict, List, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch

WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, WORKSPACE_ROOT)

from src.corpus import build_tokenizer, encode_no_special
from src.jax.checkpoint import load_raw_checkpoint_dict
from src.pytorch.spheroid_v5 import (
    CerebroSpheroidV5,
    infer_v5_config_from_state_dict,
    load_v5_checkpoint_into_torch,
)


def _clean_gsm8k_steps(answer_text: str) -> Tuple[str, str]:
    """Splits GSM8K answer into (clean_steps, final_number)."""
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
    """Loads and tokenizes GSM8K + SmolTalk examples filtered for v5_micro."""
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
        if len(p_ids) <= max_prompt_len and len(t_ids) <= max_target_len and len(p_ids) >= 4 and len(t_ids) >= 2:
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
            user_msg = ""
            asst_msg = ""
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
            if len(p_ids) <= max_prompt_len and len(t_ids) <= max_target_len and len(p_ids) >= 4 and len(t_ids) >= 2:
                examples.append((p_ids, t_ids))
                smol_kept += 1
    except Exception as e:
        print(f"⚠️ smol-smoltalk streaming skipped ({e}); continuing with GSM8K only.")

    rng = random.Random(seed)
    rng.shuffle(examples)
    print(f"✓ Prepared {len(examples):,} SFT examples (GSM8K={gsm_kept:,}, SmolTalk={smol_kept:,})")
    return examples


def collate_batch(
    batch: List[Tuple[List[int], List[int]]],
    pad_id: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    max_p = max(len(p) for p, _ in batch)
    max_t = max(len(t) for _, t in batch)
    p_ten = torch.full((len(batch), max_p), pad_id, dtype=torch.long, device=device)
    t_ten = torch.full((len(batch), max_t), -100, dtype=torch.long, device=device)
    for i, (p, t) in enumerate(batch):
        if p:
            p_ten[i, :len(p)] = torch.tensor(p, dtype=torch.long, device=device)
        if t:
            t_ten[i, :len(t)] = torch.tensor(t, dtype=torch.long, device=device)
    return p_ten, t_ten


def main() -> None:
    parser = argparse.ArgumentParser(description="Local SFT warmup for v5_micro")
    parser.add_argument("--base_ckpt", type=str, default="checkpoints/v5_micro_bioflo_latest.pt")
    parser.add_argument("--out_ckpt", type=str, default="checkpoints/v5_micro_sft/v5_micro_gsm8k_sft.pt")
    parser.add_argument("--steps", type=int, default=400, help="Optimizer update steps")
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max_prompt_len", type=int, default=256)
    parser.add_argument("--max_target_len", type=int, default=192)
    parser.add_argument("--max_gsm8k", type=int, default=7473)
    parser.add_argument("--max_smoltalk", type=int, default=8000)
    args = parser.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok_dir = os.path.join(WORKSPACE_ROOT, "data", "tokenizer")
    tokenizer = build_tokenizer(tok_dir if os.path.exists(tok_dir) else "llama")
    pad_id = getattr(tokenizer, "pad_token_id", 0) or 0
    eos_id = getattr(tokenizer, "eos_token_id", 2) or 2

    print(f"⏳ Loading {args.base_ckpt}...")
    ckpt = load_raw_checkpoint_dict(args.base_ckpt)
    cfg = infer_v5_config_from_state_dict(ckpt, preset_name="v5_micro")
    cfg.top_k_resonance = 0
    cfg.use_bidirectional_tracts = False
    cfg.use_laminar_transport = False
    cfg.use_spectral_core_readout = False

    model = CerebroSpheroidV5(cfg).to(dev)
    loaded, total = load_v5_checkpoint_into_torch(model, ckpt, verbose=True)
    print(f"✓ Loaded {loaded}/{total} tensors on {dev}")

    examples = build_sft_examples(
        tokenizer,
        max_gsm8k=args.max_gsm8k,
        max_smoltalk=args.max_smoltalk,
        max_prompt_len=args.max_prompt_len,
        max_target_len=args.max_target_len,
    )
    if not examples:
        raise RuntimeError("No SFT examples built!")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    warmup = max(10, int(0.08 * args.steps))

    def _lr_mult(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        prog = float(s - warmup) / float(max(1, args.steps - warmup))
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_mult)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_ckpt)), exist_ok=True)

    model.train()
    idx = 0
    t0 = time.time()
    running_loss = 0.0
    amp_dev = "cuda" if dev.type == "cuda" else "cpu"

    for opt_step in range(1, args.steps + 1):
        optimizer.zero_grad()
        step_loss = 0.0
        for _ in range(args.grad_accum):
            if idx + args.batch_size > len(examples):
                random.shuffle(examples)
                idx = 0
            batch = examples[idx: idx + args.batch_size]
            idx += args.batch_size
            p_ten, t_ten = collate_batch(batch, pad_id=pad_id, device=dev)
            with torch.amp.autocast(device_type=amp_dev, dtype=torch.bfloat16):
                loss, _ = model(
                    prompts=p_ten,
                    targets=t_ten,
                    sampling_p=1.0,
                    deliberation_mode="teacher_forcing",
                    pad_id=pad_id,
                )
                loss = loss / float(args.grad_accum)
            loss.backward()
            step_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        running_loss += step_loss

        if opt_step % 25 == 0 or opt_step == 1 or opt_step == args.steps:
            avg_l = running_loss / (25.0 if opt_step > 1 and opt_step % 25 == 0 else (opt_step % 25 or 1))
            if opt_step % 25 == 0:
                running_loss = 0.0
            elapsed = time.time() - t0
            print(f"Step {opt_step:04d}/{args.steps} | Loss: {step_loss:.4f} (avg {avg_l:.4f}) | LR: {scheduler.get_last_lr()[0]:.2e} | {elapsed:.1f}s", flush=True)

    # Quick qualitative probe
    model.eval()
    probe_p = "<|im_start|>user\nNatalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?<|im_end|>\n<|im_start|>assistant\n"
    p_ids = torch.tensor([encode_no_special(tokenizer, probe_p)], dtype=torch.long, device=dev)
    with torch.no_grad(), torch.amp.autocast(device_type=amp_dev, dtype=torch.bfloat16):
        out_ids = model.generate(p_ids, max_new_tokens=96, temperature=0.0, top_p=1.0, pad_id=pad_id, eos_token_id=eos_id)
    print("\n🔍 Post-SFT Probe:", tokenizer.decode(out_ids[0].tolist(), skip_special_tokens=False))

    torch.save({
        "config": asdict(cfg),
        "model_state": {k: v.detach().cpu().to(torch.bfloat16) if v.is_floating_point() else v.detach().cpu() for k, v in model.state_dict().items()},
        "step": args.steps,
        "loss": step_loss,
    }, args.out_ckpt)
    print(f"💾 Saved SFT checkpoint to {args.out_ckpt}")


if __name__ == "__main__":
    main()
