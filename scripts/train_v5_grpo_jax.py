#!/usr/bin/env python3
"""
Pure-JAX GRPO / RLVR Training Script for CerebroSpheroid V5.
Uses `src/jax/grpo_knowledge.py` (`grpo_policy_loss_jax`,
`score_multi_domain_group_rollouts`, `compute_old_log_probs_jax`) and
`src/jax/spheroid_optimizer.py` (`_apply_spheroid_grads`) with fixed
bucket shapes so XLA compiles once.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional

import jax
import jax.numpy as jnp
import numpy as np

WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, WORKSPACE_ROOT)

from src.corpus import build_tokenizer, encode_no_special, format_chatml_prompt
from src.grpo_verifiers import AdaptiveCurriculumSampler
from src.snr_teacher import (
    build_snr_context_from_sample,
    make_jax_snr_teacher_scorer,
    score_group_with_snr_teacher,
    update_ema_teacher_params,
)
from src.jax.checkpoint import (
    adapt_and_load_checkpoint_weights,
    load_raw_checkpoint_dict,
    save_jax_safetensors,
)
from src.jax.grpo_knowledge import (
    compute_old_log_probs_jax,
    grpo_policy_loss_jax,
    has_informative_group_variance,
    score_multi_domain_group_rollouts,
)
from src.jax.spheroid_optimizer import _apply_spheroid_grads, init_spheroid_opt_state
from src.jax.v5_model import (
    ModelConfigV5,
    PRESETS_V5,
    init_params_v5,
    training_rollout,
)


def load_grpo_prompts(dataset_path: str, tasks: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    allowed = {t.strip().lower() for t in tasks if t.strip()} if tasks else None
    records: List[Dict[str, Any]] = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                if not d.get("prompt"):
                    continue
                if allowed and str(d.get("category", "")).strip().lower() not in allowed:
                    continue
                records.append(d)
            except Exception:
                continue
    return records


def parse_grpo_args(args_list: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pure-JAX GRPO / RLVR Trainer for CerebroSpheroid V5")
    parser.add_argument("--preset", type=str, default="v5_micro")
    parser.add_argument("--model_path", type=str, default="checkpoints/v5_micro_sft/v5_micro_gsm8k_sft_jax.safetensors")
    parser.add_argument("--dataset_path", type=str, default="data/sft/gsm8k_grpo.jsonl")
    parser.add_argument("--output_dir", type=str, default="checkpoints/v5_micro_grpo_gsm8k_jax")
    parser.add_argument("--num_steps", type=int, default=200)
    parser.add_argument("--group_size", type=int, default=4)
    parser.add_argument("--prompt_len", type=int, default=256)
    parser.add_argument("--max_new_tokens", type=int, default=192)
    parser.add_argument("--learning_rate", type=float, default=5e-6)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--clip_ratio", type=float, default=0.20)
    parser.add_argument("--kl_coef", type=float, default=0.04)
    parser.add_argument("--ppo_epochs", type=int, default=2)
    parser.add_argument("--save_interval", type=int, default=50)
    parser.add_argument("--curriculum_mode", type=str, default="adaptive", choices=["adaptive", "uniform"])
    parser.add_argument("--tasks", type=str, default="", help="Comma-separated category filter")
    parser.add_argument("--opt_memory_mode", type=str, default="compact", choices=["compact", "exact", "fp32"])
    parser.add_argument("--use_snr_teacher", "--use-snr-teacher", dest="use_snr_teacher", action=argparse.BooleanOptionalAction, default=False, help="Enable EMA-frozen same-model privileged-SNR teacher-judge for tie-breaking & open-ended rewards (default: False)")
    parser.add_argument("--snr_teacher_ema_decay", "--snr-teacher-ema-decay", dest="snr_teacher_ema_decay", type=float, default=0.999, help="EMA decay factor for frozen SNR teacher weights (default: 0.999)")
    parser.add_argument("--snr_teacher_weight", "--snr-teacher-weight", dest="snr_teacher_weight", type=float, default=0.35, help="Reward weight for privileged-SNR teacher score alongside deterministic verifiers (default: 0.35)")
    parser.add_argument("--snr_max_think_tokens", "--snr-max-think-tokens", dest="snr_max_think_tokens", type=int, default=384, help="Maximum <think> token budget before anti-degeneration length penalty (default: 384)")
    parser.add_argument("--snr_pairwise_tiebreak", "--snr-pairwise-tiebreak", dest="snr_pairwise_tiebreak", action=argparse.BooleanOptionalAction, default=True, help="Enable position-swapped pairwise comparison when deterministic rollouts tie (default: True)")
    return parser.parse_args(args_list)


def main() -> None:
    args = parse_grpo_args()

    tok_dir = os.path.join(WORKSPACE_ROOT, "data", "tokenizer")
    tokenizer = build_tokenizer(tok_dir if os.path.exists(tok_dir) else "llama")
    pad_id = getattr(tokenizer, "pad_token_id", 0) or 0
    eos_id = getattr(tokenizer, "eos_token_id", 2) or 2

    cfg = ModelConfigV5(**{
        **PRESETS_V5[args.preset],
        "use_adaptive_thinking": False,
        "sensory_position_steps": 2048,
        "max_phase_steps": 2048,
        "max_seq_len": 2048,
    })

    print(f"⏳ Loading {args.model_path} into JAX ({jax.default_backend().upper()})...")
    ckpt = load_raw_checkpoint_dict(args.model_path)
    params, buffers = init_params_v5(jax.random.PRNGKey(0), cfg)
    loaded, buffers = adapt_and_load_checkpoint_weights(ckpt, params, jnp.bfloat16, cfg, buffers=buffers)
    params = jax.tree_util.tree_map(
        lambda x: x.astype(jnp.bfloat16) if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating) else x,
        params,
    )
    ref_params = jax.tree_util.tree_map(lambda x: x.copy() if hasattr(x, "copy") else x, params)
    use_snr = bool(getattr(args, "use_snr_teacher", False))
    teacher_params = (
        jax.tree_util.tree_map(lambda x: x.copy() if hasattr(x, "copy") else x, params)
        if use_snr
        else None
    )
    snr_scorer = (
        make_jax_snr_teacher_scorer(
            buffers=buffers,
            config=cfg,
            tokenizer=tokenizer,
            max_prompt_len=max(256, args.prompt_len + args.max_new_tokens + 160),
        )
        if use_snr
        else None
    )
    snr_status = f"Enabled (EMA={args.snr_teacher_ema_decay:.4f}, w={args.snr_teacher_weight:.2f})" if use_snr else "Disabled"
    print(f"✓ Loaded {loaded} JAX parameter arrays | Frozen ref policy ready | SNR Teacher: {snr_status}.")

    task_list = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else None
    prompts_data = load_grpo_prompts(args.dataset_path, tasks=task_list)
    if not prompts_data:
        raise RuntimeError(f"No GRPO prompts loaded from {args.dataset_path} (tasks={task_list})")
    sampler = AdaptiveCurriculumSampler(prompts_data) if args.curriculum_mode == "adaptive" else None
    print(f"📖 Loaded {len(prompts_data):,} GRPO prompts from {args.dataset_path}")

    opt_state = init_spheroid_opt_state(params, key=jax.random.PRNGKey(42), memory_mode=args.opt_memory_mode)

    @jax.jit
    def rollout_group(p, p_batch, rng_key):
        _, sampled = training_rollout(
            params=p,
            prompts=p_batch,
            target_len=args.max_new_tokens,
            buffers=buffers,
            config=cfg,
            pad_id=pad_id,
            pure_teacher_forcing=False,
            deliberation_mode="scheduled",
            sampling_p=0.0,
            repetition_penalty=1.0,
            temperature=args.temperature,
            key=rng_key,
            return_tokens=True,
        )
        return sampled

    @jax.jit
    def get_old_lp(p, p_batch, c_batch):
        return compute_old_log_probs_jax(
            params=p,
            prompts=p_batch,
            completion_ids=c_batch,
            buffers=buffers,
            config=cfg,
            pad_id=pad_id,
        )

    @jax.jit
    def grpo_update_step(p, ref_p, o_state, p_batch, c_batch, adv_arr, old_lp, lr_val):
        def _loss(param_d):
            return grpo_policy_loss_jax(
                params=param_d,
                ref_params=ref_p,
                prompts=p_batch,
                completion_ids=c_batch,
                advantages=adv_arr,
                buffers=buffers,
                config=cfg,
                old_log_probs=old_lp,
                clip_ratio=args.clip_ratio,
                kl_coef=args.kl_coef,
                pad_id=pad_id,
            )

        (loss_val, metrics), grads = jax.value_and_grad(_loss, has_aux=True)(p)
        new_p, new_o = _apply_spheroid_grads(
            p,
            o_state,
            grads,
            lr_val,
            weight_decay=0.01,
            scmer_lambda=0.01,
            scmer_interval=8,
            grad_clip_norm=0.5,
        )
        return new_p, new_o, loss_val, metrics

    os.makedirs(args.output_dir, exist_ok=True)
    rng = jax.random.PRNGKey(123)
    outcomes_hist: List[float] = []
    skipped = 0

    for step in range(1, args.num_steps + 1):
        t0 = time.time()
        sample = sampler.sample() if sampler is not None else random.choice(prompts_data)
        raw_prompt = sample["prompt"]
        fmt_p = format_chatml_prompt(sample.get("formatted_input") or raw_prompt)
        p_ids = encode_no_special(tokenizer, fmt_p)[-args.prompt_len:]

        p_arr = np.full((args.group_size, args.prompt_len), pad_id, dtype=np.int32)
        if p_ids:
            p_arr[:, :len(p_ids)] = np.asarray(p_ids, dtype=np.int32)
        p_jnp = jnp.asarray(p_arr)

        rng, subkey = jax.random.split(rng)
        comp_jnp = rollout_group(params, p_jnp, subkey)
        comp_np = np.asarray(jax.device_get(comp_jnp), dtype=np.int32)

        candidates: List[Dict[str, Any]] = []
        cleaned_comp = np.full_like(comp_np, -100)
        boundary_tokens = ("<|im_end|>", "<|im_start|>", "<|endoftext|>", "</s>", "<s>", "<pad>")
        for g in range(args.group_size):
            toks = comp_np[g].tolist()
            if eos_id in toks:
                toks = toks[: toks.index(eos_id) + 1]
            if toks:
                cleaned_comp[g, : len(toks)] = np.asarray(toks, dtype=np.int32)
            # Preserve <think>/<tool_call> structural special tokens while stripping EOS/PAD boundaries
            text_g = tokenizer.decode(toks, skip_special_tokens=False)
            for btok in boundary_tokens:
                text_g = text_g.replace(btok, "")
            text_g = text_g.strip()
            candidates.append({"text": text_g, "tokens": toks})

        task_cat = sample.get("category", "multi_step_math")
        diff_lvl = int(sample.get("difficulty", 1))
        scored, adv = score_multi_domain_group_rollouts(
            candidates=candidates,
            task_category=task_cat,
            ground_truth=sample.get("ground_truth", ""),
            expected_tool_call=sample.get("expected_tool_call") or None,
            verifier_spec=sample.get("verifier_spec"),
            difficulty=diff_lvl,
        )
        if teacher_params is not None and snr_scorer is not None:
            snr_ctx = build_snr_context_from_sample(sample, candidates=candidates, scored=scored)
            if snr_ctx.has_privileged_snr():
                scored, adv = score_group_with_snr_teacher(
                    user_prompt=raw_prompt,
                    candidates=candidates,
                    scored=scored,
                    snr=snr_ctx,
                    teacher_scorer=snr_scorer.bind(teacher_params),
                    tokenizer=tokenizer,
                    teacher_weight=float(args.snr_teacher_weight),
                    max_think_tokens=int(args.snr_max_think_tokens),
                    pairwise_tiebreak=bool(args.snr_pairwise_tiebreak),
                    task_category=task_cat,
                )

        mean_out = float(np.mean([s["outcome_reward"] for s in scored]))
        mean_rew = float(np.mean([s["total_reward"] for s in scored]))
        outcomes_hist.append(mean_out)
        if sampler is not None:
            sampler.update(sample.get("category", "multi_step_math"), int(sample.get("difficulty", 1)), mean_out)

        if not has_informative_group_variance([s["total_reward"] for s in scored]):
            skipped += 1
            print(f"Step {step:03d}/{args.num_steps} [{time.time()-t0:.2f}s] | Out: {mean_out:.2f} | R: {mean_rew:.3f} | SKIPPED (zero var)", flush=True)
            continue

        c_jnp = jnp.asarray(cleaned_comp)
        adv_jnp = jnp.asarray(adv, dtype=jnp.float32)
        old_lp = get_old_lp(params, p_jnp, c_jnp)

        prog = float(step) / float(max(1, args.num_steps))
        cur_lr = float(args.learning_rate * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))))

        loss_v = 0.0
        kl_v = 0.0
        for _ in range(args.ppo_epochs):
            params, opt_state, l_val, metrics = grpo_update_step(
                params,
                ref_params,
                opt_state,
                p_jnp,
                c_jnp,
                adv_jnp,
                old_lp,
                jnp.asarray(cur_lr, dtype=jnp.float32),
            )
            loss_v = float(l_val)
            kl_v = float(metrics["kl_div"])

        if teacher_params is not None:
            teacher_params = update_ema_teacher_params(
                teacher_params,
                params,
                decay=float(args.snr_teacher_ema_decay),
            )

        print(f"Step {step:03d}/{args.num_steps} [{time.time()-t0:.2f}s] [{task_cat}:d{diff_lvl}] | Out: {mean_out:.2f} | R: {mean_rew:.3f} | Loss: {loss_v:.4f} | KL: {kl_v:.4f}", flush=True)
        if step == 1 or step % 10 == 0:
            print(f"  Sample Cand 0: {candidates[0]['text'][:120]!r}", flush=True)

        if step % args.save_interval == 0 or step == args.num_steps:
            ckpt_out = os.path.join(args.output_dir, f"{args.preset}_grpo_step_{step}.safetensors")
            recent_out = float(np.mean(outcomes_hist[-20:])) if outcomes_hist else 0.0
            save_jax_safetensors(
                params=params,
                buffers=buffers,
                save_path=ckpt_out,
                meta={"step": step, "mean_outcome": recent_out, "preset": args.preset, "config": cfg},
                bare_bf16=True,
            )
            print(f"💾 Saved {ckpt_out}", flush=True)

    final_out = float(np.mean(outcomes_hist[-20:])) if outcomes_hist else 0.0
    print(f"\n✅ Pure-JAX GRPO Complete | Mean Outcome (last 20): {final_out:.3f} | Skipped: {skipped}/{args.num_steps}")


if __name__ == "__main__":
    main()
