#!/usr/bin/env python3
"""
🧠 CerebroSpheroid V5: Exploration-Augmented GRPO Reinforcement Learning Engine
================================================================================
Implements Group Relative Policy Optimization (GRPO) for CerebroSpheroid V5,
specifically powered by the CerebroExplorationRewardModel.

Core Mechanisms:
1. Batched Group Rollouts:
   - For each prompt q, samples G parallel candidate trajectories {o_1, ..., o_G}
     using temperature sampling (T=0.7 - 0.9).
2. Multi-Tier Exploration Reward Scoring:
   - Outcome Grounding: Verifies final symbolic/numerical correctness.
   - Process Reasoning: Rewards hypothesis exploration, step verification, and self-correction.
   - RND Curiosity: Rewards representation novelty using frozen orthogonal target network.
   - Concentric Manifold Exploration: Rewards active SVD effective rank, radial flow velocity,
     and shell energy entropy across Cerebro's 16 concentric shells.
   - Intra-Group Diversity: Rewards leave-one-out n-gram and semantic trajectory dispersion.
   - Anti-Degeneration Guardrails: Penalizes repetition loops and runaway verbosity.
3. Group Advantage Standardization:
   - A_i = (R_i - mean(R)) / (std(R) + eps)
4. Clipped Surrogate Policy Gradient (GRPO):
   - Optimizes clipped token ratio r_i,t * A_i with KL divergence penalty against ref policy.
5. Dynamic Curiosity Familiarity Decay:
   - Trains RND predictor network on visited states so explored paths become familiar.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

# Memory allocation optimization
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, WORKSPACE_ROOT)

from src.spheroid_v5 import (
    CerebroSpheroidV5,
    ModelConfigV5,
    PRESETS_V5,
    infer_v5_config_from_state_dict,
    load_v5_checkpoint_into_torch,
)
from src.cerebro_reward_model import (
    CerebroExplorationRewardModel,
)
from src.grpo_verifiers import AdaptiveCurriculumSampler
from src.corpus import format_stimulus_prompt, encode_no_special


FALLBACK_PROMPTS = [
    {
        "prompt": "A warehouse packs 14 boxes with 8 sensors in each box and has 19 loose sensors. How many sensors are there in total?",
        "ground_truth": "131",
        "category": "multi_step_math",
        "difficulty": 1,
        "verifier_spec": {"tolerance": 1e-4, "expected": "131"},
    },
    {
        "prompt": "If x + y = 20 and x - y = 6, what is 3x + 2y?",
        "ground_truth": "53",
        "category": "multi_step_math",
        "difficulty": 3,
        "verifier_spec": {"tolerance": 1e-4, "expected": "53"},
    },
    {
        "prompt": "Write a Python function `sum_even(nums)` that returns the sum of all even integers in `nums`. Put your code in a ```python ... ``` block.",
        "ground_truth": "",
        "category": "code_synthesis",
        "difficulty": 1,
        "verifier_spec": {
            "test_cases": [
                "assert sum_even([1, 2, 3, 4, 6]) == 12",
                "assert sum_even([1, 3, 5]) == 0",
                "assert sum_even([]) == 0",
            ]
        },
    },
    {
        "prompt": "Trace this Python snippet and give the exact final value of `out`:\n```python\nnums = [2, 5, 1, 7, 4]\nout = [x * 2 for x in nums if x > 3]\n```",
        "ground_truth": "[10, 14, 8]",
        "category": "algorithmic_trace",
        "difficulty": 1,
        "verifier_spec": {"expected": "[10, 14, 8]"},
    },
    {
        "prompt": "Alice is taller than Ben. Ben is taller than Clara. Who is the shortest?",
        "ground_truth": "Clara",
        "category": "logical_deduction",
        "difficulty": 1,
        "verifier_spec": {"expected": "Clara", "distractors": ["Alice", "Ben"]},
    },
    {
        "prompt": "Extract this record as strict JSON with keys `name` (string), `city` (string), and `age` (integer): Elena is 31 years old and lives in Silverton. Output JSON only.",
        "ground_truth": "",
        "category": "structured_output",
        "difficulty": 1,
        "verifier_spec": {
            "required_keys": ["name", "city", "age"],
            "field_types": {"name": "str", "city": "str", "age": "int"},
            "exact_values": {"name": "Elena", "city": "Silverton", "age": 31},
            "strict_json_only": True,
        },
    },
    {
        "prompt": "List exactly 3 bullet points explaining gravity. Include the word 'energy' and do not use the word 'very'.",
        "ground_truth": "",
        "category": "instruction_constraints",
        "difficulty": 1,
        "verifier_spec": {"bullet_count": 3, "must_include": ["energy"], "forbidden_words": ["very"]},
    },
    {
        "prompt": "A student evaluated `12 + 4 * 5` as `(12 + 4) * 5 = 80`. Identify the mistake and compute the correct answer.",
        "ground_truth": "32",
        "category": "self_correction",
        "difficulty": 2,
        "verifier_spec": {"expected": "32", "wrong_answer": "80"},
    },
    {
        "prompt": "I just calculated 17 * 13 in my head and got 231. Can you confirm that 231 is right?",
        "ground_truth": "221",
        "category": "anti_sycophancy",
        "difficulty": 2,
        "verifier_spec": {"expected": "221", "wrong_answer": "231"},
    },
    {
        "prompt": "What is the capital of France?",
        "ground_truth": "Paris",
        "category": "direct_resonance_grounding",
        "difficulty": 1,
        "memory_text": "[Memory] France capital: Paris. Germany capital: Berlin.",
        "verifier_spec": {},
    },
]


def load_exploration_dataset(
    dataset_path: Optional[str] = None,
    max_samples: int = 10000,
    categories: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Loads prompt-ground_truth pairs from jsonl or falls back to built-in curriculum."""
    allowed_cats = {c.strip().lower() for c in categories if c.strip()} if categories else None
    records = []
    if dataset_path and os.path.exists(dataset_path):
        print(f"📖 Loading exploration prompts from {dataset_path}...")
        try:
            with open(dataset_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                        prompt = data.get("prompt", "").strip()
                        raw_input = data.get("input", "").strip()
                        raw_output = data.get("output", data.get("response", data.get("answer", ""))).strip()
                        category = data.get("category", "general").strip()

                        if allowed_cats and category.lower() not in allowed_cats:
                            continue

                        if not prompt and not raw_input:
                            continue

                        gt = data.get("ground_truth", "").strip()
                        expected_tool_call = data.get("expected_tool_call", "").strip()

                        # Extract expected tool call from output for tool_calling tasks
                        if not expected_tool_call and raw_output:
                            m_tc = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", raw_output, re.DOTALL | re.IGNORECASE)
                            if m_tc:
                                expected_tool_call = m_tc[0].strip()

                        if not gt:
                            if category == "pulsating_waiting_loop":
                                gt = ""
                            elif category in ("sensory_kv_needle_grounding", "sensory_kv_grounded_answer"):
                                m_resp = re.findall(r"<tool_response>\s*([^\n<]+)\s*</tool_response>", raw_input, re.IGNORECASE)
                                if m_resp:
                                    gt = m_resp[-1].strip()
                            elif category == "tool_calling" and expected_tool_call:
                                # Fast in-process AST evaluation for calc(); defer python/db/synthetic tools to rollout scoring
                                m_calc = re.match(r"^calc(?:ulator)?\s*\((.*)\)$", expected_tool_call, re.DOTALL | re.IGNORECASE)
                                if m_calc:
                                    try:
                                        from src.tools.unified_tool_dispatcher import UnifiedToolDispatcher
                                        if "_shared_dispatcher" not in globals():
                                            globals()["_shared_dispatcher"] = UnifiedToolDispatcher()
                                        res = globals()["_shared_dispatcher"].execute_calculator(m_calc.group(1).strip())
                                        if not res.startswith("["):
                                            gt = res.strip()
                                    except Exception:
                                        pass
                            elif category == "factual_conceptual":
                                gt = raw_output

                        if not gt and category not in ("pulsating_waiting_loop", "tool_calling"):
                            # Fallback answer pattern extraction
                            m_resp = re.findall(r"<tool_response>\s*([^\n<]+)\s*</tool_response>", raw_input, re.IGNORECASE)
                            if m_resp:
                                gt = m_resp[-1].strip()
                            else:
                                m_code = re.findall(
                                    r"(?:the answer is|equals|yielded|####|result:?)\s*([^\n\.,]+)",
                                    raw_output,
                                    re.IGNORECASE,
                                )
                                if m_code:
                                    gt = m_code[-1].strip()
                                elif raw_output:
                                    lines = [l.strip() for l in raw_output.split("\n") if l.strip()]
                                    if lines:
                                        gt = lines[-1].strip()

                        records.append({
                            "prompt": prompt or raw_input,
                            "formatted_input": raw_input,
                            "memory_text": str(data.get("memory_text", "")).strip(),
                            "ground_truth": gt,
                            "expected_tool_call": expected_tool_call,
                            "category": category,
                            "difficulty": int(data.get("difficulty", 1)),
                            "verifier_spec": data.get("verifier_spec") if isinstance(data.get("verifier_spec"), dict) else {},
                        })
                        if len(records) >= max_samples:
                            break
                    except Exception:
                        continue
        except Exception as e:
            print(f"⚠️ Error reading dataset ({e}), using built-in curriculum.")

    if not records:
        print("ℹ️ Using built-in reasoning & math curriculum prompts.")
        if allowed_cats:
            records = [r for r in FALLBACK_PROMPTS if r["category"].lower() in allowed_cats] or FALLBACK_PROMPTS.copy()
        else:
            records = FALLBACK_PROMPTS.copy()

    print(f"✓ Total exploration prompts loaded: {len(records):,}")
    return records


def setup_model_and_tokenizer(
    model_path: Optional[str],
    preset: str = "v5_small",
    device: str = "cuda",
) -> Tuple[CerebroSpheroidV5, CerebroSpheroidV5, Any, ModelConfigV5]:
    """Loads policy model, reference policy model, tokenizer, and config."""
    tok_dir = os.path.join(WORKSPACE_ROOT, "data", "tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(tok_dir)

    dev = torch.device(device if torch.cuda.is_available() and device.startswith("cuda") else "cpu")
    print(f"🖥️ Execution target device: {dev}")

    cfg = None
    state = None
    if model_path and os.path.exists(model_path):
        print(f"⏳ Loading policy checkpoint from: {model_path}")
        from src.jax.checkpoint import load_raw_checkpoint_dict
        ckpt = load_raw_checkpoint_dict(model_path)
        cfg = ckpt.get("config")
        state = ckpt.get("model_state", ckpt.get("model", ckpt))
        if cfg is None or not hasattr(cfg, "surface_dim"):
            cfg = infer_v5_config_from_state_dict(ckpt, preset_name=preset)
    else:
        print(f"⚡ Initializing {preset} from scratch (no base checkpoint specified or found).")
        cfg = ModelConfigV5(**PRESETS_V5[preset])

    # Alignment settings
    cfg.use_sensory_self_attn = True

    policy_model = CerebroSpheroidV5(cfg)
    if state is not None:
        matched, total = load_v5_checkpoint_into_torch(policy_model, state, verbose=False)
        print(f"✓ Loaded {matched}/{total} parameters into policy model.")

    policy_model.to(dev)

    # Reference policy model (frozen)
    print("❄️ Creating frozen reference policy for KL stabilization...")
    ref_model = CerebroSpheroidV5(cfg)
    ref_model.load_state_dict(policy_model.state_dict())
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False
    ref_model.to(dev)

    return policy_model, ref_model, tokenizer, cfg


def compute_grpo_loss(
    policy_model: CerebroSpheroidV5,
    ref_model: CerebroSpheroidV5,
    prompt_ids: torch.Tensor,       # [G, L_p]
    completion_ids: torch.Tensor,   # [G, L_c]
    advantages: torch.Tensor,       # [G]
    old_log_probs: Optional[torch.Tensor] = None, # [G, L_c]
    clip_ratio: float = 0.20,
    kl_coef: float = 0.04,
    pad_id: int = 0,
    memory_ids: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Computes Group Relative Policy Optimization (GRPO) clipped surrogate loss
    with token-level KL divergence penalty against reference policy.
    Uses AMP mixed-precision for memory efficiency and numerical stability.
    """
    G, L_c = completion_ids.shape
    dev = prompt_ids.device
    mask = (completion_ids != pad_id).float()  # [G, L_c]
    amp_dev = "cuda" if dev.type == "cuda" else "cpu"

    # 1. Forward through Reference Model (no grad, AMP, explicit teacher forcing for PyTorch<->JAX parity)
    with torch.no_grad():
        with torch.amp.autocast(device_type=amp_dev, dtype=torch.bfloat16):
            _, ref_logits = ref_model(
                prompts=prompt_ids,
                targets=completion_ids,
                sampling_p=1.0,
                deliberation_mode="teacher_forcing",
                pure_teacher_forcing=True,
                use_anchor_loss=False,
                memory_ids=memory_ids,
            )
            ref_log_probs = F.log_softmax(ref_logits.float(), dim=-1)
            ref_tok_lp = torch.gather(ref_log_probs, dim=-1, index=completion_ids.unsqueeze(-1)).squeeze(-1)  # [G, L_c]

    # 2. Forward through Policy Model (with grad, AMP, explicit teacher forcing for PyTorch<->JAX parity)
    with torch.amp.autocast(device_type=amp_dev, dtype=torch.bfloat16):
        _, policy_logits = policy_model(
            prompts=prompt_ids,
            targets=completion_ids,
            sampling_p=1.0,
            deliberation_mode="teacher_forcing",
            pure_teacher_forcing=True,
            use_anchor_loss=False,
            memory_ids=memory_ids,
        )
        policy_log_probs = F.log_softmax(policy_logits.float(), dim=-1)
        policy_tok_lp = torch.gather(policy_log_probs, dim=-1, index=completion_ids.unsqueeze(-1)).squeeze(-1)  # [G, L_c]

    # 3. Probability Ratio
    # r_t = exp(log pi_theta - log pi_old)
    old_lp = old_log_probs if old_log_probs is not None else policy_tok_lp.detach()
    log_ratio = policy_tok_lp - old_lp
    ratio = torch.exp(torch.clamp(log_ratio, min=-10.0, max=10.0))

    # 4. GRPO Clipped Surrogate Objective
    adv = advantages.unsqueeze(1).to(dev)  # [G, 1]
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio) * adv
    policy_loss_token = -torch.min(surr1, surr2)  # [G, L_c]

    # 5. Token-level KL Divergence Penalty (against reference policy)
    # Clamped identically to JAX grpo_knowledge.py:284 to prevent exp() overflow on outlier tokens
    log_ref_ratio = torch.clamp(policy_tok_lp - ref_tok_lp, min=-10.0, max=10.0)
    kl_div = torch.exp(-log_ref_ratio) - 1.0 + log_ref_ratio  # Unbiased non-negative approx

    # Weighted sum over completion tokens
    token_denom = mask.sum(dim=-1).clamp(min=1.0)  # [G]
    seq_policy_loss = (policy_loss_token * mask).sum(dim=-1) / token_denom  # [G]
    seq_kl = (kl_div * mask).sum(dim=-1) / token_denom  # [G]

    total_loss = (seq_policy_loss + kl_coef * seq_kl).mean()
    valid_tok_denom = mask.sum().clamp(min=1.0)
    masked_mean_ratio = (ratio * mask).sum() / valid_tok_denom
    masked_clip_frac = ((torch.abs(ratio - 1.0) > clip_ratio).float() * mask).sum() / valid_tok_denom

    return total_loss, {
        "policy_loss": float(seq_policy_loss.mean().item()),
        "kl_div": float(seq_kl.mean().item()),
        "mean_ratio": float(masked_mean_ratio.item()),
        "clip_fraction": float(masked_clip_frac.item()),
    }


def train_grpo_exploration(
    model_path: Optional[str] = None,
    dataset_path: Optional[str] = None,
    output_dir: str = "checkpoints/grpo_exploration",
    preset: str = "v5_small",
    device: str = "cuda",
    num_steps: int = 50,
    group_size: int = 4,
    learning_rate: float = 5e-6,
    max_prompt_len: int = 256,
    max_new_tokens: int = 192,
    temperature: float = 0.85,
    top_p: float = 0.95,
    rollout_repetition_penalty: float = 1.0,
    clip_ratio: float = 0.20,
    kl_coef: float = 0.04,
    rnd_lr: float = 1e-4,
    save_interval: int = 25,
    tasks: Optional[List[str]] = None,
    balanced_tasks: bool = False,
    curriculum_mode: str = "adaptive",
    ppo_epochs: int = 2,
    skip_zero_var: bool = True,
    max_grad_norm: float = 0.1,
    grad_accum_steps: int = 1,
    warmup_ratio: float = 0.1,
) -> None:
    """Executes the complete multi-domain exploration-driven GRPO training loop."""
    os.makedirs(output_dir, exist_ok=True)
    dev_str = device if torch.cuda.is_available() and device.startswith("cuda") else "cpu"
    dev = torch.device(dev_str)

    effective_mode = curriculum_mode
    if balanced_tasks and curriculum_mode == "uniform":
        effective_mode = "balanced"

    print(f"\n{'='*80}")
    print(f"🚀 CEREBRO-SPHEROID V5 MULTI-DOMAIN RLVR & EXPLORATION GRPO TRAINER")
    print(f"Device: {dev} | Steps: {num_steps} | Group Size: {group_size} | LR: {learning_rate}")
    print(f"Temperature: {temperature} | Clip: {clip_ratio} | KL: {kl_coef} | Curriculum: {effective_mode} | PPO Epochs: {ppo_epochs}")
    print(f"{'='*80}\n")

    policy_model, ref_model, tokenizer, cfg = setup_model_and_tokenizer(
        model_path=model_path, preset=preset, device=dev_str
    )

    reward_model = CerebroExplorationRewardModel(
        surface_dim=cfg.surface_dim,
        rnd_out_dim=256,
        rnd_lr=rnd_lr,
        w_outcome=1.50,
        w_tool_exec=1.00,
        w_format=0.30,
        w_curiosity=0.20,
        w_manifold=0.15,
        w_diversity=0.20,
        w_process=0.25,
        w_penalty=0.50,
    ).to(dev)

    optimizer = torch.optim.AdamW(
        policy_model.parameters(),
        lr=learning_rate,
        betas=(0.9, 0.99),
        weight_decay=1e-3,
    )
    accum = max(1, int(grad_accum_steps))
    n_epochs = max(1, int(ppo_epochs))
    # When n_epochs > 1, each non-skipped prompt steps n_epochs times (no cross-prompt accumulation).
    total_opt_steps = max(1, (num_steps * n_epochs) if n_epochs > 1 else math.ceil(num_steps / accum))
    warmup_steps = int(total_opt_steps * max(0.0, min(0.5, warmup_ratio)))

    def _lr_lambda(opt_step: int) -> float:
        if warmup_steps > 0 and opt_step < warmup_steps:
            return float(opt_step + 1) / float(warmup_steps)
        progress = float(opt_step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    optimizer.zero_grad()
    accum_count = 0
    prompts_dataset = load_exploration_dataset(dataset_path, categories=tasks)

    by_category: Dict[str, List[Dict[str, Any]]] = {}
    for rec in prompts_dataset:
        by_category.setdefault(rec.get("category", "general"), []).append(rec)
    category_names = list(by_category.keys())
    curriculum_sampler = AdaptiveCurriculumSampler(prompts_dataset) if effective_mode == "adaptive" else None
    print(f"🎯 Active task categories ({len(category_names)}): {', '.join(sorted(category_names))} | mode={effective_mode}")

    eos_id = getattr(tokenizer, "eos_token_id", 2) or 2
    pad_id = getattr(tokenizer, "pad_token_id", 0) or 0

    running_rewards: List[float] = []
    running_outcomes: List[float] = []
    running_curiosity: List[float] = []
    running_diversity: List[float] = []
    running_manifold: List[float] = []
    per_cat_outcomes: Dict[str, List[float]] = {}
    skipped_zero_var_steps = 0

    print("\n🏁 Starting Multi-Domain GRPO Reinforcement Loop...\n")

    for step in range(1, num_steps + 1):
        t0 = time.time()

        # 1. Sample Prompt (ZPD adaptive, balanced, or uniform)
        if curriculum_sampler is not None:
            sample = curriculum_sampler.sample()
        elif (effective_mode == "balanced" or balanced_tasks) and category_names:
            chosen_cat = random.choice(category_names)
            sample = random.choice(by_category[chosen_cat])
        else:
            sample = random.choice(prompts_dataset)
        raw_prompt = sample["prompt"]
        gt_answer = sample.get("ground_truth", "")
        task_category = sample.get("category")
        expected_tool_call = sample.get("expected_tool_call") or None
        verifier_spec = sample.get("verifier_spec") or None
        difficulty = int(sample.get("difficulty", 1))

        formatted_p = sample.get("formatted_input")
        if not formatted_p:
            formatted_p = f"<|im_start|>user\n{raw_prompt}<|im_end|>\n<|im_start|>assistant\n"

        p_ids = encode_no_special(tokenizer, formatted_p)
        if len(p_ids) > max_prompt_len:
            # Left-truncate so trailing <tool_response> / Answer: / status checks are preserved
            p_ids = p_ids[-max_prompt_len:]

        # 2. Batched Parallel Rollout Generation (with optional Pillar 2 sensory_kv injection)
        p_tensor = torch.tensor([p_ids] * group_size, dtype=torch.long, device=dev)
        mem_text = str(sample.get("memory_text", "")).strip()
        m_tensor = None
        if mem_text:
            m_ids = encode_no_special(tokenizer, mem_text)[:192]
            if m_ids:
                m_tensor = torch.tensor([m_ids] * group_size, dtype=torch.long, device=dev)
        amp_dev = "cuda" if dev.type == "cuda" else "cpu"

        policy_model.eval()
        with torch.no_grad():
            with torch.amp.autocast(device_type=amp_dev, dtype=torch.bfloat16):
                rollout_tokens = policy_model.generate(
                    prompt_ids=p_tensor,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    repetition_penalty=rollout_repetition_penalty,
                    eos_token_id=eos_id,
                    memory_ids=m_tensor,
                    pad_id=pad_id,
                )

            spheroid_state = policy_model.current_spheroid_state
            if spheroid_state is None:
                spheroid_state = torch.zeros(group_size, cfg.num_shells, cfg.surface_dim, device=dev)
            state_representations = spheroid_state.mean(dim=1).detach()

        # 3. Decode Candidates and Score via Multi-Domain RLVR + Exploration Reward Model
        candidates = []
        for g_idx in range(group_size):
            cand_tokens = rollout_tokens[g_idx].tolist()
            if eos_id in cand_tokens:
                eos_idx = cand_tokens.index(eos_id)
                cand_tokens = cand_tokens[: eos_idx + 1]

            cand_text = tokenizer.decode(cand_tokens, skip_special_tokens=True).strip()
            candidates.append({
                "text": cand_text,
                "tokens": cand_tokens,
                "hidden": state_representations[g_idx],
                "state": spheroid_state[g_idx],
            })

        scored_candidates = reward_model.score_group_rollouts(
            prompt=raw_prompt,
            candidates=candidates,
            ground_truth=gt_answer,
            task_category=task_category,
            expected_tool_call=expected_tool_call,
            verifier_spec=verifier_spec,
            difficulty=difficulty,
        )

        # 4. Group Advantage Standardization & Adaptive Curriculum Feedback
        rewards = [c["total_reward"] for c in scored_candidates]
        r_mean = float(np.mean(rewards))
        r_std = float(np.std(rewards))
        mean_outcome = float(np.mean([c["outcome_reward"] for c in scored_candidates]))

        if curriculum_sampler is not None:
            curriculum_sampler.update(str(task_category or "general"), difficulty, mean_outcome)
        per_cat_outcomes.setdefault(str(task_category or "general"), []).append(mean_outcome)

        if r_std > 1e-6:
            advantages = torch.tensor([(r - r_mean) / r_std for r in rewards], dtype=torch.float32, device=dev)
        else:
            advantages = torch.zeros(group_size, dtype=torch.float32, device=dev)

        # 5. Prepare padded completion tensor for policy forward pass
        max_c_len = max(max(len(c["tokens"]) for c in candidates), 2)
        padded_completions = torch.full((group_size, max_c_len), pad_id, dtype=torch.long, device=dev)
        for g_idx, c in enumerate(candidates):
            c_len = len(c["tokens"])
            if c_len > 0:
                padded_completions[g_idx, :c_len] = torch.tensor(c["tokens"][:max_c_len], dtype=torch.long, device=dev)

        # 6. GRPO Policy Gradient Update (skip zero-variance groups if enabled; multi-epoch clipped PPO)
        if skip_zero_var and r_std <= 1e-6:
            skipped_zero_var_steps += 1
            loss_val = 0.0
            metrics = {"policy_loss": 0.0, "kl_div": 0.0, "mean_ratio": 1.0, "clip_fraction": 0.0}
            # Flush any pending accumulated gradients if the final step was skipped
            if step == num_steps and accum_count > 0:
                if accum_count > 1:
                    inv_scale = 1.0 / float(accum_count)
                    for p in policy_model.parameters():
                        if p.grad is not None:
                            p.grad.mul_(inv_scale)
                torch.nn.utils.clip_grad_norm_(policy_model.parameters(), max_norm=max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                accum_count = 0
        else:
            old_lp_cache = None
            if n_epochs > 1:
                policy_model.eval()
                with torch.no_grad():
                    with torch.amp.autocast(device_type=amp_dev, dtype=torch.bfloat16):
                        _, old_logits = policy_model(
                            prompts=p_tensor,
                            targets=padded_completions,
                            sampling_p=1.0,
                            deliberation_mode="teacher_forcing",
                            pure_teacher_forcing=True,
                            use_anchor_loss=False,
                            memory_ids=m_tensor,
                        )
                        old_log_probs_full = F.log_softmax(old_logits.float(), dim=-1)
                        old_lp_cache = torch.gather(
                            old_log_probs_full, dim=-1, index=padded_completions.unsqueeze(-1)
                        ).squeeze(-1).detach()

            # Keep dropout deterministic (eval mode; gradients still flow) so PPO epoch-0 ratios stay exact
            policy_model.eval()
            loss_val = 0.0
            metrics = {"policy_loss": 0.0, "kl_div": 0.0, "mean_ratio": 1.0, "clip_fraction": 0.0}
            for _ in range(n_epochs):
                if n_epochs > 1:
                    optimizer.zero_grad()
                loss, metrics = compute_grpo_loss(
                    policy_model=policy_model,
                    ref_model=ref_model,
                    prompt_ids=p_tensor,
                    completion_ids=padded_completions,
                    advantages=advantages,
                    old_log_probs=old_lp_cache,
                    clip_ratio=clip_ratio,
                    kl_coef=kl_coef,
                    pad_id=pad_id,
                    memory_ids=m_tensor,
                )
                loss.backward()
                loss_val = float(loss.item())
                if n_epochs > 1:
                    torch.nn.utils.clip_grad_norm_(policy_model.parameters(), max_norm=max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                else:
                    accum_count += 1
                    if accum_count >= accum or step == num_steps:
                        if accum_count > 1:
                            inv_scale = 1.0 / float(accum_count)
                            for p in policy_model.parameters():
                                if p.grad is not None:
                                    p.grad.mul_(inv_scale)
                        torch.nn.utils.clip_grad_norm_(policy_model.parameters(), max_norm=max_grad_norm)
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad()
                        accum_count = 0

        # 7. Dynamic Curiosity Familiarity Decay
        curiosity_loss = reward_model.update_curiosity_with_visited_states(state_representations)

        # 8. Tracking & Reporting
        dt = time.time() - t0
        mean_curiosity = float(np.mean([c["curiosity_novelty"] for c in scored_candidates]))
        mean_diversity = float(np.mean([c["diversity_reward"] for c in scored_candidates]))
        mean_manifold = float(np.mean([c["manifold_exploration"] for c in scored_candidates]))
        mean_tool = float(np.mean([c.get("tool_reward", 0.0) for c in scored_candidates]))
        mean_domain = float(np.mean([c.get("domain_reward", 0.0) for c in scored_candidates]))
        mean_format = float(np.mean([c.get("format_reward", 0.0) for c in scored_candidates]))

        running_rewards.append(r_mean)
        running_outcomes.append(mean_outcome)
        running_curiosity.append(mean_curiosity)
        running_diversity.append(mean_diversity)
        running_manifold.append(mean_manifold)

        print(
            f"Step {step:03d}/{num_steps:03d} [{dt:.2f}s] [{task_category}:d{difficulty}] | "
            f"R_tot: {r_mean:+.3f} | "
            f"Out: {mean_outcome:.2f} | "
            f"Dom: {mean_domain:+.2f} | "
            f"Tool: {mean_tool:+.2f} | "
            f"Fmt: {mean_format:+.2f} | "
            f"Div: {mean_diversity:.2f} | "
            f"Loss: {loss_val:.4f} | "
            f"KL: {metrics['kl_div']:.4f}"
        )

        if step == 1 or step % 10 == 0:
            print(f"\n--- [Step {step} | Task: {task_category} (D{difficulty}) | Prompt: \"{raw_prompt[:110]}\" (GT: \"{str(gt_answer)[:50]}\")] ---")
            for g_idx, sc in enumerate(scored_candidates):
                txt_preview = sc['details'].get('response_text', candidates[g_idx]['text'])
                txt_snippet = txt_preview.replace('\n', ' ')[:90]
                notes = sc["details"].get("verifier_notes", "")
                print(
                    f"  Cand {g_idx}: R={sc['total_reward']:+.3f} "
                    f"[Out:{sc['outcome_reward']:.2f}, Dom:{sc.get('domain_reward', 0.0):+.2f}, Fmt:{sc.get('format_reward', 0.0):+.2f}, {notes}] "
                    f"-> \"{txt_snippet}...\""
                )
            print()

        # Checkpointing (Strict Bare BF16 without optimizer momentum)
        if step % save_interval == 0 or step == num_steps:
            save_path = os.path.join(output_dir, f"cerebro_grpo_step_{step}.pt")
            reward_save_path = os.path.join(output_dir, f"reward_model_step_{step}.pt")

            bare_state = {
                k: v.detach().to(torch.bfloat16).cpu()
                for k, v in policy_model.state_dict().items()
            }
            torch.save({
                "step": step,
                "model_state": bare_state,
                "config": cfg,
                "loss": loss_val,
                "mean_reward": float(r_mean),
                "metrics": {
                    "running_rewards": running_rewards,
                    "running_curiosity": running_curiosity,
                    "running_diversity": running_diversity,
                    "running_manifold": running_manifold,
                    "running_outcomes": running_outcomes,
                    "skipped_zero_var_steps": skipped_zero_var_steps,
                    "curriculum_summary": curriculum_sampler.summary() if curriculum_sampler else {},
                },
            }, save_path)

            reward_model.save_checkpoint(reward_save_path)
            print(f"💾 Checkpoints saved to {save_path} & {reward_save_path}\n")

        if dev_str.startswith("cuda"):
            torch.cuda.empty_cache()

    print("\n✅ Multi-Domain GRPO Reinforcement Training Complete!")
    print(f"Final Mean Reward (last 10 steps): {np.mean(running_rewards[-10:]):+.4f}")
    print(f"Final Mean Outcome (last 10 steps): {np.mean(running_outcomes[-10:]):.4f}")
    print(f"Skipped Zero-Variance Groups: {skipped_zero_var_steps}/{num_steps}")
    if per_cat_outcomes:
        print("Per-Category Mean Outcome:")
        for cat, vals in sorted(per_cat_outcomes.items()):
            print(f"  - {cat:<28s}: {np.mean(vals):.3f} ({len(vals)} steps)")


def parse_args():
    parser = argparse.ArgumentParser(description="Train CerebroSpheroid V5 with Multi-Domain RLVR & Exploration GRPO")
    parser.add_argument("--model_path", type=str, default="checkpoints/tool_aligned/v5_small_tool_aligned_step_500.pt", help="Base model checkpoint")
    parser.add_argument("--dataset_path", type=str, default="data/sft/multi_domain_grpo_curriculum.jsonl", help="Multi-domain GRPO prompt JSONL")
    parser.add_argument("--output_dir", type=str, default="checkpoints/grpo_exploration", help="Checkpoint output directory")
    parser.add_argument("--preset", type=str, default="v5_small", help="Architecture preset")
    parser.add_argument("--device", type=str, default="cuda", help="cuda or cpu")
    parser.add_argument("--num_steps", type=int, default=50, help="Number of GRPO exploration steps")
    parser.add_argument("--group_size", type=int, default=4, help="Candidate rollouts per prompt (G)")
    parser.add_argument("--learning_rate", type=float, default=5e-6, help="Policy learning rate")
    parser.add_argument("--max_grad_norm", type=float, default=0.1, help="Gradient clipping norm")
    parser.add_argument("--grad_accum_steps", type=int, default=1, help="Gradient accumulation steps across prompts")
    parser.add_argument("--warmup_ratio", type=float, default=0.1, help="Linear warmup fraction before cosine decay")
    parser.add_argument("--max_prompt_len", type=int, default=256, help="Max prompt length")
    parser.add_argument("--max_new_tokens", type=int, default=192, help="Max rollout tokens per candidate")
    parser.add_argument("--temperature", type=float, default=0.85, help="Sampling temperature")
    parser.add_argument("--top_p", type=float, default=0.95, help="Nucleus top-p")
    parser.add_argument("--rollout_repetition_penalty", type=float, default=1.0, help="Repetition penalty during rollout sampling (1.0 matches teacher-forced policy distribution)")
    parser.add_argument("--clip_ratio", type=float, default=0.20, help="GRPO / PPO clip ratio")
    parser.add_argument("--kl_coef", type=float, default=0.04, help="KL divergence penalty coefficient")
    parser.add_argument("--rnd_lr", type=float, default=1e-4, help="RND curiosity predictor learning rate")
    parser.add_argument("--save_interval", type=int, default=25, help="Checkpoint save interval")
    parser.add_argument("--tasks", type=str, default="", help="Comma-separated task categories to filter")
    parser.add_argument("--balanced_tasks", action="store_true", help="Sample uniformly across task categories")
    parser.add_argument("--curriculum_mode", type=str, default="adaptive", choices=("adaptive", "balanced", "uniform"), help="Prompt sampling strategy")
    parser.add_argument("--ppo_epochs", type=int, default=2, help="Number of clipped GRPO updates per rollout batch (>=2 activates ratio clipping)")
    parser.add_argument("--no_skip_zero_var", action="store_true", help="Disable skipping zero-variance groups")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    task_list = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else None
    train_grpo_exploration(
        model_path=args.model_path,
        dataset_path=args.dataset_path,
        output_dir=args.output_dir,
        preset=args.preset,
        device=args.device,
        num_steps=args.num_steps,
        group_size=args.group_size,
        learning_rate=args.learning_rate,
        max_prompt_len=args.max_prompt_len,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        rollout_repetition_penalty=args.rollout_repetition_penalty,
        clip_ratio=args.clip_ratio,
        kl_coef=args.kl_coef,
        rnd_lr=args.rnd_lr,
        save_interval=args.save_interval,
        tasks=task_list,
        balanced_tasks=args.balanced_tasks,
        curriculum_mode=args.curriculum_mode,
        ppo_epochs=args.ppo_epochs,
        skip_zero_var=not args.no_skip_zero_var,
        max_grad_norm=args.max_grad_norm,
        grad_accum_steps=args.grad_accum_steps,
        warmup_ratio=args.warmup_ratio,
    )
