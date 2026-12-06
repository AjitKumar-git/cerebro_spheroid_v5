#!/usr/bin/env python3
"""
🧠 CerebroSpheroid V5 (JAX): Knowledge-Routing GRPO Loss & Rollout Scorer
==========================================================================
Provides full JAX/TPU parity with the PyTorch GRPO reward-shaping pipeline for
Pillar 3 (Procedural Decision-Boundary RL):
  - `score_knowledge_group_rollouts`: deterministic decision-boundary grading
    using KnowledgeRoutingEvaluator + ProtocolAndFormattingEvaluator +
    ToolExecutionEvaluator (shared identically with PyTorch).
  - `compute_group_advantages_np`: standardized GRPO group advantages.
  - `grpo_policy_loss_jax`: pure JAX differentiable clipped-surrogate GRPO loss
    with KL penalty against a frozen reference policy, fully supporting
    direct `memory_ids` / `sensory_kv` injection.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from src.cerebro_reward_model import (
    AntiDegenerationGuardrails,
    KnowledgeRoutingEvaluator,
    ProtocolAndFormattingEvaluator,
    ToolExecutionEvaluator,
    TrajectoryDiversityEvaluator,
)
from src.jax.v5_model import training_rollout
from src.v5_config import ModelConfigV5


def compute_group_advantages_np(rewards: List[float], eps: float = 1e-6) -> np.ndarray:
    """Standardizes GRPO group rewards into zero-mean, unit-variance advantages."""
    arr = np.asarray(rewards, dtype=np.float32)
    if arr.size == 0:
        return arr
    std = float(np.std(arr))
    if std <= eps:
        return np.zeros_like(arr)
    return (arr - float(np.mean(arr))) / std


def score_knowledge_group_rollouts(
    candidates: List[Dict[str, Any]],
    task_category: str,
    ground_truth: Optional[str] = None,
    expected_tool_call: Optional[str] = None,
    dispatcher: Optional[Any] = None,
    w_outcome: float = 1.2,
    w_routing: float = 1.0,
    w_tool_exec: float = 1.0,
    w_format: float = 0.5,
    w_diversity: float = 0.3,
    w_penalty: float = 0.5,
) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    """
    Framework-agnostic GRPO group scorer usable directly on JAX TPU rollouts.
    Each candidate dict requires: {'text': str, 'tokens': List[int]}.
    Returns (scored_candidates, group_advantages_np).
    """
    tool_eval = ToolExecutionEvaluator(dispatcher=dispatcher)
    token_lists = [list(c["tokens"]) for c in candidates]
    div_bonuses = TrajectoryDiversityEvaluator.evaluate_group_diversity(token_lists, candidate_embeddings=None)

    scored: List[Dict[str, Any]] = []
    for idx, cand in enumerate(candidates):
        text = str(cand.get("text", ""))
        toks = list(cand.get("tokens", []))

        tm = tool_eval.evaluate_tool_execution(
            text=text,
            ground_truth=ground_truth,
            expected_tool_call=expected_tool_call,
        )
        fm = ProtocolAndFormattingEvaluator.evaluate_protocol_and_formatting(
            text=text,
            task_category=task_category,
        )
        rm = KnowledgeRoutingEvaluator.evaluate_routing(
            text=text,
            task_category=task_category,
            ground_truth=ground_truth,
            tool_metrics=tm,
            expected_tool_call=expected_tool_call,
        )
        rep_pen = AntiDegenerationGuardrails.check_repetition_penalty(toks)
        len_pen = AntiDegenerationGuardrails.check_length_penalty(len(toks))
        tot_pen = rep_pen + len_pen

        eff_w_tool = w_tool_exec if task_category == "factual_tool_required" else 0.0
        verified_outcome = rm["verified_outcome"] if rm["is_knowledge_routing"] else (
            1.0 if tm["tool_matches_ground_truth"] else 0.0
        )
        div_r = float(div_bonuses[idx]) if idx < len(div_bonuses) else 0.0

        total_r = (
            w_outcome * verified_outcome
            + w_routing * rm["routing_reward"]
            + eff_w_tool * tm["tool_reward"]
            + w_format * fm["format_reward"]
            + w_diversity * div_r
            - w_penalty * tot_pen
        )
        scored.append({
            "total_reward": float(total_r),
            "outcome_reward": float(verified_outcome),
            "routing_reward": float(rm["routing_reward"]),
            "tool_reward": float(tm["tool_reward"]),
            "format_reward": float(fm["format_reward"]),
            "diversity_reward": div_r,
            "penalty": float(tot_pen),
            "details": {**tm, **fm, **rm},
        })

    advantages = compute_group_advantages_np([s["total_reward"] for s in scored])
    return scored, advantages


def _compute_completion_log_probs_jax(
    params: Dict[str, jnp.ndarray],
    prompts: jnp.ndarray,
    completion_ids: jnp.ndarray,
    buffers: Tuple[jnp.ndarray, jnp.ndarray],
    config: ModelConfigV5,
    pad_id: int = 0,
    memory_ids: Optional[jnp.ndarray] = None,
    mesh: Optional[Any] = None,
) -> jnp.ndarray:
    """Computes teacher-forced per-token log probabilities [G, L_c] under JAX training_rollout."""
    G, L_c = completion_ids.shape
    bos_pad = jnp.full((G, 1), -100, dtype=completion_ids.dtype)
    shifted_fb = (
        jnp.concatenate([bos_pad, completion_ids[:, :-1]], axis=1)
        if L_c > 1
        else bos_pad
    )
    logits = training_rollout(
        params=params,
        prompts=prompts,
        target_len=L_c,
        buffers=buffers,
        config=config,
        feedback_tokens=shifted_fb,
        sampling_p=1.0,
        pad_id=pad_id,
        repetition_penalty=1.0,
        targets=None,
        feedback_is_shifted=True,
        pure_teacher_forcing=True,
        deliberation_mode="teacher_forcing",
        mesh=mesh,
        memory_ids=memory_ids,
    )  # [G, L_c, V]
    log_probs = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
    safe_idx = jnp.maximum(completion_ids, 0)
    return jnp.take_along_axis(log_probs, safe_idx[:, :, None], axis=-1).squeeze(-1)


def grpo_policy_loss_jax(
    params: Dict[str, jnp.ndarray],
    ref_params: Dict[str, jnp.ndarray],
    prompts: jnp.ndarray,
    completion_ids: jnp.ndarray,
    advantages: jnp.ndarray,
    buffers: Tuple[jnp.ndarray, jnp.ndarray],
    config: ModelConfigV5,
    old_log_probs: Optional[jnp.ndarray] = None,
    clip_ratio: float = 0.20,
    kl_coef: float = 0.04,
    pad_id: int = 0,
    memory_ids: Optional[jnp.ndarray] = None,
    mesh: Optional[Any] = None,
) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
    """
    Pure JAX GRPO clipped surrogate loss + unbiased non-negative KL penalty,
    matching PyTorch `compute_grpo_loss` 1:1 with `memory_ids` Resonance injection support.
    """
    mask = (completion_ids != pad_id).astype(jnp.float32)  # [G, L_c]
    ref_tok_lp = jax.lax.stop_gradient(
        _compute_completion_log_probs_jax(
            params=ref_params,
            prompts=prompts,
            completion_ids=completion_ids,
            buffers=buffers,
            config=config,
            pad_id=pad_id,
            memory_ids=memory_ids,
            mesh=mesh,
        )
    )
    policy_tok_lp = _compute_completion_log_probs_jax(
        params=params,
        prompts=prompts,
        completion_ids=completion_ids,
        buffers=buffers,
        config=config,
        pad_id=pad_id,
        memory_ids=memory_ids,
        mesh=mesh,
    )

    old_lp = old_log_probs if old_log_probs is not None else jax.lax.stop_gradient(policy_tok_lp)
    log_ratio = jnp.clip(policy_tok_lp - old_lp, -10.0, 10.0)
    ratio = jnp.exp(log_ratio)

    adv = advantages.astype(jnp.float32)[:, None]  # [G, 1]
    surr1 = ratio * adv
    surr2 = jnp.clip(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio) * adv
    policy_loss_tok = -jnp.minimum(surr1, surr2)

    log_ref_ratio = jnp.clip(policy_tok_lp - ref_tok_lp, -10.0, 10.0)
    kl_div = jnp.exp(-log_ref_ratio) - 1.0 + log_ref_ratio

    denom = jnp.maximum(jnp.sum(mask, axis=-1), 1.0)
    seq_policy_loss = jnp.sum(policy_loss_tok * mask, axis=-1) / denom
    seq_kl = jnp.sum(kl_div * mask, axis=-1) / denom
    total_loss = jnp.mean(seq_policy_loss + kl_coef * seq_kl)

    metrics = {
        "policy_loss": jnp.mean(seq_policy_loss),
        "kl_div": jnp.mean(seq_kl),
        "mean_ratio": jnp.mean(ratio),
        "clip_fraction": jnp.mean((jnp.abs(ratio - 1.0) > clip_ratio).astype(jnp.float32)),
    }
    return total_loss, metrics
