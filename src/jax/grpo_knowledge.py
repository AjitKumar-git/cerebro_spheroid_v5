#!/usr/bin/env python3
"""
🧠 CerebroSpheroid V5 (JAX): Multi-Domain RLVR & Knowledge-Routing GRPO Engine
===============================================================================
Provides full JAX/TPU parity with the PyTorch GRPO reward-shaping pipeline across
both Tri-Pillar world-knowledge routing AND deep multi-domain verifiable tasks
(multi-step math, sandboxed code synthesis & debugging, algorithmic tracing,
logical deduction, structured JSON output, instruction constraints, self-correction,
anti-sycophancy, and multi-hop tool chains):
  - `score_multi_domain_group_rollouts` (aliased as `score_knowledge_group_rollouts`):
    deterministic multi-domain + knowledge-routing group scoring shared 1:1 with PyTorch.
  - `compute_group_advantages_np`: standardized GRPO group advantages + zero-variance flag.
  - `grpo_policy_loss_jax`: pure JAX differentiable clipped-surrogate GRPO loss with KL
    penalty against a frozen reference policy, supporting `memory_ids` Resonance injection
    and multi-epoch `old_log_probs`.
  - `compute_old_log_probs_jax`: caches reference rollout log-probs for multi-epoch GRPO.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from src.cerebro_reward_model import (
    AntiDegenerationGuardrails,
    KnowledgeRoutingEvaluator,
    ProcessVerificationEvaluator,
    ProtocolAndFormattingEvaluator,
    ToolExecutionEvaluator,
    TrajectoryDiversityEvaluator,
)
from src.grpo_verifiers import AdaptiveCurriculumSampler, MultiDomainTaskVerifier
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


def has_informative_group_variance(rewards: List[float], eps: float = 1e-6) -> bool:
    """Returns True when a rollout group has non-degenerate reward variance for GRPO updates."""
    if len(rewards) < 2:
        return False
    return float(np.std(np.asarray(rewards, dtype=np.float32))) > eps


def _evaluate_manifold_exploration_np(state_arr: np.ndarray) -> float:
    """Pure-NumPy parity mirror of ConcentricManifoldExplorer.evaluate_manifold_exploration."""
    arr = np.asarray(state_arr, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[0] < 2:
        return 0.0
    K = arr.shape[0]
    try:
        s = np.linalg.svd(arr, compute_uv=False)
        p = (s ** 2) / (float(np.sum(s ** 2)) + 1e-12)
        entropy = -float(np.sum(p * np.log(p + 1e-12)))
        eff_rank = float(np.exp(entropy))
        rank_score = min(1.0, eff_rank / max(1.0, K * 0.65))
    except Exception:
        rank_score = 0.0
    diffs = np.linalg.norm(arr[1:] - arr[:-1], axis=-1)
    norms = np.linalg.norm(arr[:-1], axis=-1) + 1e-8
    rel_flow = float(np.mean(diffs / norms))
    flow_score = min(1.0, rel_flow / 0.5)
    return float(max(0.0, min(1.0, 0.55 * rank_score + 0.45 * flow_score)))


def _evaluate_embedding_diversity_np(embs: np.ndarray) -> List[float]:
    """Pure-NumPy parity mirror of cosine embedding diversity across G rollouts."""
    arr = np.asarray(embs, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 2:
        return [0.0] * (arr.shape[0] if arr.ndim >= 1 else 0)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True) + 1e-8
    normed = arr / norms
    sim = normed @ normed.T
    G = arr.shape[0]
    out: List[float] = []
    for i in range(G):
        others = [float(sim[i, j]) for j in range(G) if j != i]
        mean_sim = sum(others) / max(1, len(others))
        out.append(float(max(0.0, min(1.0, 1.0 - mean_sim))))
    return out


def score_multi_domain_group_rollouts(
    candidates: List[Dict[str, Any]],
    task_category: str,
    ground_truth: Optional[str] = None,
    expected_tool_call: Optional[str] = None,
    verifier_spec: Optional[Dict[str, Any]] = None,
    difficulty: int = 1,
    dispatcher: Optional[Any] = None,
    w_outcome: float = 1.50,
    w_routing: float = 1.00,
    w_domain: float = 1.00,
    w_reasoning: float = 0.40,
    w_tool_exec: float = 1.00,
    w_format: float = 0.30,
    w_process: float = 0.25,
    w_curiosity: float = 0.20,
    w_manifold: float = 0.15,
    w_diversity: float = 0.20,
    w_penalty: float = 0.50,
) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    """
    Framework-agnostic GRPO group scorer usable directly on JAX TPU rollouts across
    all Tri-Pillar world-knowledge modes AND deep multi-domain RLVR tasks.
    Each candidate dict requires: {'text': str, 'tokens': List[int]} and may optionally
    include 'hidden' (np.ndarray [D]), 'state' (np.ndarray [K, D]), and 'curiosity' (float).
    Returns (scored_candidates, group_advantages_np).
    """
    tool_eval = ToolExecutionEvaluator(dispatcher=dispatcher)
    token_lists = [list(c["tokens"]) for c in candidates]
    div_bonuses = TrajectoryDiversityEvaluator.evaluate_group_diversity(token_lists, candidate_embeddings=None)

    # Blend optional hidden-state cosine diversity to match PyTorch score_group_rollouts
    hidden_list = [c.get("hidden") for c in candidates if c.get("hidden") is not None]
    if len(hidden_list) == len(candidates) and len(candidates) >= 2:
        emb_divs = _evaluate_embedding_diversity_np(np.stack([np.asarray(h, dtype=np.float32) for h in hidden_list], axis=0))
        div_bonuses = [0.5 * float(d_tok) + 0.5 * float(d_emb) for d_tok, d_emb in zip(div_bonuses, emb_divs)]

    is_strict_json = (
        str(task_category or "").strip().lower() == "structured_output"
        and bool((verifier_spec or {}).get("strict_json_only", False))
    )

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
        pm = ProcessVerificationEvaluator.evaluate_process_and_verification(
            text=text,
            ground_truth=ground_truth,
            task_category=task_category,
        )
        rm = KnowledgeRoutingEvaluator.evaluate_routing(
            text=text,
            task_category=task_category,
            ground_truth=ground_truth,
            tool_metrics=tm,
            expected_tool_call=expected_tool_call,
        )
        dm = MultiDomainTaskVerifier.evaluate(
            text=text,
            task_category=task_category,
            ground_truth=ground_truth,
            verifier_spec=verifier_spec,
            tool_metrics=tm,
            difficulty=difficulty,
        )
        rep_pen = AntiDegenerationGuardrails.check_repetition_penalty(toks)
        len_pen = AntiDegenerationGuardrails.check_length_penalty(
            len(toks),
            min_len=4 if is_strict_json else 16,
        )
        tot_pen = rep_pen + len_pen

        # 1:1 parity with PyTorch CerebroExplorationRewardModel.score_single_trajectory
        eff_w_tool = w_tool_exec
        if dm["is_multi_domain"]:
            verified_outcome = dm["outcome_reward"]
            if task_category != "multi_hop_tool_chain":
                eff_w_tool = 0.0
        elif rm["is_knowledge_routing"]:
            verified_outcome = rm["verified_outcome"]
            if task_category != "factual_tool_required":
                eff_w_tool = 0.0
        elif task_category == "tool_calling":
            verified_outcome = 1.0 if tm["tool_matches_ground_truth"] else 0.0
        elif task_category in ("sensory_kv_grounded_answer", "sensory_kv_needle_grounding", "factual_conceptual"):
            verified_outcome = pm["outcome_reward"]
            eff_w_tool = 0.0
        elif task_category == "pulsating_waiting_loop":
            text_l = text.lower()
            valid_wait = (
                fm["waiting_cues"] > 0.0
                and not tm["has_tool_call"]
                and "<tool_response>" not in text_l
                and "the answer is" not in text_l
            )
            verified_outcome = 1.0 if valid_wait else 0.0
            eff_w_tool = 0.0
        else:
            verified_outcome = max(pm["outcome_reward"], 1.0 if tm["tool_matches_ground_truth"] else 0.0)

        eff_w_format = 0.0 if is_strict_json else w_format
        eff_w_process = 0.0 if is_strict_json else w_process
        div_r = float(div_bonuses[idx]) if idx < len(div_bonuses) else 0.0
        cur_r = float(cand.get("curiosity", 0.0)) if cand.get("curiosity") is not None else 0.0
        man_r = _evaluate_manifold_exploration_np(cand["state"]) if cand.get("state") is not None else 0.0

        total_r = (
            w_outcome * verified_outcome
            + w_routing * rm["routing_reward"]
            + w_domain * dm["domain_reward"]
            + w_reasoning * dm["reasoning_quality"]
            + eff_w_tool * tm["tool_reward"]
            + eff_w_format * fm["format_reward"]
            + eff_w_process * pm["process_reward"]
            + w_curiosity * cur_r
            + w_manifold * man_r
            + w_diversity * div_r
            - w_penalty * tot_pen
        )
        scored.append({
            "total_reward": float(total_r),
            "outcome_reward": float(verified_outcome),
            "routing_reward": float(rm["routing_reward"]),
            "domain_reward": float(dm["domain_reward"]),
            "reasoning_quality": float(dm["reasoning_quality"]),
            "tool_reward": float(tm["tool_reward"]),
            "format_reward": float(fm["format_reward"]),
            "process_reward": float(pm["process_reward"]),
            "curiosity_novelty": cur_r,
            "manifold_exploration": man_r,
            "diversity_reward": div_r,
            "penalty": float(tot_pen),
            "details": {**pm, **tm, **fm, **rm, **dm},
        })

    advantages = compute_group_advantages_np([s["total_reward"] for s in scored])
    return scored, advantages


# Backward-compatible alias for Pillar 3 callers & tests
score_knowledge_group_rollouts = score_multi_domain_group_rollouts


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


def compute_old_log_probs_jax(
    params: Dict[str, jnp.ndarray],
    prompts: jnp.ndarray,
    completion_ids: jnp.ndarray,
    buffers: Tuple[jnp.ndarray, jnp.ndarray],
    config: ModelConfigV5,
    pad_id: int = 0,
    memory_ids: Optional[jnp.ndarray] = None,
    mesh: Optional[Any] = None,
) -> jnp.ndarray:
    """Computes stop-gradient rollout policy log-probs for multi-epoch clipped GRPO updates."""
    return jax.lax.stop_gradient(
        _compute_completion_log_probs_jax(
            params=params,
            prompts=prompts,
            completion_ids=completion_ids,
            buffers=buffers,
            config=config,
            pad_id=pad_id,
            memory_ids=memory_ids,
            mesh=mesh,
        )
    )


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
    mask = ((completion_ids != pad_id) & (completion_ids >= 0)).astype(jnp.float32)  # [G, L_c]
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

    valid_tok_denom = jnp.maximum(jnp.sum(mask), 1.0)
    metrics = {
        "policy_loss": jnp.mean(seq_policy_loss),
        "kl_div": jnp.mean(seq_kl),
        "mean_ratio": jnp.sum(ratio * mask) / valid_tok_denom,
        "clip_fraction": jnp.sum((jnp.abs(ratio - 1.0) > clip_ratio).astype(jnp.float32) * mask) / valid_tok_denom,
    }
    return total_loss, metrics


__all__ = [
    "AdaptiveCurriculumSampler",
    "MultiDomainTaskVerifier",
    "compute_group_advantages_np",
    "compute_old_log_probs_jax",
    "grpo_policy_loss_jax",
    "has_informative_group_variance",
    "score_knowledge_group_rollouts",
    "score_multi_domain_group_rollouts",
]
