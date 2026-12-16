#!/usr/bin/env python3
"""
CerebroSpheroid V5: EMA-Frozen Same-Model Privileged-SNR Teacher-Judge
======================================================================
Implements zero-external-API self-verification and trajectory selection for
ReST-EM / STaR rejection sampling (SFT) and GRPO tie-breaking / open-ended
reasoning without reward hacking at ~106M parameters:
  1. EMA-Frozen Teacher Isolation: Teacher parameters follow an exponential moving
     average of student parameters (default decay=0.999) with stop-gradient
     isolation so student updates never directly optimize the judge.
  2. Privileged SNR Grounding: Verification prompts always supply privileged
     ground truth, tool execution output, or multi-rollout majority consensus —
     blind ungrounded self-scoring is explicitly disallowed.
  3. Binary & Position-Swapped Pairwise Verification: Avoids noisy 1-10 scalar
     self-grades via log-prob / text PASS-vs-FAIL verdicts and symmetric (A,B)/(B,A)
     swapped pairwise comparisons to eliminate positional bias.
  4. Anti-Degeneration <think> Hygiene: Enforces AntiDegenerationGuardrails on
     both full trajectories and <think>...</think> spans to prevent verbosity/loop
     reward hacking.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
import os
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np
except ImportError:  # Pure-Python pre-push container without NumPy
    np = None  # type: ignore[assignment]

try:
    import jax
    import jax.numpy as jnp
except ImportError:  # Pure-Python CI environments without JAX installed
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

try:
    from src.cerebro_reward_model import (
        AntiDegenerationGuardrails,
        KnowledgeRoutingEvaluator,
        ProcessVerificationEvaluator,
        ProtocolAndFormattingEvaluator,
        ToolExecutionEvaluator,
        TrajectoryDiversityEvaluator,
    )
    from src.grpo_verifiers import MultiDomainTaskVerifier
except ImportError:  # Pure-Python fallback when NumPy reward module dependencies are unavailable
    AntiDegenerationGuardrails = None  # type: ignore[assignment,misc]
    KnowledgeRoutingEvaluator = None  # type: ignore[assignment,misc]
    ProcessVerificationEvaluator = None  # type: ignore[assignment,misc]
    ProtocolAndFormattingEvaluator = None  # type: ignore[assignment,misc]
    ToolExecutionEvaluator = None  # type: ignore[assignment,misc]
    TrajectoryDiversityEvaluator = None  # type: ignore[assignment,misc]
    MultiDomainTaskVerifier = None  # type: ignore[assignment,misc]

try:
    from src.corpus import encode_no_special, format_chatml_prompt, format_chatml_turn
except ImportError:  # Pure-Python fallback when optional parquet deps (pyarrow) are absent
    def encode_no_special(tokenizer: Any, text: str) -> List[int]:
        if hasattr(tokenizer, "encode"):
            try:
                return list(tokenizer.encode(text, add_special_tokens=False))
            except TypeError:
                return list(tokenizer.encode(text))
        return [abs(hash(w)) % 30000 + 3 for w in str(text or "").split()]

    def format_chatml_turn(role: str, content: str) -> str:
        r = str(role or "user").strip().lower()
        c = str(content or "").strip()
        return f"<|im_start|>{r}\n{c}<|im_end|>\n"

    def format_chatml_prompt(prompt: str, system: Optional[str] = None) -> str:
        raw_p = str(prompt or "")
        if raw_p.startswith("Document:\n"):
            return raw_p
        p = raw_p.strip()
        if p.startswith("stim "):
            p = p[5:].strip()
        if p.startswith("<stim>"):
            p = p[6:].strip()
        if p.endswith("</stim>"):
            p = p[:-7].strip()
        if not p or p == "Document:":
            return raw_p if p == "Document:" else p
        if "<|im_start|>" in p:
            if p.endswith("<|im_start|>assistant\n"):
                return p
            if p.rstrip().endswith("<|im_start|>assistant"):
                return p.rstrip() + "\n"
            if p.endswith("<|im_end|>\n"):
                return p + "<|im_start|>assistant\n"
            if p.rstrip().endswith("<|im_end|>"):
                return p.rstrip() + "\n<|im_start|>assistant\n"
            return p.rstrip() + "<|im_end|>\n<|im_start|>assistant\n"
        sys_block = format_chatml_turn("system", system) if (system and str(system).strip()) else ""
        return f"{sys_block}{format_chatml_turn('user', p)}<|im_start|>assistant\n"


HARD_VERIFIABLE_CATEGORIES = frozenset({
    "multi_step_math",
    "code_synthesis",
    "code_debugging",
    "algorithmic_trace",
    "logical_deduction",
    "structured_output",
    "instruction_constraints",
    "self_correction",
    "anti_sycophancy",
    "multi_hop_tool_chain",
    "lexical_dictionary",
    "system_info",
    "tool_calling",
    "factual_tool_required",
})


@dataclass
class SNRContext:
    """Privileged Signal-to-Noise Ratio anchors supplied exclusively to the frozen teacher."""

    ground_truth: str = ""
    tool_observations: str = ""
    consensus_answer: str = ""
    verifier_summary: str = ""
    task_category: str = "general_reasoning"

    def has_privileged_snr(self) -> bool:
        return any(
            bool(str(x or "").strip())
            for x in (
                self.ground_truth,
                self.tool_observations,
                self.consensus_answer,
                self.verifier_summary,
            )
        )

    def render_snr_block(self, max_chars: int = 1200) -> str:
        sections: List[str] = []
        if str(self.ground_truth or "").strip():
            sections.append(f"- Ground Truth Reference: {str(self.ground_truth).strip()[:450]}")
        if str(self.tool_observations or "").strip():
            sections.append(f"- Tool / Sandbox Observations: {str(self.tool_observations).strip()[:450]}")
        if str(self.verifier_summary or "").strip():
            sections.append(f"- Deterministic Verifier Summary: {str(self.verifier_summary).strip()[:250]}")
        if str(self.consensus_answer or "").strip():
            sections.append(f"- Rollout Majority Consensus: {str(self.consensus_answer).strip()[:250]}")
        if not sections:
            return "- No privileged SNR available."
        joined = "\n".join(sections)
        return joined[:max_chars]


def extract_think_and_answer(text: str) -> Tuple[str, str, bool]:
    """
    Splits a candidate completion into (think_body, visible_answer, has_balanced_think).
    Always keeps unclosed <think> traces flagged as unbalanced so lazy/truncated traces
    cannot pose as valid answers.
    """
    raw = str(text or "").strip()
    if "<think>" not in raw and "</think>" not in raw:
        return "", raw, True
    open_cnt = raw.count("<think>")
    close_cnt = raw.count("</think>")
    m = re.search(r"<think>(.*?)</think>", raw, flags=re.DOTALL)
    if m and open_cnt == close_cnt == 1:
        think_body = m.group(1).strip()
        visible = (raw[: m.start()] + "\n" + raw[m.end() :]).strip()
        return think_body, visible, True
    # Unbalanced or malformed <think>
    think_body = re.sub(r"</?think>", "", raw).strip()
    return think_body, "", False


def _extract_final_answer_anchor(text: str) -> str:
    _, visible, _ = extract_think_and_answer(text)
    body = visible or str(text or "").strip()
    if not body:
        return ""
    m_ans = re.search(r"(?:Answer|Final Answer|Result)\s*:\s*([^\n]+)", body, flags=re.IGNORECASE)
    if m_ans:
        return m_ans.group(1).strip()
    m_hash = re.search(r"####\s*([^\n]+)", body)
    if m_hash:
        return m_hash.group(1).strip()
    lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    return lines[-1][:160] if lines else body[:160]


def extract_majority_consensus(candidates: Sequence[Dict[str, Any]], min_votes: int = 2) -> str:
    """Finds a majority-vote final answer across student rollouts when gold GT is absent."""
    counts: Counter = Counter()
    canonical: Dict[str, str] = {}
    for cand in candidates:
        raw_txt = str(cand.get("text", "") if isinstance(cand, dict) else cand)
        ans = _extract_final_answer_anchor(raw_txt)
        if not ans:
            continue
        norm = re.sub(r"\s+", " ", ans.lower()).strip(" .,:;")
        if not norm:
            continue
        counts[norm] += 1
        canonical.setdefault(norm, ans)
    if not counts:
        return ""
    top_norm, top_freq = counts.most_common(1)[0]
    if top_freq >= max(1, int(min_votes)):
        return canonical[top_norm]
    return ""


def build_snr_context_from_sample(
    sample: Dict[str, Any],
    candidates: Optional[Sequence[Dict[str, Any]]] = None,
    scored: Optional[Sequence[Dict[str, Any]]] = None,
) -> SNRContext:
    """Builds privileged SNR context from ground truth, verifier/tool execution logs, and consensus vote."""
    gt = str(sample.get("ground_truth") or sample.get("answer") or sample.get("solution") or "").strip()
    expected_tc = str(sample.get("expected_tool_call") or "").strip()
    obs_parts: List[str] = []
    if expected_tc:
        obs_parts.append(f"ExpectedTool={expected_tc}")
    verifier_notes: List[str] = []
    if scored:
        for idx, s in enumerate(scored):
            det = s.get("details") or {}
            out_r = float(s.get("outcome_reward", 0.0))
            tool_out = str(det.get("tool_output") or det.get("tool_stdout") or "").strip()
            note = str(det.get("verifier_notes") or "").strip()
            if tool_out:
                obs_parts.append(f"Cand{idx}ToolOut={tool_out[:120]}")
            if note and note not in ("not_multi_domain",):
                verifier_notes.append(f"Cand{idx}:{note}(out={out_r:.2f})")
            elif out_r > 0.0:
                verifier_notes.append(f"Cand{idx}:out={out_r:.2f}")

    consensus = ""
    if not gt and candidates and len(candidates) >= 2:
        consensus = extract_majority_consensus(candidates, min_votes=2)

    return SNRContext(
        ground_truth=gt,
        tool_observations="; ".join(obs_parts),
        consensus_answer=consensus,
        verifier_summary="; ".join(verifier_notes[:4]),
        task_category=str(sample.get("category", "general_reasoning") or "general_reasoning"),
    )


def evaluate_think_hygiene(
    text: str,
    tokens: Optional[Sequence[int]] = None,
    tokenizer: Optional[Any] = None,
    max_think_tokens: int = 384,
    max_think_ratio: float = 0.78,
) -> Dict[str, float]:
    """
    Applies AntiDegenerationGuardrails specifically to <think>...</think> spans and
    visible final answers so small models cannot pad reasoning traces to game a self-judge.
    """
    think_body, visible_ans, balanced = extract_think_and_answer(text)
    if tokens is not None:
        full_toks = [int(t) for t in tokens if int(t) >= 0]
    elif tokenizer is not None and hasattr(tokenizer, "encode"):
        full_toks = encode_no_special(tokenizer, str(text or ""))
    else:
        full_toks = [abs(hash(w)) % 30000 + 3 for w in str(text or "").split()]

    if think_body:
        if tokenizer is not None and hasattr(tokenizer, "encode"):
            think_toks = encode_no_special(tokenizer, think_body)
        else:
            think_toks = [abs(hash(w)) % 30000 + 3 for w in think_body.split()]
    else:
        think_toks = []

    if AntiDegenerationGuardrails is not None:
        rep_pen = AntiDegenerationGuardrails.check_repetition_penalty(full_toks)
        think_rep_pen = AntiDegenerationGuardrails.check_repetition_penalty(think_toks, n=3, threshold=0.20)
        len_pen = AntiDegenerationGuardrails.check_length_penalty(
            len(full_toks), min_len=4 if not think_body else 12, max_len=max(512, max_think_tokens * 2)
        )
    else:
        def _rep_pen(toks: Sequence[int], n: int = 3, thresh: float = 0.25) -> float:
            if len(toks) < 16:
                return 0.0
            ng = [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]
            ratio = 1.0 - (len(set(ng)) / max(len(ng), 1))
            return float(min(2.0, (ratio - thresh) * 4.0)) if ratio > thresh else 0.0

        rep_pen = _rep_pen(full_toks, 3, 0.25)
        think_rep_pen = _rep_pen(think_toks, 3, 0.20)
        min_l = 4 if not think_body else 12
        max_l = max(512, max_think_tokens * 2)
        len_pen = (min_l - len(full_toks)) / float(min_l) if len(full_toks) < min_l else (
            min(2.0, (len(full_toks) - max_l) / float(max_l)) if len(full_toks) > max_l else 0.0
        )

    think_bloat_pen = 0.0
    if max_think_tokens > 0 and len(think_toks) > max_think_tokens:
        think_bloat_pen += min(1.5, float(len(think_toks) - max_think_tokens) / float(max(64, max_think_tokens)))
    if len(full_toks) >= 24 and think_toks:
        ratio = float(len(think_toks)) / float(max(1, len(full_toks)))
        if ratio > max_think_ratio:
            think_bloat_pen += min(1.0, (ratio - max_think_ratio) * 4.0)

    unbalanced_pen = 0.0 if balanced else 0.75
    empty_answer_pen = 0.65 if (think_body and not visible_ans.strip() and "<tool_call>" not in text) else 0.0
    total_pen = float(rep_pen + think_rep_pen + 0.5 * len_pen + think_bloat_pen + unbalanced_pen + empty_answer_pen)
    return {
        "think_penalty": total_pen,
        "rep_penalty": float(rep_pen),
        "think_rep_penalty": float(think_rep_pen),
        "think_bloat_penalty": float(think_bloat_pen),
        "unbalanced_penalty": float(unbalanced_pen),
        "empty_answer_penalty": float(empty_answer_pen),
        "think_tokens": float(len(think_toks)),
        "total_tokens": float(len(full_toks)),
        "has_balanced_think": 1.0 if balanced else 0.0,
    }


def update_ema_teacher_params(
    teacher_params: Any,
    student_params: Any,
    decay: float = 0.999,
) -> Any:
    """
    Updates frozen EMA teacher parameters from student parameters:
      theta_T <- decay * theta_T + (1 - decay) * theta_S
    Works identically on nested dicts/lists/tuples of NumPy or JAX arrays.
    """
    d = float(decay)
    if not (0.0 <= d <= 1.0):
        raise ValueError(f"EMA decay must be in [0.0, 1.0], got {decay}")

    def _update_leaf(t_leaf: Any, s_leaf: Any) -> Any:
        if t_leaf is None:
            if jnp is not None and isinstance(s_leaf, jax.Array):
                return jax.lax.stop_gradient(s_leaf.copy() if hasattr(s_leaf, "copy") else jnp.array(s_leaf))
            if np is not None and isinstance(s_leaf, np.ndarray):
                return s_leaf.copy()
            return s_leaf
        if jnp is not None and (isinstance(t_leaf, jax.Array) or isinstance(s_leaf, jax.Array)):
            t_arr = jnp.asarray(t_leaf)
            s_arr = jnp.asarray(s_leaf)
            if jnp.issubdtype(t_arr.dtype, jnp.floating) and jnp.issubdtype(s_arr.dtype, jnp.floating):
                upd = (d * t_arr.astype(jnp.float32) + (1.0 - d) * s_arr.astype(jnp.float32)).astype(t_arr.dtype)
                return jax.lax.stop_gradient(upd)
            return jax.lax.stop_gradient(s_arr)
        if np is not None and (isinstance(t_leaf, np.ndarray) or isinstance(s_leaf, np.ndarray)):
            t_np = np.asarray(t_leaf)
            s_np = np.asarray(s_leaf)
            if np.issubdtype(t_np.dtype, np.floating) and np.issubdtype(s_np.dtype, np.floating):
                return (d * t_np.astype(np.float32) + (1.0 - d) * s_np.astype(np.float32)).astype(t_np.dtype)
            return s_np.copy()
        if isinstance(t_leaf, (int, float)) and isinstance(s_leaf, (int, float)):
            return float(d * float(t_leaf) + (1.0 - d) * float(s_leaf))
        if isinstance(t_leaf, list) and isinstance(s_leaf, list):
            return [_update_leaf(a, b) for a, b in zip(t_leaf, s_leaf)]
        return s_leaf

    def _walk(t_node: Any, s_node: Any) -> Any:
        if isinstance(t_node, dict) and isinstance(s_node, dict):
            return {k: _walk(t_node.get(k), s_node[k]) for k in s_node.keys()}
        if isinstance(t_node, list) and isinstance(s_node, list):
            return [_walk(a, b) for a, b in zip(t_node, s_node)]
        if isinstance(t_node, tuple) and isinstance(s_node, tuple):
            return tuple(_walk(a, b) for a, b in zip(t_node, s_node))
        return _update_leaf(t_node, s_node)

    return _walk(teacher_params, student_params)


def build_snr_verification_prompt(
    user_prompt: str,
    candidate_text: str,
    snr: SNRContext,
    require_snr: bool = True,
) -> str:
    """
    Constructs a privileged-SNR binary verification prompt in ChatML.
    Refuses to construct ungrounded prompts when `require_snr=True`.
    """
    if require_snr and not snr.has_privileged_snr():
        raise ValueError("Privileged SNR context (ground_truth / tool_observations / consensus) is required.")
    sys_msg = (
        "You are a strict verification judge. Compare the candidate response against the "
        "privileged SNR reference evidence. Penalize factual errors, hallucinated tool calls, "
        "empty answers, or repetitive reasoning loops. Output strictly VERDICT: PASS or VERDICT: FAIL."
    )
    user_msg = (
        f"Task ({snr.task_category}):\n{str(user_prompt or '').strip()[:500]}\n\n"
        f"Privileged SNR Evidence:\n{snr.render_snr_block()}\n\n"
        f"Candidate Response:\n{str(candidate_text or '').strip()[:900]}"
    )
    return format_chatml_prompt(user_msg, system=sys_msg) + "VERDICT:"


def build_snr_pairwise_prompt(
    user_prompt: str,
    candidate_a: str,
    candidate_b: str,
    snr: SNRContext,
    require_snr: bool = True,
) -> str:
    """Constructs a privileged-SNR pairwise preference prompt ending with 'WINNER:'."""
    if require_snr and not snr.has_privileged_snr():
        raise ValueError("Privileged SNR context (ground_truth / tool_observations / consensus) is required.")
    sys_msg = (
        "You are a strict pairwise verifier. Using the privileged SNR reference evidence, "
        "decide whether Response A or Response B is more accurate, concise, and cleanly grounded. "
        "Output strictly WINNER: A or WINNER: B."
    )
    user_msg = (
        f"Task ({snr.task_category}):\n{str(user_prompt or '').strip()[:400]}\n\n"
        f"Privileged SNR Evidence:\n{snr.render_snr_block()}\n\n"
        f"[Response A]\n{str(candidate_a or '').strip()[:650]}\n\n"
        f"[Response B]\n{str(candidate_b or '').strip()[:650]}"
    )
    return format_chatml_prompt(user_msg, system=sys_msg) + "WINNER:"


def parse_binary_verdict(raw_output: Any) -> Tuple[Optional[bool], float]:
    """Parses string or calibrated score dict/float into `(is_pass, prob_score in [0,1])`."""
    if isinstance(raw_output, (int, float)):
        prob = max(0.0, min(1.0, float(raw_output)))
        return prob >= 0.5, prob
    if isinstance(raw_output, dict):
        if "prob" in raw_output:
            prob = max(0.0, min(1.0, float(raw_output["prob"])))
            return prob >= 0.5, prob
        if "pass_score" in raw_output and "fail_score" in raw_output:
            diff = float(raw_output["pass_score"]) - float(raw_output["fail_score"])
            prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, diff))))
            return prob >= 0.5, prob
        raw_output = raw_output.get("verdict") or raw_output.get("text") or ""

    txt = str(raw_output or "").strip().upper()
    if not txt:
        return None, 0.5
    if re.search(r"\b(FAIL|INCORRECT|WRONG|REJECT|NO)\b", txt) and not re.search(r"\bPASS\b", txt):
        return False, 0.0
    if re.search(r"\b(PASS|CORRECT|VALID|ACCEPT|YES)\b", txt):
        return True, 1.0
    if txt.startswith("1"):
        return True, 1.0
    if txt.startswith("0"):
        return False, 0.0
    return None, 0.5


def parse_pairwise_winner(raw_output: Any) -> str:
    """Parses pairwise judge output into 'A', 'B', or 'TIE'."""
    if isinstance(raw_output, dict):
        if "winner" in raw_output:
            raw_output = raw_output["winner"]
        elif "score_a" in raw_output and "score_b" in raw_output:
            diff = float(raw_output["score_a"]) - float(raw_output["score_b"])
            if abs(diff) < 1e-4:
                return "TIE"
            return "A" if diff > 0.0 else "B"
    txt = str(raw_output or "").strip().upper()
    if not txt:
        return "TIE"
    m = re.search(r"(?:WINNER\s*:?\s*)?\b([AB])\b", txt)
    if m:
        return m.group(1)
    if txt.startswith("A"):
        return "A"
    if txt.startswith("B"):
        return "B"
    return "TIE"


def verify_candidate_binary(
    user_prompt: str,
    candidate_text: str,
    snr: SNRContext,
    judge_fn: Callable[[str], Any],
    require_snr: bool = True,
) -> Dict[str, Any]:
    """Scores one candidate via binary privileged-SNR verification."""
    prompt = build_snr_verification_prompt(user_prompt, candidate_text, snr, require_snr=require_snr)
    raw = judge_fn(prompt)
    passed, prob = parse_binary_verdict(raw)
    return {
        "passed": bool(passed) if passed is not None else (prob >= 0.5),
        "score": float(prob),
        "raw": raw,
    }


def compare_candidates_pairwise_swapped(
    user_prompt: str,
    candidate_a: str,
    candidate_b: str,
    snr: SNRContext,
    pair_judge_fn: Callable[[str], Any],
    require_snr: bool = True,
) -> Dict[str, Any]:
    """
    Runs position-swapped pairwise comparison: (A, B) AND (B, A).
    Awards a decisive win (1.0, 0.0) or (0.0, 1.0) ONLY when both orderings agree;
    any position bias or ambiguity resolves strictly to (0.5, 0.5) tie.
    """
    p_fwd = build_snr_pairwise_prompt(user_prompt, candidate_a, candidate_b, snr, require_snr=require_snr)
    p_rev = build_snr_pairwise_prompt(user_prompt, candidate_b, candidate_a, snr, require_snr=require_snr)
    w_fwd = parse_pairwise_winner(pair_judge_fn(p_fwd))
    w_rev = parse_pairwise_winner(pair_judge_fn(p_rev))

    if w_fwd == "A" and w_rev == "B":
        return {"score_a": 1.0, "score_b": 0.0, "consistent": True, "winner": "A", "fwd": w_fwd, "rev": w_rev}
    if w_fwd == "B" and w_rev == "A":
        return {"score_a": 0.0, "score_b": 1.0, "consistent": True, "winner": "B", "fwd": w_fwd, "rev": w_rev}
    return {"score_a": 0.5, "score_b": 0.5, "consistent": False, "winner": "TIE", "fwd": w_fwd, "rev": w_rev}


class _BoundJAXSNRScorer:
    """Binds fixed-shape compiled JAX log-prob scorer to frozen EMA teacher weights."""

    def __init__(self, parent: "JAXSNRTeacherScorer", teacher_params: Any):
        self._parent = parent
        self._teacher_params = teacher_params

    def score_binary(self, prompt: str) -> Dict[str, float]:
        return self._parent.score_binary(self._teacher_params, prompt)

    def score_pairwise(self, prompt: str) -> Dict[str, Any]:
        return self._parent.score_pairwise(self._teacher_params, prompt)

    def __call__(self, prompt: str) -> Dict[str, Any]:
        if prompt.rstrip().endswith("WINNER:"):
            return self.score_pairwise(prompt)
        return self.score_binary(prompt)


class JAXSNRTeacherScorer:
    """
    Pure-JAX same-model log-prob teacher scorer with fixed shapes (zero XLA recompiles across EMA updates).
    Evaluates conditional log-probability margins between (" PASS" vs " FAIL") and (" A" vs " B").
    """

    def __init__(
        self,
        buffers: Any,
        config: Any,
        tokenizer: Any,
        max_prompt_len: int = 512,
        temperature: float = 1.0,
        margin_tie_tol: float = 0.05,
        mesh: Optional[Any] = None,
    ):
        if jax is None or jnp is None:
            raise RuntimeError("JAX is required to instantiate JAXSNRTeacherScorer.")
        from src.jax.v5_model import training_rollout

        self.buffers = buffers
        self.config = config
        self.tokenizer = tokenizer
        self.pad_id = getattr(tokenizer, "pad_token_id", 0) or 0
        self.max_prompt_len = max(64, int(max_prompt_len))
        self.temperature = max(1e-3, float(temperature))
        self.margin_tie_tol = float(margin_tie_tol)
        self.mesh = mesh

        self.pass_ids = encode_no_special(tokenizer, " PASS") or [1]
        self.fail_ids = encode_no_special(tokenizer, " FAIL") or [2]
        self.a_ids = encode_no_special(tokenizer, " A") or [1]
        self.b_ids = encode_no_special(tokenizer, " B") or [2]
        self.cand_len = max(len(self.pass_ids), len(self.fail_ids), len(self.a_ids), len(self.b_ids), 2)

        def _make_pair_arrs(ids_1: List[int], ids_2: List[int]) -> Tuple[np.ndarray, np.ndarray]:
            arr = np.full((2, self.cand_len), self.pad_id, dtype=np.int32)
            msk = np.zeros((2, self.cand_len), dtype=np.float32)
            for r_i, seq in enumerate((ids_1[: self.cand_len], ids_2[: self.cand_len])):
                if seq:
                    arr[r_i, : len(seq)] = np.asarray(seq, dtype=np.int32)
                    msk[r_i, : len(seq)] = 1.0
            return arr, msk

        self._bin_arr, self._bin_msk = _make_pair_arrs(self.pass_ids, self.fail_ids)
        self._pair_arr, self._pair_msk = _make_pair_arrs(self.a_ids, self.b_ids)

        @jax.jit
        def _eval_pair_logprobs(t_params, prompts_2x, cand_2x, mask_2x):
            bos_pad = jnp.full((2, 1), -100, dtype=cand_2x.dtype)
            shifted_fb = (
                jnp.concatenate([bos_pad, cand_2x[:, :-1]], axis=1)
                if cand_2x.shape[1] > 1
                else bos_pad
            )
            logits = training_rollout(
                params=jax.lax.stop_gradient(t_params),
                prompts=prompts_2x,
                target_len=cand_2x.shape[1],
                buffers=self.buffers,
                config=self.config,
                feedback_tokens=shifted_fb,
                sampling_p=1.0,
                pad_id=self.pad_id,
                repetition_penalty=1.0,
                targets=None,
                feedback_is_shifted=True,
                pure_teacher_forcing=True,
                deliberation_mode="teacher_forcing",
                mesh=self.mesh,
            )
            lp = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
            safe_idx = jnp.maximum(cand_2x, 0)
            tok_lp = jnp.take_along_axis(lp, safe_idx[:, :, None], axis=-1).squeeze(-1)
            denom = jnp.maximum(jnp.sum(mask_2x, axis=-1), 1.0)
            return jnp.sum(tok_lp * mask_2x, axis=-1) / denom

        self._eval_fn = _eval_pair_logprobs

    def _encode_prompt_2x(self, prompt_text: str) -> Any:
        ids = encode_no_special(self.tokenizer, prompt_text)
        if len(ids) > self.max_prompt_len:
            pref = min(64, self.max_prompt_len // 4)
            suff = self.max_prompt_len - pref
            ids = ids[:pref] + ids[-suff:]
        row = np.full((self.max_prompt_len,), self.pad_id, dtype=np.int32)
        if ids:
            row[: len(ids)] = np.asarray(ids, dtype=np.int32)
        return jnp.asarray(np.stack([row, row], axis=0), dtype=jnp.int32)

    def bind(self, teacher_params: Any) -> _BoundJAXSNRScorer:
        return _BoundJAXSNRScorer(self, teacher_params)

    def score_binary(self, teacher_params: Any, prompt_text: str) -> Dict[str, float]:
        p_2x = self._encode_prompt_2x(prompt_text)
        scores = np.asarray(
            jax.device_get(
                self._eval_fn(
                    teacher_params,
                    p_2x,
                    jnp.asarray(self._bin_arr, dtype=jnp.int32),
                    jnp.asarray(self._bin_msk, dtype=jnp.float32),
                )
            ),
            dtype=np.float32,
        )
        pass_lp = float(scores[0])
        fail_lp = float(scores[1])
        diff = max(-20.0, min(20.0, (pass_lp - fail_lp) / self.temperature))
        prob = 1.0 / (1.0 + math.exp(-diff))
        return {"prob": float(prob), "pass_score": pass_lp, "fail_score": fail_lp}

    def score_pairwise(self, teacher_params: Any, prompt_text: str) -> Dict[str, Any]:
        p_2x = self._encode_prompt_2x(prompt_text)
        scores = np.asarray(
            jax.device_get(
                self._eval_fn(
                    teacher_params,
                    p_2x,
                    jnp.asarray(self._pair_arr, dtype=jnp.int32),
                    jnp.asarray(self._pair_msk, dtype=jnp.float32),
                )
            ),
            dtype=np.float32,
        )
        sa = float(scores[0])
        sb = float(scores[1])
        diff = sa - sb
        winner = "TIE" if abs(diff) < self.margin_tie_tol else ("A" if diff > 0.0 else "B")
        return {"winner": winner, "score_a": sa, "score_b": sb, "margin": diff}


def make_jax_snr_teacher_scorer(
    buffers: Any,
    config: Any,
    tokenizer: Any,
    max_prompt_len: int = 512,
    temperature: float = 1.0,
    margin_tie_tol: float = 0.05,
    mesh: Optional[Any] = None,
) -> JAXSNRTeacherScorer:
    """Factory for fixed-shape XLA-compiled same-model EMA SNR teacher scorer."""
    return JAXSNRTeacherScorer(
        buffers=buffers,
        config=config,
        tokenizer=tokenizer,
        max_prompt_len=max_prompt_len,
        temperature=temperature,
        margin_tie_tol=margin_tie_tol,
        mesh=mesh,
    )


def _compute_advantages_np(rewards: Sequence[float], eps: float = 1e-6) -> Any:
    vals = [float(r) for r in rewards]
    if np is not None:
        arr = np.asarray(vals, dtype=np.float32)
        if arr.size == 0:
            return arr
        std = float(np.std(arr))
        if std <= eps:
            return np.zeros_like(arr)
        return (arr - float(np.mean(arr))) / std
    if not vals:
        return []
    mean_v = sum(vals) / float(len(vals))
    var_v = sum((x - mean_v) ** 2 for x in vals) / float(len(vals))
    std_v = math.sqrt(var_v)
    if std_v <= eps:
        return [0.0 for _ in vals]
    return [(x - mean_v) / std_v for x in vals]


def _score_deterministic_pure_np(
    candidates: Sequence[Dict[str, Any]],
    task_category: str,
    ground_truth: Optional[str] = None,
    expected_tool_call: Optional[str] = None,
    verifier_spec: Optional[Dict[str, Any]] = None,
    difficulty: int = 1,
) -> Tuple[List[Dict[str, Any]], Any]:
    """Deterministic group scorer supporting both NumPy reward modules and bare pure-Python fallback."""
    if np is None or MultiDomainTaskVerifier is None:
        scored_fb: List[Dict[str, Any]] = []
        gt_s = str(ground_truth or "").strip().lower()
        for cand in candidates:
            text = str(cand.get("text", ""))
            ans = _extract_final_answer_anchor(text).lower()
            out_r = 1.0 if (gt_s and (gt_s == ans or gt_s in ans)) else 0.0
            scored_fb.append({"total_reward": out_r, "outcome_reward": out_r, "penalty": 0.0, "details": {}})
        return scored_fb, _compute_advantages_np([s["total_reward"] for s in scored_fb])
    tool_eval = ToolExecutionEvaluator()
    token_lists = [list(c.get("tokens", [])) for c in candidates]
    div_bonuses = TrajectoryDiversityEvaluator.evaluate_group_diversity(token_lists, candidate_embeddings=None)
    scored: List[Dict[str, Any]] = []
    for idx, cand in enumerate(candidates):
        text = str(cand.get("text", ""))
        toks = list(cand.get("tokens", []))
        tm = tool_eval.evaluate_tool_execution(text=text, ground_truth=ground_truth, expected_tool_call=expected_tool_call)
        fm = ProtocolAndFormattingEvaluator.evaluate_protocol_and_formatting(text=text, task_category=task_category)
        pm = ProcessVerificationEvaluator.evaluate_process_and_verification(text=text, ground_truth=ground_truth, task_category=task_category)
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
        len_pen = AntiDegenerationGuardrails.check_length_penalty(len(toks), min_len=4 if str(task_category).lower() == "structured_output" else 16)
        tot_pen = rep_pen + len_pen

        if dm["is_multi_domain"]:
            verified_outcome = dm["outcome_reward"]
        elif rm["is_knowledge_routing"]:
            verified_outcome = rm["verified_outcome"]
        elif task_category == "tool_calling":
            verified_outcome = 1.0 if tm["tool_matches_ground_truth"] else 0.0
        else:
            verified_outcome = max(pm["outcome_reward"], 1.0 if tm["tool_matches_ground_truth"] else 0.0)

        div_r = float(div_bonuses[idx]) if idx < len(div_bonuses) else 0.0
        total_r = (
            1.50 * verified_outcome
            + 1.00 * rm["routing_reward"]
            + 1.00 * dm["domain_reward"]
            + 0.40 * dm["reasoning_quality"]
            + 1.00 * tm["tool_reward"]
            + 0.30 * fm["format_reward"]
            + 0.25 * pm["process_reward"]
            + 0.20 * div_r
            - 0.50 * tot_pen
        )
        scored.append({
            "total_reward": float(total_r),
            "outcome_reward": float(verified_outcome),
            "penalty": float(tot_pen),
            "details": {**pm, **tm, **fm, **rm, **dm},
        })
    return scored, _compute_advantages_np([s["total_reward"] for s in scored])


def score_group_with_snr_teacher(
    user_prompt: str,
    candidates: Sequence[Dict[str, Any]],
    scored: List[Dict[str, Any]],
    snr: SNRContext,
    teacher_scorer: Optional[Any] = None,
    tokenizer: Optional[Any] = None,
    teacher_weight: float = 0.35,
    max_think_tokens: int = 384,
    pairwise_tiebreak: bool = True,
    task_category: str = "",
) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    """
    Augments deterministic verifier scores with:
      1. Anti-degeneration <think> hygiene penalties.
      2. Privileged-SNR binary verification from the EMA-frozen teacher.
      3. Position-swapped pairwise tie-breaking when candidates tie on deterministic outcome
         or belong to open-ended reasoning tasks.
    Hard verifiable outcomes always remain the primary signal for math/code/tool domains.
    """
    cat = str(task_category or snr.task_category or "").strip().lower()
    is_hard_verifiable = cat in HARD_VERIFIABLE_CATEGORIES
    eff_weight = float(max(0.0, teacher_weight))
    if is_hard_verifiable:
        eff_weight = min(eff_weight, 0.30)

    def _call_binary(p: str) -> Any:
        if teacher_scorer is None:
            return 0.5
        if hasattr(teacher_scorer, "score_binary"):
            return teacher_scorer.score_binary(p)
        return teacher_scorer(p)

    def _call_pair(p: str) -> Any:
        if teacher_scorer is None:
            return "TIE"
        if hasattr(teacher_scorer, "score_pairwise"):
            return teacher_scorer.score_pairwise(p)
        return teacher_scorer(p)

    n = len(candidates)
    pairwise_bonuses = [0.0] * n
    snr_scores = [0.5] * n
    hygienes: List[Dict[str, float]] = []

    for i, cand in enumerate(candidates):
        txt = str(cand.get("text", ""))
        toks = cand.get("tokens")
        hyg = evaluate_think_hygiene(
            txt,
            tokens=toks,
            tokenizer=tokenizer,
            max_think_tokens=max_think_tokens,
        )
        hygienes.append(hyg)
        if teacher_scorer is not None and snr.has_privileged_snr():
            vres = verify_candidate_binary(user_prompt, txt, snr, _call_binary, require_snr=True)
            snr_scores[i] = float(vres["score"])

    # Position-swapped pairwise comparison on tied outcomes or open-ended groups
    if pairwise_tiebreak and teacher_scorer is not None and snr.has_privileged_snr() and n >= 2:
        outcomes = [float(s.get("outcome_reward", 0.0)) for s in scored]
        top_out = max(outcomes) if outcomes else 0.0
        tied_indices = [i for i, o in enumerate(outcomes) if abs(o - top_out) < 1e-4]
        compare_indices = tied_indices if len(tied_indices) >= 2 else (list(range(n)) if not is_hard_verifiable else [])
        if len(compare_indices) >= 2:
            # Anchor round-robin against first 3 tied candidates to bound compute to O(G)
            wins = {i: 0.0 for i in compare_indices}
            pair_count = {i: 0 for i in compare_indices}
            for pos_a in range(len(compare_indices)):
                idx_a = compare_indices[pos_a]
                idx_b = compare_indices[(pos_a + 1) % len(compare_indices)]
                if idx_a == idx_b:
                    continue
                cmp_res = compare_candidates_pairwise_swapped(
                    user_prompt,
                    str(candidates[idx_a].get("text", "")),
                    str(candidates[idx_b].get("text", "")),
                    snr,
                    _call_pair,
                    require_snr=True,
                )
                wins[idx_a] += float(cmp_res["score_a"])
                wins[idx_b] += float(cmp_res["score_b"])
                pair_count[idx_a] += 1
                pair_count[idx_b] += 1
            for idx_k in compare_indices:
                if pair_count[idx_k] > 0:
                    pairwise_bonuses[idx_k] = (wins[idx_k] / float(pair_count[idx_k])) - 0.5

    updated_scored: List[Dict[str, Any]] = []
    for i, base in enumerate(scored):
        entry = dict(base)
        think_pen = float(hygienes[i]["think_penalty"])
        snr_centered = (snr_scores[i] - 0.5) * 2.0  # [-1, +1]
        pair_bonus = float(pairwise_bonuses[i])      # [-0.5, +0.5]
        teacher_adj = eff_weight * (0.70 * snr_centered + 0.60 * pair_bonus)
        entry["snr_teacher_score"] = float(snr_scores[i])
        entry["snr_pairwise_bonus"] = float(pair_bonus)
        entry["think_penalty"] = think_pen
        entry["total_reward"] = float(base.get("total_reward", 0.0)) + teacher_adj - 0.45 * think_pen
        updated_scored.append(entry)

    adv = _compute_advantages_np([s["total_reward"] for s in updated_scored])
    return updated_scored, adv


def filter_rest_em_trajectories(
    records: Sequence[Dict[str, Any]],
    rollout_fn: Optional[Callable[[str, int], Sequence[Dict[str, Any]]]] = None,
    teacher_scorer: Optional[Any] = None,
    tokenizer: Optional[Any] = None,
    n_rollouts: int = 4,
    min_outcome: float = 0.5,
    min_snr_score: float = 0.45,
    max_think_tokens: int = 384,
    max_think_penalty: float = 0.85,
    require_snr: bool = True,
    out_jsonl_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Option A — ReST-EM / STaR Rejection Sampling Filter for SFT:
      1. Generates or ingests N rollouts per prompt.
      2. Scores candidates with deterministic multi-domain verifiers (`MultiDomainTaskVerifier`).
      3. Evaluates privileged-SNR teacher verification + position-swapped tie-breaking +
         `<think>` anti-degeneration guardrails.
      4. Emits ChatML-formatted winning trajectories ready for SFT (`--rest_em_jsonl`).
    """
    filtered: List[Dict[str, Any]] = []
    for rec in records:
        raw_prompt = str(rec.get("prompt") or rec.get("question") or rec.get("problem") or "").strip()
        if not raw_prompt:
            continue
        chatml_p = format_chatml_prompt(raw_prompt)
        raw_cands = rec.get("candidates") or rec.get("rollouts")
        if raw_cands is None:
            if rollout_fn is None:
                continue
            raw_cands = rollout_fn(chatml_p, max(1, int(n_rollouts)))

        cands: List[Dict[str, Any]] = []
        for c in raw_cands:
            if isinstance(c, dict):
                txt = str(c.get("text", "")).strip()
                toks = c.get("tokens")
            else:
                txt = str(c or "").strip()
                toks = None
            if not txt:
                continue
            if toks is None:
                toks = encode_no_special(tokenizer, txt) if (tokenizer is not None and hasattr(tokenizer, "encode")) else [abs(hash(w)) % 30000 + 3 for w in txt.split()]
            cands.append({"text": txt, "tokens": list(toks)})

        if not cands:
            continue

        cat = str(rec.get("category", "general_reasoning") or "general_reasoning")
        gt = rec.get("ground_truth") or rec.get("answer") or rec.get("solution")
        exp_tc = rec.get("expected_tool_call")
        v_spec = rec.get("verifier_spec")
        diff = int(rec.get("difficulty", 1))

        scored, _ = _score_deterministic_pure_np(
            candidates=cands,
            task_category=cat,
            ground_truth=gt,
            expected_tool_call=exp_tc,
            verifier_spec=v_spec,
            difficulty=diff,
        )
        snr = build_snr_context_from_sample(rec, candidates=cands, scored=scored)
        if require_snr and not snr.has_privileged_snr():
            # Allow open-ended/self-consistent candidates only if majority consensus formed across rollouts
            continue

        scored, _ = score_group_with_snr_teacher(
            user_prompt=raw_prompt,
            candidates=cands,
            scored=scored,
            snr=snr,
            teacher_scorer=teacher_scorer,
            tokenizer=tokenizer,
            teacher_weight=0.40,
            max_think_tokens=max_think_tokens,
            pairwise_tiebreak=True,
            task_category=cat,
        )

        cat_l = cat.strip().lower()
        is_hard = cat_l in HARD_VERIFIABLE_CATEGORIES
        eligible: List[Tuple[float, int]] = []
        for idx, (cand, s) in enumerate(zip(cands, scored)):
            if float(s.get("think_penalty", 0.0)) > max_think_penalty:
                continue
            out_r = float(s.get("outcome_reward", 0.0))
            if is_hard and out_r < min_outcome:
                continue
            if teacher_scorer is not None and snr.has_privileged_snr():
                if float(s.get("snr_teacher_score", 0.5)) < min_snr_score:
                    continue
            elif not is_hard and out_r < min_outcome and not snr.consensus_answer:
                continue
            eligible.append((float(s.get("total_reward", 0.0)), idx))

        if not eligible:
            continue
        eligible.sort(key=lambda x: x[0], reverse=True)
        best_score, best_idx = eligible[0]
        best_cand = cands[best_idx]
        best_meta = scored[best_idx]
        filtered.append({
            "prompt": chatml_p,
            "response": best_cand["text"],
            "messages": [
                {"role": "user", "content": raw_prompt},
                {"role": "assistant", "content": best_cand["text"]},
            ],
            "category": cat,
            "verifier_outcome": float(best_meta.get("outcome_reward", 0.0)),
            "snr_teacher_score": float(best_meta.get("snr_teacher_score", 0.5)),
            "think_penalty": float(best_meta.get("think_penalty", 0.0)),
            "total_reward": float(best_score),
            "_dataset": "rest_em_snr_sft",
        })

    if out_jsonl_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_jsonl_path)), exist_ok=True)
        with open(out_jsonl_path, "w", encoding="utf-8") as wf:
            for item in filtered:
                wf.write(json.dumps(item, ensure_ascii=False) + "\n")
    return filtered


def parse_snr_filter_args(args_list: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CerebroSpheroid V5 Same-Model Privileged-SNR ReST-EM Trajectory Filter"
    )
    parser.add_argument("--input_jsonl", "--input-jsonl", dest="input_jsonl", type=str, required=True, help="Input JSONL containing prompts and optional candidate rollouts")
    parser.add_argument("--output_jsonl", "--output-jsonl", dest="output_jsonl", type=str, required=True, help="Output ChatML ReST-EM SFT JSONL path")
    parser.add_argument("--min_outcome", "--min-outcome", dest="min_outcome", type=float, default=0.5, help="Minimum deterministic outcome score for verifiable categories (default: 0.5)")
    parser.add_argument("--min_snr_score", "--min-snr-score", dest="min_snr_score", type=float, default=0.45, help="Minimum EMA teacher binary SNR verification score (default: 0.45)")
    parser.add_argument("--max_think_tokens", "--max-think-tokens", dest="max_think_tokens", type=int, default=384, help="Maximum <think> token budget before degeneration penalty (default: 384)")
    return parser.parse_args(args_list)


def main() -> None:
    args = parse_snr_filter_args()
    with open(args.input_jsonl, "r", encoding="utf-8") as rf:
        rows = [json.loads(line) for line in rf if line.strip()]
    kept = filter_rest_em_trajectories(
        records=rows,
        min_outcome=args.min_outcome,
        min_snr_score=args.min_snr_score,
        max_think_tokens=args.max_think_tokens,
        out_jsonl_path=args.output_jsonl,
    )
    print(f"✅ ReST-EM SNR Filter complete: kept {len(kept)}/{len(rows)} verified trajectories -> {args.output_jsonl}")


__all__ = [
    "HARD_VERIFIABLE_CATEGORIES",
    "JAXSNRTeacherScorer",
    "SNRContext",
    "build_snr_context_from_sample",
    "build_snr_pairwise_prompt",
    "build_snr_verification_prompt",
    "compare_candidates_pairwise_swapped",
    "evaluate_think_hygiene",
    "extract_majority_consensus",
    "extract_think_and_answer",
    "filter_rest_em_trajectories",
    "make_jax_snr_teacher_scorer",
    "parse_binary_verdict",
    "parse_pairwise_winner",
    "parse_snr_filter_args",
    "score_group_with_snr_teacher",
    "update_ema_teacher_params",
    "verify_candidate_binary",
]


if __name__ == "__main__":
    main()
