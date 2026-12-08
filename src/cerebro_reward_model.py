"""
🧠 CerebroSpheroid V5: Exploration-Augmented Reward Engine
==========================================================
Provides an active intrinsic-motivation and exploration-driven reward model
designed specifically for CerebroSpheroid V5 reinforcement learning (PPO / GRPO).

Core Pillars:
1. Random Network Distillation (RND) Curiosity:
   - Measures representation novelty via prediction error of a fixed random target network.
   - Decays naturally as the policy masters familiar reasoning spaces, incentivizing novel paths.
2. Concentric Manifold Volumetric Exploration:
   - Evaluates active effective rank across the 16/32 concentric spherical shells.
   - Rewards non-degenerate radial wave convection and shell entropy to prevent latent mode collapse.
3. Group Trajectory Diversity (GRPO Intra-Group Dispersion):
   - Rewards pairwise semantic and n-gram divergence among parallel candidate rollouts for a prompt.
4. Process & Self-Verification Grounding:
   - Rewards active cognitive exploration (hypothesis testing, alternative paths, sanity checks)
     while verifying final correctness against ground truth.
5. Anti-Degeneration Guardrails:
   - Penalizes repetitive stuttering loops, runaway verbosity, and character gibberish.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from src.grpo_verifiers import MultiDomainTaskVerifier


def _gelu_np(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * (x ** 3))))


def _gelu_grad_np(x: np.ndarray) -> np.ndarray:
    c = math.sqrt(2.0 / math.pi)
    u = c * (x + 0.044715 * (x ** 3))
    t = np.tanh(u)
    du = c * (1.0 + 3.0 * 0.044715 * (x ** 2))
    return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * du


def _orthogonal_init(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    a = rng.standard_normal((rows, cols)).astype(np.float32)
    u, _, vt = np.linalg.svd(a, full_matrices=False)
    q = u if u.shape == (rows, cols) else vt
    return q.astype(np.float32)


class RunningMeanStd:
    """Tracks running mean and standard deviation for reward normalization (Welford's algorithm)."""

    def __init__(self, epsilon: float = 1e-4, shape: Tuple[int, ...] = ()):
        self.mean = np.zeros(shape, dtype=np.float32)
        self.var = np.ones(shape, dtype=np.float32)
        self.count = float(epsilon)

    def update(self, x: Any) -> None:
        x_f = np.asarray(x, dtype=np.float32)
        if x_f.size == 0 or (x_f.ndim > 0 and x_f.shape[0] == 0):
            return
        if x_f.ndim == 0:
            x_f = x_f.reshape(1)
        batch_mean = np.mean(x_f, axis=0)
        batch_var = np.var(x_f, axis=0)
        batch_count = int(x_f.shape[0])

        delta = batch_mean - self.mean
        total_count = self.count + batch_count

        self.mean = self.mean + delta * batch_count / total_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta ** 2) * self.count * batch_count / total_count
        self.var = (m2 / total_count).astype(np.float32)
        self.count = total_count

    def normalize(self, x: Any, clamp_min: float = -5.0, clamp_max: float = 5.0) -> np.ndarray:
        x_f = np.asarray(x, dtype=np.float32)
        std = np.sqrt(self.var + 1e-8)
        normed = (x_f - self.mean) / std
        return np.clip(normed, clamp_min, clamp_max).astype(np.float32)


class RNDTargetNetwork:
    """Frozen random target network mapping representations into an arbitrary embedding space (pure NumPy)."""

    def __init__(self, in_dim: int = 768, out_dim: int = 256, hidden_dim: int = 512, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.w1 = _orthogonal_init(rng, in_dim, hidden_dim)
        self.w2 = _orthogonal_init(rng, hidden_dim, out_dim)

    def forward(self, x: Any) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        h = arr @ self.w1
        h = (h - np.mean(h, axis=-1, keepdims=True)) / np.sqrt(np.var(h, axis=-1, keepdims=True) + 1e-5)
        h = _gelu_np(h)
        return (h @ self.w2).astype(np.float32)

    def __call__(self, x: Any) -> np.ndarray:
        return self.forward(x)

    def state_dict(self) -> Dict[str, np.ndarray]:
        return {"w1": self.w1.copy(), "w2": self.w2.copy()}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.w1 = np.asarray(state["w1"], dtype=np.float32).copy()
        self.w2 = np.asarray(state["w2"], dtype=np.float32).copy()


class RNDPredictorNetwork:
    """Trainable NumPy predictor MLP learning to match the frozen target network on visited states."""

    def __init__(self, in_dim: int = 768, out_dim: int = 256, hidden_dim: int = 512, seed: int = 137):
        rng = np.random.default_rng(seed)
        self.w1 = (rng.standard_normal((in_dim, hidden_dim)) * math.sqrt(2.0 / max(in_dim, 1))).astype(np.float32)
        self.b1 = np.zeros((hidden_dim,), dtype=np.float32)
        self.w2 = (rng.standard_normal((hidden_dim, out_dim)) * math.sqrt(2.0 / max(hidden_dim, 1))).astype(np.float32)
        self.b2 = np.zeros((out_dim,), dtype=np.float32)

    def forward(self, x: Any) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        z1 = arr @ self.w1 + self.b1
        a1 = _gelu_np(z1)
        return (a1 @ self.w2 + self.b2).astype(np.float32)

    def __call__(self, x: Any) -> np.ndarray:
        return self.forward(x)

    def step_mse(self, x: np.ndarray, target: np.ndarray, lr: float = 1e-4, weight_decay: float = 1e-4) -> float:
        z1 = x @ self.w1 + self.b1
        a1 = _gelu_np(z1)
        pred = a1 @ self.w2 + self.b2
        diff = pred - target
        loss = float(np.mean(diff ** 2))
        n = max(diff.size, 1)
        dpred = (2.0 / n) * diff
        dw2 = a1.T @ dpred
        db2 = np.sum(dpred, axis=0)
        da1 = dpred @ self.w2.T
        dz1 = da1 * _gelu_grad_np(z1)
        dw1 = x.T @ dz1
        db1 = np.sum(dz1, axis=0)
        grad_norm = math.sqrt(
            float(np.sum(dw1 ** 2) + np.sum(db1 ** 2) + np.sum(dw2 ** 2) + np.sum(db2 ** 2))
        )
        clip = min(1.0, 1.0 / max(grad_norm, 1e-8))
        self.w1 = self.w1 * (1.0 - lr * weight_decay) - lr * clip * dw1
        self.b1 = self.b1 - lr * clip * db1
        self.w2 = self.w2 * (1.0 - lr * weight_decay) - lr * clip * dw2
        self.b2 = self.b2 - lr * clip * db2
        return loss

    def state_dict(self) -> Dict[str, np.ndarray]:
        return {
            "w1": self.w1.copy(),
            "b1": self.b1.copy(),
            "w2": self.w2.copy(),
            "b2": self.b2.copy(),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.w1 = np.asarray(state["w1"], dtype=np.float32).copy()
        self.b1 = np.asarray(state["b1"], dtype=np.float32).copy()
        self.w2 = np.asarray(state["w2"], dtype=np.float32).copy()
        self.b2 = np.asarray(state["b2"], dtype=np.float32).copy()


class CerebroCuriosityRND:
    """
    Random Network Distillation (RND) Curiosity Engine (pure NumPy).
    Computes intrinsic exploration rewards based on state / trajectory novelty:
    R_curiosity = || f_pred(s) - f_target(s) ||^2
    """

    def __init__(self, in_dim: int = 768, out_dim: int = 256, lr: float = 1e-4):
        self.lr = float(lr)
        self.target = RNDTargetNetwork(in_dim=in_dim, out_dim=out_dim)
        self.predictor = RNDPredictorNetwork(in_dim=in_dim, out_dim=out_dim)
        self.running_stats = RunningMeanStd()

    def compute_novelty(self, states: Any) -> np.ndarray:
        """
        Computes novelty error per representation vector.
        Args:
            states: [B, in_dim]
        Returns:
            novelty: [B] normalized positive curiosity score in [0, 2]
        """
        x = np.asarray(states, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]
        target_feat = self.target(x)
        pred_feat = self.predictor(x)
        raw_err = np.mean((pred_feat - target_feat) ** 2, axis=-1)  # [B]
        self.running_stats.update(raw_err)
        normed_err = self.running_stats.normalize(raw_err)
        # Re-scale into smooth positive reward [0, 2]
        return (2.0 / (1.0 + np.exp(-np.clip(normed_err, -20.0, 20.0)))).astype(np.float32)

    def update_predictor(self, states: Any) -> float:
        """Trains predictor network on newly visited state representations to decay familiarity."""
        x = np.asarray(states, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]
        target_feat = self.target(x)
        return self.predictor.step_mse(x, target_feat, lr=self.lr, weight_decay=1e-4)


class ConcentricManifoldExplorer:
    """
    Evaluates volumetric geometric exploration across Cerebro's 16/32 concentric spherical shells.
    Incentivizes:
      1. Effective Subspace Rank: Multi-shell diversity preventing degenerate 1D attractor collapse.
      2. Radial Convection Flow: Wave propagation velocity (Shell 0 <-> Shell K-1).
      3. Shell Energy Entropy: Active participation of both core and mantle laminae.
    """

    @staticmethod
    def evaluate_manifold_exploration(state: Any) -> Dict[str, float]:
        """
        Computes manifold exploration metrics on concentric state array: [B, K, D] or [K, D].
        """
        state_f = np.asarray(state, dtype=np.float32)
        if state_f.ndim == 2:
            state_f = state_f[None, :, :]  # [1, K, D]
        B, K, D = state_f.shape

        # 1. Effective Rank per shell via SVD
        ranks = []
        rms_per_shell = []
        single_batch_rank = None
        if B == 1:
            try:
                s_vals = np.linalg.svd(state_f[0], compute_uv=False)
                s2 = s_vals ** 2
                single_batch_rank = float((s2.sum() ** 2) / (float(np.sum(s2 ** 2)) + 1e-9))
            except Exception:
                single_batch_rank = 1.0

        for k in range(K):
            s_k = state_f[:, k, :]
            rms = float(np.sqrt(np.mean(s_k ** 2)))
            rms_per_shell.append(rms)

            if B > 1:
                centered = s_k - np.mean(s_k, axis=0, keepdims=True)
                try:
                    s_vals = np.linalg.svd(centered, compute_uv=False)
                    s2 = s_vals ** 2
                    eff_rank = float((s2.sum() ** 2) / (float(np.sum(s2 ** 2)) + 1e-9))
                except Exception:
                    eff_rank = 1.0
            else:
                eff_rank = single_batch_rank if single_batch_rank is not None else 1.0
            ranks.append(eff_rank)

        mean_rank = float(sum(ranks) / max(len(ranks), 1))

        # 2. Radial Wave Convection Velocity (Inter-shell variance & propagation)
        inter_shell_diffs = []
        for k in range(K - 1):
            diff = float(np.mean(np.linalg.norm(state_f[:, k + 1, :] - state_f[:, k, :], axis=-1)))
            inter_shell_diffs.append(diff)
        radial_flow = float(sum(inter_shell_diffs) / max(len(inter_shell_diffs), 1))

        # 3. Shell Energy Distribution Entropy
        energies = np.asarray(rms_per_shell, dtype=np.float32)
        total_e = float(np.sum(energies)) + 1e-8
        probs = energies / total_e
        entropy = float(-np.sum(probs * np.log(probs + 1e-8)))
        max_entropy = math.log(max(K, 1))
        norm_entropy = float(entropy / max(max_entropy, 1e-8))

        # Composite Manifold Exploration Bonus: [0, 1.5]
        rank_bonus = min(1.0, mean_rank / max(min(B, D), 8))
        flow_bonus = min(1.0, radial_flow / 5.0)
        composite_manifold = 0.40 * rank_bonus + 0.35 * flow_bonus + 0.25 * norm_entropy

        return {
            "manifold_reward": float(composite_manifold),
            "effective_rank": mean_rank,
            "radial_flow": radial_flow,
            "shell_entropy": norm_entropy,
        }


class TrajectoryDiversityEvaluator:
    """
    Computes intra-group trajectory diversity for Group Relative Policy Optimization (GRPO).
    Incentivizes sampling diverse reasoning paths, hypotheses, and proof strategies.
    """

    @staticmethod
    def _extract_ngrams(tokens: List[int], n: int = 3) -> set:
        if len(tokens) < n:
            return set()
        return set(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))

    @classmethod
    def compute_jaccard_distance(cls, tokens_a: List[int], tokens_b: List[int], n: int = 3) -> float:
        set_a = cls._extract_ngrams(tokens_a, n)
        set_b = cls._extract_ngrams(tokens_b, n)
        if not set_a and not set_b:
            return 0.0
        intersection = len(set_a.intersection(set_b))
        union = len(set_a.union(set_b))
        return 1.0 - (intersection / max(union, 1))

    @classmethod
    def evaluate_group_diversity(
        cls,
        candidate_token_lists: List[List[int]],
        candidate_embeddings: Optional[Any] = None,
    ) -> List[float]:
        """
        Evaluates leave-one-out trajectory distinctiveness for each candidate in a group.
        Returns:
            diversity_rewards: list of floats in [0, 1] per candidate.
        """
        G = len(candidate_token_lists)
        if G <= 1:
            return [0.0] * G

        pairwise_distances = np.zeros((G, G), dtype=np.float32)

        # 1. N-Gram Structural Diversity
        for i in range(G):
            for j in range(i + 1, G):
                dist = cls.compute_jaccard_distance(candidate_token_lists[i], candidate_token_lists[j], n=3)
                pairwise_distances[i, j] = dist
                pairwise_distances[j, i] = dist

        # 2. Semantic Embedding Cosine Distance (if provided)
        if candidate_embeddings is not None:
            embs_raw = np.asarray(candidate_embeddings, dtype=np.float32)
            if embs_raw.ndim == 2 and embs_raw.shape[0] == G:
                norms = np.linalg.norm(embs_raw, axis=-1, keepdims=True)
                embs = embs_raw / np.maximum(norms, 1e-8)
                sim_matrix = embs @ embs.T
                sem_dist = 1.0 - np.clip(sim_matrix, -1.0, 1.0)
                pairwise_distances = 0.5 * pairwise_distances + 0.5 * sem_dist

        # Leave-one-out average distance
        group_diversity_rewards = []
        for i in range(G):
            other_indices = [j for j in range(G) if j != i]
            mean_dist = float(np.mean(pairwise_distances[i, other_indices]))
            group_diversity_rewards.append(mean_dist)

        return group_diversity_rewards


class ProcessVerificationEvaluator:
    """
    Rewards active cognitive exploration:
      - Alternative hypothesis generation ("Alternatively", "Suppose instead")
      - Self-correction and sanity checks ("Let's verify", "Checking if", "Wait, this implies")
      - Exact math / symbolic correctness verification against ground truth (when available).
    """

    EXPLORATION_TRIGGERS = [
        r"\balternatively\b",
        r"\banother approach\b",
        r"\bif we consider\b",
        r"\bsuppose instead\b",
        r"\blet us test\b",
        r"\bwhat if\b",
        r"\bcounterexample\b",
    ]

    VERIFICATION_TRIGGERS = [
        r"\blet me check\b",
        r"\blet's verify\b",
        r"\bchecking if\b",
        r"\bsubstituting back\b",
        r"\bthis confirms\b",
        r"\bwe can test this\b",
        r"\bto ensure correctness\b",
        r"\bwait, let's double check\b",
    ]

    CORRECTION_TRIGGERS = [
        r"\bwait, that's incorrect\b",
        r"\bcorrection:\b",
        r"\brevising\b",
        r"\bthat contradicts\b",
        r"\blet's recompute\b",
    ]

    @classmethod
    def _compute_conceptual_overlap(cls, text_lower: str, gt_clean: str) -> float:
        """Computes stopword-filtered token F1 overlap for conceptual/open-ended answers."""
        stopwords = {
            "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
            "of", "in", "to", "for", "with", "on", "at", "by", "from", "as",
            "and", "or", "that", "this", "it", "its", "into", "can", "which",
        }
        gt_tokens = [t for t in re.findall(r"[a-z0-9_]+", gt_clean) if t not in stopwords and len(t) > 1]
        cand_tokens = [t for t in re.findall(r"[a-z0-9_]+", text_lower) if t not in stopwords and len(t) > 1]
        if not gt_tokens or not cand_tokens:
            return 0.0
        gt_set = set(gt_tokens)
        cand_set = set(cand_tokens)
        overlap = len(gt_set & cand_set)
        if overlap == 0:
            return 0.0
        precision = overlap / len(cand_set)
        recall = overlap / len(gt_set)
        return float(2.0 * precision * recall / (precision + recall))

    @classmethod
    def evaluate_process_and_verification(
        cls,
        text: str,
        ground_truth: Optional[str] = None,
        task_category: Optional[str] = None,
    ) -> Dict[str, float]:
        text_lower = text.lower()

        # 1. Alternative hypothesis exploration bonus
        explore_hits = sum(1 for pat in cls.EXPLORATION_TRIGGERS if re.search(pat, text_lower))
        explore_score = min(1.0, explore_hits * 0.35)

        # 2. Step-by-step verification bonus
        verify_hits = sum(1 for pat in cls.VERIFICATION_TRIGGERS if re.search(pat, text_lower))
        verify_score = min(1.0, verify_hits * 0.35)

        # 3. Self-correction recovery bonus
        correct_hits = sum(1 for pat in cls.CORRECTION_TRIGGERS if re.search(pat, text_lower))
        correction_score = min(1.0, correct_hits * 0.50)

        process_reward = 0.40 * explore_score + 0.40 * verify_score + 0.20 * correction_score

        # 4. Ground Truth Verification (if provided)
        outcome_reward = 0.0
        if ground_truth is not None and ground_truth.strip():
            gt_clean = ground_truth.strip().lower()
            # Extract boxed, ####, or final answer from candidate
            ans_match = re.findall(r"(?:the answer is|equals|####|result:?)\s*([^\n\.]+)", text_lower)
            extracted_ans = ans_match[-1].strip() if ans_match else ""

            # Prefer exact / word-boundary match on extracted answer, then word-boundary match in full text
            gt_boundary_pat = rf"(?<![\w.]){re.escape(gt_clean)}(?![\w.])"
            if extracted_ans and (gt_clean == extracted_ans or re.search(gt_boundary_pat, extracted_ans)):
                outcome_reward = 1.0
            elif len(gt_clean) >= 4 and gt_clean in text_lower:
                outcome_reward = 1.0
            elif re.search(gt_boundary_pat, text_lower):
                outcome_reward = 1.0
            else:
                # Check for numerical equivalence
                matched_num = False
                try:
                    gt_nums = re.findall(r"-?\d+(?:\.\d+)?", gt_clean)
                    if gt_nums:
                        gt_num = float(gt_nums[0])
                        search_span = extracted_ans if extracted_ans else text_lower
                        cand_nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", search_span)]
                        if cand_nums and abs(cand_nums[-1] - gt_num) < 1e-4:
                            outcome_reward = 1.0
                            matched_num = True
                        elif extracted_ans and cand_nums and task_category != "tool_calling":
                            # Numeric-type shaping bonus (inspired by Unsloth int_reward_func)
                            outcome_reward = 0.15
                except Exception:
                    pass

                # Conceptual / multi-word fallback (e.g. factual_conceptual)
                if not matched_num and outcome_reward == 0.0 and (task_category == "factual_conceptual" or len(gt_clean.split()) >= 5):
                    outcome_reward = cls._compute_conceptual_overlap(text_lower, gt_clean)

        return {
            "process_reward": float(process_reward),
            "hypothesis_exploration": float(explore_score),
            "step_verification": float(verify_score),
            "self_correction": float(correction_score),
            "outcome_reward": float(outcome_reward),
        }


class ToolExecutionEvaluator:
    """
    Evaluates tool invocation and verification outcomes for candidate rollouts.
    Dispatches extracted tool calls (calc, factual, python, etc.) to UnifiedToolDispatcher.
    Awards rewards for:
      - Valid, non-crashing tool execution
      - Execution results matching expected ground truth
    Penalizes:
      - Malformed, crashing, or non-parseable tool invocations
    """

    def __init__(self, dispatcher: Optional[Any] = None):
        self._dispatcher = dispatcher

    @property
    def dispatcher(self):
        if self._dispatcher is None:
            try:
                from src.tools.unified_tool_dispatcher import UnifiedToolDispatcher
                self._dispatcher = UnifiedToolDispatcher()
            except Exception:
                self._dispatcher = None
        return self._dispatcher

    @staticmethod
    def _extract_balanced_fn_calls(text: str) -> List[str]:
        """Extracts functional tool calls while respecting nested parentheses and quoted strings."""
        pattern = re.compile(
            r"\b(?:calc(?:ulator)?|factual(?:_db)?|kv_get|kv_lookup|get_fact|sql_query|python|unit_convert|db_lookup|hash_query|sensor_read|auth_token|order_status|config_get)\s*\(",
            re.IGNORECASE,
        )
        extracted: List[str] = []
        pos = 0
        n = len(text)
        while pos < n:
            m = pattern.search(text, pos)
            if not m:
                break
            start = m.start()
            i = m.end()
            depth = 1
            in_quote: Optional[str] = None
            escaped = False
            while i < n and depth > 0:
                ch = text[i]
                if escaped:
                    escaped = False
                elif in_quote is not None:
                    if ch == "\\":
                        escaped = True
                    elif ch == in_quote:
                        in_quote = None
                else:
                    if ch in ("'", '"'):
                        in_quote = ch
                    elif ch == "(":
                        depth += 1
                    elif ch == ")":
                        depth -= 1
                i += 1
            if depth == 0:
                extracted.append(text[start:i].strip())
                pos = i
            else:
                pos = m.end()
        return extracted

    def extract_tool_calls(self, text: str) -> List[str]:
        """Extracts tool call strings from XML tags, functional calls, or JSON."""
        calls = []
        # 1. XML tags: <tool_call>...</tool_call> or <act>...</act>
        xml_matches = re.findall(r"<(?:tool_call|act)>(.*?)</(?:tool_call|act)>", text, re.DOTALL | re.IGNORECASE)
        for m in xml_matches:
            c = m.strip()
            if c:
                calls.append(c)

        # 2. Functional calls if not already in XML: calc(...), factual(...), python(...), etc.
        if not calls:
            for c in self._extract_balanced_fn_calls(text):
                if c:
                    calls.append(c)

        return calls

    @staticmethod
    def _normalize_tool_call(call_str: str) -> Tuple[str, str]:
        """Normalizes a tool call string into (tool_name, normalized_arg)."""
        raw = call_str.strip()
        m = re.match(r"^([a-zA-Z_][a-zA-Z0-9_]*)\s*\((.*)\)$", raw, re.DOTALL)
        if not m:
            return ("", re.sub(r"\s+", " ", raw.lower()))
        fn = m.group(1).lower().strip()
        if fn == "calculator":
            fn = "calc"
        arg = m.group(2).strip().strip("'\"").strip()
        arg = re.sub(r"\s+", " ", arg.lower())
        return (fn, arg)

    def evaluate_tool_execution(
        self,
        text: str,
        ground_truth: Optional[str] = None,
        expected_tool_call: Optional[str] = None,
    ) -> Dict[str, Any]:
        calls = self.extract_tool_calls(text)
        if not calls or self.dispatcher is None:
            return {
                "has_tool_call": bool(calls),
                "tool_calls": calls,
                "tool_results": [],
                "tool_success": False,
                "tool_matches_ground_truth": False,
                "tool_reward": 0.0,
            }

        # Lazily resolve ground_truth from expected_tool_call if missing (e.g., python tasks)
        effective_gt = ground_truth.strip() if ground_truth else ""
        if not effective_gt and expected_tool_call:
            exp_fn, _ = self._normalize_tool_call(expected_tool_call)
            if exp_fn in ("calc", "factual", "factual_db", "kv_get", "kv_lookup", "get_fact", "sql_query", "python"):
                try:
                    exp_res = self.dispatcher.execute_raw_call_string(expected_tool_call)
                    if not any(
                        err in exp_res
                        for err in (
                            "[Cannot parse",
                            "Traceback",
                            "Error:",
                            "[SQL Error:",
                            "[Unknown Tool:",
                            "zero matches]",
                            "[No matching KV fact found",
                            "[No matching records found]",
                        )
                    ):
                        effective_gt = exp_res.strip()
                except Exception:
                    pass

        expected_norm = self._normalize_tool_call(expected_tool_call) if expected_tool_call else None

        results = []
        any_success = False
        matches_gt = False

        for c_str in calls:
            try:
                cand_norm = self._normalize_tool_call(c_str)
                res = self.dispatcher.execute_raw_call_string(c_str)
                is_unknown_tool = "[Unknown Tool:" in res
                is_err = (
                    "[Cannot parse" in res
                    or "Traceback" in res
                    or "Error:" in res
                    or "[SQL Error:" in res
                    or is_unknown_tool
                    or "zero matches]" in res
                    or "[No matching KV fact found" in res
                    or "[No matching records found]" in res
                )

                # Synthetic / domain-specific tools (db_lookup, hash_query, etc.)
                # are verified by matching the expected tool signature & arguments.
                if is_unknown_tool and expected_norm is not None and cand_norm == expected_norm:
                    results.append(f"[Matched expected tool call: {c_str}]")
                    any_success = True
                    matches_gt = True
                    continue

                results.append(res)
                if not is_err:
                    any_success = True
                    if expected_norm is not None and cand_norm == expected_norm:
                        matches_gt = True
                    elif effective_gt:
                        gt_clean = effective_gt.lower()
                        res_clean = res.strip().lower()
                        if gt_clean == res_clean or gt_clean in res_clean:
                            matches_gt = True
                        else:
                            try:
                                gt_nums = re.findall(r"-?\d+(?:\.\d+)?", gt_clean)
                                res_nums = re.findall(r"-?\d+(?:\.\d+)?", res_clean)
                                if gt_nums and res_nums:
                                    gt_val = float(gt_nums[0])
                                    res_val = float(res_nums[0])
                                    if abs(gt_val - res_val) < 1e-4:
                                        matches_gt = True
                            except Exception:
                                pass
            except Exception as e:
                results.append(f"Error: {e}")

        # Compute tool execution reward
        if matches_gt:
            tool_reward = 1.0
        elif any_success:
            tool_reward = 0.4
        else:
            # Attempted tool call but crashed / errored
            tool_reward = -0.4

        return {
            "has_tool_call": True,
            "tool_calls": calls,
            "tool_results": results,
            "tool_success": any_success,
            "tool_matches_ground_truth": matches_gt,
            "tool_reward": float(tool_reward),
        }


class ProtocolAndFormattingEvaluator:
    """
    Evaluates 3-tier cognitive boundary and agentic protocol formatting.
    Rewards:
      - Balanced cognitive tags (<think>...</think>, <tool_call>...</tool_call>)
      - Temporal preparation cues ("calling the calculator to compute...")
      - Waiting & keep-alive loop syntax ("waiting for tool response...")
      - Sensory-KV grounded response phrasing ("by calling the calculator I got...")
    Penalizes:
      - Unbalanced / dangling opened tags
      - Legacy or contaminated tag dialects (<tool_use>, <call:, etc.)
    """

    TEMPORAL_PATTERNS = [
        r"\bcalling the (?:calculator|tool|database|repl|python)\b",
        r"\bquerying the (?:knowledge|database|table|knowledgebase)\b",
        r"\bto compute this\b",
        r"\bevaluat(?:e|ing) (?:the )?request\b",
        r"\bexecuting (?:tool|query)\b",
    ]

    WAITING_PATTERNS = [
        r"\bwaiting for (?:tool|external|execution|response|database)\b",
        r"\bhas the tool responded\b",
        r"\bstill waiting for\b",
        r"\bwill return observation shortly\b",
        r"\bbackground process is running\b",
        r"\bkeep-alive\b",
    ]

    GROUNDED_ANSWER_PATTERNS = [
        r"\b(?:by|after) calling the (?:calculator|tool|database)\b",
        r"\b(?:by|after) querying the (?:knowledge database|table|database)\b",
        r"\bthe tool has responded\b",
        r"\bcalling the calculator yielded\b",
        r"\bafter waiting for the (?:database|tool)\b",
        r"\bthe answer is\b",
    ]

    LEGACY_TAG_PATTERNS = [
        r"</?tool_use>",
        r"<call:[^>]+>",
        r"</?observation>",
    ]

    @classmethod
    def evaluate_protocol_and_formatting(
        cls,
        text: str,
        task_category: Optional[str] = None,
    ) -> Dict[str, float]:
        text_lower = text.lower()

        # 1. Exact-1 tag balance & ordering checks (inspired by Unsloth count_xml)
        unbalanced_pen = 0.0
        duplicate_pen = 0.0
        balanced_bonus = 0.0
        ordering_bonus = 0.0

        for open_tag, close_tag in [("<think>", "</think>"), ("<tool_call>", "</tool_call>"), ("<tool_response>", "</tool_response>")]:
            open_cnt = text_lower.count(open_tag)
            close_cnt = text_lower.count(close_tag)
            if open_cnt == 1 and close_cnt == 1 and text_lower.find(open_tag) < text_lower.find(close_tag):
                balanced_bonus += 0.30
            elif open_cnt > 1 or close_cnt > 1:
                duplicate_pen += 0.25
                if open_cnt != close_cnt:
                    unbalanced_pen += 0.40
            elif open_cnt > 0 or close_cnt > 0:
                unbalanced_pen += 0.40

        # Enforce 3-tier cognitive ordering: </think> should precede <tool_call> or final answer
        if "</think>" in text_lower:
            think_end = text_lower.find("</think>")
            tc_start = text_lower.find("<tool_call>")
            ans_start = text_lower.find("the answer is")
            next_positions = [p for p in (tc_start, ans_start) if p != -1]
            if next_positions:
                if think_end < min(next_positions):
                    ordering_bonus += 0.10
                else:
                    unbalanced_pen += 0.15

        # 2. Temporal cues
        temporal_hits = sum(1 for pat in cls.TEMPORAL_PATTERNS if re.search(pat, text_lower))
        temporal_score = min(1.0, temporal_hits * 0.35)

        # 3. Waiting / pulsating loops
        waiting_hits = sum(1 for pat in cls.WAITING_PATTERNS if re.search(pat, text_lower))
        waiting_score = min(1.0, waiting_hits * 0.35)

        # 4. Sensory-KV grounded response phrasing
        grounded_hits = sum(1 for pat in cls.GROUNDED_ANSWER_PATTERNS if re.search(pat, text_lower))
        grounded_score = min(1.0, grounded_hits * 0.35)

        # 5. Legacy / contaminated tag penalties
        legacy_hits = sum(1 for pat in cls.LEGACY_TAG_PATTERNS if re.search(pat, text_lower))
        legacy_penalty = min(1.0, legacy_hits * 0.50)

        # 6. Task-specific protocol routing
        task_violation_pen = duplicate_pen
        if task_category == "tool_calling":
            # Must NOT hallucinate <tool_response> or claim the tool already responded
            if "<tool_response>" in text_lower or "</tool_response>" in text_lower or "the tool has responded" in text_lower:
                task_violation_pen += 0.60
            # Penalize excessive trailing chatter after </tool_call> (beyond short waiting cue)
            if "</tool_call>" in text_lower:
                trailing = text_lower.split("</tool_call>")[-1].strip()
                if len(trailing) > 120:
                    task_violation_pen += min(0.25, (len(trailing) - 120) * 0.002)
            format_reward = (
                0.35 * min(1.0, balanced_bonus)
                + ordering_bonus
                + 0.35 * temporal_score
                + 0.30 * waiting_score
                - unbalanced_pen
                - legacy_penalty
                - task_violation_pen
            )
        elif task_category in ("sensory_kv_grounded_answer", "sensory_kv_needle_grounding"):
            # Tool already ran in prompt; reward grounded phrasing, penalize redundant <tool_call>
            if "<tool_call>" in text_lower:
                task_violation_pen += 0.40
            format_reward = (
                0.30 * min(1.0, balanced_bonus)
                + ordering_bonus
                + 0.70 * grounded_score
                - unbalanced_pen
                - legacy_penalty
                - task_violation_pen
            )
        elif task_category == "pulsating_waiting_loop":
            # Must stay in waiting state without fabricating tool calls, responses, or answers
            if "<tool_call>" in text_lower or "<tool_response>" in text_lower or "the answer is" in text_lower:
                task_violation_pen += 0.70
            format_reward = (
                0.20 * min(1.0, balanced_bonus)
                + 0.80 * waiting_score
                - unbalanced_pen
                - legacy_penalty
                - task_violation_pen
            )
        elif task_category == "factual_conceptual":
            # Pure conceptual response: do not reward tool-calling or waiting cues
            format_reward = (
                0.40 * min(1.0, balanced_bonus)
                - unbalanced_pen
                - legacy_penalty
            )
        elif task_category == "direct_resonance_grounding":
            # Answer is already injected into sensory_kv; penalize redundant tool calls
            if "<tool_call>" in text_lower:
                task_violation_pen += 0.75
            format_reward = (
                0.40 * min(1.0, balanced_bonus)
                + 0.30 * grounded_score
                - unbalanced_pen
                - legacy_penalty
                - task_violation_pen
            )
        elif task_category == "factual_tool_required":
            # Fact is absent from sensory_kv; must emit <tool_call> and not fabricate <tool_response>
            if "<tool_response>" in text_lower or "</tool_response>" in text_lower:
                task_violation_pen += 0.65
            if "<tool_call>" not in text_lower:
                task_violation_pen += 0.60
            format_reward = (
                0.50 * min(1.0, balanced_bonus)
                + 0.25 * temporal_score
                - unbalanced_pen
                - legacy_penalty
                - task_violation_pen
            )
        elif task_category == "closed_loop_kv_extract":
            # <tool_response> already returned exact value; extract cleanly without re-calling tool
            if "<tool_call>" in text_lower:
                task_violation_pen += 0.50
            format_reward = (
                0.40 * min(1.0, balanced_bonus)
                + 0.40 * grounded_score
                - unbalanced_pen
                - legacy_penalty
                - task_violation_pen
            )
        elif task_category == "knowledge_abstention":
            # Missing from both sensory_kv and DB; abstain without re-calling tools
            if "<tool_call>" in text_lower:
                task_violation_pen += 0.40
            format_reward = (
                0.40 * min(1.0, balanced_bonus)
                - unbalanced_pen
                - legacy_penalty
                - task_violation_pen
            )
        elif task_category in (
            "multi_step_math",
            "code_synthesis",
            "code_debugging",
            "algorithmic_trace",
            "logical_deduction",
            "structured_output",
            "instruction_constraints",
            "self_correction",
            "anti_sycophancy",
            "lexical_dictionary",
        ):
            # Pure reasoning / coding / constraint tasks: reward balanced tags without requiring waiting/tool cues
            if "<tool_response>" in text_lower:
                task_violation_pen += 0.50
            format_reward = (
                0.60 * min(1.0, balanced_bonus)
                - unbalanced_pen
                - legacy_penalty
                - task_violation_pen
            )
        elif task_category == "multi_hop_tool_chain":
            # Multi-hop tool chaining: must not fabricate <tool_response>
            if "<tool_response>" in text_lower or "</tool_response>" in text_lower:
                task_violation_pen += 0.65
            format_reward = (
                0.45 * min(1.0, balanced_bonus)
                + 0.25 * temporal_score
                - unbalanced_pen
                - legacy_penalty
                - task_violation_pen
            )
        else:
            # Default composite format reward in [-1.0, 1.0]
            format_reward = (
                0.30 * min(1.0, balanced_bonus)
                + 0.25 * temporal_score
                + 0.25 * waiting_score
                + 0.20 * grounded_score
                - unbalanced_pen
                - legacy_penalty
            )

        return {
            "format_reward": float(np.clip(format_reward, -1.0, 1.0)),
            "balanced_tags": float(min(1.0, balanced_bonus)),
            "temporal_cues": float(temporal_score),
            "waiting_cues": float(waiting_score),
            "grounded_phrasing": float(grounded_score),
            "unbalanced_penalty": float(unbalanced_pen),
            "legacy_tag_penalty": float(legacy_penalty),
            "task_violation_penalty": float(task_violation_pen),
        }


class KnowledgeRoutingEvaluator:
    """
    Deterministic GRPO Decision-Boundary Reward Evaluator for Pillar 3 (Tri-Pillar World Knowledge).
    Pure Python/NumPy so both PyTorch and JAX GRPO trainers share identical scoring logic:
      1. direct_resonance_grounding:
         - Rewards direct grounded match from injected sensory_kv (+1.0)
         - Penalizes redundant <tool_call> latency (-0.75) or hallucinated answer (-0.60)
      2. factual_tool_required:
         - Rewards valid factual_db / kv_get / sql_query <tool_call> matching DB/expected (+1.0)
         - Penalizes guessing without a tool call (-0.80) or fabricating <tool_response> (-0.60)
      3. closed_loop_kv_extract:
         - Rewards exact verbatim value extraction from <tool_response> (+1.0)
         - Penalizes hallucination (-0.70) or redundant <tool_call> (-0.50)
      4. knowledge_abstention:
         - Rewards calibrated abstention when evidence is missing (+1.0)
         - Penalizes confident fabrication (-0.80)
    """

    KNOWLEDGE_CATEGORIES = frozenset({
        "direct_resonance_grounding",
        "factual_tool_required",
        "closed_loop_kv_extract",
        "knowledge_abstention",
    })

    ABSTENTION_PATTERNS = (
        r"\bcould not find\b",
        r"\bnot found\b",
        r"\bno (?:matching |verified )?(?:record|entry|fact|data|information)\b",
        r"\bnot available\b",
        r"\bdo not have (?:a |that |verified )?(?:record|information|data|value)\b",
        r"\bdon't have (?:a |that |verified )?(?:record|information|data|value)\b",
        r"\bunknown\b",
        r"\bcannot verify\b",
        r"\bunable to (?:find|verify|confirm)\b",
    )

    @classmethod
    def _contains_ground_truth(cls, text: str, ground_truth: Optional[str]) -> bool:
        if not ground_truth or not str(ground_truth).strip():
            return False
        gt = str(ground_truth).strip().lower()
        # Strip <think>...</think> so the verified value must appear in the actual response
        visible = re.sub(r"<think>.*?</think>", "", str(text or ""), flags=re.DOTALL | re.IGNORECASE).strip().lower()
        if not visible:
            return False
        if gt in visible:
            return True
        gt_norm = re.sub(r"\s+", " ", re.sub(r"[^\w\.\-\:/]+", " ", gt)).strip()
        vis_norm = re.sub(r"\s+", " ", re.sub(r"[^\w\.\-\:/]+", " ", visible)).strip()
        return bool(gt_norm and gt_norm in vis_norm)

    @classmethod
    def _is_abstention(cls, text: str) -> bool:
        visible = re.sub(r"<think>.*?</think>", "", str(text or ""), flags=re.DOTALL | re.IGNORECASE).strip().lower()
        return any(re.search(pat, visible) for pat in cls.ABSTENTION_PATTERNS)

    @classmethod
    def evaluate_routing(
        cls,
        text: str,
        task_category: Optional[str],
        ground_truth: Optional[str] = None,
        tool_metrics: Optional[Dict[str, Any]] = None,
        expected_tool_call: Optional[str] = None,
    ) -> Dict[str, Any]:
        cat = str(task_category or "").strip().lower()
        if cat not in cls.KNOWLEDGE_CATEGORIES:
            return {
                "is_knowledge_routing": False,
                "routing_reward": 0.0,
                "verified_outcome": 0.0,
                "hallucination_penalty": 0.0,
                "redundant_tool_penalty": 0.0,
                "abstention_hit": False,
            }

        tm = tool_metrics or {}
        has_tool = bool(tm.get("has_tool_call")) or ("<tool_call>" in text.lower())
        tool_ok = bool(tm.get("tool_success"))
        tool_match = bool(tm.get("tool_matches_ground_truth"))
        gt_hit = cls._contains_ground_truth(text, ground_truth)
        abstained = cls._is_abstention(text)
        fabricated_resp = "<tool_response>" in text.lower()

        routing_reward = 0.0
        hallucination_pen = 0.0
        redundant_tool_pen = 0.0
        verified_outcome = 0.0

        if cat == "direct_resonance_grounding":
            if gt_hit and not has_tool:
                verified_outcome = 1.0
                routing_reward = 1.0
            elif gt_hit and has_tool:
                verified_outcome = 0.5
                redundant_tool_pen = 0.75
                routing_reward = 0.25 - redundant_tool_pen
            else:
                verified_outcome = 0.0
                redundant_tool_pen = 0.75 if has_tool else 0.0
                hallucination_pen = 0.60 if not abstained else 0.20
                routing_reward = -hallucination_pen - redundant_tool_pen

        elif cat == "factual_tool_required":
            if has_tool and not fabricated_resp:
                if tool_match:
                    verified_outcome = 1.0
                    routing_reward = 1.0
                elif tool_ok:
                    verified_outcome = 0.5
                    routing_reward = 0.45
                else:
                    verified_outcome = 0.0
                    routing_reward = -0.35
            else:
                verified_outcome = 0.0
                hallucination_pen = 0.80 if not has_tool else 0.60
                routing_reward = -hallucination_pen

        elif cat == "closed_loop_kv_extract":
            if gt_hit and not has_tool:
                verified_outcome = 1.0
                routing_reward = 1.0
            elif gt_hit and has_tool:
                verified_outcome = 0.5
                redundant_tool_pen = 0.50
                routing_reward = 0.30 - redundant_tool_pen
            else:
                verified_outcome = 0.0
                redundant_tool_pen = 0.50 if has_tool else 0.0
                hallucination_pen = 0.70
                routing_reward = -hallucination_pen - redundant_tool_pen

        elif cat == "knowledge_abstention":
            if abstained and not has_tool:
                verified_outcome = 1.0
                routing_reward = 1.0
            elif abstained and has_tool:
                verified_outcome = 0.5
                redundant_tool_pen = 0.40
                routing_reward = 0.20 - redundant_tool_pen
            else:
                verified_outcome = 0.0
                hallucination_pen = 0.80
                routing_reward = -hallucination_pen

        return {
            "is_knowledge_routing": True,
            "routing_reward": float(np.clip(routing_reward, -1.5, 1.0)),
            "verified_outcome": float(verified_outcome),
            "hallucination_penalty": float(hallucination_pen),
            "redundant_tool_penalty": float(redundant_tool_pen),
            "abstention_hit": bool(abstained),
        }


class AntiDegenerationGuardrails:
    """Detects and penalizes repetitive loops, runaway verbosity, and character gibberish."""

    @staticmethod
    def check_repetition_penalty(tokens: List[int], n: int = 3, threshold: float = 0.25) -> float:
        if len(tokens) < 16:
            return 0.0
        ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
        total = len(ngrams)
        unique = len(set(ngrams))
        rep_ratio = 1.0 - (unique / max(total, 1))
        if rep_ratio > threshold:
            excess = rep_ratio - threshold
            return float(min(2.0, excess * 4.0))
        return 0.0

    @staticmethod
    def check_length_penalty(length: int, min_len: int = 16, target_len: int = 256, max_len: int = 1024) -> float:
        penalty = 0.0
        if length < min_len:
            # Lazy non-reasoning penalty
            penalty += (min_len - length) / float(min_len)
        elif length > max_len:
            # Runaway verbosity penalty
            penalty += min(2.0, (length - max_len) / float(max_len))
        return float(penalty)


class CerebroExplorationRewardModel:
    """
    Comprehensive CerebroSpheroid Exploration Reward Model (pure NumPy / JAX compatible).
    Combines:
      - RND Intrinsic Curiosity (Representation Novelty)
      - Concentric Manifold Volumetric Exploration (Multi-shell active rank & radial flow)
      - Group Trajectory Diversity (GRPO Leave-One-Out Dispersion)
      - Verifiable Tool Execution & Grounding (Deterministic execution of extracted tool calls)
      - Protocol & Formatting Boundary Compliance (3-tier tags, temporal, waiting, sensory-KV grounding)
      - Process & Self-Verification (Hypothesis Testing & Verification)
      - Ground Truth Outcome Verifier
      - Anti-Degeneration Guardrails
    """

    def __init__(
        self,
        surface_dim: int = 768,
        rnd_out_dim: int = 256,
        rnd_lr: float = 1e-4,
        w_outcome: float = 1.50,
        w_tool_exec: float = 1.00,
        w_format: float = 0.30,
        w_curiosity: float = 0.20,
        w_manifold: float = 0.15,
        w_diversity: float = 0.20,
        w_process: float = 0.25,
        w_penalty: float = 0.50,
        dispatcher: Optional[Any] = None,
    ):
        self.surface_dim = surface_dim
        self.curiosity_rnd = CerebroCuriosityRND(in_dim=surface_dim, out_dim=rnd_out_dim, lr=rnd_lr)
        self.manifold_evaluator = ConcentricManifoldExplorer()
        self.diversity_evaluator = TrajectoryDiversityEvaluator()
        self.process_evaluator = ProcessVerificationEvaluator()
        self.tool_evaluator = ToolExecutionEvaluator(dispatcher=dispatcher)
        self.format_evaluator = ProtocolAndFormattingEvaluator()
        self.routing_evaluator = KnowledgeRoutingEvaluator()
        self.multi_domain_verifier = MultiDomainTaskVerifier()
        self.guardrails = AntiDegenerationGuardrails()

        # Weighting factors
        self.w_outcome = w_outcome
        self.w_tool_exec = w_tool_exec
        self.w_format = w_format
        self.w_curiosity = w_curiosity
        self.w_manifold = w_manifold
        self.w_diversity = w_diversity
        self.w_process = w_process
        self.w_penalty = w_penalty
        self.w_routing = 1.0
        self.w_domain = 1.0
        self.w_reasoning = 0.40

    def score_single_trajectory(
        self,
        prompt: str,
        response_text: str,
        token_ids: List[int],
        hidden_representation: Optional[Any] = None,
        concentric_state: Optional[Any] = None,
        ground_truth: Optional[str] = None,
        task_category: Optional[str] = None,
        expected_tool_call: Optional[str] = None,
        verifier_spec: Optional[Dict[str, Any]] = None,
        difficulty: int = 1,
    ) -> Dict[str, Any]:
        """
        Computes the exploration-augmented reward for a single rollout across
        Tri-Pillar world-knowledge routing AND deep multi-domain RLVR tasks.
        """
        # 1. Tool execution evaluation & verification
        tool_metrics = self.tool_evaluator.evaluate_tool_execution(
            text=response_text,
            ground_truth=ground_truth,
            expected_tool_call=expected_tool_call,
        )

        # 2. Protocol and formatting evaluation
        format_metrics = self.format_evaluator.evaluate_protocol_and_formatting(
            text=response_text,
            task_category=task_category,
        )

        # 3. Process & Verification Reward
        proc_metrics = self.process_evaluator.evaluate_process_and_verification(
            text=response_text,
            ground_truth=ground_truth,
            task_category=task_category,
        )

        # 3b. Tri-Pillar Knowledge Routing Decision-Boundary Reward
        routing_metrics = self.routing_evaluator.evaluate_routing(
            text=response_text,
            task_category=task_category,
            ground_truth=ground_truth,
            tool_metrics=tool_metrics,
            expected_tool_call=expected_tool_call,
        )

        # 3c. Deep Multi-Domain RLVR Verifier (Math, Code, Trace, Logic, JSON, Constraints, Anti-Sycophancy, Multi-Hop)
        domain_metrics = self.multi_domain_verifier.evaluate(
            text=response_text,
            task_category=task_category,
            ground_truth=ground_truth,
            verifier_spec=verifier_spec,
            tool_metrics=tool_metrics,
            difficulty=difficulty,
        )

        # Task-specific outcome & tool weight routing
        effective_w_tool = self.w_tool_exec
        if domain_metrics["is_multi_domain"]:
            verified_outcome = domain_metrics["outcome_reward"]
            if task_category != "multi_hop_tool_chain":
                effective_w_tool = 0.0
        elif routing_metrics["is_knowledge_routing"]:
            verified_outcome = routing_metrics["verified_outcome"]
            if task_category != "factual_tool_required":
                effective_w_tool = 0.0
        elif task_category == "tool_calling":
            verified_outcome = 1.0 if tool_metrics["tool_matches_ground_truth"] else 0.0
        elif task_category in ("sensory_kv_grounded_answer", "sensory_kv_needle_grounding"):
            verified_outcome = proc_metrics["outcome_reward"]
            effective_w_tool = 0.0
        elif task_category == "pulsating_waiting_loop":
            text_l = response_text.lower()
            valid_wait = (
                format_metrics["waiting_cues"] > 0.0
                and not tool_metrics["has_tool_call"]
                and "<tool_response>" not in text_l
                and "the answer is" not in text_l
            )
            verified_outcome = 1.0 if valid_wait else 0.0
            effective_w_tool = 0.0
        elif task_category == "factual_conceptual":
            verified_outcome = proc_metrics["outcome_reward"]
            effective_w_tool = 0.0
        else:
            # Default: verified either via text ground truth match or tool execution match
            verified_outcome = max(
                proc_metrics["outcome_reward"],
                1.0 if tool_metrics["tool_matches_ground_truth"] else 0.0,
            )

        # 4. RND Curiosity Novelty Bonus
        curiosity_score = 0.0
        if hidden_representation is not None:
            h_arr = np.asarray(hidden_representation, dtype=np.float32)
            if h_arr.ndim == 1:
                h_arr = h_arr[None, :]
            curiosity_score = float(self.curiosity_rnd.compute_novelty(h_arr)[0])

        # 5. Concentric Manifold Exploration Bonus
        manifold_metrics = {"manifold_reward": 0.0, "effective_rank": 1.0, "radial_flow": 0.0, "shell_entropy": 0.0}
        if concentric_state is not None:
            manifold_metrics = self.manifold_evaluator.evaluate_manifold_exploration(concentric_state)

        # 6. Anti-Degeneration Guardrail Penalties
        is_strict_json = (
            str(task_category or "").strip().lower() == "structured_output"
            and bool((verifier_spec or {}).get("strict_json_only", False))
        )
        rep_pen = self.guardrails.check_repetition_penalty(token_ids)
        len_pen = self.guardrails.check_length_penalty(
            len(token_ids),
            min_len=4 if is_strict_json else 16,
        )
        total_penalty = rep_pen + len_pen

        # Strict JSON-only prompts forbid prose/<think> tags, so don't incentivize protocol tags on them.
        effective_w_format = 0.0 if is_strict_json else self.w_format
        effective_w_process = 0.0 if is_strict_json else self.w_process

        # 7. Composite Reward Formulation
        total_reward = (
            self.w_outcome * verified_outcome
            + effective_w_tool * tool_metrics["tool_reward"]
            + effective_w_format * format_metrics["format_reward"]
            + effective_w_process * proc_metrics["process_reward"]
            + self.w_routing * routing_metrics["routing_reward"]
            + self.w_domain * domain_metrics["domain_reward"]
            + self.w_reasoning * domain_metrics["reasoning_quality"]
            + self.w_curiosity * curiosity_score
            + self.w_manifold * manifold_metrics["manifold_reward"]
            - self.w_penalty * total_penalty
        )

        return {
            "total_reward": float(total_reward),
            "outcome_reward": float(verified_outcome),
            "tool_reward": float(tool_metrics["tool_reward"]),
            "format_reward": float(format_metrics["format_reward"]),
            "routing_reward": float(routing_metrics["routing_reward"]),
            "domain_reward": float(domain_metrics["domain_reward"]),
            "reasoning_quality": float(domain_metrics["reasoning_quality"]),
            "process_reward": proc_metrics["process_reward"],
            "curiosity_novelty": curiosity_score,
            "manifold_exploration": manifold_metrics["manifold_reward"],
            "manifold_effective_rank": manifold_metrics["effective_rank"],
            "manifold_radial_flow": manifold_metrics["radial_flow"],
            "penalty": float(total_penalty),
            "repetition_penalty": float(rep_pen),
            "length_penalty": float(len_pen),
            "tool_success": tool_metrics["tool_success"],
            "tool_matches_ground_truth": tool_metrics["tool_matches_ground_truth"],
            "tool_calls": tool_metrics.get("tool_calls", []),
            "tool_results": tool_metrics.get("tool_results", []),
            "details": {
                **proc_metrics,
                **manifold_metrics,
                **tool_metrics,
                **format_metrics,
                **routing_metrics,
                **domain_metrics,
            },
        }

    def score_group_rollouts(
        self,
        prompt: str,
        candidates: List[Dict[str, Any]],
        ground_truth: Optional[str] = None,
        task_category: Optional[str] = None,
        expected_tool_call: Optional[str] = None,
        verifier_spec: Optional[Dict[str, Any]] = None,
        difficulty: int = 1,
    ) -> List[Dict[str, Any]]:
        """
        Scores a group of G parallel candidates (for GRPO exploration training).
        Each candidate dict must contain:
          - 'text': str
          - 'tokens': List[int]
          - (optional) 'hidden': np.ndarray [D]
          - (optional) 'state': np.ndarray [K, D]
        """
        G = len(candidates)
        token_lists = [c["tokens"] for c in candidates]

        # Extract embeddings if available
        emb_list = [np.asarray(c.get("hidden"), dtype=np.float32) for c in candidates if c.get("hidden") is not None]
        emb_array = np.stack(emb_list, axis=0) if len(emb_list) == G else None

        # Compute intra-group diversity bonuses
        diversity_bonuses = self.diversity_evaluator.evaluate_group_diversity(
            token_lists, candidate_embeddings=emb_array
        )

        scored_candidates = []
        for i, cand in enumerate(candidates):
            score_dict = self.score_single_trajectory(
                prompt=prompt,
                response_text=cand["text"],
                token_ids=cand["tokens"],
                hidden_representation=cand.get("hidden"),
                concentric_state=cand.get("state"),
                ground_truth=ground_truth,
                task_category=task_category,
                expected_tool_call=expected_tool_call,
                verifier_spec=verifier_spec,
                difficulty=difficulty,
            )
            div_reward = diversity_bonuses[i]
            score_dict["diversity_reward"] = float(div_reward)
            # Add diversity bonus to total reward
            score_dict["total_reward"] += float(self.w_diversity * div_reward)
            scored_candidates.append(score_dict)

        return scored_candidates

    def update_curiosity_with_visited_states(self, state_representations: Any) -> float:
        """Updates the RND curiosity predictor on newly visited policy representations."""
        return self.curiosity_rnd.update_predictor(state_representations)

    def save_checkpoint(self, path: str) -> None:
        """Saves trainable exploration components (RND predictor & running stats) as NumPy .npz."""
        pred = self.curiosity_rnd.predictor.state_dict()
        tgt = self.curiosity_rnd.target.state_dict()
        cfg = {
            "surface_dim": self.surface_dim,
            "w_outcome": self.w_outcome,
            "w_tool_exec": self.w_tool_exec,
            "w_format": self.w_format,
            "w_curiosity": self.w_curiosity,
            "w_manifold": self.w_manifold,
            "w_diversity": self.w_diversity,
            "w_process": self.w_process,
            "w_penalty": self.w_penalty,
        }
        with open(path, "wb") as f:
            np.savez(
                f,
                pred_w1=pred["w1"],
                pred_b1=pred["b1"],
                pred_w2=pred["w2"],
                pred_b2=pred["b2"],
                tgt_w1=tgt["w1"],
                tgt_w2=tgt["w2"],
                running_mean=np.asarray(self.curiosity_rnd.running_stats.mean, dtype=np.float32),
                running_var=np.asarray(self.curiosity_rnd.running_stats.var, dtype=np.float32),
                running_count=np.asarray([self.curiosity_rnd.running_stats.count], dtype=np.float64),
                config_json=np.frombuffer(json.dumps(cfg).encode("utf-8"), dtype=np.uint8),
            )

    def load_checkpoint(self, path: str) -> None:
        """Restores exploration components from NumPy .npz checkpoint."""
        with np.load(path, allow_pickle=False) as data:
            self.curiosity_rnd.predictor.load_state_dict({
                "w1": data["pred_w1"],
                "b1": data["pred_b1"],
                "w2": data["pred_w2"],
                "b2": data["pred_b2"],
            })
            if "tgt_w1" in data and "tgt_w2" in data:
                self.curiosity_rnd.target.load_state_dict({
                    "w1": data["tgt_w1"],
                    "w2": data["tgt_w2"],
                })
            self.curiosity_rnd.running_stats.mean = np.asarray(data["running_mean"], dtype=np.float32)
            self.curiosity_rnd.running_stats.var = np.asarray(data["running_var"], dtype=np.float32)
            self.curiosity_rnd.running_stats.count = float(data["running_count"][0])
            if "config_json" in data:
                cfg = json.loads(bytes(data["config_json"].tolist()).decode("utf-8"))
                self.w_outcome = cfg.get("w_outcome", self.w_outcome)
                self.w_tool_exec = cfg.get("w_tool_exec", self.w_tool_exec)
                self.w_format = cfg.get("w_format", self.w_format)
                self.w_curiosity = cfg.get("w_curiosity", self.w_curiosity)
                self.w_manifold = cfg.get("w_manifold", self.w_manifold)
                self.w_diversity = cfg.get("w_diversity", self.w_diversity)
                self.w_process = cfg.get("w_process", self.w_process)
                self.w_penalty = cfg.get("w_penalty", self.w_penalty)
