"""
CerebroSpheroid V5 Micro — Human vs. AI Text Origin Classifier (Anti-Model-Collapse).
=====================================================================================

Uses the compact `v5_micro` CerebroSpheroid architecture (~41M parameters:
4 sensory self-attention layers + 8 concentric volumetric deliberation shells,
surface_dim=384, radial_dim=192) to distinguish authentic human-authored text
from AI/LLM-generated text inside the Discrete Evidence Engine (DEE).

Why `v5_micro` for DEE Anti-Collapse Filtering:
  - ~82 MB in BF16 -> loads in <1s and classifies thousands of docs/min on a
    single T4 GPU or TPU v5e-1 (and runs cleanly on CPU).
  - Warm-starts directly from the already-trained 10B-token `v5_micro`
    foundation checkpoint (no training from scratch).
  - Uses bidirectional sensory encoding (`encode_sensory(..., is_causal=False)`)
    plus 8-shell spheroid deliberation (`deliberate_cycles_jax`) to inspect
    both local token predictability and document-level discourse cadence.

Operating Modes:
  1. `v5_micro_finetuned_head`: Trained classification head (`classifier.*`)
     on top of the `v5_micro` backbone -> calibrated `[human, ai]` probabilities.
  2. `v5_micro_lm_zero_shot`: When pointed at a base `v5_micro` LM checkpoint
     without fine-tuned `classifier.*` weights, computes neural token-level NLL
     flatness/burstiness + entropy uniformity fused with stylometric signals.
  3. `stylometric_fallback`: Zero-dependency deterministic analyzer when no
     checkpoint or JAX accelerator runtime is configured.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np
    HAS_NUMPY = True
except Exception:
    np = None
    HAS_NUMPY = False

try:
    import jax
    import jax.numpy as jnp
    HAS_JAX = True
except Exception:
    jax = None
    jnp = None
    HAS_JAX = False

from src.v5_config import ModelConfigV5, PRESETS_V5


AI_DETECTOR_PRESET = "v5_micro"
AI_DETECTOR_SYNC_MODEL = "v5_micro_ai_detector"
DEFAULT_AI_THRESHOLD = 0.70

AI_DETECTOR_HEAD_KEYS: Tuple[str, ...] = (
    "classifier.norm.weight",
    "classifier.fc1.weight",
    "classifier.fc1.bias",
    "classifier.head.weight",
    "classifier.head.bias",
    "classifier.temperature",
)

# High-precision LLM discourse markers & synthetic prose tells (lowercased).
# Deliberately excludes normal scientific/technical vocabulary to avoid false
# positives on authentic human academic writing.
_AI_DISCOURSE_MARKERS: Tuple[Tuple[str, float], ...] = (
    ("as an ai language model", 1.00),
    ("as a large language model", 1.00),
    ("as an artificial intelligence", 0.90),
    ("delve into", 0.32),
    ("delving into", 0.32),
    ("rich tapestry", 0.36),
    ("tapestry of", 0.28),
    ("it is important to note that", 0.28),
    ("it's important to note that", 0.28),
    ("it is worth noting that", 0.22),
    ("in today's fast-paced world", 0.42),
    ("in today's digital age", 0.38),
    ("in today's rapidly evolving", 0.38),
    ("a testament to", 0.28),
    ("stands as a testament", 0.34),
    ("navigating the complexities", 0.36),
    ("ever-evolving landscape", 0.38),
    ("dynamic landscape of", 0.30),
    ("multifaceted nature of", 0.30),
    ("fostering a sense of", 0.32),
    ("underscore the importance", 0.26),
    ("underscores the importance", 0.26),
    ("plays a crucial role in", 0.24),
    ("plays a pivotal role in", 0.28),
    ("embark on a journey", 0.34),
    ("shed light on", 0.20),
    ("pave the way for", 0.22),
    ("let's dive in", 0.28),
    ("let's explore", 0.20),
    ("in conclusion, ", 0.22),
    ("in summary, ", 0.20),
    ("ultimately, embracing", 0.34),
    ("harnessing the power of", 0.34),
    ("unlock the full potential", 0.38),
    ("game-changer in", 0.26),
    ("beacon of hope", 0.28),
    ("realm of possibilities", 0.34),
)

_STRUCTURED_TRANSITION_STARTERS: Tuple[str, ...] = (
    "firstly,",
    "secondly,",
    "thirdly,",
    "furthermore,",
    "moreover,",
    "additionally,",
    "consequently,",
    "nonetheless,",
    "ultimately,",
    "overall,",
    "in conclusion,",
    "in summary,",
    "to summarize,",
    "notably,",
    "importantly,",
)

_CODE_LINE_PREFIXES: Tuple[str, ...] = (
    "def ",
    "async def ",
    "class ",
    "import ",
    "from ",
    "fn ",
    "pub fn ",
    "pub struct ",
    "impl ",
    "#include ",
    "package ",
    "func ",
    "function ",
    "const ",
    "let ",
    "export ",
)

_SENTENCE_SPLIT_RE = re.compile(r"[.!?]+(?:\s+|$)")
_WORD_RE = re.compile(r"[A-Za-z0-9']+")


@dataclass
class AiOriginPrediction:
    """Structured Human-vs-AI classification output for a single document."""

    ai_probability: float
    human_probability: float
    label: str  # "human" | "ai" | "uncertain"
    confidence: float
    model_variant: str = AI_DETECTOR_PRESET
    mode: str = "stylometric_fallback"
    stylometric_ai_score: float = 0.0
    neural_ai_score: Optional[float] = None
    explanation: str = ""
    signals: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ai_probability": round(float(self.ai_probability), 6),
            "human_probability": round(float(self.human_probability), 6),
            "label": self.label,
            "confidence": round(float(self.confidence), 6),
            "model_variant": self.model_variant,
            "mode": self.mode,
            "stylometric_ai_score": round(float(self.stylometric_ai_score), 6),
            "neural_ai_score": (
                None if self.neural_ai_score is None else round(float(self.neural_ai_score), 6)
            ),
            "explanation": self.explanation,
            "signals": {k: round(float(v), 5) for k, v in self.signals.items()},
        }


def get_v5_micro_detector_config(max_seq_len: int = 512) -> ModelConfigV5:
    """Returns the canonical `v5_micro` ModelConfigV5 tuned for fast AI-origin classification."""
    cfg_dict = dict(PRESETS_V5[AI_DETECTOR_PRESET])
    cfg_dict["use_selective_loss"] = False
    cfg_dict["use_energy_regularization"] = False
    cfg_dict["use_adaptive_thinking"] = False
    cfg_dict["num_mtp_heads"] = 1
    cfg_dict["sensory_position_steps"] = max(int(cfg_dict.get("sensory_position_steps", 2048)), int(max_seq_len))
    return ModelConfigV5(**cfg_dict)


def _looks_like_code_or_math(text: str) -> bool:
    """Detects source code or dense LaTeX math documents so prose stylometry avoids false positives."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return False
    code_lines = 0
    for ln in lines[:80]:
        if ln.startswith(_CODE_LINE_PREFIXES) or ln.endswith(("{", "};", ";")) or "```" in ln:
            code_lines += 1
    if code_lines >= 3 and (code_lines / max(1, min(len(lines), 80))) >= 0.25:
        return True
    latex_hits = sum(text.count(tok) for tok in ("\\frac", "\\begin{", "\\sum", "\\int", "$$", "\\theorem", "\\proof"))
    if latex_hits >= 3:
        return True
    return False


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def compute_stylometric_ai_score(
    text: str,
    threshold: float = DEFAULT_AI_THRESHOLD,
) -> AiOriginPrediction:
    """Zero-dependency deterministic stylometric Human-vs-AI origin estimator.

    Used both as a fast pre-screener / fallback when no neural `v5_micro` checkpoint
    is available and as an auxiliary signal fused with zero-shot LM perplexity features.
    """
    cleaned = (text or "").strip()
    words = _WORD_RE.findall(cleaned)
    n_words = len(words)
    if n_words < 20:
        return AiOriginPrediction(
            ai_probability=0.15,
            human_probability=0.85,
            label="human",
            confidence=0.70,
            model_variant=AI_DETECTOR_PRESET,
            mode="stylometric_fallback",
            stylometric_ai_score=0.15,
            explanation="Short text (<20 words); insufficient prose cadence for AI-origin flag.",
            signals={"word_count": float(n_words)},
        )

    lower = cleaned.lower()
    is_code_math = _looks_like_code_or_math(cleaned)

    # 1. Explicit AI discourse clichés & synthetic phrasing
    marker_score = 0.0
    matched_markers: List[str] = []
    for phrase, weight in _AI_DISCOURSE_MARKERS:
        hits = lower.count(phrase)
        if hits > 0:
            marker_score += weight * (1.0 + 0.35 * min(hits - 1, 3))
            matched_markers.append(phrase)

    # Direct self-identification ("as an ai language model") is decisive even in code/math
    if marker_score >= 0.95:
        return AiOriginPrediction(
            ai_probability=0.98,
            human_probability=0.02,
            label="ai",
            confidence=0.96,
            model_variant=AI_DETECTOR_PRESET,
            mode="stylometric_fallback",
            stylometric_ai_score=0.98,
            explanation=f"Explicit AI self-reference marker detected: {matched_markers[:3]}",
            signals={"marker_score": marker_score, "word_count": float(n_words)},
        )

    # 2. Sentence-length burstiness (human prose has higher variance / burstiness than LLM prose)
    raw_sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if len(_WORD_RE.findall(s)) >= 3]
    sent_lengths = [len(_WORD_RE.findall(s)) for s in raw_sentences]
    n_sents = len(sent_lengths)
    if n_sents >= 4:
        mean_len = sum(sent_lengths) / float(n_sents)
        var_len = sum((l - mean_len) ** 2 for l in sent_lengths) / float(n_sents)
        cv = math.sqrt(var_len) / max(mean_len, 1.0)
        # LLM essays typically cluster tightly around cv in [0.10, 0.28] with mean_len in [14, 28]
        uniformity_score = max(0.0, min(1.0, (0.34 - cv) / 0.24)) if 12.0 <= mean_len <= 32.0 else 0.0
    else:
        mean_len = float(n_words)
        cv = 0.50
        uniformity_score = 0.0

    # 3. Formulaic transition-word starts ("Furthermore,", "Moreover,", "In conclusion,")
    transition_starts = 0
    for s in raw_sentences:
        sl = s.lstrip(" -*#0123456789.)").lower()
        if any(sl.startswith(tr) for tr in _STRUCTURED_TRANSITION_STARTERS):
            transition_starts += 1
    transition_ratio = transition_starts / float(max(n_sents, 1))

    # 4. Bulleted bold-header list cadence ("**Key Point:** ...") common in LLM summaries
    bold_bullet_hits = len(re.findall(r"(?m)^\s*(?:[-*]|\d+\.)\s+\*\*[^*\n]{2,50}\*\*\s*:", cleaned))
    bold_bullet_score = min(1.0, bold_bullet_hits / 3.0)

    # 5. Lexical diversity band (repeated safe high-probability phrasing)
    lower_words = [w.lower() for w in words]
    unique_ratio = len(set(lower_words)) / float(max(n_words, 1))

    # Combine signals conservatively so authentic human prose/code/math isn't wrongly purged
    logit = -2.35
    logit += min(3.4, marker_score * 3.1)
    logit += transition_ratio * 2.6
    logit += uniformity_score * 1.15
    logit += bold_bullet_score * 1.25
    if is_code_math:
        # Code and math legitimately have uniform syntax & structured steps
        logit -= 1.35

    ai_prob = _sigmoid(logit)
    human_prob = 1.0 - ai_prob
    if ai_prob >= threshold:
        label = "ai"
    elif ai_prob <= (1.0 - threshold):
        label = "human"
    else:
        label = "uncertain" if abs(ai_prob - 0.5) < 0.15 else ("ai" if ai_prob >= 0.5 else "human")
    confidence = abs(ai_prob - 0.5) * 2.0

    reasons: List[str] = []
    if matched_markers:
        reasons.append(f"AI discourse markers ({len(matched_markers)}: {', '.join(matched_markers[:3])})")
    if transition_ratio >= 0.25 and n_sents >= 4:
        reasons.append(f"formulaic transitions ({transition_starts}/{n_sents} sentences)")
    if uniformity_score >= 0.55:
        reasons.append(f"low sentence-length burstiness (CV={cv:.2f})")
    if bold_bullet_hits >= 2:
        reasons.append(f"LLM bold-bullet template ({bold_bullet_hits} items)")
    if not reasons:
        reasons.append("natural human burstiness and phrasing distribution")

    return AiOriginPrediction(
        ai_probability=ai_prob,
        human_probability=human_prob,
        label=label,
        confidence=confidence,
        model_variant=AI_DETECTOR_PRESET,
        mode="stylometric_fallback",
        stylometric_ai_score=ai_prob,
        neural_ai_score=None,
        explanation="; ".join(reasons),
        signals={
            "marker_score": marker_score,
            "sentence_cv": cv,
            "uniformity_score": uniformity_score,
            "transition_ratio": transition_ratio,
            "bold_bullet_hits": float(bold_bullet_hits),
            "unique_word_ratio": unique_ratio,
            "is_code_or_math": 1.0 if is_code_math else 0.0,
        },
    )


# ==============================================================================
# JAX `v5_micro` NEURAL AI-ORIGIN CLASSIFIER ARCHITECTURE
# ==============================================================================


def has_trained_classifier_head(params: Dict[str, Any]) -> bool:
    """Returns True if the loaded parameter dict contains a `v5_micro` AI-origin head."""
    return (
        isinstance(params, dict)
        and "classifier.head.weight" in params
        and "classifier.fc1.weight" in params
    )


def init_ai_detector_head(
    key: Any,
    config: ModelConfigV5,
    dtype: Any = None,
) -> Dict[str, Any]:
    """Initializes the classification head layered on top of the `v5_micro` backbone."""
    if not HAS_JAX:
        raise RuntimeError("JAX is required to initialize v5_micro neural AI detector parameters.")

    target_dtype = dtype if dtype is not None else jnp.float32
    d = int(config.surface_dim)
    k1, k2 = jax.random.split(key, 2)
    fc1_scale = 1.0 / math.sqrt(float(2 * d))
    head_scale = 1.0 / math.sqrt(float(d))

    return {
        "classifier.norm.weight": jnp.ones((d,), dtype=target_dtype),
        "classifier.fc1.weight": (jax.random.normal(k1, (d, 2 * d), dtype=jnp.float32) * fc1_scale).astype(target_dtype),
        "classifier.fc1.bias": jnp.zeros((d,), dtype=target_dtype),
        "classifier.head.weight": (jax.random.normal(k2, (2, d), dtype=jnp.float32) * head_scale).astype(target_dtype),
        "classifier.head.bias": jnp.zeros((2,), dtype=target_dtype),
        "classifier.temperature": jnp.ones((1,), dtype=jnp.float32),
    }


def init_ai_detector_params(
    key: Any,
    config: Optional[ModelConfigV5] = None,
    base_params: Optional[Dict[str, Any]] = None,
    base_buffers: Optional[Tuple[Any, Any]] = None,
    dtype: Any = None,
) -> Tuple[Dict[str, Any], Tuple[Any, Any], ModelConfigV5]:
    """Initializes a full `v5_micro` AI-origin classifier, optionally warm-starting from base params."""
    if not HAS_JAX:
        raise RuntimeError("JAX is required to initialize v5_micro neural AI detector parameters.")

    from .v5_model import init_params_v5

    cfg = config if config is not None else get_v5_micro_detector_config()
    target_dtype = dtype if dtype is not None else jnp.float32
    k_base, k_head = jax.random.split(key, 2)

    if base_params is not None and base_buffers is not None:
        params = dict(base_params)
        buffers = base_buffers
    else:
        params, buffers = init_params_v5(k_base, cfg)
        params = {
            k: v.astype(target_dtype) if jnp.issubdtype(v.dtype, jnp.floating) else v
            for k, v in params.items()
        }

    head_params = init_ai_detector_head(k_head, cfg, dtype=target_dtype)
    for k, v in head_params.items():
        if k not in params:
            params[k] = v
    return params, buffers, cfg


def _rms_norm_jax(x: Any, weight: Any, eps: float = 1e-6) -> Any:
    xf = x.astype(jnp.float32)
    inv_rms = jax.lax.rsqrt(jnp.mean(jnp.square(xf), axis=-1, keepdims=True) + eps)
    return (xf * inv_rms).astype(x.dtype) * weight.astype(x.dtype)


def encode_document_for_ai_detection_jax(
    params: Dict[str, Any],
    buffers: Tuple[Any, Any],
    token_ids: Any,
    attention_mask: Any,
    config: ModelConfigV5,
    is_training: bool = False,
) -> Any:
    """Encodes a batch of documents `[B, L]` via `v5_micro` sensory + 8-shell spheroid deliberation.

    Returns fused representation `[B, 2 * surface_dim]` concatenating masked sensory mean-pool
    and core shell S0 deliberation synthesis.
    """
    from .v5_model import deliberate_cycles_jax, encode_sensory

    # Build bidirectional key-padding mask `[B, 1, 1, L]` for encode_sensory
    mask_f = attention_mask.astype(jnp.float32)
    valid_bool = mask_f > 0.5
    attn_mask = valid_bool[:, None, None, :]

    flux, sensory_kv = encode_sensory(
        params,
        token_ids,
        config=config,
        pos_offset=0,
        is_causal=False,
        attn_mask=attn_mask,
        use_remat=False,
    )  # flux: [B, L, D]

    # Masked mean pooling over active tokens
    denom = jnp.maximum(jnp.sum(mask_f, axis=1, keepdims=True), 1.0)
    mean_flux = (jnp.sum(flux.astype(jnp.float32) * mask_f[:, :, None], axis=1) / denom).astype(flux.dtype)

    # Inject document summary into outer mantle of the 8-shell spheroid & deliberate
    B, D = mean_flux.shape
    K = int(config.num_shells)
    init_state = jnp.zeros((B, K, D), dtype=flux.dtype)
    init_state = init_state.at[:, K - 1, :].set(mean_flux)
    # Seed gentle radial gradient so inner shells engage immediately
    if K > 1:
        init_state = init_state.at[:, 0, :].set((0.25 * mean_flux.astype(jnp.float32)).astype(flux.dtype))

    delib_out = deliberate_cycles_jax(
        params,
        init_state,
        buffers,
        config=config,
        is_training=is_training,
        sensory_kv=sensory_kv,
        return_energy=False,
    )
    final_state = delib_out[0]
    core_s0 = final_state[:, 0, :]  # [B, D]

    norm_w = params["classifier.norm.weight"]
    h_sens = _rms_norm_jax(mean_flux, norm_w)
    h_core = _rms_norm_jax(core_s0, norm_w)
    return jnp.concatenate([h_sens, h_core], axis=-1)  # [B, 2*D]


def forward_ai_detector_jax(
    params: Dict[str, Any],
    buffers: Tuple[Any, Any],
    token_ids: Any,
    attention_mask: Any,
    config: ModelConfigV5,
    is_training: bool = False,
) -> Any:
    """Computes temperature-calibrated `[B, 2]` logits (`[human_logit, ai_logit]`)."""
    fused = encode_document_for_ai_detection_jax(
        params=params,
        buffers=buffers,
        token_ids=token_ids,
        attention_mask=attention_mask,
        config=config,
        is_training=is_training,
    )
    w_fc1 = params["classifier.fc1.weight"].astype(jnp.float32)
    b_fc1 = params["classifier.fc1.bias"].astype(jnp.float32)
    w_head = params["classifier.head.weight"].astype(jnp.float32)
    b_head = params["classifier.head.bias"].astype(jnp.float32)
    temp = jnp.clip(params.get("classifier.temperature", jnp.ones((1,), dtype=jnp.float32)).astype(jnp.float32), 0.25, 10.0)

    h = jax.nn.silu(jnp.matmul(fused.astype(jnp.float32), w_fc1.T) + b_fc1)
    logits = (jnp.matmul(h, w_head.T) + b_head) / temp
    return logits


def compute_ai_detector_loss_jax(
    params: Dict[str, Any],
    buffers: Tuple[Any, Any],
    token_ids: Any,
    attention_mask: Any,
    labels: Any,
    config: ModelConfigV5,
    label_smoothing: float = 0.05,
    ai_class_weight: float = 1.0,
) -> Tuple[Any, Dict[str, Any]]:
    """Computes label-smoothed 2-class cross-entropy loss (`0=human, 1=ai`) + batch accuracy."""
    logits = forward_ai_detector_jax(
        params=params,
        buffers=buffers,
        token_ids=token_ids,
        attention_mask=attention_mask,
        config=config,
        is_training=True,
    )
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    labels_i = labels.astype(jnp.int32)
    one_hot = jax.nn.one_hot(labels_i, num_classes=2, dtype=jnp.float32)
    eps = float(max(0.0, min(0.25, label_smoothing)))
    smooth_targets = one_hot * (1.0 - eps) + (eps / 2.0)

    per_sample_loss = -jnp.sum(smooth_targets * log_probs, axis=-1)
    sample_weights = jnp.where(labels_i == 1, float(ai_class_weight), 1.0)
    loss = jnp.sum(per_sample_loss * sample_weights) / jnp.maximum(jnp.sum(sample_weights), 1.0)

    preds = jnp.argmax(logits, axis=-1)
    acc = jnp.mean((preds == labels_i).astype(jnp.float32))
    ai_probs = jax.nn.softmax(logits, axis=-1)[:, 1]
    return loss, {"loss": loss, "accuracy": acc, "mean_ai_prob": jnp.mean(ai_probs)}


def zero_shot_lm_curvature_features_jax(
    params: Dict[str, Any],
    token_ids: Any,
    attention_mask: Any,
    config: ModelConfigV5,
    buffers: Optional[Tuple[Any, Any]] = None,
) -> Tuple[Any, Any, Any]:
    """Computes per-document zero-shot neural LM features through the full causal
    `v5_micro` Spheroid pipeline (sensory encoder -> 8-shell deliberation -> motor `emit_step`):
      - `mean_nll`: average causal token negative log-likelihood
      - `nll_cv`: coefficient of variation of token-level NLL (burstiness)
      - `mean_entropy`: average next-token predictive entropy

    AI-generated text typically shows low `mean_nll`, low `nll_cv` (flat surprisal),
    and low `mean_entropy` compared to human writing.
    """
    from .v5_model import (
        apply_rope,
        deliberate_cycles_jax,
        emit_step,
        encode_sensory,
        generate_small_world_indices,
    )

    if buffers is None:
        buffers = generate_small_world_indices(
            int(config.num_shells),
            int(getattr(config, "num_shortcut_tracts", getattr(config, "num_tracts", 48))),
            bidirectional=bool(getattr(config, "use_bidirectional_tracts", True)),
            max_span=int(getattr(config, "shortcut_max_span", 0) or 0),
            outward_only=bool(getattr(config, "use_outward_only_tracts", False)),
        )

    flux, (k_sens, v_sens) = encode_sensory(
        params,
        token_ids,
        config=config,
        pos_offset=0,
        is_causal=True,
        attn_mask=None,
        use_remat=False,
    )
    B, L, D = flux.shape
    st_dtype = flux.dtype
    pos_all = jnp.arange(L, dtype=jnp.int32)
    valid_bool = (attention_mask > 0.5)[:, None, None, :]

    if getattr(config, "use_rope", True):
        k_rot = apply_rope(k_sens, pos_all, theta=config.rope_theta)
    else:
        k_rot = k_sens

    # Seed initial spheroid state strictly from causal prefix token 0 (zero future leakage)
    K = int(config.num_shells)
    init_state = jnp.zeros((B, K, D), dtype=st_dtype)
    prefix0 = flux[:, 0, :]
    init_state = init_state.at[:, K - 1, :].set(prefix0)
    if K > 1:
        init_state = init_state.at[:, 0, :].set((0.25 * prefix0.astype(jnp.float32)).astype(st_dtype))

    delib_out = deliberate_cycles_jax(
        params,
        init_state,
        buffers,
        config=config,
        is_training=False,
        sensory_kv=None,
        return_energy=False,
    )
    init_core_state = delib_out[0].astype(st_dtype)
    init_plan = jnp.zeros((B, D), dtype=st_dtype)
    keep_base_state = bool(getattr(config, "use_sensory_core_coupling", False)) and (
        not bool(getattr(config, "use_per_token_efference", False))
    )

    # Stream causal motor emission step-by-step via lax.scan so peak logit memory stays O(B*V)
    def _causal_lm_step(carry, t):
        st, pl = carry
        feed = jnp.where(t == 0, jnp.zeros((B, D), dtype=st_dtype), flux[:, t, :])
        step_mask = valid_bool & (pos_all[None, None, None, :] <= t)
        q_pos = jnp.maximum(t, 1)
        step_logits, n_st, _, n_pl = emit_step(
            params,
            st,
            (k_rot, v_sens),
            pl,
            None,
            t,
            buffers,
            config=config,
            auditory_feedback=feed,
            repetition_penalty=1.0,
            attn_mask=step_mask,
            query_position=q_pos,
            keys_pre_rotated=True,
        )
        lp = jax.nn.log_softmax(step_logits.astype(jnp.float32), axis=-1)
        pr = jnp.exp(lp)
        tgt = token_ids[:, t + 1]
        tgt_lp = jnp.take_along_axis(lp, tgt[:, None], axis=-1).squeeze(-1)
        tok_nll_t = -tgt_lp
        tok_ent_t = -jnp.sum(pr * lp, axis=-1)
        next_st = st if keep_base_state else n_st.astype(st_dtype)
        return (next_st, n_pl.astype(st_dtype)), (tok_nll_t, tok_ent_t)

    _, (tok_nll_seq, tok_ent_seq) = jax.lax.scan(
        _causal_lm_step,
        (init_core_state, init_plan),
        jnp.arange(max(L - 1, 0), dtype=jnp.int32),
    )
    tok_nll = jnp.swapaxes(tok_nll_seq, 0, 1)  # [B, L-1]
    tok_ent = jnp.swapaxes(tok_ent_seq, 0, 1)  # [B, L-1]

    valid = (attention_mask[:, 1:] > 0.5).astype(jnp.float32)
    denom = jnp.maximum(jnp.sum(valid, axis=1), 1.0)

    mean_nll = jnp.sum(tok_nll * valid, axis=1) / denom
    var_nll = jnp.sum(jnp.square(tok_nll - mean_nll[:, None]) * valid, axis=1) / denom
    nll_cv = jnp.sqrt(jnp.maximum(var_nll, 1e-8)) / jnp.maximum(mean_nll, 1e-4)
    mean_ent = jnp.sum(tok_ent * valid, axis=1) / denom
    return mean_nll, nll_cv, mean_ent


def load_v5_tokenizer(tokenizer_path: Optional[str] = None, vocab_size: int = 32000) -> Any:
    """Loads the LLaMA-32k tokenizer used by CerebroSpheroid V5 (with offline fallback)."""
    try:
        from transformers import AutoTokenizer
    except Exception:
        return None

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    candidates: List[Tuple[str, bool]] = []
    if tokenizer_path:
        candidates.append((tokenizer_path, os.path.isdir(tokenizer_path)))
    local_tok = os.path.join(repo_root, "data", "tokenizer")
    if os.path.isdir(local_tok):
        candidates.append((local_tok, True))
    candidates.extend([
        ("huggyllama/llama-7b", False),
        ("openlm-research/open_llama_7b", False),
        ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", False),
    ])

    hf_token = None
    try:
        from src.hf_utils import get_hf_token
        hf_token = get_hf_token()
    except Exception:
        hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")

    for cand, is_local in candidates:
        try:
            kwargs: Dict[str, Any] = {"local_files_only": is_local}
            if hf_token and not is_local:
                kwargs["token"] = hf_token
            tok = AutoTokenizer.from_pretrained(cand, **kwargs)
            if getattr(tok, "pad_token_id", None) is None:
                tok.pad_token_id = 0
            if len(tok) <= vocab_size:
                return tok
        except Exception:
            continue
    return None


def encode_texts_to_padded_batch(
    texts: Sequence[str],
    tokenizer: Any,
    max_seq_len: int = 512,
    vocab_size: int = 32000,
) -> Tuple[Any, Any]:
    """Tokenizes and pads a batch of texts into `(token_ids [B, L], attention_mask [B, L])`."""
    if not HAS_NUMPY:
        raise RuntimeError("NumPy is required for neural batch tokenization.")

    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0) if tokenizer is not None else 0
    bos_id = int(getattr(tokenizer, "bos_token_id", 1) or 1) if tokenizer is not None else 1

    encoded: List[List[int]] = []
    for txt in texts:
        s = (txt or "").strip()
        if tokenizer is not None:
            ids = tokenizer.encode(s, add_special_tokens=False)
            ids = [bos_id] + [int(t) for t in ids[: max_seq_len - 1] if 0 <= int(t) < vocab_size]
        else:
            raw = s.encode("utf-8", errors="ignore")[: max_seq_len - 1]
            ids = [bos_id] + [(int(b) + 3) % vocab_size for b in raw]
        if len(ids) < 2:
            ids = [bos_id, pad_id]
        encoded.append(ids)

    # Bucket sequence length to powers of 2 / multiples of 64 to keep XLA JIT cache tiny
    max_len_in_batch = max(len(x) for x in encoded)
    bucket_len = min(max_seq_len, max(64, ((max_len_in_batch + 63) // 64) * 64))

    batch_ids = np.full((len(encoded), bucket_len), pad_id, dtype=np.int32)
    batch_mask = np.zeros((len(encoded), bucket_len), dtype=np.float32)
    for i, ids in enumerate(encoded):
        n = min(len(ids), bucket_len)
        batch_ids[i, :n] = ids[:n]
        batch_mask[i, :n] = 1.0
    return batch_ids, batch_mask


def resolve_ai_detector_checkpoint(
    checkpoint_path: Optional[str] = None,
    auto_download: bool = False,
    cache_dir: Optional[str] = None,
    cloud_url: str = "https://bioflo.in/api/cerebro/sync.php",
    cloud_token: Optional[str] = None,
) -> Optional[str]:
    """Resolves a local `v5_micro` AI-detector checkpoint or pulls from bioflo.in if enabled."""
    if checkpoint_path and os.path.exists(checkpoint_path):
        return checkpoint_path

    if not auto_download:
        return checkpoint_path if (checkpoint_path and os.path.exists(checkpoint_path)) else None

    target_dir = cache_dir or os.path.join(
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
        "checkpoints",
        AI_DETECTOR_SYNC_MODEL,
    )
    os.makedirs(target_dir, exist_ok=True)
    det_cache = os.path.join(target_dir, f"{AI_DETECTOR_SYNC_MODEL}_best.safetensors")
    if os.path.exists(det_cache):
        return det_cache

    try:
        from src.cloud_sync import get_sync_token, pull_checkpoint
        tok = get_sync_token(cloud_token)
        # Try dedicated fine-tuned detector slot first
        if pull_checkpoint(det_cache, target_type="best", model=AI_DETECTOR_SYNC_MODEL, url=cloud_url, token=tok) and os.path.exists(det_cache):
            return det_cache
        # Fallback to trained 10B-token base v5_micro foundation checkpoint (zero-shot LM mode)
        base_cache = os.path.join(target_dir, "v5_micro_foundation_best.pt")
        if os.path.exists(base_cache):
            return base_cache
        if pull_checkpoint(base_cache, target_type="best", model=AI_DETECTOR_PRESET, url=cloud_url, token=tok) and os.path.exists(base_cache):
            return base_cache
    except Exception:
        pass
    return None


class V5MicroAiDetector:
    """Production Human-vs-AI classifier powered by CerebroSpheroid `v5_micro`.

    Automatically selects the strongest available backend:
      1. Fine-tuned `v5_micro` classification head (`v5_micro_finetuned_head`)
      2. Base 10B-token `v5_micro` LM zero-shot surprisal/burstiness (`v5_micro_lm_zero_shot`)
      3. Deterministic pure-Python stylometric fallback (`stylometric_fallback`)
    """

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        tokenizer_path: Optional[str] = None,
        max_seq_len: int = 512,
        batch_size: int = 32,
        threshold: float = DEFAULT_AI_THRESHOLD,
        dtype: str = "auto",
        auto_download: bool = False,
        strict_neural: bool = False,
    ):
        self.max_seq_len = max(64, int(max_seq_len))
        self.batch_size = max(1, int(batch_size))
        self.threshold = float(threshold)
        self.config = get_v5_micro_detector_config(max_seq_len=self.max_seq_len)
        self.params: Optional[Dict[str, Any]] = None
        self.buffers: Optional[Tuple[Any, Any]] = None
        self.tokenizer: Any = None
        self.mode: str = "stylometric_fallback"
        self.checkpoint_path: Optional[str] = None
        self._jit_head_fn = None
        self._jit_lm_fn = None

        resolved = resolve_ai_detector_checkpoint(checkpoint_path, auto_download=auto_download)
        if resolved and HAS_JAX and HAS_NUMPY:
            self._load_neural_checkpoint(resolved, tokenizer_path=tokenizer_path, dtype=dtype)
        elif strict_neural:
            raise RuntimeError(
                f"Strict neural mode requested for v5_micro AI detector, but "
                f"HAS_JAX={HAS_JAX}, HAS_NUMPY={HAS_NUMPY}, checkpoint={resolved!r}."
            )

    def _resolve_dtype(self, dtype: str) -> Any:
        d = (dtype or "auto").strip().lower()
        if d in ("bf16", "bfloat16"):
            return jnp.bfloat16
        if d in ("fp16", "float16"):
            return jnp.float16
        if d in ("fp32", "float32"):
            return jnp.float32
        backend = jax.default_backend().lower()
        if backend == "tpu":
            return jnp.bfloat16
        if backend == "gpu":
            dev_kind = jax.devices()[0].device_kind.lower() if jax.devices() else ""
            if any(k in dev_kind for k in ("a100", "h100", "h200", "l4", "rtx 30", "rtx 40", "rtx 50")):
                return jnp.bfloat16
            return jnp.float16
        return jnp.float32

    def _load_neural_checkpoint(
        self,
        ckpt_path: str,
        tokenizer_path: Optional[str] = None,
        dtype: str = "auto",
    ) -> None:
        from .checkpoint import decode_safetensors_bytes, infer_v5_config_from_checkpoint, load_jax_checkpoint

        target_dtype = self._resolve_dtype(dtype)
        cfg = infer_v5_config_from_checkpoint(ckpt_path, default_preset=AI_DETECTOR_PRESET)
        cfg.use_selective_loss = False
        cfg.use_energy_regularization = False
        cfg.use_adaptive_thinking = False
        cfg.num_mtp_heads = 1
        params, buffers, cfg, _meta = load_jax_checkpoint(
            ckpt_path,
            config=cfg,
            target_dtype=target_dtype,
            default_preset=AI_DETECTOR_PRESET,
        )

        # Also extract any `classifier.*` tensors from native safetensors checkpoint
        if ckpt_path.endswith(".safetensors") and os.path.exists(ckpt_path):
            try:
                with open(ckpt_path, "rb") as fh:
                    raw_tensors, _raw_meta = decode_safetensors_bytes(fh.read())
                for k in AI_DETECTOR_HEAD_KEYS:
                    if k in raw_tensors:
                        arr = raw_tensors[k]
                        dt = jnp.float32 if k == "classifier.temperature" else target_dtype
                        params[k] = jnp.asarray(arr, dtype=dt)
            except Exception:
                pass

        self.config = cfg
        self.params = params
        self.buffers = buffers
        self.checkpoint_path = ckpt_path
        self.tokenizer = load_v5_tokenizer(tokenizer_path=tokenizer_path, vocab_size=int(cfg.vocab_size))

        if has_trained_classifier_head(params):
            self.mode = "v5_micro_finetuned_head"
            cfg_ref = self.config

            @jax.jit
            def _predict_head(p, b, ids, mask):
                logits = forward_ai_detector_jax(p, b, ids, mask, cfg_ref, is_training=False)
                return jax.nn.softmax(logits, axis=-1)

            self._jit_head_fn = _predict_head
        else:
            self.mode = "v5_micro_lm_zero_shot"
            cfg_ref = self.config

            @jax.jit
            def _predict_lm(p, b, ids, mask):
                return zero_shot_lm_curvature_features_jax(p, ids, mask, cfg_ref, buffers=b)

            self._jit_lm_fn = _predict_lm

    def classify_text(self, text: str) -> AiOriginPrediction:
        return self.classify_batch([text])[0]

    def classify_batch(self, texts: Sequence[str]) -> List[AiOriginPrediction]:
        if not texts:
            return []

        if self.params is None or self.buffers is None or not HAS_JAX or not HAS_NUMPY:
            return [compute_stylometric_ai_score(t, threshold=self.threshold) for t in texts]

        results: List[AiOriginPrediction] = []
        for start in range(0, len(texts), self.batch_size):
            chunk = list(texts[start : start + self.batch_size])
            batch_ids, batch_mask = encode_texts_to_padded_batch(
                chunk,
                tokenizer=self.tokenizer,
                max_seq_len=self.max_seq_len,
                vocab_size=int(self.config.vocab_size),
            )
            ids_j = jnp.asarray(batch_ids, dtype=jnp.int32)
            mask_j = jnp.asarray(batch_mask, dtype=jnp.float32)

            if self.mode == "v5_micro_finetuned_head" and self._jit_head_fn is not None:
                probs = np.asarray(self._jit_head_fn(self.params, self.buffers, ids_j, mask_j), dtype=np.float32)
                for idx, txt in enumerate(chunk):
                    human_p = float(probs[idx, 0])
                    ai_p = float(probs[idx, 1])
                    stylo = compute_stylometric_ai_score(txt, threshold=self.threshold)
                    # Hard override only on explicit AI self-identification ("as an ai language model")
                    if stylo.stylometric_ai_score >= 0.95 and ai_p < 0.90:
                        ai_p = max(ai_p, 0.95)
                        human_p = 1.0 - ai_p
                    label = "ai" if ai_p >= self.threshold else ("human" if ai_p <= (1.0 - self.threshold) else ("ai" if ai_p >= 0.5 else "human"))
                    results.append(
                        AiOriginPrediction(
                            ai_probability=ai_p,
                            human_probability=human_p,
                            label=label,
                            confidence=abs(ai_p - 0.5) * 2.0,
                            model_variant=AI_DETECTOR_PRESET,
                            mode="v5_micro_finetuned_head",
                            stylometric_ai_score=stylo.stylometric_ai_score,
                            neural_ai_score=float(probs[idx, 1]),
                            explanation=f"v5_micro neural classifier P(AI)={ai_p:.3f}; stylometric={stylo.stylometric_ai_score:.3f}",
                            signals={
                                **stylo.signals,
                                "v5_micro_ai_prob": float(probs[idx, 1]),
                            },
                        )
                    )
            else:
                mean_nll, nll_cv, mean_ent = self._jit_lm_fn(self.params, self.buffers, ids_j, mask_j)
                mean_nll_np = np.asarray(mean_nll, dtype=np.float32)
                nll_cv_np = np.asarray(nll_cv, dtype=np.float32)
                mean_ent_np = np.asarray(mean_ent, dtype=np.float32)
                for idx, txt in enumerate(chunk):
                    stylo = compute_stylometric_ai_score(txt, threshold=self.threshold)
                    nll = float(mean_nll_np[idx])
                    cv = float(nll_cv_np[idx])
                    ent = float(mean_ent_np[idx])
                    # Low NLL + low surprisal burstiness (CV) + low entropy indicates synthetic LM cadence
                    nll_signal = max(0.0, min(1.0, (3.4 - nll) / 2.2))
                    flatness_signal = max(0.0, min(1.0, (0.95 - cv) / 0.55))
                    ent_signal = max(0.0, min(1.0, (3.2 - ent) / 2.0))
                    neural_p = _sigmoid(-1.6 + 1.5 * nll_signal + 1.4 * flatness_signal + 0.9 * ent_signal)
                    # Fuse zero-shot LM signal (55%) + stylometric signal (45%)
                    ai_p = max(stylo.stylometric_ai_score if stylo.stylometric_ai_score >= 0.95 else 0.0, 0.55 * neural_p + 0.45 * stylo.stylometric_ai_score)
                    ai_p = max(0.0, min(1.0, ai_p))
                    human_p = 1.0 - ai_p
                    label = "ai" if ai_p >= self.threshold else ("human" if ai_p <= (1.0 - self.threshold) else ("ai" if ai_p >= 0.5 else "human"))
                    results.append(
                        AiOriginPrediction(
                            ai_probability=ai_p,
                            human_probability=human_p,
                            label=label,
                            confidence=abs(ai_p - 0.5) * 2.0,
                            model_variant=AI_DETECTOR_PRESET,
                            mode="v5_micro_lm_zero_shot",
                            stylometric_ai_score=stylo.stylometric_ai_score,
                            neural_ai_score=neural_p,
                            explanation=(
                                f"v5_micro zero-shot LM (NLL={nll:.2f}, CV={cv:.2f}, H={ent:.2f}) "
                                f"fused with stylometry ({stylo.stylometric_ai_score:.2f})"
                            ),
                            signals={
                                **stylo.signals,
                                "lm_mean_nll": nll,
                                "lm_nll_cv": cv,
                                "lm_mean_entropy": ent,
                                "neural_zero_shot_ai_prob": neural_p,
                            },
                        )
                    )
        return results


def save_ai_detector_checkpoint(
    output_path: str,
    params: Dict[str, Any],
    buffers: Tuple[Any, Any],
    config: ModelConfigV5,
    metrics: Optional[Dict[str, Any]] = None,
    force_bf16: bool = True,
) -> str:
    """Saves a complete `v5_micro` Human-vs-AI classifier checkpoint in native `.safetensors`."""
    if not HAS_NUMPY:
        raise RuntimeError("NumPy is required to save safetensors checkpoints.")

    import json
    from .checkpoint import encode_safetensors_bytes

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    tensors: Dict[str, Any] = {}
    for k, v in params.items():
        tensors[k] = v
    if buffers is not None and len(buffers) == 2:
        tensors["core.src_indices"] = buffers[0]
        tensors["core.dst_indices"] = buffers[1]

    meta = {
        "format": "cerebrospheroid_v5_ai_detector",
        "preset": AI_DETECTOR_PRESET,
        "surface_dim": str(config.surface_dim),
        "radial_dim": str(config.radial_dim),
        "num_shells": str(config.num_shells),
        "num_heads": str(config.num_heads),
        "num_sensory_layers": str(config.num_sensory_layers),
        "thinking_cycles": str(config.thinking_cycles),
        "vocab_size": str(config.vocab_size),
        "has_classifier_head": "true",
        "metrics_json": json.dumps(metrics or {}, sort_keys=True),
    }
    raw = encode_safetensors_bytes(
        tensors,
        metadata=meta,
        force_bf16=force_bf16,
        compact_int=True,
    )
    tmp_path = output_path + ".tmp"
    with open(tmp_path, "wb") as fh:
        fh.write(raw)
    os.replace(tmp_path, output_path)
    return output_path
