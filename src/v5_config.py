"""
Shared CerebroSpheroid V5 Configuration & Presets
=================================================

Single source of truth for ModelConfigV5 and PRESETS_V5 used across
the JAX runtime (`src/jax/v5_model.py`), checkpointing, and tooling.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple


# Canonical context horizon bounds for agentic long-context training & inference
MAX_CONTEXT_LENGTH: int = 1_048_576          # 1M-token RoPE agentic context ceiling
MAX_AUTO_LEARNED_POS_STEPS: int = 8192       # Auto-sizing ceiling for learned pos/phase tables (RoPE handles >8k..1M)


def resolve_long_context_rope_theta(
    max_seq_len: int,
    base_theta: float = 500000.0,
) -> float:
    """Returns RoPE base frequency for `max_seq_len`.

    Preserves `base_theta` (500,000.0) up to 32,768 tokens for bit-identical parity with
    existing checkpoints, and applies smooth Adjusted Base Frequency (ABF) scaling for
    64k..1M+ agentic contexts when no explicit `--rope-theta` override is supplied.
    """
    seq = max(1, int(max_seq_len))
    base = float(base_theta)
    if seq <= 32768:
        return base
    scale = float(seq) / 32768.0
    return round(base * (scale ** 1.1), 1)


# Archived pre-V5.1 defaults (preserved for historical reference only; no longer used as active fallback)
LEGACY_V5_CONFIG_ARCHIVE: Dict[str, Any] = {
    "max_phase_steps": 4096,
    "sensory_position_steps": 1024,
    "num_sensory_layers": 1,
    "max_seq_len": 32768,
    "top_k_resonance": 16,
    "use_centralized_readout": True,
    "use_core_halting": True,
    "use_bidirectional_tracts": False,
    "preserve_shell_norm_clamp": True,
}


@dataclass
class ModelConfigV5:
    """Architectural hyperparameters for CerebroSpheroid V5.1 (JAX)."""
    vocab_size: int = 32000            # LLaMA Byte-Fallback BPE
    surface_dim: int = 768             # Spheroid boundary dimension (D)
    radial_dim: int = 512              # Radial wave channel depth (D_r)
    num_shells: int = 32               # Concentric spherical laminae (K)
    num_shortcut_tracts: int = 96      # Axonal shortcut tracts
    num_heads: int = 8                 # Arcuate Fasciculus cross-resonance heads
    max_phase_steps: int = 2048        # Premotor phase clock horizon
    sensory_position_steps: int = 2048 # Learned sensory position embedding capacity
    thinking_cycles: int = 4           # Subconscious deliberation steps before emission
    phase_scale: float = 2.0           # Normalized phase clock signal amplitude
    dropout: float = 0.0               # Regularization dropout (reserved)
    use_tied_embeddings: bool = True   # Affine-tied sensory-motor dictionary
    use_swiglu: bool = True            # SwiGLU non-linear gating
    use_shell_tap: bool = True         # Multi-shell efferent tap
    use_plan: bool = True              # Recurrent premotor executive plan
    use_sensory_self_attn: bool = True # Contextual inter-token self-attention in SensoryInputDNN
    num_sensory_layers: int = 4        # Stacked self-attention blocks in sensory encoder (V5.1)
    use_rope: bool = True              # Rotary Position Embeddings in Arcuate cross-resonance
    rope_theta: float = 500000.0       # Rotary Position Embedding base (32k+ horizon)
    max_seq_len: int = 2048            # Precomputed rotary horizon
    top_k_resonance: int = 0           # Full dense resonance in V5.1 (0 disables top-k truncation)
    use_deliberation_probe: bool = True        # Subconscious core probe of sensory KV buffer
    use_per_token_efference: bool = False      # Per-token motor efference feedback into core
    use_centralized_readout: bool = False      # Full-mantle readout in V5.1 (False)
    use_contractive_deliberation: bool = True  # Contractive state estimation
    contractive_delib_decay: float = 0.75      # Exponential decay rate for deliberation step size
    deliberation_early_halt_thresh: float = 0.025  # Early halt threshold on Shell 0 innovation
    use_spectral_core_readout: bool = True     # Orthonormal DCT multi-band spectral decomposition on Shell 0
    spectral_band_splits: Optional[Tuple[int, int, int]] = None  # Optional Low/Mid/High band splits
    use_core_inquiry: bool = True              # Deliberation probe inquiry driven by Shell 0
    use_dual_evidence_grounding: bool = True   # Dual evidence grounding (Core S0 + Mantle S15)
    sensory_evidence_core_scale: float = 0.05  # Evidence injection step scale
    use_core_halting: bool = True              # Core Shell 0 halting/readout gating
    deliberation_oscillation_halt: bool = True # Detect limit cycle / oscillation in deliberation
    use_laminar_transport: bool = True         # Learned depth-dependent inter-shell laminar transport gates
    # Frontier 2026 Architectural Upgrades
    use_adaptive_thinking: bool = False        # Dynamic halting gate during subconscious deliberation (enable in SFT/reasoning)
    min_thinking_cycles: int = 1               # Minimum deliberation cycles before confidence early-exit
    max_thinking_cycles: int = 8               # Upper bound for adaptive deliberation
    thinking_halt_threshold: float = 0.75      # Halting confidence threshold
    thinking_cost_weight: float = 0.001        # Mild ACT / PonderNet geometric prior regularization
    use_confidence_thinking: bool = False      # SFT calibrated confidence-gated deliberation & dynamic inference early-exit
    thinking_confidence_loss_weight: float = 0.15  # BCE calibration weight supervising core.halting_gate
    thinking_confidence_target_ce: float = 2.0 # Per-sample CE pivot for calibrated confidence targets
    thinking_target_avg_cycles: float = 2.5    # PonderNet geometric prior mean cycle target (prevents halting collapse)
    thinking_bptt_cycles: int = 0              # Truncated BPTT for thinking cycles (0: full BPTT; 1: DEQ/stop-grad warmup over C-1 cycles; k: backprop final k cycles only)
    # Per-token recurrent shell cascade (ports thinking-cycle recurrence to every token in training & decode)
    per_token_delib_cycles: int = 1            # Recurrent deliberate_step passes per token (1=legacy single pass; >1=true K*R per-token depth)
    per_token_delib_alpha: float = 1.0         # Per-cycle residual update scale (1.0=full replacement; <1.0=contractive damping)
    per_token_delib_bptt_cycles: int = 0       # Truncated BPTT over per-token cycles (0=full BPTT; k=backprop final k cycles only)
    per_token_delib_norm_clamp: bool = False   # Preserve per-shell radial norm hierarchy across repeated per-token cycles
    per_token_delib_adaptive: bool = False     # Reuse core.halting_gate for per-token inference early-exit (lax.while_loop) when R>1
    num_mtp_heads: int = 1                     # Multi-Token Prediction heads
    use_sparse_mot: bool = True                # Mixture-of-Tracts sparse axonal routing
    top_k_tracts: int = 24                     # Active shortcut tracts routed per step
    use_energy_regularization: bool = True     # Contrastive fixed-point energy guard
    enable_multimodal: bool = True             # Multimodal continuous sensory projection
    visual_dim: int = 512                      # Perceptual / Visual patch dimension
    audio_dim: int = 512                       # Acoustic / Audio frame dimension
    num_visual_patches: int = 16               # Default visual tokens per perceptual stimulus
    image_patch_size: int = 16                 # Pixel patch size (16x16)
    tool_token_id: Optional[int] = 31          # Token ID for tool execution trigger
    act_token_id: Optional[int] = 31           # Backward-compatible alias for tool_token_id
    think_token_id: Optional[int] = 29
    think_end_token_id: Optional[int] = 30
    tool_end_token_id: Optional[int] = 32
    act_end_token_id: Optional[int] = 32
    router_loss_weight: float = 0.0
    energy_reg_weight: float = 0.01
    use_selective_loss: bool = False           # Noise-capped selective token weighting
    selective_focal_gamma: float = 0.5         # Mild focal exponent on mastered tokens
    selective_noise_cap: float = 8.5           # Soft CE cap attenuating web-noise spikes
    z_loss_weight: float = 0.0                 # Logit Z-loss regularizer
    use_bidirectional_tracts: bool = True      # Bidirectional Option B tracts (V5.1)
    use_sequential_cascade: bool = True        # Sequential K-1 -> 0 shell cascade
    use_sync_inward_cascade: bool = True       # Synchronous inward cascade with mixed identity+SwiGLU connectors
    use_sensory_core_coupling: bool = True     # Per-token sensory-core coupling without recurrent h_t drift
    use_parallel_plan_scan: bool = True        # Parallel associative scan for plan recurrence
    preserve_shell_norm_clamp: bool = True     # Preserve per-shell radial norm hierarchy
    # Depth-preservation & anti-shortcut-collapse guardrails (prevents middle-shell dormancy on deep K>=16 spheroids)
    sync_inward_alpha_min: float = -0.5        # Minimum logit for core.sync_inward_alpha (sigmoid(-0.5) ≈ 0.378 cascade floor)
    shortcut_dropout_rate: float = 0.25        # Per-tract inverted dropout during training so shortcuts cannot starve middle shells
    shortcut_mix_max: float = 0.20             # Upper ceiling on core.shortcut_mix_scale (prevents shortcut highway dominance; safe for resume)
    shortcut_gate_min: float = -2.5            # Lower logit clamp on core.shortcut_gate (prevents permanent tract death)
    shortcut_gate_max: float = 2.0             # Upper logit clamp on core.shortcut_gate (prevents static bias overpowering dynamic router)
    shortcut_flux_cap: float = 4.0             # Per-token sum cap on active shortcut conductances (bounds s_mix * sum(gates) <= 0.80)
    shell_gain_min: float = 0.20               # Minimum effective core.shell_gains so inner/middle SwiGLU shells stay awake
    shell_balance_loss_weight: float = 0.01    # Reverse-KL anti-starvation regularizer on motor.shell_score (0.0 at eval)
    # Input-conditioned dynamic Mixture-of-Tracts (MoT) & low-rank factorized axonal tracts
    use_dynamic_mot: bool = True               # Source-shell input-conditioned per-token axonal tract routing (zero-init drop-in)
    mot_token_top_k: int = 0                   # Per-token active tracts (0 = auto min(top_k_tracts, max(4, top_k_tracts // 2)))
    mot_block_top_k: int = 0                   # Block-level dense MXU candidate tract pool (0 = auto)
    mot_balance_loss_weight: float = 0.01      # Switch-style load-balancing reg T*sum(f*P)-1 across all T tracts (0.0 at eval)
    shortcut_rank: int = 0                     # Low-rank tract bottleneck (0 = full-rank [T,D,D]; >0 = factorized [T,D,r]+[T,r,D])
    shortcut_logit_softcap: float = 4.0        # Smooth Gemma-2 tanh logit soft-cap for dynamic MoT simplex routing
    shortcut_max_span: int = 0                 # Max shell jump |src-dst| for bounded-span dilated skips (0=legacy; 4-5 on compact/base/large)
    use_outward_only_tracts: bool = False      # Strictly outward (src < dst) 3-scale corticofugal feedback tracts (zero inward bypasses; True on small/compact/base/large)
    use_convex_inward_cascade: bool = False    # O(1) variance-preserving convex inward transport (1-a)*s_in + a*(...) (True on compact/base/large)
    use_balanced_shell_readout: bool = False   # Unit-RMS balanced shell_pool projection into motor fusion (True on compact/base/large)
    use_shortcut_fast_exit: bool = False       # Conditional axonal activation + easy-token 1-shell fast-exit reflex (True on compact/base/large)
    shortcut_fast_exit_threshold: float = 0.75 # Inference confidence threshold p_easy >= thresh for 1-shell lax.cond fast output (0.0 = soft blend only)
    shortcut_fast_exit_ce_pivot: float = 1.5   # Detached per-token CE pivot defining easy tokens for self-calibrated fast-exit supervision
    shortcut_fast_exit_loss_weight: float = 0.05  # Self-calibrated token-ease BCE + anti-collapse budget loss weight (0.0 at eval)
    shortcut_fast_exit_max_rate: float = 0.50  # Upper safety budget on batch-mean fast-exit probability during training (protects middle shells)
    # Engram N-Gram Conditional Memory (Single Packed TPU Table + Multiplicative-XOR Hashing)
    use_engram: bool = False                   # Enable O(1) N-gram conditional memory lookup
    engram_preset: str = "balanced"            # "balanced" (~1.50B) | "high_capacity" (~3.20B) | "test" | "custom"
    engram_head_dim: int = 64                  # Per-head dim (16 heads * 64 = 1024 -> 1:1 with v5_small)
    engram_gate_init: float = -4.0             # Sigmoid gate init (-4.0 => sigmoid ≈ 0.018 for SCMER stability)
    engram_row_align: int = 64                 # Pad packed table rows to multiple of 64 for FSDP & MXU alignment
    engram_always_project: bool = False        # Always attach [surface_dim, out_dim] linear adapter (required for cross-model modular Engram cartridges even when surface_dim == 1024)
    engram_primes_by_order: Optional[Tuple[Tuple[int, Tuple[int, ...]], ...]] = None  # Optional custom override


PRESETS_V5: Dict[str, Dict[str, Any]] = {
    # Frozen (~41M total / ~38M active) — trained checkpoint compatibility preserved
    "v5_micro": {
        "surface_dim": 384,
        "radial_dim": 192,
        "num_shells": 8,
        "num_shortcut_tracts": 24,
        "num_heads": 6,
        "num_sensory_layers": 4,
        "top_k_tracts": 12,
        "thinking_cycles": 4,
        "phase_scale": 2.0,
        "use_sensory_self_attn": True,
        "use_sparse_mot": True,
        "use_deliberation_probe": True,
        "use_adaptive_thinking": False,
        "use_energy_regularization": False,
    },
    # Rescaled 350M-class tier (~338M total / ~304M active, head_dim=128, power-of-2 MXU aligned)
    "v5_small": {
        "surface_dim": 1024,
        "radial_dim": 384,
        "num_shells": 16,
        "num_shortcut_tracts": 48,
        "num_heads": 8,
        "num_sensory_layers": 6,
        "top_k_tracts": 16,
        "use_outward_only_tracts": True,
        "thinking_cycles": 4,
        "phase_scale": 2.0,
        "use_sensory_self_attn": True,
        "use_sparse_mot": True,
        "use_deliberation_probe": True,
        "use_adaptive_thinking": False,
        "use_energy_regularization": False,
    },
    "tpu_v5e_1": {
        "surface_dim": 1024,
        "radial_dim": 384,
        "num_shells": 16,
        "num_shortcut_tracts": 48,
        "num_heads": 8,
        "num_sensory_layers": 6,
        "top_k_tracts": 16,
        "use_outward_only_tracts": True,
        "thinking_cycles": 4,
        "phase_scale": 2.0,
        "use_sensory_self_attn": True,
        "use_sparse_mot": True,
        "use_deliberation_probe": True,
        "use_adaptive_thinking": False,
        "use_energy_regularization": False,
    },
    "tpu_v6e_1": {
        "surface_dim": 1024,
        "radial_dim": 384,
        "num_shells": 16,
        "num_shortcut_tracts": 48,
        "num_heads": 8,
        "num_sensory_layers": 6,
        "top_k_tracts": 16,
        "use_outward_only_tracts": True,
        "thinking_cycles": 4,
        "phase_scale": 2.0,
        "use_sensory_self_attn": True,
        "use_sparse_mot": True,
        "use_deliberation_probe": True,
        "use_adaptive_thinking": False,
        "use_energy_regularization": False,
    },
    "tpu_v6e": {
        "surface_dim": 1024,
        "radial_dim": 384,
        "num_shells": 16,
        "num_shortcut_tracts": 48,
        "num_heads": 8,
        "num_sensory_layers": 6,
        "top_k_tracts": 16,
        "use_outward_only_tracts": True,
        "thinking_cycles": 4,
        "phase_scale": 2.0,
        "use_sensory_self_attn": True,
        "use_sparse_mot": True,
        "use_deliberation_probe": True,
        "use_adaptive_thinking": False,
        "use_energy_regularization": False,
    },
    # Rescaled 1B-class high-MFU tier (~1.37B total / ~1.14B active, head_dim=128, power-of-2 MXU aligned)
    "v5_compact": {
        "surface_dim": 2048,
        "radial_dim": 768,
        "num_shells": 16,
        "num_shortcut_tracts": 64,
        "num_heads": 16,
        "num_sensory_layers": 6,
        "top_k_tracts": 16,
        "mot_token_top_k": 8,
        "shortcut_rank": 256,
        "use_dynamic_mot": True,
        "use_convex_inward_cascade": True,
        "use_balanced_shell_readout": True,
        "shortcut_max_span": 4,
        "use_shortcut_fast_exit": True,
        "use_outward_only_tracts": True,
        "thinking_cycles": 4,
        "phase_scale": 2.0,
        "use_sensory_self_attn": True,
        "use_sparse_mot": True,
        "use_deliberation_probe": True,
        "use_adaptive_thinking": False,
        "use_energy_regularization": False,
    },
    # Rescaled 4B-class flagship tier (~4.35B total / ~3.31B active, head_dim=128, 24 heads div by 8)
    "v5_base": {
        "surface_dim": 3072,
        "radial_dim": 1024,
        "num_shells": 20,
        "num_shortcut_tracts": 128,
        "num_heads": 24,
        "num_sensory_layers": 10,
        "top_k_tracts": 24,
        "mot_token_top_k": 12,
        "shortcut_rank": 384,
        "use_dynamic_mot": True,
        "use_convex_inward_cascade": True,
        "use_balanced_shell_readout": True,
        "shortcut_max_span": 5,
        "use_shortcut_fast_exit": True,
        "use_outward_only_tracts": True,
        "thinking_cycles": 4,
        "phase_scale": 2.0,
        "use_sensory_self_attn": True,
        "use_sparse_mot": True,
        "use_deliberation_probe": True,
        "use_adaptive_thinking": False,
        "use_energy_regularization": False,
    },
    # Scaled 10B-class pod tier (~10.49B total / ~8.24B active, head_dim=128, 32 heads)
    "v5_large": {
        "surface_dim": 4096,
        "radial_dim": 1536,
        "num_shells": 28,
        "num_shortcut_tracts": 160,
        "num_heads": 32,
        "num_sensory_layers": 16,
        "top_k_tracts": 32,
        "mot_token_top_k": 16,
        "shortcut_rank": 512,
        "use_dynamic_mot": True,
        "use_convex_inward_cascade": True,
        "use_balanced_shell_readout": True,
        "shortcut_max_span": 5,
        "use_shortcut_fast_exit": True,
        "use_outward_only_tracts": True,
        "thinking_cycles": 4,
        "phase_scale": 2.0,
        "use_sensory_self_attn": True,
        "use_sparse_mot": True,
        "use_deliberation_probe": True,
        "use_adaptive_thinking": False,
        "use_energy_regularization": False,
    },
    "v5_test": {
        "vocab_size": 2048,
        "surface_dim": 128,
        "radial_dim": 64,
        "num_shells": 8,
        "num_shortcut_tracts": 8,
        "num_heads": 4,
        "max_phase_steps": 128,
        "thinking_cycles": 2,
        "phase_scale": 2.0,
        "top_k_tracts": 4,
        "visual_dim": 128,
    },
}


# Verified strict-prime Engram N-gram table presets for TPU v5e-8 (16 heads: 4x2-gram + 6x3-gram + 6x4-gram)
# Every table size below is strictly prime and distinct across all 16 heads so collision sets never mirror.
# (Corrected composites from draft tables to nearest distinct primes: 600013->600043, 1400057->1400081, 4500071->4500103)
ENGRAM_PRESETS_V5: Dict[str, Dict[str, Any]] = {
    # Preset Compact / T4: (~246.4M params | ~1.61 GiB/GPU at 14 B/param on 2x Tesla T4 15 GiB) — Best for 2x T4 / single-chip 16GB runs
    "compact": {
        "head_dim": 64,
        "primes_by_order": (
            (2, (99989, 99991, 100003, 100019)),
            (3, (224969, 224977, 224993, 225023, 225037, 225061)),
            (4, (349963, 349967, 349981, 350003, 350029, 350033)),
        ),
    },
    # Preset A: Balanced (~1.498B params | ~2.44 GiB/chip at 14 B/param on 8x TPU v5e-8) — Best for 1B-10B token runs
    "balanced": {
        "head_dim": 64,
        "primes_by_order": (
            (2, (599999, 600011, 600043, 600053)),
            (3, (1399999, 1400017, 1400039, 1400051, 1400081, 1400093)),
            (4, (2099963, 2100011, 2100031, 2100053, 2100079, 2100097)),
        ),
    },
    # Preset B: High-Capacity (~3.200B params | ~5.22 GiB/chip at 14 B/param on 8x TPU v5e-8) — Scaling beyond 10B tokens
    "high_capacity": {
        "head_dim": 64,
        "primes_by_order": (
            (2, (1249999, 1250009, 1250023, 1250057)),
            (3, (2999999, 3000017, 3000029, 3000047, 3000077, 3000089)),
            (4, (4499969, 4500007, 4500029, 4500049, 4500061, 4500103)),
        ),
    },
    # Lightweight verified-prime preset for fast CPU/unit-test verification (16 heads x 8 dim = 128)
    "test": {
        "head_dim": 8,
        "primes_by_order": (
            (2, (101, 103, 107, 109)),
            (3, (197, 199, 211, 223, 227, 229)),
            (4, (293, 307, 311, 313, 317, 331)),
        ),
    },
}

ENGRAM_PRESET_ALIASES: Dict[str, str] = {
    "c": "compact",
    "preset_c": "compact",
    "t4": "compact",
    "small": "compact",
    "micro": "compact",
    "250m": "compact",
    "compact": "compact",
    "a": "balanced",
    "preset_a": "balanced",
    "1.5b": "balanced",
    "balanced": "balanced",
    "b": "high_capacity",
    "preset_b": "high_capacity",
    "3.2b": "high_capacity",
    "high": "high_capacity",
    "high_capacity": "high_capacity",
    "test": "test",
}


def normalize_engram_preset_name(name: Optional[str]) -> str:
    """Normalizes Engram preset aliases ('c'/'t4'->'compact', 'a'/'preset_a'->'balanced', 'b'/'preset_b'->'high_capacity')."""
    if not name:
        return "balanced"
    key = str(name).strip().lower()
    return ENGRAM_PRESET_ALIASES.get(key, key)


def resolve_engram_layout(
    config: Optional[Any] = None,
    preset: Optional[str] = None,
    head_dim: Optional[int] = None,
    row_align: Optional[int] = None,
) -> Dict[str, Any]:
    """Resolves the packed single-table Engram layout (orders, strict primes, static row offsets, padded rows)."""
    raw_preset = preset if preset is not None else getattr(config, "engram_preset", "balanced")
    eff_preset = normalize_engram_preset_name(raw_preset)
    custom_spec = getattr(config, "engram_primes_by_order", None) if config is not None else None

    if custom_spec:
        primes_by_order = tuple((int(order), tuple(int(p) for p in ps)) for order, ps in custom_spec)
        default_hd = int(getattr(config, "engram_head_dim", 64))
    else:
        spec = ENGRAM_PRESETS_V5.get(eff_preset, ENGRAM_PRESETS_V5["balanced"])
        primes_by_order = spec["primes_by_order"]
        default_hd = int(spec["head_dim"])

    if head_dim is not None:
        eff_head_dim = int(head_dim)
    elif config is not None and getattr(config, "engram_head_dim", None) is not None and eff_preset != "test":
        eff_head_dim = int(getattr(config, "engram_head_dim", default_hd))
    else:
        eff_head_dim = default_hd

    eff_align = max(1, int(row_align if row_align is not None else (getattr(config, "engram_row_align", 64) if config is not None else 64)))

    orders_list = []
    primes_list = []
    offsets_list = []
    running_offset = 0
    for order, prime_tuple in primes_by_order:
        n_ord = int(order)
        for p_val in prime_tuple:
            p_int = int(p_val)
            orders_list.append(n_ord)
            primes_list.append(p_int)
            offsets_list.append(running_offset)
            running_offset += p_int

    total_prime_rows = running_offset
    padded_rows = ((total_prime_rows + eff_align - 1) // eff_align) * eff_align
    num_heads = len(primes_list)
    out_dim = num_heads * eff_head_dim
    return {
        "preset": eff_preset,
        "head_dim": eff_head_dim,
        "num_heads": num_heads,
        "out_dim": out_dim,
        "orders": tuple(orders_list),
        "primes": tuple(primes_list),
        "offsets": tuple(offsets_list),
        "primes_by_order": primes_by_order,
        "max_ngram_order": max(orders_list) if orders_list else 2,
        "total_prime_rows": total_prime_rows,
        "padded_rows": padded_rows,
        "row_align": eff_align,
        "total_params": padded_rows * eff_head_dim,
    }



def infer_v5_config_from_state_dict(
    state_dict: Dict[str, Any],
    base_config: Optional[ModelConfigV5] = None,
    default_preset: Optional[str] = None,
) -> ModelConfigV5:
    """Infers exact ModelConfigV5 dimensions and feature flags from any flat JAX/safetensors state dict."""
    ckpt_preset = state_dict.get("preset") if isinstance(state_dict, dict) and isinstance(state_dict.get("preset"), str) else None
    eff_preset = ckpt_preset if (ckpt_preset and ckpt_preset in PRESETS_V5) else default_preset
    if base_config is not None:
        cfg = dataclasses.replace(base_config)
    elif eff_preset and eff_preset in PRESETS_V5:
        cfg = ModelConfigV5(**PRESETS_V5[eff_preset])
    else:
        cfg = ModelConfigV5()
    if not isinstance(state_dict, dict):
        return cfg

    # Unwrap full checkpoint dicts seamlessly if passed directly
    if "model_state" in state_dict and isinstance(state_dict["model_state"], dict):
        state_dict = state_dict["model_state"]
    elif "params" in state_dict and isinstance(state_dict["params"], dict):
        state_dict = state_dict["params"]

    def _shape(key: str) -> Optional[Tuple[int, ...]]:
        val = state_dict.get(key)
        if val is None or not hasattr(val, "shape"):
            return None
        return tuple(int(s) for s in val.shape)

    emb_shape = _shape("sensory.embedding.weight") or _shape("sensory_dnn.embedding.weight")
    if emb_shape and len(emb_shape) == 2:
        cfg.vocab_size, cfg.surface_dim = emb_shape[0], emb_shape[1]

    pos_shape = _shape("sensory.pos_embed.weight") or _shape("sensory_dnn.pos_embed.weight")
    if pos_shape and len(pos_shape) >= 1:
        cfg.sensory_position_steps = pos_shape[0]

    phase_shape = (
        _shape("motor.phase_embed.weight")
        or _shape("motor_decoder.phase_embed.weight")
        or _shape("motor_dnn.phase_embed.weight")
    )
    if phase_shape and len(phase_shape) >= 1:
        cfg.max_phase_steps = phase_shape[0]

    shell_shape = (
        _shape("core.shell_gains")
        or _shape("volumetric_core.shell_gains")
        or _shape("core.intra_norms.weight")
        or _shape("motor.shell_score")
        or _shape("core.shell_w_up")
        or _shape("core.shell_w1")
        or _shape("volumetric_core.shell_w_up")
        or _shape("volumetric_core.shell_w1")
    )
    if shell_shape and len(shell_shape) >= 1:
        cfg.num_shells = shell_shape[0]

    rad_shape = _shape("core.radial_in_proj.weight") or _shape("volumetric_core.radial_in_proj.weight")
    if rad_shape and len(rad_shape) == 2:
        cfg.radial_dim = rad_shape[0]
    else:
        conv_shape = _shape("core.inward_w1") or _shape("volumetric_core.inward_w1")
        if conv_shape and len(conv_shape) >= 2:
            cfg.radial_dim = conv_shape[-1] if conv_shape[-2] == cfg.surface_dim else conv_shape[-2]
            if shell_shape is None:
                cfg.num_shells = conv_shape[0] + 1

    tract_down_shape = _shape("core.shortcut_down") or _shape("volumetric_core.shortcut_down")
    tract_shape = (
        _shape("core.shortcut_weight")
        or _shape("volumetric_core.shortcut_weight")
        or tract_down_shape
        or _shape("core.shortcut_gate")
        or _shape("core.tract_w1")
        or _shape("volumetric_core.tract_w1")
    )
    if tract_shape and len(tract_shape) >= 1:
        cfg.num_shortcut_tracts = tract_shape[0]
    if tract_down_shape and len(tract_down_shape) == 3:
        cfg.shortcut_rank = int(tract_down_shape[2])
    elif (_shape("core.shortcut_weight") or _shape("volumetric_core.shortcut_weight")) is not None:
        cfg.shortcut_rank = 0
    if "core.shortcut_router.weight" in state_dict:
        cfg.use_dynamic_mot = True
    if "core.shortcut_fast_gate.weight" in state_dict:
        cfg.use_shortcut_fast_exit = True

    # Count stacked sensory self-attention layers (JAX `extra_layers` and legacy `attn_layers`)
    extra_layer_indices = set()
    legacy_attn_indices = set()
    mtp_indices = set()
    for k in state_dict.keys():
        if k.startswith(("sensory.extra_layers.", "sensory_dnn.extra_layers.")):
            parts = k.split(".")
            if len(parts) > 2 and parts[2].isdigit():
                extra_layer_indices.add(int(parts[2]))
        elif k.startswith("sensory.attn_layers."):
            parts = k.split(".")
            if len(parts) > 2 and parts[2].isdigit():
                legacy_attn_indices.add(int(parts[2]))
        elif k.startswith(("motor.mtp.", "motor_decoder.mtp.")):
            parts = k.split(".")
            if len(parts) > 2 and parts[2].isdigit():
                mtp_indices.add(int(parts[2]))

    if extra_layer_indices:
        cfg.num_sensory_layers = max(extra_layer_indices) + 2
        cfg.use_sensory_self_attn = True
    elif legacy_attn_indices:
        cfg.num_sensory_layers = max(legacy_attn_indices) + 1
        cfg.use_sensory_self_attn = True
    elif any(
        k.startswith(("sensory.self_attn_", "sensory.q_self.", "sensory.out_self.", "sensory_dnn.out_self."))
        for k in state_dict.keys()
    ):
        cfg.num_sensory_layers = max(1, int(cfg.num_sensory_layers))
        cfg.use_sensory_self_attn = True

    if mtp_indices:
        cfg.num_mtp_heads = max(mtp_indices) + 1

    has_model_tensors = any(
        k.startswith(("sensory.", "sensory_dnn.", "core.", "volumetric_core.", "motor.", "motor_decoder."))
        for k in state_dict.keys()
    )
    if has_model_tensors:
        if any(
            k in state_dict
            for k in ("motor.head.weight", "motor_decoder.head.weight", "motor.vocab_head.weight", "motor_dnn.vocab_head.weight")
        ):
            cfg.use_tied_embeddings = False
        cfg.use_swiglu = any(
            (k.endswith(("shell_w_up", "shell_w_gate", "intra_w_gate", "intra_gate_proj.weight")) or "intra_w_gate" in k)
            for k in state_dict.keys()
        )
        cfg.use_shell_tap = any("shell_score" in k for k in state_dict.keys())
        cfg.use_plan = any(
            ("plan_w" in k or "plan_gate" in k or "plan_proj" in k or "plan_gru" in k)
            for k in state_dict.keys()
        )
        cfg.use_deliberation_probe = any(
            ("deliberation_probe" in k or "delib_probe" in k) for k in state_dict.keys()
        )
        cfg.use_laminar_transport = any(
            ("laminar_in_gate" in k or "laminar_out_gate" in k or "laminar_" in k)
            for k in state_dict.keys()
        )
        cfg.use_spectral_core_readout = any(
            ("spectral_band_gains" in k or "spectral_residual_gate" in k or "spectral_norm.weight" in k or "spectral_proj.weight" in k)
            for k in state_dict.keys()
        )
        cfg.use_sync_inward_cascade = any("sync_inward_phi" in k for k in state_dict.keys())
        cfg.use_per_token_efference = any("efference_gate.weight" in k for k in state_dict.keys())
        if any("tract_router" in k for k in state_dict.keys()):
            cfg.use_sparse_mot = True
        cfg.use_adaptive_thinking = any(
            ("halting_gate.weight" in k or "halt_proj" in k or "halt_gate" in k)
            for k in state_dict.keys()
        )
        if any(("shortcut_rev_gate" in k or "rev_tract_" in k or "outward_tract_" in k) for k in state_dict.keys()):
            cfg.use_bidirectional_tracts = True
        engram_shape = _shape("engram.table.weight")
        if engram_shape and len(engram_shape) == 2:
            cfg.use_engram = True
            cfg.engram_head_dim = engram_shape[1]
            for p_name in tuple(ENGRAM_PRESETS_V5.keys()):
                lay = resolve_engram_layout(preset=p_name, head_dim=engram_shape[1])
                if engram_shape[0] in (lay["padded_rows"], lay["total_prime_rows"]):
                    cfg.engram_preset = p_name
                    break
        if "engram.proj.weight" in state_dict:
            cfg.engram_always_project = True
    return cfg


def infer_v5_config_from_checkpoint(
    ckpt: Dict[str, Any],
    default_preset: str = "v5_small",
) -> ModelConfigV5:
    """Infers ModelConfigV5 from a checkpoint dictionary (config metadata + state tensors)."""
    base = ModelConfigV5(**PRESETS_V5[default_preset]) if default_preset in PRESETS_V5 else ModelConfigV5()
    if not isinstance(ckpt, dict):
        return base
    cfg_raw = ckpt.get("config")
    if isinstance(cfg_raw, ModelConfigV5):
        base = dataclasses.replace(cfg_raw)
    elif isinstance(cfg_raw, dict):
        valid = {f.name for f in dataclasses.fields(ModelConfigV5)}
        filtered = {k: v for k, v in cfg_raw.items() if k in valid}
        if filtered:
            base = dataclasses.replace(base, **filtered)
    state = ckpt.get("model_state") or ckpt.get("model_state_dict") or ckpt.get("state_dict") or ckpt
    if isinstance(state, dict):
        return infer_v5_config_from_state_dict(state, base_config=base)
    return base

