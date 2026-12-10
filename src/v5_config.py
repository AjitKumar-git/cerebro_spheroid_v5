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
    use_adaptive_thinking: bool = True         # Dynamic halting gate during subconscious deliberation
    max_thinking_cycles: int = 8               # Upper bound for adaptive deliberation
    thinking_halt_threshold: float = 0.75      # Halting confidence threshold
    thinking_cost_weight: float = 0.001        # Mild ACT ponder regularization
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

    tract_shape = (
        _shape("core.shortcut_weight")
        or _shape("volumetric_core.shortcut_weight")
        or _shape("core.shortcut_gate")
        or _shape("core.tract_w1")
        or _shape("volumetric_core.tract_w1")
    )
    if tract_shape and len(tract_shape) >= 1:
        cfg.num_shortcut_tracts = tract_shape[0]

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

