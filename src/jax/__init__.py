"""
CerebroSpheroid V5: Pure JAX Spheroid Engine Package.
"""

from .v5_model import (
    ModelConfigV5,
    PRESETS_V5,
    init_params_v5,
    generate_small_world_indices,
    encode_sensory,
    deliberate_step,
    deliberate_cycles_jax,
    emit_step,
    training_rollout,
    compute_manifold_diagnostics_jax,
    generate_text_jax,
)

from .spheroid_optimizer import (
    zeropower_via_newtonschulz5_jax,
    clamp_spectral_norm_jax,
    init_spheroid_opt_state,
    build_spheroid_train_engine,
    build_train_step_spheroid,
)

from .scmer_optimizer import (
    init_scmer_opt_state,
    build_scmer_train_engine,
    build_train_step_scmer,
    build_pmap_local_sgd_step_scmer,
)
from .scmer import compute_scmer_step

from .checkpoint import (
    save_jax_to_torch_pt,
    load_torch_pt_to_jax,
    adapt_and_load_checkpoint_weights,
    adapt_jax_to_torch_state_dict,
    discover_latest_checkpoint,
    AsyncCheckpointManager,
)

from .data_streamer import LinguisticDataStreamer
from autotune.auto_tuner import run_auto_tuner

__all__ = [
    "ModelConfigV5",
    "PRESETS_V5",
    "init_params_v5",
    "generate_small_world_indices",
    "encode_sensory",
    "deliberate_step",
    "deliberate_cycles_jax",
    "emit_step",
    "training_rollout",
    "compute_manifold_diagnostics_jax",
    "generate_text_jax",
    "zeropower_via_newtonschulz5_jax",
    "clamp_spectral_norm_jax",
    "init_spheroid_opt_state",
    "build_spheroid_train_engine",
    "build_train_step_spheroid",
    "save_jax_to_torch_pt",
    "load_torch_pt_to_jax",
    "adapt_and_load_checkpoint_weights",
    "adapt_jax_to_torch_state_dict",
    "discover_latest_checkpoint",
    "AsyncCheckpointManager",
    "LinguisticDataStreamer",
    "run_auto_tuner",
]
