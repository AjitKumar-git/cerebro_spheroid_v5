import jax
import jax.numpy as jnp

from src.jax.v5_model import init_params_v5, training_rollout
from src.v5_config import ModelConfigV5


def _tiny_cfg(**overrides):
    kwargs = dict(
        vocab_size=64,
        surface_dim=32,
        radial_dim=16,
        num_shells=4,
        num_shortcut_tracts=8,
        num_heads=4,
        max_phase_steps=16,
        sensory_position_steps=16,
        max_seq_len=16,
        thinking_cycles=4,
        min_thinking_cycles=1,
        max_thinking_cycles=4,
        use_sync_inward_cascade=True,
        use_sensory_core_coupling=True,
        use_deliberation_probe=False,
        use_adaptive_thinking=False,
        use_confidence_thinking=False,
        use_sparse_mot=False,
        use_outward_only_tracts=True,
        preserve_shell_norm_clamp=True,
        contractive_delib_decay=0.5,
    )
    kwargs.update(overrides)
    return ModelConfigV5(**kwargs)


def test_shell_outer_adaptive_loop_delta_changes_output_and_stays_finite():
    cfg_off = _tiny_cfg(use_adaptive_loop_delta=False)
    cfg_on = _tiny_cfg(use_adaptive_loop_delta=True)
    params, buffers = init_params_v5(jax.random.PRNGKey(0), cfg_off)
    # Give core weights non-trivial magnitude (matching a trained checkpoint rather than near-zero init).
    params = dict(params)
    params["core.intra_swiglu.w_down"] = jax.random.normal(
        jax.random.PRNGKey(7), params["core.intra_swiglu.w_down"].shape, dtype=jnp.float32
    ) * 0.1
    params["core.sync_inward_phi.w_down"] = jax.random.normal(
        jax.random.PRNGKey(8), params["core.sync_inward_phi.w_down"].shape, dtype=jnp.float32
    ) * 0.1

    prompts = jnp.array([[1]], dtype=jnp.int32)
    fb = jnp.array([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=jnp.int32)
    targets = jnp.array([[2, 3, 4, 5, 6, 7, 8, 9]], dtype=jnp.int32)

    def _run_loss(cfg):
        out = training_rollout(
            params=params,
            prompts=prompts,
            target_len=8,
            buffers=buffers,
            config=cfg,
            feedback_tokens=fb,
            sampling_p=1.0,
            pitfall_prob=0.0,
            targets=targets,
            remat=False,
            feedback_is_shifted=True,
            pure_teacher_forcing=True,
            deliberation_mode="teacher_forcing",
            use_anchor_loss=False,
            return_tokens=False,
        )
        return out[0] if isinstance(out, tuple) else out

    loss_off = _run_loss(cfg_off)
    loss_on = _run_loss(cfg_on)

    assert jnp.isfinite(loss_off)
    assert jnp.isfinite(loss_on)
    # Enabling adaptive-delta loop damping must actively alter multi-cycle dynamics in use_shell_outer.
    assert float(jnp.abs(loss_off - loss_on)) > 1e-3

    def _loss(p):
        out = training_rollout(
            params=p,
            prompts=prompts,
            target_len=8,
            buffers=buffers,
            config=cfg_on,
            feedback_tokens=fb,
            sampling_p=1.0,
            pitfall_prob=0.0,
            targets=targets,
            remat=False,
            feedback_is_shifted=True,
            pure_teacher_forcing=True,
            deliberation_mode="teacher_forcing",
            use_anchor_loss=False,
        )
        return out[0] if isinstance(out, tuple) else out

    loss_val, grads = jax.value_and_grad(_loss)(params)
    assert jnp.isfinite(loss_val)
    g_wd = grads["core.intra_swiglu.w_down"]
    assert jnp.all(jnp.isfinite(g_wd))
    # All 4 shells must remain unlocked and receive non-zero gradients.
    assert jnp.all(jnp.linalg.norm(g_wd.reshape(g_wd.shape[0], -1), axis=1) > 0)
