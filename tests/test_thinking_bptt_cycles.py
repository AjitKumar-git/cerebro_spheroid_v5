import jax
import jax.numpy as jnp
import pytest

from src.jax.v5_model import (
    deliberate_cycles_jax,
    init_params_v5,
)
from src.v5_config import ModelConfigV5


def _tiny_config(**overrides):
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
        use_deliberation_probe=False,
        use_adaptive_thinking=False,
        use_confidence_thinking=False,
        use_sparse_mot=False,
        thinking_bptt_cycles=0,
    )
    kwargs.update(overrides)
    return ModelConfigV5(**kwargs)


def _setup_model(cfg):
    key = jax.random.PRNGKey(0)
    params, buffers = init_params_v5(key, cfg)
    state = jax.random.normal(jax.random.PRNGKey(1), (2, cfg.num_shells, cfg.surface_dim), dtype=jnp.float32)
    return params, buffers, state


@pytest.mark.parametrize("mode", ["fixed", "adaptive", "confidence"])
def test_thinking_bptt_forward_matches_full_and_truncates_grads(mode):
    mode_kwargs = {
        "fixed": dict(use_adaptive_thinking=False, use_confidence_thinking=False),
        "adaptive": dict(use_adaptive_thinking=True, use_confidence_thinking=False),
        "confidence": dict(use_adaptive_thinking=False, use_confidence_thinking=True),
    }[mode]

    cfg_full = _tiny_config(thinking_bptt_cycles=0, **mode_kwargs)
    cfg_trunc = _tiny_config(thinking_bptt_cycles=1, **mode_kwargs)
    cfg_eq = _tiny_config(thinking_bptt_cycles=4, **mode_kwargs)

    params, buffers, state = _setup_model(cfg_full)
    want_logits = mode != "fixed"

    out_full = deliberate_cycles_jax(
        params, state, buffers, config=cfg_full, is_training=True, return_energy=True, return_halt_logits=want_logits
    )
    out_trunc = deliberate_cycles_jax(
        params, state, buffers, config=cfg_trunc, is_training=True, return_energy=True, return_halt_logits=want_logits
    )
    out_eq = deliberate_cycles_jax(
        params, state, buffers, config=cfg_eq, is_training=True, return_energy=True, return_halt_logits=want_logits
    )

    for a, b, c in zip(out_full, out_trunc, out_eq):
        assert jnp.allclose(a, b, atol=1e-5, rtol=1e-5)
        assert jnp.allclose(a, c, atol=1e-5, rtol=1e-5)

    def _loss(cfg):
        def fn(s, p):
            res = deliberate_cycles_jax(
                p, s, buffers, config=cfg, is_training=True, return_energy=True, return_halt_logits=want_logits
            )
            loss = jnp.mean(res[0] ** 2) + 0.1 * res[1] + 0.05 * res[2]
            if want_logits:
                loss = loss + 0.1 * jnp.mean(res[3] ** 2)
            return loss
        return fn

    g_full_s, g_full_p = jax.grad(_loss(cfg_full), argnums=(0, 1))(state, params)
    g_trunc_s, g_trunc_p = jax.grad(_loss(cfg_trunc), argnums=(0, 1))(state, params)
    g_eq_s, g_eq_p = jax.grad(_loss(cfg_eq), argnums=(0, 1))(state, params)

    # thinking_bptt_cycles == cycles matches full BPTT gradients identically.
    assert jnp.allclose(g_full_s, g_eq_s, atol=1e-5, rtol=1e-5)
    for k in g_full_p:
        assert jnp.allclose(g_full_p[k], g_eq_p[k], atol=1e-5, rtol=1e-5)

    # thinking_bptt_cycles == 1 genuinely truncates the gradient path through early cycles.
    assert not jnp.allclose(g_full_s, g_trunc_s, atol=1e-6, rtol=1e-6)
    assert jnp.all(jnp.isfinite(g_trunc_s))


def test_thinking_bptt_eval_mode_preserves_full_graph_and_matches_zero():
    cfg_full = _tiny_config(thinking_bptt_cycles=0)
    cfg_trunc = _tiny_config(thinking_bptt_cycles=1)
    params, buffers, state = _setup_model(cfg_full)

    def _loss(cfg):
        def fn(s):
            final_s, _, energy = deliberate_cycles_jax(
                params, s, buffers, config=cfg, is_training=False, return_energy=True
            )
            return jnp.mean(final_s ** 2) + 0.05 * energy
        return fn

    g_full = jax.grad(_loss(cfg_full))(state)
    g_trunc = jax.grad(_loss(cfg_trunc))(state)
    assert jnp.allclose(g_full, g_trunc, atol=1e-5, rtol=1e-5)
    assert jnp.all(jnp.isfinite(g_trunc))
