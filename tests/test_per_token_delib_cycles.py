import jax
import jax.numpy as jnp

from src.v5_config import ModelConfigV5, PRESETS_V5
from src.jax.v5_model import (
    init_params_v5,
    deliberate_step,
    _per_token_delib_cycles_jax,
    training_rollout,
)


def _mini_cfg(**overrides):
    kw = dict(PRESETS_V5["v5_small"])
    kw.update({
        "vocab_size": 128,
        "surface_dim": 64,
        "radial_dim": 32,
        "num_shells": 4,
        "num_shortcut_tracts": 8,
        "top_k_tracts": 4,
        "num_heads": 2,
        "num_sensory_layers": 1,
        "max_seq_len": 64,
        "sensory_position_steps": 64,
        "max_phase_steps": 64,
        "thinking_cycles": 2,
        "use_adaptive_thinking": False,
        "shortcut_dropout_rate": 0.0,
    })
    kw.update(overrides)
    return ModelConfigV5(**kw)


def test_r1_exact_parity_with_deliberate_step():
    cfg = _mini_cfg(per_token_delib_cycles=1)
    params, bufs = init_params_v5(jax.random.PRNGKey(0), cfg)
    st = jax.random.normal(jax.random.PRNGKey(1), (2, cfg.num_shells, cfg.surface_dim))
    ref = deliberate_step(params, st, bufs, config=cfg)
    out = _per_token_delib_cycles_jax(params, st, bufs, config=cfg, is_training=True)
    assert jnp.allclose(ref, out, atol=1e-6)


def test_r4_damping_and_norm_clamp_preserve_shell_norms():
    cfg = _mini_cfg(per_token_delib_cycles=4, per_token_delib_alpha=0.5, per_token_delib_norm_clamp=True)
    params, bufs = init_params_v5(jax.random.PRNGKey(0), cfg)
    st = jax.random.normal(jax.random.PRNGKey(2), (2, cfg.num_shells, cfg.surface_dim))
    out = _per_token_delib_cycles_jax(params, st, bufs, config=cfg, is_training=False)
    in_norms = jnp.linalg.norm(st, axis=-1)
    out_norms = jnp.linalg.norm(out, axis=-1)
    assert jnp.allclose(in_norms, out_norms, atol=1e-4)
    assert not jnp.allclose(out, deliberate_step(params, st, bufs, config=cfg), atol=1e-3)


def test_r2_training_rollout_all_shells_receive_gradients():
    cfg = _mini_cfg(per_token_delib_cycles=2, per_token_delib_alpha=0.5, per_token_delib_norm_clamp=True)
    params, bufs = init_params_v5(jax.random.PRNGKey(0), cfg)
    q = jnp.ones((2, 1), dtype=jnp.int32)
    r = jax.random.randint(jax.random.PRNGKey(3), (2, 16), 1, cfg.vocab_size, dtype=jnp.int32)

    def loss_fn(p):
        return training_rollout(p, q, 16, bufs, config=cfg, targets=r, pure_teacher_forcing=True)

    loss, grads = jax.value_and_grad(loss_fn)(params)
    assert jnp.isfinite(loss)
    shell_g = grads["core.shell_gains"]
    assert shell_g.shape[0] == cfg.num_shells
    assert jnp.all(jnp.isfinite(shell_g))
    assert jnp.all(jnp.abs(shell_g) > 0.0)


def test_truncated_bptt_over_per_token_cycles():
    cfg_full = _mini_cfg(per_token_delib_cycles=3, per_token_delib_alpha=0.5, per_token_delib_bptt_cycles=0)
    cfg_trunc = _mini_cfg(per_token_delib_cycles=3, per_token_delib_alpha=0.5, per_token_delib_bptt_cycles=1)
    params, bufs = init_params_v5(jax.random.PRNGKey(0), cfg_full)
    st = jax.random.normal(jax.random.PRNGKey(4), (2, cfg_full.num_shells, cfg_full.surface_dim))

    def f_full(p):
        return jnp.mean(_per_token_delib_cycles_jax(p, st, bufs, config=cfg_full, is_training=True) ** 2)

    def f_trunc(p):
        return jnp.mean(_per_token_delib_cycles_jax(p, st, bufs, config=cfg_trunc, is_training=True) ** 2)

    v_full, g_full = jax.value_and_grad(f_full)(params)
    v_trunc, g_trunc = jax.value_and_grad(f_trunc)(params)
    # Forward values must match identically; gradients differ because warmup cycles are stop_gradient'd.
    assert jnp.allclose(v_full, v_trunc, atol=1e-5)
    assert jnp.all(jnp.isfinite(g_trunc["core.shell_gains"]))
    assert not jnp.allclose(g_full["core.shell_gains"], g_trunc["core.shell_gains"], atol=1e-6)


def test_adaptive_per_token_early_exit_at_inference():
    cfg = _mini_cfg(per_token_delib_cycles=4, per_token_delib_alpha=0.5, per_token_delib_adaptive=True, min_thinking_cycles=1)
    params, bufs = init_params_v5(jax.random.PRNGKey(0), cfg)
    assert "core.halting_gate.weight" in params
    st = jax.random.normal(jax.random.PRNGKey(5), (1, cfg.num_shells, cfg.surface_dim))

    # High bias -> exit after cycle 1 (matches single damped step)
    p_hi = dict(params)
    p_hi["core.halting_gate.bias"] = jnp.array([10.0], dtype=jnp.float32)
    out_hi = _per_token_delib_cycles_jax(p_hi, st, bufs, config=cfg, allow_fast_exit_skip=True, is_training=False)
    one_step = st + 0.5 * (deliberate_step(p_hi, st, bufs, config=cfg, allow_fast_exit_skip=True) - st)
    assert jnp.allclose(out_hi, one_step, atol=1e-5)

    # Low bias -> runs all 4 cycles (matches non-adaptive 4-cycle fixed scan)
    p_lo = dict(params)
    p_lo["core.halting_gate.bias"] = jnp.array([-10.0], dtype=jnp.float32)
    out_lo = _per_token_delib_cycles_jax(p_lo, st, bufs, config=cfg, allow_fast_exit_skip=True, is_training=False)
    cfg_fixed = _mini_cfg(per_token_delib_cycles=4, per_token_delib_alpha=0.5, per_token_delib_adaptive=False)
    out_fixed = _per_token_delib_cycles_jax(p_lo, st, bufs, config=cfg_fixed, allow_fast_exit_skip=True, is_training=False)
    assert jnp.allclose(out_lo, out_fixed, atol=1e-5)
