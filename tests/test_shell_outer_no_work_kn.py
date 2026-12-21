import jax
import jax.numpy as jnp
import numpy as np
import pytest

from src.jax.v5_model import (
    _build_outward_only_tract_pairs,
    _compute_mot_balance_loss,
    _compute_radial_profile_jax,
    _contract_shortcut_tracts,
    _effective_shell_gains,
    _effective_shortcut_mix_scale,
    _effective_sync_inward_alphas,
    _route_dynamic_mot_simplex,
    init_params_v5,
    rms_norm,
    training_rollout,
)
from src.v5_config import ModelConfigV5


def _make_cfg(**overrides):
    kwargs = dict(
        vocab_size=64,
        surface_dim=32,
        radial_dim=16,
        num_shells=8,
        num_shortcut_tracts=12,
        num_heads=4,
        max_phase_steps=16,
        sensory_position_steps=16,
        max_seq_len=16,
        num_sensory_layers=1,
        thinking_cycles=1,
        use_sync_inward_cascade=True,
        use_outward_only_tracts=True,
        use_bidirectional_tracts=False,
        use_dynamic_mot=True,
        use_sparse_mot=True,
        top_k_tracts=6,
        mot_token_top_k=4,
        mot_block_top_k=8,
        use_shortcut_fast_exit=False,
        use_shell_tap=True,
        use_deliberation_probe=False,
        use_sensory_core_coupling=True,
        use_parallel_plan_scan=True,
        use_swiglu=True,
        use_engram=False,
        shortcut_dropout_rate=0.0,
    )
    kwargs.update(overrides)
    return ModelConfigV5(**kwargs)


def _reference_shell_outer_loss(params, buffers, cfg, prompts, targets):
    """Computes loss via training_rollout with a deliberately non-fast path? No,
    explicitly compares the refactored shell_outer against a full [K, N_tok, D] work_kn reference
    on a single token batch.
    """
    B, K, D = prompts.shape[0], cfg.num_shells, cfg.surface_dim
    T = targets.shape[1]
    src_idx, dst_idx = buffers
    # Build deterministic synthetic shell state & token flux
    state = jnp.broadcast_to(jnp.linspace(-0.2, 0.2, D, dtype=jnp.float32)[None, None, :], (B, K, D))
    rad_prof = _compute_radial_profile_jax(K, config=cfg, dtype=jnp.float32)
    tf_b = jax.random.normal(jax.random.PRNGKey(42), (B, T, D), dtype=jnp.float32) * 0.1
    n_tok = B * T

    alphas = _effective_sync_inward_alphas(params, cfg, jnp.float32)
    betas = jax.nn.sigmoid(params["core.sync_inward_beta"]).astype(jnp.float32)
    s_mix = _effective_shortcut_mix_scale(params, cfg, jnp.float32)
    sync_norm_w = params["core.sync_inward_norm.weight"]
    phi_g = params["core.sync_inward_phi.w_gate"]
    phi_v = params["core.sync_inward_phi.w_val"]
    phi_d = params["core.sync_inward_phi.w_down"]
    intra_n = params["core.intra_norms.weight"]
    intra_g = params["core.intra_swiglu.w_gate"]
    intra_v = params["core.intra_swiglu.w_val"]
    intra_d = params["core.intra_swiglu.w_down"]
    gains = _effective_shell_gains(params, cfg, jnp.float32)
    rad_norm_w = params["core.radial_norm.weight"]

    # Reference top shell + full K-shell work_kn
    s_top = (state[:, None, K - 1, :] + (0.1 * rad_prof[0, K - 1, 0]) * tf_b).reshape(n_tok, D)
    h_top = rms_norm(s_top, intra_n[K - 1])
    s_top_out = s_top + jnp.matmul(jax.nn.silu(jnp.matmul(h_top, intra_g[K - 1])) * jnp.matmul(h_top, intra_v[K - 1]), intra_d[K - 1]) * gains[K - 1]
    shells = [None] * K
    shells[K - 1] = s_top_out
    x = s_top_out
    for k in range(K - 2, -1, -1):
        s_in = (state[:, k, :][:, None, :] + (0.1 * rad_prof[0, k, 0]) * tf_b).reshape(n_tok, D)
        n_x = rms_norm(x, sync_norm_w)
        phi = jnp.matmul(jax.nn.silu(jnp.matmul(n_x, phi_g[k])) * jnp.matmul(n_x, phi_v[k]), phi_d[k])
        s_k = s_in + alphas[k] * (betas[k] * x + (1.0 - betas[k]) * phi)
        h_k = rms_norm(s_k, intra_n[k])
        x = s_k + jnp.matmul(jax.nn.silu(jnp.matmul(h_k, intra_g[k])) * jnp.matmul(h_k, intra_v[k]), intra_d[k]) * gains[k]
        shells[k] = x
    work_kn = jnp.stack(shells, axis=0)
    assert work_kn.shape == (K, n_tok, D)
    return work_kn


@pytest.mark.parametrize(
    "use_dynamic_mot,outward_only,use_shell_tap,use_fast_exit,remat,trace_buffers",
    [
        (True, True, True, False, True, False),
        (True, True, True, True, True, False),
        (True, True, False, False, False, True),
        (True, False, True, False, True, True),
        (False, True, True, False, True, False),
        (False, True, True, True, False, False),
    ],
)
def test_shell_outer_no_work_kn_trains_all_shells(
    use_dynamic_mot, outward_only, use_shell_tap, use_fast_exit, remat, trace_buffers
):
    cfg = _make_cfg(
        use_dynamic_mot=use_dynamic_mot,
        use_outward_only_tracts=outward_only,
        use_bidirectional_tracts=(not outward_only),
        use_shell_tap=use_shell_tap,
        use_shortcut_fast_exit=use_fast_exit,
    )
    params, buffers = init_params_v5(jax.random.PRNGKey(0), cfg)
    if use_dynamic_mot and "core.shortcut_router.weight" in params:
        params["core.shortcut_router.weight"] = jax.random.normal(
            jax.random.PRNGKey(7), params["core.shortcut_router.weight"].shape, dtype=jnp.float32
        ) * 0.1
    prompts = jnp.ones((2, 4), dtype=jnp.int32)
    targets = jnp.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=jnp.int32)

    def _run(p, b):
        return training_rollout(
            params=p,
            prompts=prompts,
            target_len=targets.shape[1],
            buffers=b,
            config=cfg,
            targets=targets,
            remat=remat,
            pure_teacher_forcing=True,
        )

    if trace_buffers:
        loss_fn = jax.jit(lambda p, b: jax.value_and_grad(_run)(p, b))
        loss, grads = loss_fn(params, buffers)
    else:
        loss, grads = jax.jit(lambda p: jax.value_and_grad(lambda pp: _run(pp, buffers))(p))(params)

    assert jnp.isfinite(loss)
    # Every shell 0..K-1 must remain active and receive non-zero finite gradients (AGENTS.md Rule 7).
    intra_grad = grads["core.intra_swiglu.w_down"]
    assert intra_grad.shape[0] == cfg.num_shells
    assert jnp.all(jnp.isfinite(intra_grad))
    shell_norms = jnp.linalg.norm(intra_grad.reshape(cfg.num_shells, -1), axis=-1)
    assert jnp.all(shell_norms > 0.0), f"Zero shell gradient detected: {shell_norms}"


def test_shell_outer_jaxpr_eliminates_work_kn_and_all_scores():
    # Use distinct K=10, M=6, N_tok=8, T=14, D=32 so shapes cannot collide in jaxpr.
    cfg = _make_cfg(
        use_dynamic_mot=True,
        use_outward_only_tracts=True,
        num_shells=10,
        num_shortcut_tracts=14,
        mot_block_top_k=6,
    )
    params, buffers = init_params_v5(jax.random.PRNGKey(0), cfg)
    src_np = np.asarray(buffers[0])
    expected_k_src = int(src_np.max()) + 1
    assert expected_k_src < cfg.num_shells

    prompts = jnp.ones((2, 4), dtype=jnp.int32)
    targets = jnp.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=jnp.int32)

    def _run(p):
        return training_rollout(
            params=p,
            prompts=prompts,
            target_len=targets.shape[1],
            buffers=buffers,
            config=cfg,
            targets=targets,
            remat=True,
            pure_teacher_forcing=True,
        )

    jaxpr = jax.make_jaxpr(_run)(params)
    jaxpr_str = str(jaxpr)
    n_tok = 2 * targets.shape[1]
    # Full [K, N_tok, D] shell tensor and [N_tok, K, T] all_scores tensor must NOT appear.
    assert f"[{cfg.num_shells},{n_tok},{cfg.surface_dim}]" not in jaxpr_str
    assert f"[{n_tok},{cfg.num_shells},{cfg.num_shortcut_tracts}]" not in jaxpr_str
    # Compact [k_src_keep, N_tok, D] buffer DOES appear.
    assert f"[{expected_k_src},{n_tok},{cfg.surface_dim}]" in jaxpr_str


@pytest.mark.parametrize(
    "use_dynamic_mot,use_shell_tap,use_fast_exit",
    [
        (True, True, False),
        (True, True, True),
        (False, True, False),
        (False, False, True),
    ],
)
def test_shell_outer_exact_parity_with_head(use_dynamic_mot, use_shell_tap, use_fast_exit):
    import importlib.util
    import subprocess
    import tempfile

    raw_src = subprocess.check_output(["git", "show", "HEAD:src/jax/v5_model.py"])
    with tempfile.NamedTemporaryFile(suffix=".py", delete=False) as tf:
        tf.write(raw_src)
        old_path = tf.name
    spec = importlib.util.spec_from_file_location("_v5_model_head_ref", old_path)
    old_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old_mod)

    cfg = _make_cfg(
        use_dynamic_mot=use_dynamic_mot,
        use_outward_only_tracts=True,
        use_shell_tap=use_shell_tap,
        use_shortcut_fast_exit=use_fast_exit,
        num_shells=10,
        num_shortcut_tracts=14,
        mot_block_top_k=6,
    )
    params, buffers = init_params_v5(jax.random.PRNGKey(3), cfg)
    if use_dynamic_mot and "core.shortcut_router.weight" in params:
        params["core.shortcut_router.weight"] = jax.random.normal(
            jax.random.PRNGKey(9), params["core.shortcut_router.weight"].shape, dtype=jnp.float32
        ) * 0.2
    prompts = jnp.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=jnp.int32)
    targets = jnp.array([[9, 10, 11, 12], [13, 14, 15, 16]], dtype=jnp.int32)

    def _run(mod, p):
        return mod.training_rollout(
            params=p,
            prompts=prompts,
            target_len=targets.shape[1],
            buffers=buffers,
            config=cfg,
            targets=targets,
            remat=True,
            pure_teacher_forcing=True,
        )

    import src.jax.v5_model as new_mod
    loss_old, g_old = jax.value_and_grad(lambda p: _run(old_mod, p))(params)
    loss_new, g_new = jax.value_and_grad(lambda p: _run(new_mod, p))(params)

    assert jnp.allclose(loss_old, loss_new, atol=1e-5, rtol=1e-5), f"{loss_old} vs {loss_new}"
    for k in g_old:
        assert jnp.allclose(g_old[k], g_new[k], atol=5e-4, rtol=1e-3), (
            f"Grad mismatch on {k}: max_abs={float(jnp.max(jnp.abs(g_old[k] - g_new[k]))):.3e}"
        )

