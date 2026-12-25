import jax
import jax.numpy as jnp

from src.jax import v5_model


def test_no_pallas_dependency_in_v5_model():
    """Verify Pallas TPU FlashAttention has been fully removed in favor of internal JAX/XLA attention."""
    assert not hasattr(v5_model, "_tpu_flash_attention")
    assert not hasattr(v5_model, "_is_tpu_flash_attention_supported")


def test_chunked_mha_internal_jax_left_pad_causal_parity():
    """Verify internal JAX dot_product_attention handles left-padded causal offsets cleanly."""
    B, H, Q_len, Dh = 2, 2, 16, 128
    q_off = 3
    K_len = q_off + Q_len
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(0), 3)
    q = jax.random.normal(k1, (B, H, Q_len, Dh), dtype=jnp.float32)
    k = jax.random.normal(k2, (B, H, K_len, Dh), dtype=jnp.float32)
    v = jax.random.normal(k3, (B, H, K_len, Dh), dtype=jnp.float32)
    attn_mask = jnp.ones((B, 1, 1, K_len), dtype=jnp.bool_)

    @jax.jit
    def _run(q_in, k_in, v_in, m_in):
        return v5_model._chunked_mha_jax(
            q_in,
            k_in,
            v_in,
            attn_mask=m_in,
            is_causal=True,
            query_pos_offset=q_off,
            top_k_res=0,
            mesh=None,
        )

    out = _run(q, k, v, attn_mask)
    assert out.shape == (B, Q_len, H * Dh)
    assert jnp.all(jnp.isfinite(out))

    # Reference causal attention with explicit offset mask
    scale = Dh ** -0.5
    scores = jnp.einsum("bhqd,bhkd->bhqk", q, k) * scale
    q_pos = jnp.arange(Q_len)[:, None] + q_off
    k_pos = jnp.arange(K_len)[None, :]
    scores = jnp.where(k_pos <= q_pos, scores, -1e9)
    probs = jax.nn.softmax(scores, axis=-1)
    ref = jnp.swapaxes(jnp.einsum("bhqk,bhkd->bhqd", probs, v), 1, 2).reshape(B, Q_len, H * Dh)
    assert jnp.allclose(out, ref, atol=1e-4, rtol=1e-4)
