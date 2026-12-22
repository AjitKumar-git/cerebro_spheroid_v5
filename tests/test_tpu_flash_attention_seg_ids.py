from types import ModuleType, SimpleNamespace

import jax
import jax.numpy as jnp

from src.jax import v5_model


def test_chunked_mha_tpu_flash_q_seg_matches_batch_size(monkeypatch):
    captured = {}

    class _SegmentIds:
        def __init__(self, q, kv):
            self.q = q
            self.kv = kv

    def _fake_flash_attention(q, k, v, segment_ids=None, causal=False, sm_scale=1.0):
        captured["q_shape"] = q.shape
        captured["k_shape"] = k.shape
        captured["v_shape"] = v.shape
        captured["causal"] = causal
        captured["q_seg_shape"] = None if segment_ids is None else segment_ids.q.shape
        captured["kv_seg_shape"] = None if segment_ids is None else segment_ids.kv.shape
        captured["q_seg_tail"] = None if segment_ids is None else segment_ids.q[:, -1]
        if segment_ids is not None and segment_ids.q.shape != (q.shape[0], q.shape[2]):
            raise ValueError(
                f"Q segment ids shape mismatch: expected (batch_size={q.shape[0]}, q_seq_len={q.shape[2]},), got {segment_ids.q.shape}"
            )
        return jnp.zeros_like(q)

    fake_tpu_fa = SimpleNamespace(SegmentIds=_SegmentIds, flash_attention=_fake_flash_attention)
    monkeypatch.setattr(v5_model, "_tpu_flash_attention", fake_tpu_fa)
    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    monkeypatch.delenv("CEREBRO_DISABLE_TPU_FLASH_ATTN", raising=False)

    B, H, Q_len, Dh = 4, 2, 4096, 128
    q_off = 1
    K_len = q_off + Q_len  # 4097 -> pad_tail = 127 -> q_fa/k_fa len = 4224
    q = jnp.ones((B, H, Q_len, Dh), dtype=jnp.bfloat16)
    k = jnp.ones((B, H, K_len, Dh), dtype=jnp.bfloat16)
    v = jnp.ones((B, H, K_len, Dh), dtype=jnp.bfloat16)
    attn_mask = jnp.ones((1, 1, 1, K_len), dtype=jnp.bool_)

    out = v5_model._chunked_mha_jax(
        q,
        k,
        v,
        attn_mask=attn_mask,
        is_causal=True,
        query_pos_offset=q_off,
        top_k_res=0,
        mesh=None,
    )

    assert out.shape == (B, Q_len, H * Dh)
    assert captured["q_shape"] == (B, H, 4224, Dh)
    assert captured["q_seg_shape"] == (B, 4224)
    assert captured["kv_seg_shape"] == (B, 4224)
    assert jnp.all(captured["q_seg_tail"] == 2)


def test_chunked_mha_tpu_flash_falls_back_when_libtpu_too_old(monkeypatch):
    calls = {"probe": 0}

    fake_mod = ModuleType("fake_tpu_flash_attention")

    def _failing_flash_attention(q, k, v, segment_ids=None, causal=False, sm_scale=1.0):
        calls["probe"] += 1
        raise RuntimeError(
            "Pallas TPU requires a libtpu version that's at most a month old. Found version string:\n"
            "PJRT C API\nTFRT TPU v5 lite\nBuilt on Jun 12 2025"
        )

    fake_mod.flash_attention = _failing_flash_attention
    monkeypatch.setattr(v5_model, "_tpu_flash_attention", fake_mod)
    monkeypatch.setattr(v5_model, "_TPU_FLASH_ATTN_SUPPORTED", None)
    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    monkeypatch.delenv("CEREBRO_DISABLE_TPU_FLASH_ATTN", raising=False)

    B, H, Q_len, Dh = 2, 2, 128, 128
    q = jnp.ones((B, H, Q_len, Dh), dtype=jnp.bfloat16)
    k = jnp.ones((B, H, Q_len, Dh), dtype=jnp.bfloat16)
    v = jnp.ones((B, H, Q_len, Dh), dtype=jnp.bfloat16)

    @jax.jit
    def _run(q_in, k_in, v_in):
        return v5_model._chunked_mha_jax(
            q_in,
            k_in,
            v_in,
            attn_mask=None,
            is_causal=True,
            query_pos_offset=0,
            top_k_res=0,
            mesh=None,
        )

    out1 = _run(q, k, v)
    out2 = _run(q, k, v)

    assert out1.shape == (B, Q_len, H * Dh)
    assert out2.shape == (B, Q_len, H * Dh)
    assert jnp.all(jnp.isfinite(out1))
    assert v5_model._TPU_FLASH_ATTN_SUPPORTED is False
    # Lowering probe should run only once and then remain cached.
    assert calls["probe"] == 1

