#!/usr/bin/env python3
"""
Tests for CerebroSpheroid V5 (`v5_micro`) KV Cache Feed Optimizations:
  1. Static bucket rounding & `v5_micro` cache footprint sanity.
  2. Sensory 4-layer causal prefill + O(T) cached step parity (including BOS at slot 0)
     vs full-sequence causal encoding in BOTH PyTorch and JAX.
  3. Pre-packed / pre-rotated Pillar 2 `memory_kv` reuse parity (`pack_sensory_memory_kv`
     and `pack_sensory_memory_kv_jax`) across `generate_causal_prefill`,
     `generate_causal_prefill_jax`, and `build_fast_generate_fn`.
  4. Full PyTorch <-> JAX `generate_causal_prefill` greedy token parity (L=1, L=8,
     with raw `memory_ids`, and with pre-packed pre-rotated `memory_kv`).
"""

from __future__ import annotations

import os
import sys

WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, WORKSPACE_ROOT)

from src.v5_config import ModelConfigV5, PRESETS_V5


def test_v5_micro_kv_cache_footprint_and_bucket_math():
    cfg = ModelConfigV5(**PRESETS_V5["v5_micro"])
    assert cfg.surface_dim == 384
    assert cfg.num_heads == 6
    assert cfg.surface_dim // cfg.num_heads == 64
    assert cfg.num_sensory_layers == 4
    # Per-token bf16 footprint: motor 1.5 KB + 4-layer sensory 6.0 KB = 7.5 KB/tok
    head_dim = cfg.surface_dim // cfg.num_heads
    motor_bytes_per_tok = 2 * cfg.num_heads * head_dim * 2
    sens_bytes_per_tok = cfg.num_sensory_layers * 2 * cfg.num_heads * head_dim * 2
    assert motor_bytes_per_tok == 1536
    assert sens_bytes_per_tok == 6144
    total_2048_mb = (motor_bytes_per_tok + sens_bytes_per_tok) * 2048 / (1024 * 1024)
    assert 14.0 <= total_2048_mb <= 16.0


def test_sensory_cached_step_exact_equivalence_and_bos_visibility_pytorch_jax():
    import pytest

    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    jax.config.update("jax_default_matmul_precision", "highest")

    from src.jax.checkpoint import adapt_jax_to_torch_state_dict
    from src.jax.v5_model import (
        _encode_sensory_cached_step,
        encode_sensory,
        init_params_v5,
    )
    from src.pytorch.spheroid_v5 import CerebroSpheroidV5, load_v5_checkpoint_into_torch

    # 4-layer sensory micro config with non-zero out_self weights so BOS visibility is strongly tested
    cfg_dict = dict(PRESETS_V5["v5_test"])
    cfg_dict["vocab_size"] = 256
    cfg_dict["num_sensory_layers"] = 4
    cfg_dict["use_rope"] = True
    cfg_dict["use_sensory_self_attn"] = True
    cfg_dict["sensory_position_steps"] = 128
    cfg_dict["max_phase_steps"] = 128
    cfg_dict["max_seq_len"] = 128
    cfg = ModelConfigV5(**cfg_dict)

    jax_params, _ = init_params_v5(jax.random.PRNGKey(7), cfg)
    # Give sensory.out_self non-zero weights so BOS attention visibly affects later tokens
    jax_params["sensory.out_self.weight"] = (
        jax.random.normal(jax.random.PRNGKey(99), jax_params["sensory.out_self.weight"].shape) * 0.1
    ).astype(jax_params["sensory.out_self.weight"].dtype)
    pt_state = adapt_jax_to_torch_state_dict(jax_params, config=cfg)
    pt_model = CerebroSpheroidV5(cfg)
    load_v5_checkpoint_into_torch(pt_model, pt_state, verbose=False)
    pt_model.eval()

    full_np = np.array([[5, 11, 23, 37, 41, 59, 73, 89]], dtype=np.int32)
    L_mem = 4
    L_prompt = 5
    L_full = full_np.shape[1]
    H = cfg.num_heads
    D_h = cfg.surface_dim // H

    # --- 1. PyTorch: Parallel full sequence vs (Parallel prompt prefill + O(T) forward_cached_step) ---
    with torch.no_grad():
        full_t = torch.as_tensor(full_np, dtype=torch.long)
        ref_flux_pt, (ref_k_pt, ref_v_pt) = pt_model.sensory_dnn(full_t, pos_offset=L_mem, is_causal=True)

        p_flux_pt, (p_k_pt, p_v_pt), (sk_pre_pt, sv_pre_pt) = pt_model.sensory_dnn(
            full_t[:, :L_prompt], pos_offset=L_mem, is_causal=True, return_layer_kv=True
        )
        assert sk_pre_pt.shape == (4, 1, H, L_prompt, D_h)
        # BOS slot 0 must be non-zero in layer 0 sensory cache
        assert float(sk_pre_pt[0, :, :, 0, :].abs().max().item()) > 1e-4

        sens_k_buf = torch.zeros((4, 1, H, L_full, D_h), dtype=p_flux_pt.dtype)
        sens_v_buf = torch.zeros((4, 1, H, L_full, D_h), dtype=p_flux_pt.dtype)
        sens_k_buf[:, :, :, :L_prompt, :] = sk_pre_pt
        sens_v_buf[:, :, :, :L_prompt, :] = sv_pre_pt

        flux_steps = [p_flux_pt]
        k_steps = [p_k_pt]
        v_steps = [p_v_pt]
        for slot in range(L_prompt, L_full):
            f_s, (k_s, v_s) = pt_model.sensory_dnn.forward_cached_step(
                full_t[:, slot : slot + 1],
                pos_offset=L_mem + slot,
                sens_k_buf=sens_k_buf,
                sens_v_buf=sens_v_buf,
                cache_slot=slot,
            )
            flux_steps.append(f_s)
            k_steps.append(k_s)
            v_steps.append(v_s)

        cat_flux_pt = torch.cat(flux_steps, dim=1)
        cat_k_pt = torch.cat(k_steps, dim=2)
        cat_v_pt = torch.cat(v_steps, dim=2)

        assert float((cat_flux_pt - ref_flux_pt).abs().max().item()) < 1e-4
        assert float((cat_k_pt - ref_k_pt).abs().max().item()) < 1e-4
        assert float((cat_v_pt - ref_v_pt).abs().max().item()) < 1e-4

        # Also test L == 1 (BOS-only) prefill + cached decode for slots 1..L_full-1
        bos_flux_pt, _, (bos_sk_pt, bos_sv_pt) = pt_model.sensory_dnn(
            full_t[:, :1], pos_offset=L_mem, is_causal=True, return_layer_kv=True
        )
        assert float((bos_flux_pt - ref_flux_pt[:, :1, :]).abs().max().item()) < 1e-4
        sk_b = torch.zeros((4, 1, H, L_full, D_h), dtype=bos_flux_pt.dtype)
        sv_b = torch.zeros((4, 1, H, L_full, D_h), dtype=bos_flux_pt.dtype)
        sk_b[:, :, :, :1, :] = bos_sk_pt
        sv_b[:, :, :, :1, :] = bos_sv_pt
        for slot in range(1, L_full):
            f_s, _ = pt_model.sensory_dnn.forward_cached_step(
                full_t[:, slot : slot + 1], pos_offset=L_mem + slot, sens_k_buf=sk_b, sens_v_buf=sv_b, cache_slot=slot
            )
            assert float((f_s - ref_flux_pt[:, slot : slot + 1, :]).abs().max().item()) < 1e-4

    # --- 2. JAX: Parallel full sequence vs (Parallel prompt prefill + _encode_sensory_cached_step) ---
    full_jx = jnp.asarray(full_np, dtype=jnp.int32)
    ref_flux_jx, (ref_k_jx, ref_v_jx) = encode_sensory(jax_params, full_jx, config=cfg, pos_offset=L_mem, is_causal=True)
    p_flux_jx, (p_k_jx, p_v_jx), (sk_pre_jx, sv_pre_jx) = encode_sensory(
        jax_params, full_jx[:, :L_prompt], config=cfg, pos_offset=L_mem, is_causal=True, return_layer_kv=True
    )
    assert sk_pre_jx.shape == (4, 1, H, L_prompt, D_h)
    sens_k_jx = jnp.zeros((4, 1, H, L_full, D_h), dtype=p_flux_jx.dtype).at[:, :, :, :L_prompt, :].set(sk_pre_jx)
    sens_v_jx = jnp.zeros((4, 1, H, L_full, D_h), dtype=p_flux_jx.dtype).at[:, :, :, :L_prompt, :].set(sv_pre_jx)
    sval_jx = jnp.zeros((1, 1, 1, L_full), dtype=bool).at[:, :, :, :L_prompt].set(True)
    pos_all = jnp.arange(L_full, dtype=jnp.int32)

    jx_flux_steps = [p_flux_jx]
    for slot in range(L_prompt, L_full):
        sval_jx = sval_jx.at[:, :, :, slot].set(True)
        smask = sval_jx & (pos_all[None, None, None, :] <= slot)
        f_s, _, sens_k_jx, sens_v_jx = _encode_sensory_cached_step(
            jax_params, full_jx[:, slot : slot + 1], L_mem + slot, sens_k_jx, sens_v_jx, smask, config=cfg, cache_slot=slot
        )
        jx_flux_steps.append(f_s)
    cat_flux_jx = jnp.concatenate(jx_flux_steps, axis=1)
    assert float(jnp.max(jnp.abs(cat_flux_jx - ref_flux_jx))) < 1e-4
    # Cross-runtime PyTorch <-> JAX sensory flux parity
    assert float(np.max(np.abs(cat_flux_pt.numpy() - np.asarray(cat_flux_jx)))) < 1e-3


def test_prepacked_memory_kv_and_causal_prefill_pytorch_jax_parity():
    import pytest

    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    jax.config.update("jax_default_matmul_precision", "highest")

    from src.jax.checkpoint import adapt_jax_to_torch_state_dict
    from src.jax.v5_model import (
        build_fast_generate_fn,
        generate_causal_prefill_jax,
        init_params_v5,
        pack_sensory_memory_kv_jax,
    )
    from src.pytorch.spheroid_v5 import CerebroSpheroidV5, load_v5_checkpoint_into_torch

    cfg_dict = dict(PRESETS_V5["v5_test"])
    cfg_dict["vocab_size"] = 256
    cfg_dict["num_sensory_layers"] = 4
    cfg_dict["use_rope"] = True
    cfg_dict["top_k_resonance"] = 0
    cfg_dict["use_deliberation_probe"] = True
    cfg_dict["use_adaptive_thinking"] = False
    cfg_dict["thinking_cycles"] = 2
    cfg_dict["sensory_position_steps"] = 256
    cfg_dict["max_phase_steps"] = 256
    cfg_dict["max_seq_len"] = 256
    cfg = ModelConfigV5(**cfg_dict)

    jax_params, jax_buffers = init_params_v5(jax.random.PRNGKey(42), cfg)
    pt_state = adapt_jax_to_torch_state_dict(jax_params, config=cfg)
    pt_model = CerebroSpheroidV5(cfg)
    load_v5_checkpoint_into_torch(pt_model, pt_state, verbose=False)
    pt_model.eval()

    prompt_np = np.array([[4, 8, 15, 16, 23, 42, 7, 19]], dtype=np.int32)
    mem_np = np.array([[50, 51, 52, 53, 54, 55]], dtype=np.int32)

    # 1. Pack & pre-rotate memory_kv into static bucket=64 in both PyTorch and JAX
    (pt_mk, pt_mv), pt_mmask = pt_model.pack_sensory_memory_kv(
        torch.as_tensor(mem_np, dtype=torch.long), memory_buckets=(64,), pre_rotate=True
    )
    (jx_mk, jx_mv), jx_mmask = pack_sensory_memory_kv_jax(
        jax_params, jnp.asarray(mem_np, dtype=jnp.int32), config=cfg, memory_buckets=(64,), pre_rotate=True
    )
    assert pt_mk.shape == (1, cfg.num_heads, 64, cfg.surface_dim // cfg.num_heads)
    assert tuple(jx_mk.shape) == tuple(pt_mk.shape)
    assert float(np.max(np.abs(pt_mk.numpy() - np.asarray(jx_mk)))) < 1e-4
    assert float(np.max(np.abs(pt_mv.numpy() - np.asarray(jx_mv)))) < 1e-4

    # 2. Pre-packed memory_kv matches padded memory_ids bit-for-bit in BOTH runtimes
    mem_padded_np = np.pad(mem_np, ((0, 0), (0, 64 - mem_np.shape[1])), constant_values=0)
    with torch.no_grad():
        pt_from_ids = pt_model.generate_causal_prefill(
            torch.as_tensor(prompt_np, dtype=torch.long),
            max_new_tokens=6,
            temperature=0.0,
            repetition_penalty=1.0,
            memory_ids=torch.as_tensor(mem_padded_np, dtype=torch.long),
        )
        pt_from_packed = pt_model.generate_causal_prefill(
            torch.as_tensor(prompt_np, dtype=torch.long),
            max_new_tokens=6,
            temperature=0.0,
            repetition_penalty=1.0,
            memory_kv=(pt_mk, pt_mv),
            memory_valid_mask=pt_mmask,
            memory_keys_pre_rotated=True,
        )
    jx_from_ids = generate_causal_prefill_jax(
        params=jax_params,
        prompt_ids=jnp.asarray(prompt_np, dtype=jnp.int32),
        max_new_tokens=6,
        buffers=jax_buffers,
        config=cfg,
        temperature=0.0,
        repetition_penalty=1.0,
        memory_ids=jnp.asarray(mem_padded_np, dtype=jnp.int32),
    )
    jx_from_packed = generate_causal_prefill_jax(
        params=jax_params,
        prompt_ids=jnp.asarray(prompt_np, dtype=jnp.int32),
        max_new_tokens=6,
        buffers=jax_buffers,
        config=cfg,
        temperature=0.0,
        repetition_penalty=1.0,
        memory_kv=(jx_mk, jx_mv),
        memory_valid_mask=jx_mmask,
        memory_keys_pre_rotated=True,
    )
    assert pt_from_ids[0].tolist() == pt_from_packed[0].tolist()
    assert jx_from_ids == jx_from_packed
    assert pt_from_packed[0].tolist() == jx_from_packed

    # 3. BOS-only (L=1) parity
    bos_np = np.array([[4]], dtype=np.int32)
    with torch.no_grad():
        pt_bos = pt_model.generate_causal_prefill(
            torch.as_tensor(bos_np, dtype=torch.long), max_new_tokens=5, temperature=0.0, repetition_penalty=1.0
        )
    jx_bos = generate_causal_prefill_jax(
        params=jax_params,
        prompt_ids=jnp.asarray(bos_np, dtype=jnp.int32),
        max_new_tokens=5,
        buffers=jax_buffers,
        config=cfg,
        temperature=0.0,
        repetition_penalty=1.0,
    )
    assert pt_bos[0].tolist() == jx_bos

    # 4. build_fast_generate_fn pre-packed memory_kv matches memory_ids bit-for-bit
    fast_gen = build_fast_generate_fn(
        config=cfg,
        buffers=jax_buffers,
        max_new_tokens=4,
        prompt_buckets=(16,),
        memory_buckets=(0, 64),
    )
    out_ids = fast_gen(jax_params, jnp.asarray(prompt_np, dtype=jnp.int32), memory_ids=jnp.asarray(mem_np, dtype=jnp.int32), temperature=0.0)
    out_kv = fast_gen(
        jax_params,
        jnp.asarray(prompt_np, dtype=jnp.int32),
        memory_kv=(jx_mk, jx_mv),
        memory_valid_mask=jx_mmask,
        memory_keys_pre_rotated=True,
        temperature=0.0,
    )
    assert out_ids.tolist() == out_kv.tolist()
