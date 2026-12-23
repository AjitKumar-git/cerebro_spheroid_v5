#!/usr/bin/env python3
"""
Tests for CerebroSpheroid V5 (`v5_micro`) KV Cache Feed Optimizations (Pure JAX):
  1. Static bucket rounding & `v5_micro` cache footprint sanity.
  2. Sensory 4-layer causal prefill + O(T) cached step parity (including BOS at slot 0)
     vs full-sequence causal encoding in JAX.
  3. Pre-packed / pre-rotated Pillar 2 `memory_kv` reuse parity (`pack_sensory_memory_kv_jax`)
     across `generate_causal_prefill_jax` and `build_fast_generate_fn`.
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


def test_sensory_cached_step_exact_equivalence_and_bos_visibility_jax():
    import pytest

    np = pytest.importorskip("numpy")
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    jax.config.update("jax_default_matmul_precision", "highest")

    from src.jax.v5_model import (
        _encode_sensory_cached_step,
        encode_sensory,
        init_params_v5,
    )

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
    jax_params["sensory.out_self.weight"] = (
        jax.random.normal(jax.random.PRNGKey(99), jax_params["sensory.out_self.weight"].shape) * 0.1
    ).astype(jax_params["sensory.out_self.weight"].dtype)

    full_np = np.array([[5, 11, 23, 37, 41, 59, 73, 89]], dtype=np.int32)
    L_mem = 4
    L_prompt = 5
    L_full = full_np.shape[1]
    H = cfg.num_heads
    D_h = cfg.surface_dim // H

    # Parallel full sequence vs (Parallel prompt prefill + _encode_sensory_cached_step)
    full_jx = jnp.asarray(full_np, dtype=jnp.int32)
    ref_flux_jx, _ = encode_sensory(jax_params, full_jx, config=cfg, pos_offset=L_mem, is_causal=True)
    p_flux_jx, _, (sk_pre_jx, sv_pre_jx) = encode_sensory(
        jax_params, full_jx[:, :L_prompt], config=cfg, pos_offset=L_mem, is_causal=True, return_layer_kv=True
    )
    assert sk_pre_jx.shape == (4, 1, H, L_prompt, D_h)
    assert float(jnp.max(jnp.abs(sk_pre_jx[0, :, :, 0, :]))) > 1e-4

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


def test_prepacked_memory_kv_and_causal_prefill_jax():
    import pytest

    np = pytest.importorskip("numpy")
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    jax.config.update("jax_default_matmul_precision", "highest")

    from src.jax.v5_model import (
        build_fast_generate_fn,
        generate_causal_prefill_jax,
        init_params_v5,
        pack_sensory_memory_kv_jax,
    )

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
    prompt_np = np.array([[4, 8, 15, 16, 23, 42, 7, 19]], dtype=np.int32)
    mem_np = np.array([[50, 51, 52, 53, 54, 55]], dtype=np.int32)

    # 1. Pack & pre-rotate memory_kv into static bucket=64 in JAX
    (jx_mk, jx_mv), jx_mmask = pack_sensory_memory_kv_jax(
        jax_params, jnp.asarray(mem_np, dtype=jnp.int32), config=cfg, memory_buckets=(64,), pre_rotate=True
    )
    assert tuple(jx_mk.shape) == (1, cfg.num_heads, 64, cfg.surface_dim // cfg.num_heads)

    # 2. Pre-packed memory_kv matches padded memory_ids bit-for-bit
    mem_padded_np = np.pad(mem_np, ((0, 0), (0, 64 - mem_np.shape[1])), constant_values=0)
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
    assert jx_from_ids == jx_from_packed

    # 3. BOS-only (L=1) generation
    bos_np = np.array([[4]], dtype=np.int32)
    jx_bos = generate_causal_prefill_jax(
        params=jax_params,
        prompt_ids=jnp.asarray(bos_np, dtype=jnp.int32),
        max_new_tokens=5,
        buffers=jax_buffers,
        config=cfg,
        temperature=0.0,
        repetition_penalty=1.0,
    )
    assert len(jx_bos) == 5

    # 4. build_fast_generate_fn pre-packed memory_kv matches memory_ids bit-for-bit
    fast_gen = build_fast_generate_fn(
        config=cfg,
        buffers=jax_buffers,
        max_new_tokens=4,
        prompt_buckets=(16,),
        memory_buckets=(0, 64),
    )
    out_ids = fast_gen(
        jax_params,
        jnp.asarray(prompt_np, dtype=jnp.int32),
        memory_ids=jnp.asarray(mem_np, dtype=jnp.int32),
        temperature=0.0,
    )
    out_kv = fast_gen(
        jax_params,
        jnp.asarray(prompt_np, dtype=jnp.int32),
        memory_kv=(jx_mk, jx_mv),
        memory_valid_mask=jx_mmask,
        memory_keys_pre_rotated=True,
        temperature=0.0,
    )
    assert out_ids.tolist() == out_kv.tolist()

    # 5. Exact parity across build_fast_generate_fn, generate_causal_prefill_jax, and Best-of-N
    #    for both L=1 (BOS-only) and L>1 (multi-token prompt) in pretrain mode, plus L=1 full_prompt_deliberation=True
    from src.jax.kv_generation import generate_best_of_n_speculative_jax

    fast_gen_nopad = build_fast_generate_fn(
        config=cfg,
        buffers=jax_buffers,
        max_new_tokens=5,
        prompt_buckets=(16,),
        repetition_penalty=1.0,
        full_prompt_deliberation=False,
    )
    fast_gen_full = build_fast_generate_fn(
        config=cfg,
        buffers=jax_buffers,
        max_new_tokens=5,
        prompt_buckets=(16,),
        repetition_penalty=1.0,
        full_prompt_deliberation=True,
    )
    for arr_np in (bos_np, prompt_np):
        arr_j = jnp.asarray(arr_np, dtype=jnp.int32)
        tok_fast = fast_gen_nopad(jax_params, arr_j, temperature=0.0)[0].tolist()
        tok_cp = generate_causal_prefill_jax(
            params=jax_params,
            prompt_ids=arr_j,
            max_new_tokens=5,
            buffers=jax_buffers,
            config=cfg,
            temperature=0.0,
            repetition_penalty=1.0,
            full_prompt_deliberation=False,
        )
        tok_bon = generate_best_of_n_speculative_jax(
            params=jax_params,
            prompt_ids=arr_j,
            max_new_tokens=5,
            buffers=jax_buffers,
            config=cfg,
            n_samples=1,
            temperature=0.0,
            repetition_penalty=1.0,
            use_speculative=False,
            eos_id=-1,
            full_prompt_deliberation=False,
        )["winner_ids"]
        assert tok_fast == tok_cp == tok_bon, f"Mismatch for L={arr_np.shape[1]}: fast={tok_fast}, cp={tok_cp}, bon={tok_bon}"
        if arr_np.shape[1] == 1:
            tok_fast_full = fast_gen_full(jax_params, arr_j, temperature=0.0)[0].tolist()
            tok_cp_full = generate_causal_prefill_jax(
                params=jax_params,
                prompt_ids=arr_j,
                max_new_tokens=5,
                buffers=jax_buffers,
                config=cfg,
                temperature=0.0,
                repetition_penalty=1.0,
                full_prompt_deliberation=True,
            )
            assert tok_fast_full == tok_cp_full == tok_fast, (
                f"L=1 full_prompt_deliberation mismatch: fast_full={tok_fast_full}, cp_full={tok_cp_full}, fast={tok_fast}"
            )
