"""
CerebroSpheroid V5: KV-Cache Prefill & Autoregressive Generation Engine (JAX)
=============================================================================

Dedicated inference and decoding module extracted from `src/jax/v5_model.py`:
- Causal KV-cache prefill (`generate_causal_prefill_jax`, `_prefill_single_prompt_jax`)
- Speculative MTP Best-of-N & Skeleton-of-Thought decoding
- Fast JIT-compiled KV-cache generation (`build_fast_generate_fn`, `generate_text_jax`)
- Closed-loop tool execution & tri-stream decoding (`generate_closed_loop_tool_jax`, `generate_tri_stream_jax`)

All public and helper symbols are lazily re-exported from `src.jax.v5_model` for
100% backward compatibility without circular imports.
"""

from __future__ import annotations

from collections import Counter
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import jax
import jax.numpy as jnp
from jax import lax

try:
    from ..v5_config import ModelConfigV5, PRESETS_V5
except ImportError:
    from src.v5_config import ModelConfigV5, PRESETS_V5

try:
    from .sharding import (
        build_param_sharding_tree,
        constrain_sharding,
        get_batch_sharding,
        shard_buffers,
    )
except ImportError:
    from src.jax.sharding import (
        build_param_sharding_tree,
        constrain_sharding,
        get_batch_sharding,
        shard_buffers,
    )

try:
    from .engram import (
        init_engram_context_jax,
        roll_engram_context_jax,
    )
except ImportError:
    from src.jax.engram import (
        init_engram_context_jax,
        roll_engram_context_jax,
    )

try:
    from .v5_model import (
        KV_CACHE_BUCKETS,
        MEMORY_KV_BUCKETS,
        _compute_radial_profile_jax,
        _encode_sensory_cached_step,
        _prepare_sensory_memory_prefix_jax,
        _select_static_bucket,
        apply_rope,
        deliberate_cycles_jax,
        emit_step,
        encode_sensory,
        init_params_v5,
        rms_norm,
        training_rollout,
    )
except ImportError:
    from src.jax.v5_model import (
        KV_CACHE_BUCKETS,
        MEMORY_KV_BUCKETS,
        _compute_radial_profile_jax,
        _encode_sensory_cached_step,
        _prepare_sensory_memory_prefix_jax,
        _select_static_bucket,
        apply_rope,
        deliberate_cycles_jax,
        emit_step,
        encode_sensory,
        init_params_v5,
        rms_norm,
        training_rollout,
    )


def generate_causal_prefill_jax(
    params: Dict[str, jnp.ndarray],
    prompt_ids: jnp.ndarray,
    max_new_tokens: int,
    buffers: Tuple[jnp.ndarray, jnp.ndarray],
    config: ModelConfigV5,
    temperature: float = 0.3,
    repetition_penalty: float = 1.15,
    key: Optional[jax.Array] = None,
    mesh: Optional[Any] = None,
    memory_ids: Optional[jnp.ndarray] = None,
    memory_kv: Optional[Tuple[jnp.ndarray, jnp.ndarray]] = None,
    memory_valid_mask: Optional[jnp.ndarray] = None,
    memory_keys_pre_rotated: bool = False,
    kv_buckets: Optional[Tuple[int, ...]] = KV_CACHE_BUCKETS,
    pad_id: int = 0,
    full_prompt_deliberation: bool = False,
) -> List[int]:
    """
    Vectorized parallel prefill + pre-allocated bucketed decode in JAX:
      - Pretrain mode (`full_prompt_deliberation=False`): causal prompt prefill + BOS deliberation +
        clean motor warmup (no refractory pollution, exact training RoPE query_position alignment).
      - SFT mode (`full_prompt_deliberation=True`): bidirectional full-prompt sensory encoding +
        recency-weighted centroid + full-prompt deliberation + step-0 silence slot, matching
        `train_v5_sft.py` / `training_rollout` 1:1.
    """
    B, L = prompt_ids.shape
    dtype = params["sensory.embedding.weight"].dtype
    num_heads = config.num_heads if config is not None else 8
    head_dim = config.surface_dim // num_heads
    num_sens_layers = max(1, int(getattr(config, "num_sensory_layers", 1)))
    use_rope_gen = bool(config is not None and config.use_rope)
    rope_theta_gen = config.rope_theta if config is not None else 500000.0

    mem_kv, mem_valid_mask, L_mem = _prepare_sensory_memory_prefix_jax(
        params=params,
        batch_size=B,
        config=config,
        pad_id=pad_id,
        memory_ids=memory_ids,
        memory_kv=memory_kv,
        memory_valid_mask=memory_valid_mask,
        mesh=mesh,
    )

    prompt_valid_2d = prompt_ids != pad_id
    prompt_valid = prompt_valid_2d[:, None, None, :]

    if full_prompt_deliberation:
        raw_sens_len = max(1, max_new_tokens)
        raw_total_len = L_mem + L + 1 + max_new_tokens
    else:
        raw_sens_len = L + max_new_tokens
        raw_total_len = L_mem + L + 1 + max_new_tokens
    sens_total_len = _select_static_bucket(raw_sens_len, kv_buckets)
    total_len = _select_static_bucket(raw_total_len, kv_buckets)

    sens_k_buf = jnp.zeros((num_sens_layers, B, num_heads, sens_total_len, head_dim), dtype=dtype)
    sens_v_buf = jnp.zeros((num_sens_layers, B, num_heads, sens_total_len, head_dim), dtype=dtype)
    sens_valid_buf = jnp.zeros((B, 1, 1, sens_total_len), dtype=bool)

    # 1. Parallel sensory prefill + pre-allocated static Arcuate motor KV buffers with pre-rotated keys
    k_buf = jnp.zeros((B, num_heads, total_len, head_dim), dtype=dtype)
    v_buf = jnp.zeros((B, num_heads, total_len, head_dim), dtype=dtype)
    valid_buf = jnp.zeros((B, 1, 1, total_len), dtype=bool)
    if mem_kv is not None and L_mem > 0:
        mk_rot = (
            mem_kv[0]
            if (memory_keys_pre_rotated or not use_rope_gen)
            else apply_rope(mem_kv[0], jnp.arange(L_mem, dtype=jnp.int32), theta=rope_theta_gen)
        )
        k_buf = k_buf.at[:, :, :L_mem, :].set(mk_rot.astype(dtype))
        v_buf = v_buf.at[:, :, :L_mem, :].set(mem_kv[1].astype(dtype))
        valid_buf = valid_buf.at[:, :, :, :L_mem].set(mem_valid_mask)

    tail_flux = None
    if full_prompt_deliberation:
        prompt_flux, (prompt_k, prompt_v) = encode_sensory(
            params,
            prompt_ids,
            config=config,
            pos_offset=L_mem,
            attn_mask=prompt_valid,
            is_causal=False,
            mesh=mesh,
            return_layer_kv=False,
        )
        prompt_k_rot = (
            apply_rope(prompt_k, jnp.arange(L, dtype=jnp.int32) + L_mem, theta=rope_theta_gen)
            if use_rope_gen
            else prompt_k
        )
        k_buf = constrain_sharding(
            k_buf.at[:, :, L_mem : L_mem + L, :].set(prompt_k_rot.astype(dtype)),
            ("fsdp", "mp", None, None),
            mesh,
        )
        v_buf = constrain_sharding(
            v_buf.at[:, :, L_mem : L_mem + L, :].set(prompt_v.astype(dtype)),
            ("fsdp", "mp", None, None),
            mesh,
        )
        valid_buf = valid_buf.at[:, :, :, L_mem : L_mem + L].set(prompt_valid)
    else:
        # Pretrain mode (1:1 parity with training_rollout(prompts=BOS, prefill_tokens=prompt[1:])):
        # - BOS sits at L_mem with return_layer_kv=False (never enters sensory self-attention or sens_k_buf).
        # - Slot L_mem + 1 is the masked step-0 silence slot.
        # - Prompt tail prompt_ids[:, 1:] is encoded causally at pos_offset=L_mem+2 into k_buf[L_mem+2:L_mem+L+1]
        #   and sens_k_buf[1:L] (slot 0 of sens_k_buf remains masked, matching update_slot=step_idx+1).
        bos_ids = prompt_ids[:, :1]
        bos_valid = prompt_valid[:, :, :, :1]
        bos_flux, (bos_k, bos_v) = encode_sensory(
            params,
            bos_ids,
            config=config,
            pos_offset=L_mem,
            attn_mask=bos_valid,
            is_causal=False,
            mesh=mesh,
            return_layer_kv=False,
        )
        bos_k_rot = (
            apply_rope(bos_k, jnp.arange(1, dtype=jnp.int32) + L_mem, theta=rope_theta_gen)
            if use_rope_gen
            else bos_k
        )
        k_buf = k_buf.at[:, :, L_mem : L_mem + 1, :].set(bos_k_rot.astype(dtype))
        v_buf = v_buf.at[:, :, L_mem : L_mem + 1, :].set(bos_v.astype(dtype))
        valid_buf = valid_buf.at[:, :, :, L_mem : L_mem + 1].set(bos_valid)
        if L > 1:
            tail_ids = prompt_ids[:, 1:]
            tail_valid = prompt_valid[:, :, :, 1:]
            tail_flux, (tail_k, tail_v), (sens_k_pre, sens_v_pre) = encode_sensory(
                params,
                tail_ids,
                config=config,
                pos_offset=L_mem + 2,
                attn_mask=tail_valid,
                is_causal=True,
                mesh=mesh,
                return_layer_kv=True,
                prefix_tokens=bos_ids,
            )
            sens_k_buf = sens_k_buf.at[:, :, :, 1:L, :].set(sens_k_pre.astype(dtype))
            sens_v_buf = sens_v_buf.at[:, :, :, 1:L, :].set(sens_v_pre.astype(dtype))
            sens_valid_buf = sens_valid_buf.at[:, :, :, 1:L].set(tail_valid)
            tail_k_rot = (
                apply_rope(tail_k, jnp.arange(L - 1, dtype=jnp.int32) + L_mem + 2, theta=rope_theta_gen)
                if use_rope_gen
                else tail_k
            )
            k_buf = k_buf.at[:, :, L_mem + 2 : L_mem + L + 1, :].set(tail_k_rot.astype(dtype))
            v_buf = v_buf.at[:, :, L_mem + 2 : L_mem + L + 1, :].set(tail_v.astype(dtype))
            valid_buf = valid_buf.at[:, :, :, L_mem + 2 : L_mem + L + 1].set(tail_valid)
        k_buf = constrain_sharding(k_buf, ("fsdp", "mp", None, None), mesh)
        v_buf = constrain_sharding(v_buf, ("fsdp", "mp", None, None), mesh)

    # 3. Subconscious deliberation:
    #    - full_prompt_deliberation=True: recency-weighted centroid & KV over all L prompt tokens.
    #    - full_prompt_deliberation=False: BOS-only seed & KV (matching BOS-only pretraining 1:1).
    radial_profile = _compute_radial_profile_jax(config.num_shells, config=config, dtype=jnp.float32)
    if full_prompt_deliberation:
        delib_kv = (k_buf[:, :, : L_mem + L, :], v_buf[:, :, : L_mem + L, :])
        delib_valid = valid_buf[:, :, :, : L_mem + L]
        mask_f = prompt_valid_2d.astype(jnp.float32)
        pos_idx_f = jnp.arange(L, dtype=jnp.float32)[None, :]
        last_valid_pos = jnp.max(jnp.where(mask_f > 0.0, pos_idx_f, 0.0), axis=1, keepdims=True)
        recency_w = jnp.exp(0.05 * (pos_idx_f - last_valid_pos)) * mask_f
        w_sum = jnp.maximum(jnp.sum(recency_w, axis=1, keepdims=True), 1.0)
        prompt_centroid = (
            jnp.sum(prompt_flux.astype(jnp.float32) * recency_w[:, :, None], axis=1, keepdims=True) / w_sum[:, :, None]
        )
    else:
        delib_kv = (k_buf[:, :, : L_mem + 1, :], v_buf[:, :, : L_mem + 1, :])
        delib_valid = valid_buf[:, :, :, : L_mem + 1]
        prompt_centroid = bos_flux.astype(jnp.float32)
    state = (
        jnp.broadcast_to(prompt_centroid, (B, config.num_shells, config.surface_dim)) * radial_profile
    ).astype(dtype)
    state, _, _ = deliberate_cycles_jax(
        params,
        state,
        buffers,
        config=config,
        is_training=False,
        sensory_kv=delib_kv,
        return_energy=True,
        mesh=mesh,
        keys_pre_rotated=use_rope_gen,
        attn_mask=delib_valid,
    )

    plan = jnp.zeros((B, config.surface_dim), dtype=dtype)
    trace = jnp.zeros((B, config.vocab_size), dtype=dtype)
    aff_scale = params["motor.affine_scale"]
    has_tri_aff = all(k in params for k in ("motor.affine_think", "motor.affine_act", "motor.affine_answer"))
    aff_th = params["motor.affine_think"] if has_tri_aff else None
    aff_ac = params["motor.affine_act"] if has_tri_aff else None
    aff_an = params["motor.affine_answer"] if has_tri_aff else None
    aff_default = (aff_scale * aff_an)[None, :].astype(dtype) if has_tri_aff else aff_scale[None, :].astype(dtype)

    th_start = int(getattr(config, "think_token_id", None) or 29)
    th_end = int(getattr(config, "think_end_token_id", None) or 30)
    act_start = int(getattr(config, "tool_token_id", None) or getattr(config, "act_token_id", None) or 31)
    act_end = int(getattr(config, "tool_end_token_id", None) or getattr(config, "act_end_token_id", None) or 32)
    if full_prompt_deliberation:
        p_pos = jnp.arange(L, dtype=jnp.int32)[None, :]
        last_th_s = jnp.max(jnp.where(prompt_ids == th_start, p_pos, -1), axis=1)
        last_th_e = jnp.max(jnp.where(prompt_ids == th_end, p_pos, -1), axis=1)
        mode_th = last_th_s > last_th_e
        last_ac_s = jnp.max(jnp.where(prompt_ids == act_start, p_pos, -1), axis=1)
        last_ac_e = jnp.max(jnp.where(prompt_ids == act_end, p_pos, -1), axis=1)
        mode_ac = last_ac_s > last_ac_e
    else:
        bos_flat = prompt_ids[:, 0]
        mode_th = (bos_flat == th_start) & (bos_flat != th_end)
        mode_ac = (bos_flat == act_start) & (bos_flat != act_end)

    def _active_affine(m_th, m_ac):
        if not has_tri_aff:
            return aff_default
        head_mod = jnp.where(
            m_th[:, None],
            aff_th[None, :],
            jnp.where(m_ac[:, None], aff_ac[None, :], aff_an[None, :]),
        )
        return (aff_scale[None, :] * head_mod).astype(dtype)

    gen_key = key if key is not None else jax.random.PRNGKey(42)
    keep_base_state = bool(getattr(config, "use_sensory_core_coupling", False)) and (
        not bool(getattr(config, "use_per_token_efference", False))
    )
    pos_all = jnp.arange(total_len, dtype=jnp.int32)
    sens_pos_all = jnp.arange(sens_total_len, dtype=jnp.int32)

    # 4. Motor-state prefill warmup over pre-populated prompt KV & tail_flux (pretrain mode only)
    if (not full_prompt_deliberation) and L > 1:
        def _prefill_motor_step(carry, t):
            st, pl, m_th, m_ac = carry
            feed = jnp.where(
                t == 0,
                jnp.zeros((B, config.surface_dim), dtype=dtype),
                tail_flux[:, jnp.maximum(t - 1, 0), :].astype(dtype),
            )
            mask = valid_buf & (pos_all[None, None, None, :] <= (L_mem + 1 + t))
            q_pos = L_mem + 1 + t
            _, n_st, _, n_pl = emit_step(
                params,
                st,
                (k_buf, v_buf),
                pl,
                None,
                t,
                buffers,
                config=config,
                auditory_feedback=feed,
                repetition_penalty=1.0,
                attn_mask=mask,
                query_position=q_pos,
                affine_scale=_active_affine(m_th, m_ac),
                keys_pre_rotated=True,
                mesh=mesh,
            )
            nxt_p_tok = prompt_ids[:, t + 1]
            n_m_th = (m_th | (nxt_p_tok == th_start)) & (nxt_p_tok != th_end)
            n_m_ac = (m_ac | (nxt_p_tok == act_start)) & (nxt_p_tok != act_end)
            next_st = st if keep_base_state else n_st.astype(dtype)
            return (next_st, n_pl.astype(dtype), n_m_th, n_m_ac), None

        (state, plan, mode_th, mode_ac), _ = jax.lax.scan(
            _prefill_motor_step,
            (state, plan, mode_th, mode_ac),
            jnp.arange(L - 1, dtype=jnp.int32),
        )
        init_decode_thought = tail_flux[:, L - 2, :].astype(dtype)
    else:
        init_decode_thought = jnp.zeros((B, config.surface_dim), dtype=dtype)

    if max_new_tokens <= 0:
        return []

    # 5. Pre-allocated decode loop (ONLY max_new_tokens steps)
    init_eg_ctx_prefill = init_engram_context_jax(B, config=config, prompt_ids=prompt_ids)

    def _decode_step(carry, step_idx):
        st, tr, pl, th, kb, vb, valb, skb, svb, svalb, m_th, m_ac, eg_ctx = carry
        if full_prompt_deliberation:
            t = step_idx
            feed = jnp.where(t == 0, jnp.zeros_like(th), th)
            mask = valb & (pos_all[None, None, None, :] <= (L_mem + L + t))
            q_pos = L_mem + L + t
            kv_slot = jnp.minimum(L_mem + L + 1 + step_idx, total_len - 1)
            s_slot = jnp.minimum(step_idx, sens_total_len - 1)
            sens_pos = L_mem + L + 1 + step_idx
        else:
            t = (L - 1) + step_idx
            feed = jnp.where(t == 0, jnp.zeros_like(th), th)
            mask = valb & (pos_all[None, None, None, :] <= (L_mem + 1 + t))
            q_pos = L_mem + 1 + t
            kv_slot = jnp.minimum(L_mem + L + 1 + step_idx, total_len - 1)
            s_slot = jnp.minimum(L + step_idx, sens_total_len - 1)
            sens_pos = L_mem + L + 1 + step_idx
        logits, n_st, n_tr, n_pl = emit_step(
            params,
            st,
            (kb, vb),
            pl,
            tr,
            t,
            buffers,
            config=config,
            auditory_feedback=feed,
            repetition_penalty=repetition_penalty,
            attn_mask=mask,
            query_position=q_pos,
            affine_scale=_active_affine(m_th, m_ac),
            keys_pre_rotated=True,
            mesh=mesh,
        )
        if temperature is not None and temperature > 1e-4:
            step_key = jax.random.fold_in(gen_key, t)
            pred = lax.stop_gradient(
                jax.random.categorical(step_key, logits.astype(jnp.float32) / float(temperature), axis=-1)
            )
        else:
            pred = lax.stop_gradient(jnp.argmax(logits, axis=-1))

        n_valb = valb.at[:, :, :, kv_slot].set(True)
        n_svalb = svalb.at[:, :, :, s_slot].set(True)
        sens_mask = n_svalb & (sens_pos_all[None, None, None, :] <= s_slot)
        t_flux, (tk, tv), n_skb, n_svb = _encode_sensory_cached_step(
            params,
            pred[:, None],
            sens_pos,
            skb,
            svb,
            sens_mask,
            config=config,
            cache_slot=s_slot,
            engram_ctx_tokens=eg_ctx,
        )
        n_eg_ctx = roll_engram_context_jax(eg_ctx, pred)
        tk_rot = apply_rope(tk, kv_slot, theta=rope_theta_gen) if use_rope_gen else tk
        n_kb = lax.dynamic_update_slice(kb, tk_rot.astype(dtype), (0, 0, kv_slot, 0))
        n_vb = lax.dynamic_update_slice(vb, tv.astype(dtype), (0, 0, kv_slot, 0))
        n_m_th = (m_th | (pred == th_start)) & (pred != th_end)
        n_m_ac = (m_ac | (pred == act_start)) & (pred != act_end)
        next_st = st if keep_base_state else n_st.astype(dtype)
        return (
            next_st,
            n_tr,
            n_pl.astype(dtype),
            t_flux[:, 0, :].astype(dtype),
            n_kb,
            n_vb,
            n_valb,
            n_skb,
            n_svb,
            n_svalb,
            n_m_th,
            n_m_ac,
            n_eg_ctx,
        ), pred

    _, preds = jax.lax.scan(
        _decode_step,
        (
            state,
            trace,
            plan,
            init_decode_thought,
            k_buf,
            v_buf,
            valid_buf,
            sens_k_buf,
            sens_v_buf,
            sens_valid_buf,
            mode_th,
            mode_ac,
            init_eg_ctx_prefill,
        ),
        jnp.arange(max_new_tokens, dtype=jnp.int32),
    )
    return [int(preds[i, 0]) for i in range(max_new_tokens)]


def _extract_normalized_answer_text(text: str) -> str:
    """Extracts a normalized final answer for majority-vote / consensus early exit."""
    cleaned = str(text or "").strip()
    if not cleaned:
        return ""
    for stop_tok in ("<|im_end|>", "<|endoftext|>", "</s>"):
        if stop_tok in cleaned:
            cleaned = cleaned.split(stop_tok)[0].strip()
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>")[-1].strip()
    m_hash = re.search(r"####\s*([^\n]+)", cleaned)
    if m_hash:
        return re.sub(r"[\s,$]+", "", m_hash.group(1).strip()).lower()
    m_box = re.search(r"\\boxed\{([^}]+)\}", cleaned)
    if m_box:
        return re.sub(r"\s+", "", m_box.group(1).strip()).lower()
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    tail = lines[-1] if lines else cleaned
    tail = re.sub(r"^(?:final\s+answer|answer)\s*[:\-]\s*", "", tail, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", tail).strip().lower()


def _parse_skeleton_points(outline_text: str, max_sections: int = 6) -> List[str]:
    """Parses numbered or bulleted skeleton outline points into clean, deduplicated section headings."""
    cleaned = str(outline_text or "")
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>")[-1]
    points: List[str] = []
    seen = set()
    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = re.match(r"^(?:(?:\d+[.)]|[-*•])\s+)(.+)$", line)
        if m:
            pt = m.group(1).strip()
            key = pt.lower()
            if len(pt) >= 2 and key not in seen:
                seen.add(key)
                points.append(pt)
                if len(points) >= max_sections:
                    break
    return points


def _prefill_single_prompt_jax(
    params: Dict[str, jnp.ndarray],
    prompt_ids: jnp.ndarray,
    max_new_tokens: int,
    buffers: Tuple[jnp.ndarray, jnp.ndarray],
    config: ModelConfigV5,
    repetition_penalty: float = 1.15,
    mesh: Optional[Any] = None,
    memory_ids: Optional[jnp.ndarray] = None,
    memory_kv: Optional[Tuple[jnp.ndarray, jnp.ndarray]] = None,
    memory_valid_mask: Optional[jnp.ndarray] = None,
    memory_keys_pre_rotated: bool = False,
    kv_buckets: Optional[Tuple[int, ...]] = KV_CACHE_BUCKETS,
    pad_id: int = 0,
    full_prompt_deliberation: bool = False,
) -> Dict[str, Any]:
    """Runs prompt prefill ONCE at batch_size=1 so Best-of-N decode streams share prefix KV."""
    p_ids = jnp.asarray(prompt_ids, dtype=jnp.int32)
    if p_ids.ndim == 1:
        p_ids = p_ids[None, :]
    elif p_ids.shape[0] > 1:
        p_ids = p_ids[:1]

    B, L = p_ids.shape
    dtype = params["sensory.embedding.weight"].dtype
    num_heads = config.num_heads if config is not None else 8
    head_dim = config.surface_dim // num_heads
    num_sens_layers = max(1, int(getattr(config, "num_sensory_layers", 1)))
    use_rope_gen = bool(config is not None and config.use_rope)
    rope_theta_gen = config.rope_theta if config is not None else 500000.0

    mem_kv, mem_valid_mask, L_mem = _prepare_sensory_memory_prefix_jax(
        params=params,
        batch_size=B,
        config=config,
        pad_id=pad_id,
        memory_ids=memory_ids,
        memory_kv=memory_kv,
        memory_valid_mask=memory_valid_mask,
        mesh=mesh,
    )

    prompt_valid_2d = p_ids != pad_id
    prompt_valid = prompt_valid_2d[:, None, None, :]

    if full_prompt_deliberation:
        raw_sens_len = max(1, max_new_tokens + 8)
        raw_total_len = L_mem + L + 1 + max_new_tokens + 8
    else:
        raw_sens_len = L + max_new_tokens + 8
        raw_total_len = L_mem + L + 1 + max_new_tokens + 8
    sens_total_len = _select_static_bucket(raw_sens_len, kv_buckets)
    total_len = _select_static_bucket(raw_total_len, kv_buckets)

    sens_k_buf = jnp.zeros((num_sens_layers, B, num_heads, sens_total_len, head_dim), dtype=dtype)
    sens_v_buf = jnp.zeros((num_sens_layers, B, num_heads, sens_total_len, head_dim), dtype=dtype)
    sens_valid_buf = jnp.zeros((B, 1, 1, sens_total_len), dtype=bool)

    k_buf = jnp.zeros((B, num_heads, total_len, head_dim), dtype=dtype)
    v_buf = jnp.zeros((B, num_heads, total_len, head_dim), dtype=dtype)
    valid_buf = jnp.zeros((B, 1, 1, total_len), dtype=bool)
    if mem_kv is not None and L_mem > 0:
        mk_rot = (
            mem_kv[0]
            if (memory_keys_pre_rotated or not use_rope_gen)
            else apply_rope(mem_kv[0], jnp.arange(L_mem, dtype=jnp.int32), theta=rope_theta_gen)
        )
        k_buf = k_buf.at[:, :, :L_mem, :].set(mk_rot.astype(dtype))
        v_buf = v_buf.at[:, :, :L_mem, :].set(mem_kv[1].astype(dtype))
        valid_buf = valid_buf.at[:, :, :, :L_mem].set(mem_valid_mask)

    tail_flux = None
    if full_prompt_deliberation:
        prompt_flux, (prompt_k, prompt_v) = encode_sensory(
            params,
            p_ids,
            config=config,
            pos_offset=L_mem,
            attn_mask=prompt_valid,
            is_causal=False,
            mesh=mesh,
            return_layer_kv=False,
        )
        prompt_k_rot = (
            apply_rope(prompt_k, jnp.arange(L, dtype=jnp.int32) + L_mem, theta=rope_theta_gen)
            if use_rope_gen
            else prompt_k
        )
        k_buf = k_buf.at[:, :, L_mem : L_mem + L, :].set(prompt_k_rot.astype(dtype))
        v_buf = v_buf.at[:, :, L_mem : L_mem + L, :].set(prompt_v.astype(dtype))
        valid_buf = valid_buf.at[:, :, :, L_mem : L_mem + L].set(prompt_valid)
    else:
        bos_ids = p_ids[:, :1]
        bos_valid = prompt_valid[:, :, :, :1]
        bos_flux, (bos_k, bos_v) = encode_sensory(
            params,
            bos_ids,
            config=config,
            pos_offset=L_mem,
            attn_mask=bos_valid,
            is_causal=False,
            mesh=mesh,
            return_layer_kv=False,
        )
        bos_k_rot = (
            apply_rope(bos_k, jnp.arange(1, dtype=jnp.int32) + L_mem, theta=rope_theta_gen)
            if use_rope_gen
            else bos_k
        )
        k_buf = k_buf.at[:, :, L_mem : L_mem + 1, :].set(bos_k_rot.astype(dtype))
        v_buf = v_buf.at[:, :, L_mem : L_mem + 1, :].set(bos_v.astype(dtype))
        valid_buf = valid_buf.at[:, :, :, L_mem : L_mem + 1].set(bos_valid)
        if L > 1:
            tail_ids = p_ids[:, 1:]
            tail_valid = prompt_valid[:, :, :, 1:]
            tail_flux, (tail_k, tail_v), (sens_k_pre, sens_v_pre) = encode_sensory(
                params,
                tail_ids,
                config=config,
                pos_offset=L_mem + 2,
                attn_mask=tail_valid,
                is_causal=True,
                mesh=mesh,
                return_layer_kv=True,
                prefix_tokens=bos_ids,
            )
            sens_k_buf = sens_k_buf.at[:, :, :, 1:L, :].set(sens_k_pre.astype(dtype))
            sens_v_buf = sens_v_buf.at[:, :, :, 1:L, :].set(sens_v_pre.astype(dtype))
            sens_valid_buf = sens_valid_buf.at[:, :, :, 1:L].set(tail_valid)
            tail_k_rot = (
                apply_rope(tail_k, jnp.arange(L - 1, dtype=jnp.int32) + L_mem + 2, theta=rope_theta_gen)
                if use_rope_gen
                else tail_k
            )
            k_buf = k_buf.at[:, :, L_mem + 2 : L_mem + L + 1, :].set(tail_k_rot.astype(dtype))
            v_buf = v_buf.at[:, :, L_mem + 2 : L_mem + L + 1, :].set(tail_v.astype(dtype))
            valid_buf = valid_buf.at[:, :, :, L_mem + 2 : L_mem + L + 1].set(tail_valid)

    # Subconscious deliberation: full prompt when full_prompt_deliberation=True, BOS-only when False.
    radial_profile = _compute_radial_profile_jax(config.num_shells, config=config, dtype=jnp.float32)
    if full_prompt_deliberation:
        delib_kv = (k_buf[:, :, : L_mem + L, :], v_buf[:, :, : L_mem + L, :])
        delib_valid = valid_buf[:, :, :, : L_mem + L]
        mask_f = prompt_valid_2d.astype(jnp.float32)
        pos_idx_f = jnp.arange(L, dtype=jnp.float32)[None, :]
        last_valid_pos = jnp.max(jnp.where(mask_f > 0.0, pos_idx_f, 0.0), axis=1, keepdims=True)
        recency_w = jnp.exp(0.05 * (pos_idx_f - last_valid_pos)) * mask_f
        w_sum = jnp.maximum(jnp.sum(recency_w, axis=1, keepdims=True), 1.0)
        prompt_centroid = (
            jnp.sum(prompt_flux.astype(jnp.float32) * recency_w[:, :, None], axis=1, keepdims=True) / w_sum[:, :, None]
        )
    else:
        delib_kv = (k_buf[:, :, : L_mem + 1, :], v_buf[:, :, : L_mem + 1, :])
        delib_valid = valid_buf[:, :, :, : L_mem + 1]
        prompt_centroid = bos_flux.astype(jnp.float32)
    state = (
        jnp.broadcast_to(prompt_centroid, (B, config.num_shells, config.surface_dim)) * radial_profile
    ).astype(dtype)
    state, _, _ = deliberate_cycles_jax(
        params,
        state,
        buffers,
        config=config,
        is_training=False,
        sensory_kv=delib_kv,
        return_energy=True,
        mesh=mesh,
        keys_pre_rotated=use_rope_gen,
        attn_mask=delib_valid,
    )

    plan = jnp.zeros((B, config.surface_dim), dtype=dtype)
    trace = jnp.zeros((B, config.vocab_size), dtype=dtype)
    aff_scale = params["motor.affine_scale"]
    has_tri_aff = all(k in params for k in ("motor.affine_think", "motor.affine_act", "motor.affine_answer"))
    aff_th = params["motor.affine_think"] if has_tri_aff else None
    aff_ac = params["motor.affine_act"] if has_tri_aff else None
    aff_an = params["motor.affine_answer"] if has_tri_aff else None
    aff_default = (aff_scale * aff_an)[None, :].astype(dtype) if has_tri_aff else aff_scale[None, :].astype(dtype)

    th_start = int(getattr(config, "think_token_id", None) or 29)
    th_end = int(getattr(config, "think_end_token_id", None) or 30)
    act_start = int(getattr(config, "tool_token_id", None) or getattr(config, "act_token_id", None) or 31)
    act_end = int(getattr(config, "tool_end_token_id", None) or getattr(config, "act_end_token_id", None) or 32)
    if full_prompt_deliberation:
        p_pos = jnp.arange(L, dtype=jnp.int32)[None, :]
        last_th_s = jnp.max(jnp.where(p_ids == th_start, p_pos, -1), axis=1)
        last_th_e = jnp.max(jnp.where(p_ids == th_end, p_pos, -1), axis=1)
        mode_th = last_th_s > last_th_e
        last_ac_s = jnp.max(jnp.where(p_ids == act_start, p_pos, -1), axis=1)
        last_ac_e = jnp.max(jnp.where(p_ids == act_end, p_pos, -1), axis=1)
        mode_ac = last_ac_s > last_ac_e
    else:
        bos_flat = p_ids[:, 0]
        mode_th = (bos_flat == th_start) & (bos_flat != th_end)
        mode_ac = (bos_flat == act_start) & (bos_flat != act_end)

    def _active_affine(m_th, m_ac):
        if not has_tri_aff:
            return aff_default
        head_mod = jnp.where(
            m_th[:, None],
            aff_th[None, :],
            jnp.where(m_ac[:, None], aff_ac[None, :], aff_an[None, :]),
        )
        return (aff_scale[None, :] * head_mod).astype(dtype)

    keep_base_state = bool(getattr(config, "use_sensory_core_coupling", False)) and (
        not bool(getattr(config, "use_per_token_efference", False))
    )
    pos_all = jnp.arange(total_len, dtype=jnp.int32)

    if (not full_prompt_deliberation) and L > 1:
        def _prefill_motor_step(carry, t):
            st, pl, m_th, m_ac = carry
            feed = jnp.where(
                t == 0,
                jnp.zeros((B, config.surface_dim), dtype=dtype),
                tail_flux[:, jnp.maximum(t - 1, 0), :].astype(dtype),
            )
            mask = valid_buf & (pos_all[None, None, None, :] <= (L_mem + 1 + t))
            q_pos = L_mem + 1 + t
            _, n_st, _, n_pl = emit_step(
                params,
                st,
                (k_buf, v_buf),
                pl,
                None,
                t,
                buffers,
                config=config,
                auditory_feedback=feed,
                repetition_penalty=1.0,
                attn_mask=mask,
                query_position=q_pos,
                affine_scale=_active_affine(m_th, m_ac),
                keys_pre_rotated=True,
                mesh=mesh,
            )
            nxt_p_tok = p_ids[:, t + 1]
            n_m_th = (m_th | (nxt_p_tok == th_start)) & (nxt_p_tok != th_end)
            n_m_ac = (m_ac | (nxt_p_tok == act_start)) & (nxt_p_tok != act_end)
            next_st = st if keep_base_state else n_st.astype(dtype)
            return (next_st, n_pl.astype(dtype), n_m_th, n_m_ac), None

        (state, plan, mode_th, mode_ac), _ = jax.lax.scan(
            _prefill_motor_step,
            (state, plan, mode_th, mode_ac),
            jnp.arange(L - 1, dtype=jnp.int32),
        )
        init_thought = tail_flux[:, L - 2, :].astype(dtype)
    else:
        init_thought = jnp.zeros((B, config.surface_dim), dtype=dtype)

    return {
        "state": state,
        "trace": trace,
        "plan": plan,
        "thought": init_thought,
        "k_buf": k_buf,
        "v_buf": v_buf,
        "valid_buf": valid_buf,
        "sens_k_buf": sens_k_buf,
        "sens_v_buf": sens_v_buf,
        "sens_valid_buf": sens_valid_buf,
        "mode_th": mode_th,
        "mode_ac": mode_ac,
        "L": L,
        "L_mem": L_mem,
        "total_len": total_len,
        "sens_total_len": sens_total_len,
        "full_prompt_deliberation": bool(full_prompt_deliberation),
        "dtype": dtype,
        "use_rope": use_rope_gen,
        "rope_theta": rope_theta_gen,
        "keep_base_state": keep_base_state,
        "has_tri_aff": has_tri_aff,
        "aff_scale": aff_scale,
        "aff_th": aff_th,
        "aff_ac": aff_ac,
        "aff_an": aff_an,
        "aff_default": aff_default,
        "th_start": th_start,
        "th_end": th_end,
        "act_start": act_start,
        "act_end": act_end,
    }


def _broadcast_prefill_to_n(prefill: Dict[str, Any], n_samples: int) -> Tuple[Any, ...]:
    """Broadcasts a single B=1 prefilled KV & core state across N parallel decode streams."""
    N = max(1, int(n_samples))

    def _tile_b(x: jnp.ndarray, axis: int = 0) -> jnp.ndarray:
        if N == 1:
            return x
        reps = [1] * x.ndim
        reps[axis] = N
        return jnp.tile(x, tuple(reps))

    return (
        _tile_b(prefill["state"], 0),
        _tile_b(prefill["trace"], 0),
        _tile_b(prefill["plan"], 0),
        _tile_b(prefill["thought"], 0),
        _tile_b(prefill["k_buf"], 0),
        _tile_b(prefill["v_buf"], 0),
        _tile_b(prefill["valid_buf"], 0),
        _tile_b(prefill["sens_k_buf"], 1),
        _tile_b(prefill["sens_v_buf"], 1),
        _tile_b(prefill["sens_valid_buf"], 0),
        _tile_b(prefill["mode_th"], 0),
        _tile_b(prefill["mode_ac"], 0),
    )


def _sample_per_stream_with_logprob(
    logits: jnp.ndarray,
    temperature: float,
    rng_key: jax.Array,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Samples (or argmaxes) one token per stream independently and returns (tok, logp, probs)."""
    N = logits.shape[0]
    logits_f32 = logits.astype(jnp.float32)
    log_probs = jax.nn.log_softmax(logits_f32, axis=-1)
    if temperature is not None and temperature > 1e-4:
        scaled = logits_f32 / float(temperature)
        probs = jax.nn.softmax(scaled, axis=-1)
        keys = jax.random.split(rng_key, N)
        toks = lax.stop_gradient(jax.vmap(jax.random.categorical)(keys, scaled)).astype(jnp.int32)
    else:
        probs = jax.nn.softmax(logits_f32, axis=-1)
        toks = lax.stop_gradient(jnp.argmax(logits_f32, axis=-1)).astype(jnp.int32)
    tok_lp = jnp.take_along_axis(log_probs, toks[:, None], axis=-1).squeeze(-1)
    return toks, tok_lp, probs


def _propose_mtp_draft_jax(
    params: Dict[str, jnp.ndarray],
    h_0: jnp.ndarray,
    tok_0: jnp.ndarray,
    config: ModelConfigV5,
    temperature: float,
    rng_key: jax.Array,
    num_draft: int,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Proposes `num_draft` speculative tokens per stream using trained MTP SwiGLU heads."""
    dtype = h_0.dtype
    w_tok_emb = params["sensory.embedding.weight"]
    w_out = params.get("motor.head.weight", w_tok_emb)
    temp = jnp.clip(params["motor.temperature_scale"].astype(jnp.float32), 0.1, 5.0).astype(dtype)

    draft_toks: List[jnp.ndarray] = []
    draft_probs: List[jnp.ndarray] = []
    h_prev = h_0
    tok_prev = tok_0
    cur_key = rng_key

    for m in range(1, num_draft + 1):
        emb_prev = w_tok_emb[jnp.maximum(tok_prev, 0)].astype(dtype)
        h_in = jnp.concatenate([h_prev, emb_prev], axis=-1)
        gate_m = jax.nn.silu(jnp.matmul(h_in, params[f"motor.mtp.{m}.fc_gate.weight"].T))
        val_m = jnp.matmul(h_in, params[f"motor.mtp.{m}.fc_val.weight"].T)
        down_m = jnp.matmul(gate_m * val_m, params[f"motor.mtp.{m}.fc_down.weight"].T)
        h_m = rms_norm(h_prev + down_m, params[f"motor.mtp.{m}.norm.weight"]).astype(dtype)
        scale_m = params[f"motor.mtp.{m}.affine_scale"][None, :].astype(dtype)
        logits_m = jnp.matmul((h_m * scale_m) / temp, w_out.T)
        cur_key, sub_k = jax.random.split(cur_key)
        d_tok, _, d_prob = _sample_per_stream_with_logprob(logits_m, temperature, sub_k)
        draft_toks.append(d_tok)
        draft_probs.append(d_prob)
        h_prev = h_m
        tok_prev = d_tok

    return jnp.stack(draft_toks, axis=1), jnp.stack(draft_probs, axis=1)


def _speculative_accept_step(
    target_logits: jnp.ndarray,
    draft_tok: jnp.ndarray,
    draft_probs: jnp.ndarray,
    temperature: float,
    rng_key: jax.Array,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Exact Leviathan et al. speculative verification (greedy-exact when temperature <= 1e-4)."""
    N = target_logits.shape[0]
    t_f32 = target_logits.astype(jnp.float32)
    t_log_probs = jax.nn.log_softmax(t_f32, axis=-1)
    if temperature is None or temperature <= 1e-4:
        t_argmax = jnp.argmax(t_f32, axis=-1).astype(jnp.int32)
        accepted = (draft_tok == t_argmax)
        chosen = jnp.where(accepted, draft_tok, t_argmax)
        chosen_lp = jnp.take_along_axis(t_log_probs, chosen[:, None], axis=-1).squeeze(-1)
        return accepted, chosen, chosen_lp

    p = jax.nn.softmax(t_f32 / float(temperature), axis=-1)
    q = jnp.maximum(draft_probs.astype(jnp.float32), 1e-12)
    p_d = jnp.take_along_axis(p, draft_tok[:, None], axis=-1).squeeze(-1)
    q_d = jnp.take_along_axis(q, draft_tok[:, None], axis=-1).squeeze(-1)
    accept_prob = jnp.minimum(1.0, p_d / q_d)

    k_u, k_res = jax.random.split(rng_key)
    u = jax.random.uniform(k_u, shape=(N,), dtype=jnp.float32)
    accepted = u < accept_prob

    residual = jnp.maximum(p - q, 0.0)
    res_sum = jnp.sum(residual, axis=-1, keepdims=True)
    res_probs = jnp.where(res_sum > 1e-8, residual / jnp.maximum(res_sum, 1e-8), p)
    res_logits = jnp.log(jnp.maximum(res_probs, 1e-12))
    res_keys = jax.random.split(k_res, N)
    resampled = lax.stop_gradient(jax.vmap(jax.random.categorical)(res_keys, res_logits)).astype(jnp.int32)

    chosen = jnp.where(accepted, draft_tok, resampled)
    chosen_lp = jnp.take_along_axis(t_log_probs, chosen[:, None], axis=-1).squeeze(-1)
    return accepted, chosen, chosen_lp


def generate_best_of_n_speculative_jax(
    params: Dict[str, jnp.ndarray],
    prompt_ids: jnp.ndarray,
    max_new_tokens: int,
    buffers: Tuple[jnp.ndarray, jnp.ndarray],
    config: ModelConfigV5,
    n_samples: int = 4,
    temperature: float = 0.7,
    repetition_penalty: float = 1.15,
    key: Optional[jax.Array] = None,
    mesh: Optional[Any] = None,
    tokenizer: Optional[Any] = None,
    eos_id: int = 2,
    stop_token_ids: Optional[Sequence[int]] = None,
    pad_id: int = 0,
    use_speculative: bool = True,
    draft_k: int = 3,
    draft_params: Optional[Dict[str, jnp.ndarray]] = None,
    draft_buffers: Optional[Tuple[jnp.ndarray, jnp.ndarray]] = None,
    draft_config: Optional[ModelConfigV5] = None,
    chunk_size: int = 32,
    verifier_fn: Optional[Callable[[str, List[int]], Any]] = None,
    early_exit: bool = True,
    consensus_k: Optional[int] = None,
    answer_extractor_fn: Optional[Callable[[str], str]] = None,
    memory_ids: Optional[jnp.ndarray] = None,
    memory_kv: Optional[Tuple[jnp.ndarray, jnp.ndarray]] = None,
    memory_valid_mask: Optional[jnp.ndarray] = None,
    memory_keys_pre_rotated: bool = False,
    kv_buckets: Optional[Tuple[int, ...]] = KV_CACHE_BUCKETS,
    full_prompt_deliberation: bool = False,
) -> Dict[str, Any]:
    """
    Shared-Prefix Best-of-N + Speculative Decoding + Early-Exit ("First-Verified-Wins") in pure JAX.

    Works on ALL CerebroSpheroid V5 presets (v5_micro, v5_small, v5_compact, v5_base, v5_large):
      1. Prefill Once (B=1): computes prompt sensory KV, arcuate KV, and deliberation once
         (BOS-only for pretrain, full-prompt bidirectional for SFT), then broadcasts across N
         parallel decode streams with zero extra prefill compute.
      2. Speculative Decode (optional):
         - Uses native trained MTP heads (`num_mtp_heads > 1`) when present in `params`, OR
         - Uses an external fast draft model (e.g. `v5_micro` drafting for `v5_small`/`v5_base`), OR
         - Runs standard batched shared-prefix Best-of-N decode when `num_mtp_heads == 1` and no drafter.
      3. Chunked Early-Exit & Selection:
         - Evaluates completed candidates after each `chunk_size` window via `verifier_fn` (or
           `consensus_k` majority vote) and halts the batch immediately on first verified pass.
    """
    N = max(1, int(n_samples))
    max_new = max(0, int(max_new_tokens))
    if max_new == 0:
        return {
            "winner_ids": [],
            "winner_text": "",
            "winner_index": 0,
            "winner_score": 0.0,
            "all_token_ids": [[] for _ in range(N)],
            "all_texts": ["" for _ in range(N)],
            "all_scores": [0.0 for _ in range(N)],
            "all_mean_logprobs": [0.0 for _ in range(N)],
            "early_exited": False,
            "early_exit_reason": None,
            "speculative_mode": "none",
            "accepted_spec_tokens": 0,
            "drafted_spec_tokens": 0,
            "acceptance_rate": 0.0,
            "chunks_run": 0,
        }

    # 1. Shared-Prefix Prefill ONCE at B=1, then broadcast to N streams
    prefill = _prefill_single_prompt_jax(
        params=params,
        prompt_ids=prompt_ids,
        max_new_tokens=max_new,
        buffers=buffers,
        config=config,
        repetition_penalty=repetition_penalty,
        mesh=mesh,
        memory_ids=memory_ids,
        memory_kv=memory_kv,
        memory_valid_mask=memory_valid_mask,
        memory_keys_pre_rotated=memory_keys_pre_rotated,
        kv_buckets=kv_buckets,
        pad_id=pad_id,
        full_prompt_deliberation=full_prompt_deliberation,
    )
    L = prefill["L"]
    L_mem = prefill["L_mem"]
    total_len = prefill["total_len"]
    sens_total_len = prefill["sens_total_len"]
    is_full_delib = bool(prefill["full_prompt_deliberation"])
    dtype = prefill["dtype"]
    use_rope_gen = prefill["use_rope"]
    rope_theta_gen = prefill["rope_theta"]
    keep_base_state = prefill["keep_base_state"]
    has_tri_aff = prefill["has_tri_aff"]
    aff_scale = prefill["aff_scale"]
    aff_th = prefill["aff_th"]
    aff_ac = prefill["aff_ac"]
    aff_an = prefill["aff_an"]
    aff_default = prefill["aff_default"]
    th_start = prefill["th_start"]
    th_end = prefill["th_end"]
    act_start = prefill["act_start"]
    act_end = prefill["act_end"]

    state, trace, plan, thought, k_buf, v_buf, valid_buf, sens_k_buf, sens_v_buf, sens_valid_buf, mode_th, mode_ac = (
        _broadcast_prefill_to_n(prefill, N)
    )
    pos_all = jnp.arange(total_len, dtype=jnp.int32)
    sens_pos_all = jnp.arange(sens_total_len, dtype=jnp.int32)
    b_idx = jnp.arange(N, dtype=jnp.int32)

    def _active_affine(m_th, m_ac):
        if not has_tri_aff:
            return aff_default
        head_mod = jnp.where(
            m_th[:, None],
            aff_th[None, :],
            jnp.where(m_ac[:, None], aff_ac[None, :], aff_an[None, :]),
        )
        return (aff_scale[None, :] * head_mod).astype(dtype)

    # Detect speculative mode: External Drafter > Native MTP Heads > Standard Best-of-N
    avail_mtp = 0
    if use_speculative:
        cfg_mtp = max(1, int(getattr(config, "num_mtp_heads", 1)))
        for m in range(1, cfg_mtp):
            if f"motor.mtp.{m}.fc_gate.weight" in params:
                avail_mtp = m
            else:
                break

    use_ext_drafter = bool(use_speculative and draft_params is not None and draft_config is not None)
    use_mtp_spec = bool(use_speculative and (not use_ext_drafter) and avail_mtp >= 1)
    spec_mode = "external_drafter" if use_ext_drafter else ("mtp_heads" if use_mtp_spec else "none")
    eff_draft_k = max(1, int(draft_k)) if use_ext_drafter else avail_mtp

    draft_bundle = None
    if use_ext_drafter:
        d_bufs = draft_buffers
        if d_bufs is None:
            _, d_bufs = init_params_v5(jax.random.PRNGKey(0), draft_config)
        d_prefill = _prefill_single_prompt_jax(
            params=draft_params,
            prompt_ids=prompt_ids,
            max_new_tokens=max_new,
            buffers=d_bufs,
            config=draft_config,
            repetition_penalty=repetition_penalty,
            mesh=None,
            memory_ids=memory_ids,
            kv_buckets=kv_buckets,
            pad_id=pad_id,
            full_prompt_deliberation=full_prompt_deliberation,
        )
        d_state_tuple = _broadcast_prefill_to_n(d_prefill, N)
        draft_bundle = (d_prefill, d_bufs, d_state_tuple)

    def _step_coords(pos_vec, L_v, Lm_v, full_delib_flag: bool):
        if full_delib_flag:
            t_v = pos_vec
            mask_lim = Lm_v + L_v + t_v
            q_pos_v = Lm_v + L_v + t_v
        else:
            t_v = (L_v - 1) + pos_vec
            mask_lim = Lm_v + 1 + t_v
            q_pos_v = Lm_v + 1 + t_v
        return t_v, mask_lim, q_pos_v

    def _advance_kv_one_token(
        p_dict, cfg_obj, carry_tuple, tok_ids, stream_pos, L_val, Lm_val, tot_len, s_tot_len, dt, u_rope, r_theta, k_base, m_ref, full_delib_flag: bool = False
    ):
        st, tr, pl, _th, kb, vb, valb, skb, svb, svalb, m_th, m_ac = carry_tuple
        if full_delib_flag:
            kv_slot = jnp.minimum(Lm_val + L_val + 1 + stream_pos, tot_len - 1)
            s_slot = jnp.minimum(stream_pos, s_tot_len - 1)
            sens_pos = Lm_val + L_val + 1 + stream_pos
        else:
            kv_slot = jnp.minimum(Lm_val + L_val + 1 + stream_pos, tot_len - 1)
            s_slot = jnp.minimum(L_val + stream_pos, s_tot_len - 1)
            sens_pos = Lm_val + L_val + 1 + stream_pos
        n_valb = valb.at[b_idx, 0, 0, kv_slot].set(True)
        n_svalb = svalb.at[b_idx, 0, 0, s_slot].set(True)
        s_pos = jnp.arange(s_tot_len, dtype=jnp.int32)
        sens_mask = n_svalb & (s_pos[None, None, None, :] <= s_slot[:, None, None, None])
        t_flux, (tk, tv), n_skb, n_svb = _encode_sensory_cached_step(
            p_dict,
            tok_ids[:, None],
            sens_pos,
            skb,
            svb,
            sens_mask,
            config=cfg_obj,
            cache_slot=s_slot,
        )
        tk_rot = apply_rope(tk, kv_slot[:, None], theta=r_theta) if u_rope else tk
        n_kb = kb.at[b_idx, :, kv_slot, :].set(tk_rot[:, :, 0, :].astype(dt))
        n_vb = vb.at[b_idx, :, kv_slot, :].set(tv[:, :, 0, :].astype(dt))
        th_s = int(getattr(cfg_obj, "think_token_id", None) or 29)
        th_e = int(getattr(cfg_obj, "think_end_token_id", None) or 30)
        ac_s = int(getattr(cfg_obj, "tool_token_id", None) or getattr(cfg_obj, "act_token_id", None) or 31)
        ac_e = int(getattr(cfg_obj, "tool_end_token_id", None) or getattr(cfg_obj, "act_end_token_id", None) or 32)
        n_m_th = (m_th | (tok_ids == th_s)) & (tok_ids != th_e)
        n_m_ac = (m_ac | (tok_ids == ac_s)) & (tok_ids != ac_e)
        return (
            st, tr, pl, t_flux[:, 0, :].astype(dt),
            n_kb, n_vb, n_valb, n_skb, n_svb, n_svalb, n_m_th, n_m_ac,
        )

    def _single_emit_step(carry_tuple, stream_pos, step_rng):
        st, tr, pl, th, kb, vb, valb, skb, svb, svalb, m_th, m_ac = carry_tuple
        t, mask_lim, q_pos = _step_coords(stream_pos, L, L_mem, is_full_delib)
        feed = jnp.where((t == 0)[:, None], jnp.zeros_like(th), th)
        mask = valb & (pos_all[None, None, None, :] <= mask_lim[:, None, None, None])
        logits, n_st, n_tr, n_pl, h_0 = emit_step(
            params,
            st,
            (kb, vb),
            pl,
            tr,
            t,
            buffers,
            config=config,
            auditory_feedback=feed,
            repetition_penalty=repetition_penalty,
            attn_mask=mask,
            query_position=q_pos,
            affine_scale=_active_affine(m_th, m_ac),
            keys_pre_rotated=True,
            mesh=mesh,
            return_hidden=True,
        )
        tok, tok_lp, _ = _sample_per_stream_with_logprob(logits, temperature, step_rng)
        next_st = st if keep_base_state else n_st.astype(dtype)
        upd_carry = _advance_kv_one_token(
            params, config,
            (next_st, n_tr, n_pl.astype(dtype), th, kb, vb, valb, skb, svb, svalb, m_th, m_ac),
            tok, stream_pos, L, L_mem, total_len, sens_total_len, dtype, use_rope_gen, rope_theta_gen, keep_base_state, mesh,
            full_delib_flag=is_full_delib,
        )
        return upd_carry, tok, tok_lp, h_0, logits

    # JIT-compiled standard chunk decoder (used when spec_mode == "none")
    eff_chunk = max(1, min(int(chunk_size), max_new))

    def _run_std_chunk(carry_tuple, start_pos, chunk_rng, n_steps: int):
        def _body(c, i):
            cur_pos = start_pos + i
            s_key = jax.random.fold_in(chunk_rng, i)
            n_c, tok, tok_lp, _, _ = _single_emit_step(c, cur_pos, s_key)
            return n_c, (tok, tok_lp)

        return jax.lax.scan(_body, carry_tuple, jnp.arange(n_steps, dtype=jnp.int32))

    std_chunk_jits: Dict[int, Callable] = {}

    def _get_std_chunk_fn(n_steps: int) -> Callable:
        if n_steps not in std_chunk_jits:
            std_chunk_jits[n_steps] = jax.jit(lambda c, sp, rk: _run_std_chunk(c, sp, rk, n_steps))
        return std_chunk_jits[n_steps]

    # Host tracking per stream
    stream_tokens: List[List[int]] = [[] for _ in range(N)]
    stream_logprobs: List[List[float]] = [[] for _ in range(N)]
    finished: List[bool] = [False for _ in range(N)]
    verified_scores: List[Optional[float]] = [None for _ in range(N)]
    verified_passed: List[bool] = [False for _ in range(N)]
    stop_set = {int(eos_id)}
    if stop_token_ids:
        stop_set.update(int(x) for x in stop_token_ids)

    gen_key = key if key is not None else jax.random.PRNGKey(42)
    cur_carry = (
        state, trace, plan, thought,
        k_buf, v_buf, valid_buf,
        sens_k_buf, sens_v_buf, sens_valid_buf,
        mode_th, mode_ac,
    )
    stream_pos = jnp.zeros((N,), dtype=jnp.int32)
    draft_carry = draft_bundle[2] if draft_bundle is not None else None

    total_drafted = 0
    total_accepted = 0
    chunks_run = 0
    early_exited = False
    early_exit_reason: Optional[str] = None
    early_winner_idx: Optional[int] = None

    def _decode_stream_text(toks: List[int]) -> str:
        if tokenizer is None:
            return " ".join(str(t) for t in toks)
        try:
            return str(tokenizer.decode(toks, skip_special_tokens=False))
        except Exception:
            return str(tokenizer.decode(toks))

    def _evaluate_finished_streams() -> bool:
        nonlocal early_exited, early_exit_reason, early_winner_idx
        extractor = answer_extractor_fn or _extract_normalized_answer_text
        for idx_s in range(N):
            if not finished[idx_s] or verified_scores[idx_s] is not None:
                continue
            txt_s = _decode_stream_text(stream_tokens[idx_s])
            if verifier_fn is not None:
                vres = verifier_fn(txt_s, stream_tokens[idx_s])
                if isinstance(vres, tuple):
                    passed_s = bool(vres[0])
                    score_s = float(vres[1])
                elif isinstance(vres, bool):
                    passed_s = bool(vres)
                    score_s = 1.0 if passed_s else 0.0
                else:
                    score_s = float(vres)
                    passed_s = score_s > 0.0
                verified_passed[idx_s] = passed_s
                verified_scores[idx_s] = score_s
                if early_exit and passed_s:
                    early_exited = True
                    early_exit_reason = "first_verified_wins"
                    early_winner_idx = idx_s
                    return True

        if early_exit and consensus_k is not None and int(consensus_k) >= 2:
            ans_groups: Dict[str, List[int]] = {}
            for idx_s in range(N):
                if finished[idx_s] and stream_tokens[idx_s]:
                    ans_key = extractor(_decode_stream_text(stream_tokens[idx_s]))
                    if ans_key:
                        ans_groups.setdefault(ans_key, []).append(idx_s)
            for ans_key, idxs in ans_groups.items():
                if len(idxs) >= int(consensus_k):
                    best_i = max(
                        idxs,
                        key=lambda i: sum(stream_logprobs[i]) / max(1, len(stream_logprobs[i])),
                    )
                    early_exited = True
                    early_exit_reason = f"consensus_{len(idxs)}_of_{N}"
                    early_winner_idx = best_i
                    return True
        return False

    def _append_stream_token(idx_s: int, tok_int: int, lp_val: float) -> None:
        if finished[idx_s] or len(stream_tokens[idx_s]) >= max_new:
            return
        stream_tokens[idx_s].append(tok_int)
        stream_logprobs[idx_s].append(lp_val)
        if tok_int in stop_set or len(stream_tokens[idx_s]) >= max_new:
            finished[idx_s] = True

    def _mask_kv_to_pos(c_tuple, pos_vec, L_v, Lm_v, tot_l, s_tot_l, full_delib_flag: bool = False):
        st, tr, pl, th, kb, vb, valb, skb, svb, svalb, m_th, m_ac = c_tuple
        pa = jnp.arange(tot_l, dtype=jnp.int32)[None, None, None, :]
        spa = jnp.arange(s_tot_l, dtype=jnp.int32)[None, None, None, :]
        if full_delib_flag:
            kv_end = (Lm_v + L_v + pos_vec)[:, None, None, None]
            s_end = (pos_vec - 1)[:, None, None, None]
        else:
            kv_end = (Lm_v + L_v + pos_vec)[:, None, None, None]
            s_end = (L_v + pos_vec - 1)[:, None, None, None]
        n_valb = valb & (pa <= kv_end)
        n_svalb = svalb & (spa <= s_end)
        return (st, tr, pl, th, kb, vb, n_valb, skb, svb, n_svalb, m_th, m_ac)

    def _select_carry_per_stream(snapshots: List[Tuple[Any, ...]], take_idx: jnp.ndarray) -> Tuple[Any, ...]:
        """Selects each stream's exact state at its accepted speculative step index."""
        out_fields = []
        for field_i in range(len(snapshots[0])):
            # sens_k_buf / sens_v_buf have batch axis at dim 1 ([num_layers, N, H, L, Dh])
            if field_i in (7, 8):
                stacked = jnp.stack([s[field_i] for s in snapshots], axis=0)  # [M, Ls, N, H, T, Dh]
                # Gather along axis 0 per stream n at axis 2
                sel = jnp.swapaxes(stacked, 0, 2)  # [N, Ls, M, H, T, Dh]
                picked = sel[b_idx, :, take_idx]  # [N, Ls, H, T, Dh]
                out_fields.append(jnp.swapaxes(picked, 0, 1))  # [Ls, N, H, T, Dh]
            else:
                stacked = jnp.stack([s[field_i] for s in snapshots], axis=0)  # [M, N, ...]
                out_fields.append(stacked[take_idx, b_idx])
        return tuple(out_fields)

    if spec_mode == "none":
        # Fast JIT-compiled chunked Best-of-N decoding (zero extra prefill cost)
        produced = 0
        while produced < max_new and not all(finished):
            step_chunk = min(eff_chunk, max_new - produced)
            gen_key, ck = jax.random.split(gen_key)
            chunk_fn = _get_std_chunk_fn(step_chunk)
            cur_carry, (tok_mat, lp_mat) = chunk_fn(cur_carry, stream_pos, ck)
            tok_np = jax.device_get(tok_mat)  # [step_chunk, N]
            lp_np = jax.device_get(lp_mat)    # [step_chunk, N]
            for s_i in range(step_chunk):
                for n_i in range(N):
                    _append_stream_token(n_i, int(tok_np[s_i, n_i]), float(lp_np[s_i, n_i]))
            stream_pos = stream_pos + step_chunk
            produced += step_chunk
            chunks_run += 1
            if _evaluate_finished_streams():
                break
    else:
        # Batched Speculative Decoding (Native MTP heads OR External Draft Model) with exact rollback
        tokens_since_check = 0
        while not all(finished) and min(len(t) for t in stream_tokens) < max_new:
            gen_key, step_k = jax.random.split(gen_key)
            if spec_mode == "mtp_heads":
                # 1. Primary target token + hidden state h_0
                c_after_0, tok_0, lp_0, h_0, _ = _single_emit_step(cur_carry, stream_pos, step_k)
                gen_key, d_key = jax.random.split(gen_key)
                # 2. Propose K lightweight MTP draft tokens
                d_toks, d_probs = _propose_mtp_draft_jax(
                    params, h_0, tok_0, config, temperature, d_key, eff_draft_k
                )
                # 3. Verify all K draft tokens across all N streams
                snapshots: List[Tuple[Any, ...]] = [c_after_0]
                ver_toks: List[jnp.ndarray] = [tok_0]
                ver_lps: List[jnp.ndarray] = [lp_0]
                all_acc = jnp.ones((N,), dtype=jnp.bool_)
                acc_count = jnp.ones((N,), dtype=jnp.int32)  # tok_0 always accepted
                walk_carry = c_after_0
                for j in range(eff_draft_k):
                    pos_j = stream_pos + (j + 1)
                    st_j, tr_j, pl_j, th_j, kb_j, vb_j, valb_j, skb_j, svb_j, svalb_j, m_th_j, m_ac_j = walk_carry
                    t_j, mask_lim_j, q_pos_j = _step_coords(pos_j, L, L_mem, is_full_delib)
                    feed_j = jnp.where((t_j == 0)[:, None], jnp.zeros_like(th_j), th_j)
                    mask_j = valb_j & (pos_all[None, None, None, :] <= mask_lim_j[:, None, None, None])
                    t_logits_j, n_st_j, n_tr_j, n_pl_j = emit_step(
                        params,
                        st_j,
                        (kb_j, vb_j),
                        pl_j,
                        tr_j,
                        t_j,
                        buffers,
                        config=config,
                        auditory_feedback=feed_j,
                        repetition_penalty=repetition_penalty,
                        attn_mask=mask_j,
                        query_position=q_pos_j,
                        affine_scale=_active_affine(m_th_j, m_ac_j),
                        keys_pre_rotated=True,
                        mesh=mesh,
                    )
                    gen_key, v_key = jax.random.split(gen_key)
                    acc_j, chosen_j, chosen_lp_j = _speculative_accept_step(
                        t_logits_j, d_toks[:, j], d_probs[:, j, :], temperature, v_key
                    )
                    emit_active = all_acc
                    acc_count = acc_count + emit_active.astype(jnp.int32)
                    all_acc = all_acc & acc_j
                    ver_toks.append(chosen_j)
                    ver_lps.append(chosen_lp_j)
                    next_st_j = st_j if keep_base_state else n_st_j.astype(dtype)
                    walk_carry = _advance_kv_one_token(
                        params, config,
                        (next_st_j, n_tr_j, n_pl_j.astype(dtype), th_j, kb_j, vb_j, valb_j, skb_j, svb_j, svalb_j, m_th_j, m_ac_j),
                        chosen_j, pos_j, L, L_mem, total_len, sens_total_len, dtype, use_rope_gen, rope_theta_gen, keep_base_state, mesh,
                        full_delib_flag=is_full_delib,
                    )
                    snapshots.append(walk_carry)

                take_idx = jnp.clip(acc_count - 1, 0, len(snapshots) - 1)
                cur_carry = _select_carry_per_stream(snapshots, take_idx)
                stream_pos = stream_pos + acc_count
                cur_carry = _mask_kv_to_pos(cur_carry, stream_pos, L, L_mem, total_len, sens_total_len, full_delib_flag=is_full_delib)

                vt_np = jax.device_get(jnp.stack(ver_toks, axis=1))   # [N, 1 + K]
                vl_np = jax.device_get(jnp.stack(ver_lps, axis=1))    # [N, 1 + K]
                ac_np = jax.device_get(acc_count)                     # [N]
                active_streams = sum(1 for f in finished if not f)
                total_drafted += active_streams * eff_draft_k
                for n_i in range(N):
                    if not finished[n_i]:
                        n_acc = int(ac_np[n_i])
                        total_accepted += max(0, n_acc - 1)
                        for j in range(n_acc):
                            _append_stream_token(n_i, int(vt_np[n_i, j]), float(vl_np[n_i, j]))
                tokens_since_check += max(1, int(ac_np.max()))
            else:
                # External fast draft model (e.g. v5_micro drafting for v5_small/v5_base)
                assert draft_bundle is not None and draft_carry is not None and draft_config is not None and draft_params is not None
                d_prefill, d_bufs, _ = draft_bundle
                d_L = d_prefill["L"]
                d_Lm = d_prefill["L_mem"]
                d_tot = d_prefill["total_len"]
                d_stot = d_prefill["sens_total_len"]
                d_dt = d_prefill["dtype"]
                d_full_delib = bool(d_prefill["full_prompt_deliberation"])
                d_pos_all = jnp.arange(d_tot, dtype=jnp.int32)
                d_keep_base = d_prefill["keep_base_state"]
                d_has_tri = d_prefill["has_tri_aff"]
                d_aff_scale = d_prefill["aff_scale"]
                d_aff_th = d_prefill["aff_th"]
                d_aff_ac = d_prefill["aff_ac"]
                d_aff_an = d_prefill["aff_an"]
                d_aff_def = d_prefill["aff_default"]

                def _draft_active_affine(dm_th_v, dm_ac_v):
                    if not d_has_tri:
                        return d_aff_def
                    d_mod = jnp.where(
                        dm_th_v[:, None],
                        d_aff_th[None, :],
                        jnp.where(dm_ac_v[:, None], d_aff_ac[None, :], d_aff_an[None, :]),
                    )
                    return (d_aff_scale[None, :] * d_mod).astype(d_dt)

                def _draft_emit_and_advance(d_c_tuple, dp_vec, forced_tok):
                    dst_v, dtr_v, dpl_v, dth_v, dkb_v, dvb_v, dvalb_v, dskb_v, dsvb_v, dsvalb_v, dm_th_v, dm_ac_v = d_c_tuple
                    dt_v, dmask_lim_v, dq_pos_v = _step_coords(dp_vec, d_L, d_Lm, d_full_delib)
                    dfeed_v = jnp.where((dt_v == 0)[:, None], jnp.zeros_like(dth_v), dth_v)
                    dmask_v = dvalb_v & (d_pos_all[None, None, None, :] <= dmask_lim_v[:, None, None, None])
                    d_lg_v, dn_st_v, dn_tr_v, dn_pl_v = emit_step(
                        draft_params, dst_v, (dkb_v, dvb_v), dpl_v, dtr_v, dt_v, d_bufs,
                        config=draft_config, auditory_feedback=dfeed_v, repetition_penalty=repetition_penalty,
                        attn_mask=dmask_v, query_position=dq_pos_v, affine_scale=_draft_active_affine(dm_th_v, dm_ac_v),
                        keys_pre_rotated=True, mesh=None,
                    )
                    dn_st_eff_v = dst_v if d_keep_base else dn_st_v.astype(d_dt)
                    nxt_d_tuple = _advance_kv_one_token(
                        draft_params, draft_config,
                        (dn_st_eff_v, dn_tr_v, dn_pl_v.astype(d_dt), dth_v, dkb_v, dvb_v, dvalb_v, dskb_v, dsvb_v, dsvalb_v, dm_th_v, dm_ac_v),
                        forced_tok, dp_vec, d_L, d_Lm, d_tot, d_stot, d_dt, d_prefill["use_rope"], d_prefill["rope_theta"], d_keep_base, None,
                        full_delib_flag=d_full_delib,
                    )
                    return d_lg_v, nxt_d_tuple

                # 1. Draft K tokens with fast draft model
                d_tok_list: List[jnp.ndarray] = []
                d_prob_list: List[jnp.ndarray] = []
                d_step0_post_state = None
                d_walk = draft_carry
                for j in range(eff_draft_k):
                    dp_j = stream_pos + j
                    dst, dtr, dpl, dth, dkb, dvb, dvalb, dskb, dsvb, dsvalb, dm_th, dm_ac = d_walk
                    dt_j, dmask_lim_j, dq_pos_j = _step_coords(dp_j, d_L, d_Lm, d_full_delib)
                    dfeed = jnp.where((dt_j == 0)[:, None], jnp.zeros_like(dth), dth)
                    dmask = dvalb & (d_pos_all[None, None, None, :] <= dmask_lim_j[:, None, None, None])
                    d_logits, dn_st, dn_tr, dn_pl = emit_step(
                        draft_params, dst, (dkb, dvb), dpl, dtr, dt_j, d_bufs,
                        config=draft_config, auditory_feedback=dfeed, repetition_penalty=repetition_penalty,
                        attn_mask=dmask, query_position=dq_pos_j, affine_scale=_draft_active_affine(dm_th, dm_ac),
                        keys_pre_rotated=True, mesh=None,
                    )
                    gen_key, dk_j = jax.random.split(gen_key)
                    dtok_j, _, dprob_j = _sample_per_stream_with_logprob(d_logits, temperature, dk_j)
                    d_tok_list.append(dtok_j)
                    d_prob_list.append(dprob_j)
                    dn_st_eff = dst if d_keep_base else dn_st.astype(d_dt)
                    if j == 0:
                        d_step0_post_state = (dn_st_eff, dn_tr, dn_pl.astype(d_dt))
                    d_walk = _advance_kv_one_token(
                        draft_params, draft_config,
                        (dn_st_eff, dn_tr, dn_pl.astype(d_dt), dth, dkb, dvb, dvalb, dskb, dsvb, dsvalb, dm_th, dm_ac),
                        dtok_j, dp_j, d_L, d_Lm, d_tot, d_stot, d_dt, d_prefill["use_rope"], d_prefill["rope_theta"], d_keep_base, None,
                        full_delib_flag=d_full_delib,
                    )

                # 2. Target model verifies K proposed tokens (+ 1 bonus token if all K accepted)
                t_snapshots: List[Tuple[Any, ...]] = []
                d_snapshots: List[Tuple[Any, ...]] = []
                ver_toks = []
                ver_lps = []
                all_acc = jnp.ones((N,), dtype=jnp.bool_)
                acc_count = jnp.zeros((N,), dtype=jnp.int32)
                t_walk = cur_carry
                d_sync_walk = draft_carry
                for j in range(eff_draft_k):
                    pos_j = stream_pos + j
                    st_j, tr_j, pl_j, th_j, kb_j, vb_j, valb_j, skb_j, svb_j, svalb_j, m_th_j, m_ac_j = t_walk
                    t_j, mask_lim_j, q_pos_j = _step_coords(pos_j, L, L_mem, is_full_delib)
                    feed_j = jnp.where((t_j == 0)[:, None], jnp.zeros_like(th_j), th_j)
                    mask_j = valb_j & (pos_all[None, None, None, :] <= mask_lim_j[:, None, None, None])
                    t_logits_j, n_st_j, n_tr_j, n_pl_j = emit_step(
                        params, st_j, (kb_j, vb_j), pl_j, tr_j, t_j, buffers,
                        config=config, auditory_feedback=feed_j, repetition_penalty=repetition_penalty,
                        attn_mask=mask_j, query_position=q_pos_j, affine_scale=_active_affine(m_th_j, m_ac_j),
                        keys_pre_rotated=True, mesh=mesh,
                    )
                    gen_key, vk_j = jax.random.split(gen_key)
                    acc_j, chosen_j, chosen_lp_j = _speculative_accept_step(
                        t_logits_j, d_tok_list[j], d_prob_list[j], temperature, vk_j
                    )
                    acc_count = acc_count + all_acc.astype(jnp.int32)
                    all_acc = all_acc & acc_j
                    ver_toks.append(chosen_j)
                    ver_lps.append(chosen_lp_j)
                    next_st_j = st_j if keep_base_state else n_st_j.astype(dtype)
                    t_walk = _advance_kv_one_token(
                        params, config,
                        (next_st_j, n_tr_j, n_pl_j.astype(dtype), th_j, kb_j, vb_j, valb_j, skb_j, svb_j, svalb_j, m_th_j, m_ac_j),
                        chosen_j, pos_j, L, L_mem, total_len, sens_total_len, dtype, use_rope_gen, rope_theta_gen, keep_base_state, mesh,
                        full_delib_flag=is_full_delib,
                    )
                    t_snapshots.append(t_walk)
                    if j == 0 and d_step0_post_state is not None:
                        _, _, _, dth0, dkb0, dvb0, dvalb0, dskb0, dsvb0, dsvalb0, dm_th0, dm_ac0 = d_sync_walk
                        d_sync_walk = _advance_kv_one_token(
                            draft_params, draft_config,
                            (d_step0_post_state[0], d_step0_post_state[1], d_step0_post_state[2], dth0, dkb0, dvb0, dvalb0, dskb0, dsvb0, dsvalb0, dm_th0, dm_ac0),
                            chosen_j, pos_j, d_L, d_Lm, d_tot, d_stot, d_dt, d_prefill["use_rope"], d_prefill["rope_theta"], d_keep_base, None,
                            full_delib_flag=d_full_delib,
                        )
                    else:
                        _, d_sync_walk = _draft_emit_and_advance(d_sync_walk, pos_j, chosen_j)
                    d_snapshots.append(d_sync_walk)

                # Bonus token when all K draft tokens were accepted
                gen_key, bk = jax.random.split(gen_key)
                t_bonus_carry, bonus_tok, bonus_lp, _, _ = _single_emit_step(t_walk, stream_pos + eff_draft_k, bk)
                _, d_bonus_carry = _draft_emit_and_advance(d_sync_walk, stream_pos + eff_draft_k, bonus_tok)
                t_snapshots.append(t_bonus_carry)
                d_snapshots.append(d_bonus_carry)
                ver_toks.append(bonus_tok)
                ver_lps.append(bonus_lp)
                acc_count = acc_count + all_acc.astype(jnp.int32)

                take_idx = jnp.clip(acc_count - 1, 0, len(t_snapshots) - 1)
                cur_carry = _select_carry_per_stream(t_snapshots, take_idx)
                draft_carry = _select_carry_per_stream(d_snapshots, take_idx)
                stream_pos = stream_pos + acc_count
                cur_carry = _mask_kv_to_pos(cur_carry, stream_pos, L, L_mem, total_len, sens_total_len, full_delib_flag=is_full_delib)
                draft_carry = _mask_kv_to_pos(draft_carry, stream_pos, d_L, d_Lm, d_tot, d_stot, full_delib_flag=d_full_delib)

                vt_np = jax.device_get(jnp.stack(ver_toks, axis=1))
                vl_np = jax.device_get(jnp.stack(ver_lps, axis=1))
                ac_np = jax.device_get(acc_count)
                active_streams = sum(1 for f in finished if not f)
                total_drafted += active_streams * eff_draft_k
                for n_i in range(N):
                    if not finished[n_i]:
                        n_acc = int(ac_np[n_i])
                        total_accepted += max(0, n_acc - 1)
                        for j in range(n_acc):
                            _append_stream_token(n_i, int(vt_np[n_i, j]), float(vl_np[n_i, j]))
                tokens_since_check += max(1, int(ac_np.max()))

            if tokens_since_check >= eff_chunk or all(finished):
                chunks_run += 1
                tokens_since_check = 0
                if _evaluate_finished_streams():
                    break

    # Final scoring & winner selection
    all_texts = [_decode_stream_text(toks) for toks in stream_tokens]
    all_mean_lps = [
        (sum(lps) / float(max(1, len(lps)))) if lps else -1e9
        for lps in stream_logprobs
    ]

    if verifier_fn is not None:
        for idx_s in range(N):
            if verified_scores[idx_s] is None:
                vres = verifier_fn(all_texts[idx_s], stream_tokens[idx_s])
                if isinstance(vres, tuple):
                    verified_passed[idx_s] = bool(vres[0])
                    verified_scores[idx_s] = float(vres[1])
                elif isinstance(vres, bool):
                    verified_passed[idx_s] = bool(vres)
                    verified_scores[idx_s] = 1.0 if vres else 0.0
                else:
                    verified_scores[idx_s] = float(vres)
                    verified_passed[idx_s] = verified_scores[idx_s] > 0.0
        all_scores = [float(s if s is not None else -1e9) for s in verified_scores]
        if early_winner_idx is not None:
            winner_idx = early_winner_idx
        else:
            winner_idx = max(
                range(N),
                key=lambda i: (1 if verified_passed[i] else 0, all_scores[i], all_mean_lps[i]),
            )
    else:
        all_scores = list(all_mean_lps)
        if early_winner_idx is not None:
            winner_idx = early_winner_idx
        elif N >= 3:
            extractor = answer_extractor_fn or _extract_normalized_answer_text
            extracted = [extractor(t) for t in all_texts]
            non_empty = [a for a in extracted if a]
            counts = Counter(non_empty)
            if counts:
                top_ans, top_cnt = counts.most_common(1)[0]
                if top_cnt >= 2:
                    group_idxs = [i for i, a in enumerate(extracted) if a == top_ans]
                    winner_idx = max(group_idxs, key=lambda i: all_mean_lps[i])
                else:
                    winner_idx = max(range(N), key=lambda i: all_mean_lps[i])
            else:
                winner_idx = max(range(N), key=lambda i: all_mean_lps[i])
        else:
            winner_idx = max(range(N), key=lambda i: all_mean_lps[i])

    acc_rate = float(total_accepted) / float(max(1, total_drafted)) if total_drafted > 0 else 0.0
    return {
        "winner_ids": stream_tokens[winner_idx],
        "winner_text": all_texts[winner_idx],
        "winner_index": int(winner_idx),
        "winner_score": float(all_scores[winner_idx]),
        "all_token_ids": stream_tokens,
        "all_texts": all_texts,
        "all_scores": all_scores,
        "all_mean_logprobs": all_mean_lps,
        "early_exited": bool(early_exited),
        "early_exit_reason": early_exit_reason,
        "speculative_mode": spec_mode,
        "accepted_spec_tokens": int(total_accepted),
        "drafted_spec_tokens": int(total_drafted),
        "acceptance_rate": acc_rate,
        "chunks_run": int(chunks_run),
    }


def generate_skeleton_of_thought_jax(
    params: Dict[str, jnp.ndarray],
    prompt: str,
    tokenizer: Any,
    buffers: Tuple[jnp.ndarray, jnp.ndarray],
    config: ModelConfigV5,
    max_outline_tokens: int = 96,
    max_section_tokens: int = 128,
    max_sections: int = 6,
    variants_per_section: int = 1,
    temperature: float = 0.6,
    repetition_penalty: float = 1.15,
    key: Optional[jax.Array] = None,
    mesh: Optional[Any] = None,
    use_speculative: bool = True,
    draft_params: Optional[Dict[str, jnp.ndarray]] = None,
    draft_buffers: Optional[Tuple[jnp.ndarray, jnp.ndarray]] = None,
    draft_config: Optional[ModelConfigV5] = None,
    section_verifier_fn: Optional[Callable[[str, str], float]] = None,
) -> Dict[str, Any]:
    """
    Skeleton-of-Thought + Mini-Batched Parallel Expansion in pure JAX.
      1. Generates a concise numbered skeleton outline (using speculative decoding when available).
      2. Expands all M sections (x variants_per_section) in a SINGLE parallel batched JAX pass.
      3. Picks the highest-scoring variant per section and stitches the final response.
    """
    pad_id = getattr(tokenizer, "pad_token_id", 0) or 0
    eos_id = getattr(tokenizer, "eos_token_id", 2) or 2
    bos_id = getattr(tokenizer, "bos_token_id", None)
    rng = key if key is not None else jax.random.PRNGKey(42)

    def _enc(text: str) -> List[int]:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            return [int(bos_id) if bos_id is not None else 1]
        if bos_id is not None and ids[0] != int(bos_id):
            return [int(bos_id)] + ids
        return ids

    # 1. Fast outline generation
    outline_prompt = (
        f"<|im_start|>user\n{prompt.strip()}\n"
        f"Provide only a concise numbered outline of 3 to {max_sections} key points.<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    rng, k_out = jax.random.split(rng)
    outline_res = generate_best_of_n_speculative_jax(
        params=params,
        prompt_ids=jnp.asarray([_enc(outline_prompt)], dtype=jnp.int32),
        max_new_tokens=max_outline_tokens,
        buffers=buffers,
        config=config,
        n_samples=1,
        temperature=min(0.4, float(temperature)),
        repetition_penalty=repetition_penalty,
        key=k_out,
        mesh=mesh,
        tokenizer=tokenizer,
        eos_id=eos_id,
        pad_id=pad_id,
        use_speculative=use_speculative,
        draft_params=draft_params,
        draft_buffers=draft_buffers,
        draft_config=draft_config,
    )
    outline_text = outline_res["winner_text"].split("<|im_end|>")[0].strip()
    points = _parse_skeleton_points(outline_text, max_sections=max_sections)

    if len(points) < 2:
        # Fallback cleanly to Best-of-N speculative generation when prompt isn't multi-section
        rng, k_fb = jax.random.split(rng)
        direct_prompt = f"<|im_start|>user\n{prompt.strip()}<|im_end|>\n<|im_start|>assistant\n"
        fb_res = generate_best_of_n_speculative_jax(
            params=params,
            prompt_ids=jnp.asarray([_enc(direct_prompt)], dtype=jnp.int32),
            max_new_tokens=max_section_tokens * 2,
            buffers=buffers,
            config=config,
            n_samples=max(1, int(variants_per_section)),
            temperature=temperature,
            repetition_penalty=repetition_penalty,
            key=k_fb,
            mesh=mesh,
            tokenizer=tokenizer,
            eos_id=eos_id,
            pad_id=pad_id,
            use_speculative=use_speculative,
            draft_params=draft_params,
            draft_buffers=draft_buffers,
            draft_config=draft_config,
        )
        return {
            "text": fb_res["winner_text"].split("<|im_end|>")[0].strip(),
            "outline": points,
            "sections": [],
            "used_skeleton": False,
            "speculative_mode": fb_res["speculative_mode"],
        }

    # 2. Build ONE parallel batch of M * variants_per_section section expansion prompts
    V = max(1, int(variants_per_section))
    sec_prompts_ids: List[List[int]] = []
    sec_owners: List[int] = []
    for s_idx, pt in enumerate(points):
        sp = (
            f"<|im_start|>user\nTopic: {prompt.strip()}\n"
            f"Write a clear, concise explanation for this section only: {pt}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        sp_ids = _enc(sp)
        for _ in range(V):
            sec_prompts_ids.append(sp_ids)
            sec_owners.append(s_idx)

    B_sec = len(sec_prompts_ids)
    max_p_len = max(len(x) for x in sec_prompts_ids)
    p_bucket = _select_static_bucket(max_p_len, KV_CACHE_BUCKETS)
    batch_p = jnp.full((B_sec, p_bucket), pad_id, dtype=jnp.int32)
    for i, seq_i in enumerate(sec_prompts_ids):
        batch_p = batch_p.at[i, : len(seq_i)].set(jnp.asarray(seq_i, dtype=jnp.int32))

    # Batched parallel expansion across all M * V sequences simultaneously
    gen_fn = build_fast_generate_fn(
        config=config,
        buffers=buffers,
        mesh=mesh,
        max_new_tokens=max_section_tokens,
        pad_id=pad_id,
        repetition_penalty=repetition_penalty,
    )
    rng, k_exp = jax.random.split(rng)
    sec_out_ids = jax.device_get(
        gen_fn(params, batch_p, temperature=float(temperature), key=k_exp, gen_tokens=max_section_tokens)
    )

    # 3. Pick best variant per section and concatenate
    expanded_sections: List[Dict[str, Any]] = []
    for s_idx, pt in enumerate(points):
        cand_texts: List[str] = []
        for i, owner in enumerate(sec_owners):
            if owner != s_idx:
                continue
            toks_i = [int(t) for t in sec_out_ids[i].tolist()]
            if eos_id in toks_i:
                toks_i = toks_i[: toks_i.index(eos_id)]
            txt_i = tokenizer.decode(toks_i, skip_special_tokens=False).split("<|im_end|>")[0].strip()
            if "</think>" in txt_i:
                txt_i = txt_i.split("</think>")[-1].strip()
            cand_texts.append(txt_i)
        if section_verifier_fn is not None:
            best_txt = max(cand_texts, key=lambda t: float(section_verifier_fn(pt, t)))
        else:
            best_txt = max(cand_texts, key=lambda t: (len(t.split()) >= 4, -abs(len(t) - 240)))
        expanded_sections.append({"heading": pt, "body": best_txt, "variants": cand_texts})

    stitched = "\n\n".join(f"**{i + 1}. {sec['heading']}**\n{sec['body']}" for i, sec in enumerate(expanded_sections))
    return {
        "text": stitched,
        "outline": points,
        "sections": expanded_sections,
        "used_skeleton": True,
        "speculative_mode": outline_res["speculative_mode"],
    }


def build_fast_generate_fn(
    config: ModelConfigV5,
    buffers: Tuple[jnp.ndarray, jnp.ndarray],
    mesh: Optional[Any] = None,
    max_new_tokens: int = 128,
    pad_id: int = 0,
    repetition_penalty: float = 1.15,
    prompt_buckets: Tuple[int, ...] = KV_CACHE_BUCKETS,
    memory_buckets: Tuple[int, ...] = MEMORY_KV_BUCKETS,
    full_prompt_deliberation: bool = False,
) -> Callable:
    """
    Builds a pre-JIT-compiled, bucketed autoregressive generator supporting both single-TPU
    and multi-TPU Tensor-Parallel (`mesh`) inference, static-bucketed `memory_ids`,
    pre-packed/pre-rotated `memory_kv` prefixes, and both pretrain (`full_prompt_deliberation=False`)
    and SFT full-prompt bidirectional deliberation (`full_prompt_deliberation=True`).
    """
    compiled_by_bucket: Dict[Tuple[str, int, int, int, bool], Callable] = {}
    replicated_buffers = shard_buffers(buffers, mesh) if mesh is not None else buffers

    def _get_compiled(
        mode: str,
        mem_bucket_len: int,
        pf_bucket_len: int,
        gen_len: int,
        sample_params: Dict[str, jnp.ndarray],
        is_full_delib: bool,
        per_row_pf: bool = False,
    ) -> Callable:
        ckey = (mode, mem_bucket_len, pf_bucket_len, gen_len, is_full_delib or per_row_pf)
        if ckey in compiled_by_bucket:
            return compiled_by_bucket[ckey]

        total_steps = gen_len if is_full_delib else (pf_bucket_len + gen_len)
        use_pf_args = (not is_full_delib) and (pf_bucket_len > 0)

        if mode == "none":
            if use_pf_args:
                def _gen_core_no_mem(p, bos_ids, pf_toks, pf_len_arr, temperature_arr, rng_key):
                    _, sampled_toks = training_rollout(
                        params=p,
                        prompts=bos_ids,
                        target_len=total_steps,
                        buffers=replicated_buffers,
                        config=config,
                        pad_id=pad_id,
                        repetition_penalty=repetition_penalty,
                        temperature=temperature_arr,
                        key=rng_key,
                        return_tokens=True,
                        mesh=mesh,
                        prefill_tokens=pf_toks,
                        prefill_len=pf_len_arr,
                    )
                    return sampled_toks
            else:
                def _gen_core_no_mem(p, bos_ids, temperature_arr, rng_key):
                    _, sampled_toks = training_rollout(
                        params=p,
                        prompts=bos_ids,
                        target_len=total_steps,
                        buffers=replicated_buffers,
                        config=config,
                        pad_id=pad_id,
                        repetition_penalty=repetition_penalty,
                        temperature=temperature_arr,
                        key=rng_key,
                        return_tokens=True,
                        mesh=mesh,
                    )
                    return sampled_toks

            if mesh is not None:
                from jax.sharding import NamedSharding, PartitionSpec
                p_shard = build_param_sharding_tree(sample_params, mesh)
                b_shard = get_batch_sharding(mesh, ndim=2)
                b1_shard = NamedSharding(mesh, PartitionSpec("fsdp"))
                rep = NamedSharding(mesh, PartitionSpec())
                pf_len_sh = b1_shard if per_row_pf else rep
                in_sh = (p_shard, b_shard, b_shard, pf_len_sh, rep, rep) if use_pf_args else (p_shard, b_shard, rep, rep)
                fn = jax.jit(
                    _gen_core_no_mem,
                    in_shardings=in_sh,
                    out_shardings=b_shard,
                )
            else:
                fn = jax.jit(_gen_core_no_mem)
        elif mode == "mem_ids":
            if use_pf_args:
                def _gen_core_with_mem(p, bos_ids, pf_toks, pf_len_arr, mem_ids, temperature_arr, rng_key):
                    _, sampled_toks = training_rollout(
                        params=p,
                        prompts=bos_ids,
                        target_len=total_steps,
                        buffers=replicated_buffers,
                        config=config,
                        pad_id=pad_id,
                        repetition_penalty=repetition_penalty,
                        temperature=temperature_arr,
                        key=rng_key,
                        return_tokens=True,
                        mesh=mesh,
                        memory_ids=mem_ids,
                        prefill_tokens=pf_toks,
                        prefill_len=pf_len_arr,
                    )
                    return sampled_toks
            else:
                def _gen_core_with_mem(p, bos_ids, mem_ids, temperature_arr, rng_key):
                    _, sampled_toks = training_rollout(
                        params=p,
                        prompts=bos_ids,
                        target_len=total_steps,
                        buffers=replicated_buffers,
                        config=config,
                        pad_id=pad_id,
                        repetition_penalty=repetition_penalty,
                        temperature=temperature_arr,
                        key=rng_key,
                        return_tokens=True,
                        mesh=mesh,
                        memory_ids=mem_ids,
                    )
                    return sampled_toks

            if mesh is not None:
                from jax.sharding import NamedSharding, PartitionSpec
                p_shard = build_param_sharding_tree(sample_params, mesh)
                b_shard = get_batch_sharding(mesh, ndim=2)
                b1_shard = NamedSharding(mesh, PartitionSpec("fsdp"))
                rep = NamedSharding(mesh, PartitionSpec())
                pf_len_sh = b1_shard if per_row_pf else rep
                in_sh = (p_shard, b_shard, b_shard, pf_len_sh, b_shard, rep, rep) if use_pf_args else (p_shard, b_shard, b_shard, rep, rep)
                fn = jax.jit(
                    _gen_core_with_mem,
                    in_shardings=in_sh,
                    out_shardings=b_shard,
                )
            else:
                fn = jax.jit(_gen_core_with_mem)
        else:
            pre_rot_flag = (mode == "mem_kv_rot")

            if use_pf_args:
                def _gen_core_with_mem_kv(p, bos_ids, pf_toks, pf_len_arr, mem_k, mem_v, mem_mask, temperature_arr, rng_key):
                    _, sampled_toks = training_rollout(
                        params=p,
                        prompts=bos_ids,
                        target_len=total_steps,
                        buffers=replicated_buffers,
                        config=config,
                        pad_id=pad_id,
                        repetition_penalty=repetition_penalty,
                        temperature=temperature_arr,
                        key=rng_key,
                        return_tokens=True,
                        mesh=mesh,
                        memory_kv=(mem_k, mem_v),
                        memory_valid_mask=mem_mask,
                        memory_keys_pre_rotated=pre_rot_flag,
                        prefill_tokens=pf_toks,
                        prefill_len=pf_len_arr,
                    )
                    return sampled_toks
            else:
                def _gen_core_with_mem_kv(p, bos_ids, mem_k, mem_v, mem_mask, temperature_arr, rng_key):
                    _, sampled_toks = training_rollout(
                        params=p,
                        prompts=bos_ids,
                        target_len=total_steps,
                        buffers=replicated_buffers,
                        config=config,
                        pad_id=pad_id,
                        repetition_penalty=repetition_penalty,
                        temperature=temperature_arr,
                        key=rng_key,
                        return_tokens=True,
                        mesh=mesh,
                        memory_kv=(mem_k, mem_v),
                        memory_valid_mask=mem_mask,
                        memory_keys_pre_rotated=pre_rot_flag,
                    )
                    return sampled_toks

            if mesh is not None:
                from jax.sharding import NamedSharding, PartitionSpec
                p_shard = build_param_sharding_tree(sample_params, mesh)
                b_shard = get_batch_sharding(mesh, ndim=2)
                b1_shard = NamedSharding(mesh, PartitionSpec("fsdp"))
                kv_shard = NamedSharding(mesh, PartitionSpec("fsdp", "mp", None, None))
                m_shard = NamedSharding(mesh, PartitionSpec("fsdp", None, None, None))
                rep = NamedSharding(mesh, PartitionSpec())
                pf_len_sh = b1_shard if per_row_pf else rep
                in_sh = (p_shard, b_shard, b_shard, pf_len_sh, kv_shard, kv_shard, m_shard, rep, rep) if use_pf_args else (p_shard, b_shard, kv_shard, kv_shard, m_shard, rep, rep)
                fn = jax.jit(
                    _gen_core_with_mem_kv,
                    in_shardings=in_sh,
                    out_shardings=b_shard,
                )
            else:
                fn = jax.jit(_gen_core_with_mem_kv)

        compiled_by_bucket[ckey] = fn
        return fn

    def generate(
        params: Dict[str, jnp.ndarray],
        prompt_ids: jnp.ndarray,
        temperature: float = 0.7,
        key: Optional[jax.Array] = None,
        gen_tokens: Optional[int] = None,
        memory_ids: Optional[jnp.ndarray] = None,
        memory_kv: Optional[Tuple[jnp.ndarray, jnp.ndarray]] = None,
        memory_valid_mask: Optional[jnp.ndarray] = None,
        memory_keys_pre_rotated: bool = False,
    ) -> jnp.ndarray:
        ids = jnp.asarray(prompt_ids, dtype=jnp.int32)
        if ids.ndim == 1:
            ids = ids[None, :]
        B, L = ids.shape
        target_gen = int(gen_tokens if gen_tokens is not None else max_new_tokens)

        per_row_pf = False
        if full_prompt_deliberation:
            # Keep L == 1 unpadded so single-BOS prompts stay at position 0 with run_self_attn=False
            # (exact 1:1 parity with training_rollout and generate_causal_prefill_jax).
            p_bucket = 1 if L == 1 else _select_static_bucket(L, prompt_buckets)
            bos_ids = ids
            if p_bucket > L:
                # Left-pad so the last real prompt token always sits at p_bucket - 1,
                # keeping RoPE distance from response step 0 (query_position=p_bucket) == 1
                # with zero artificial bucket-padding gap (matching unpadded SFT prefill).
                pad_blk = jnp.full((B, p_bucket - L), pad_id, dtype=jnp.int32)
                bos_ids = jnp.concatenate([pad_blk, bos_ids], axis=1)
            pf_len = 0
            pf_bucket = p_bucket
            pf_toks = None
            pf_len_arr = None
        else:
            pf_len = max(0, L - 1)
            bos_ids = ids[:, :1]
            if pf_len > 0:
                pf_bucket = _select_static_bucket(pf_len, prompt_buckets)
                pf_toks = ids[:, 1:]
                if pf_bucket > pf_len:
                    pad_blk = jnp.full((B, pf_bucket - pf_len), pad_id, dtype=jnp.int32)
                    pf_toks = jnp.concatenate([pf_toks, pad_blk], axis=1)
                if B > 1 and bool(jnp.any(ids[:, 1:] == pad_id)):
                    per_row_pf = True
                    pf_len_arr = jnp.maximum(0, jnp.sum(ids != pad_id, axis=1).astype(jnp.int32) - 1)
                else:
                    pf_len_arr = jnp.asarray(pf_len, dtype=jnp.int32)
            else:
                pf_bucket = 0
                pf_toks = None
                pf_len_arr = jnp.asarray(0, dtype=jnp.int32)

        if mesh is not None:
            from jax.sharding import NamedSharding, PartitionSpec
            b_shard = get_batch_sharding(mesh, ndim=2)
            bos_ids = jax.device_put(bos_ids, b_shard)
            if pf_toks is not None:
                pf_toks = jax.device_put(pf_toks, b_shard)
            if per_row_pf and pf_len_arr is not None:
                pf_len_arr = jax.device_put(pf_len_arr, NamedSharding(mesh, PartitionSpec("fsdp")))

        rng = key if key is not None else jax.random.PRNGKey(42)
        temp_arr = jnp.asarray(float(temperature), dtype=jnp.float32)

        def _slice_out(out_toks: jnp.ndarray) -> jnp.ndarray:
            if full_prompt_deliberation:
                return out_toks[:, :target_gen]
            if per_row_pf and pf_len_arr is not None:
                return jax.vmap(lambda row, s: lax.dynamic_slice(row, (s,), (target_gen,)))(out_toks, pf_len_arr)
            return out_toks[:, pf_len : pf_len + target_gen]

        use_pf_call = (not full_prompt_deliberation) and (pf_bucket > 0)

        if memory_kv is not None:
            mk, mv = memory_kv
            if mk.shape[0] == 1 and B > 1:
                mk = jnp.broadcast_to(mk, (B,) + mk.shape[1:])
                mv = jnp.broadcast_to(mv, (B,) + mv.shape[1:])
            Lm = int(mk.shape[2])
            if memory_valid_mask is not None:
                mm = jnp.asarray(memory_valid_mask, dtype=jnp.bool_)
                if mm.ndim == 2:
                    mm = mm[:, None, None, :]
                elif mm.ndim == 1:
                    mm = mm[None, None, None, :]
                if mm.shape[0] == 1 and B > 1:
                    mm = jnp.broadcast_to(mm, (B, 1, 1, Lm))
            else:
                mm = jnp.ones((B, 1, 1, Lm), dtype=jnp.bool_)
            m_bucket = _select_static_bucket(Lm, memory_buckets)
            if m_bucket > Lm:
                pad_k = jnp.zeros((B, mk.shape[1], m_bucket - Lm, mk.shape[3]), dtype=mk.dtype)
                pad_v = jnp.zeros((B, mv.shape[1], m_bucket - Lm, mv.shape[3]), dtype=mv.dtype)
                pad_m = jnp.zeros((B, 1, 1, m_bucket - Lm), dtype=jnp.bool_)
                mk = jnp.concatenate([mk, pad_k], axis=2)
                mv = jnp.concatenate([mv, pad_v], axis=2)
                mm = jnp.concatenate([mm, pad_m], axis=-1)
            mode = "mem_kv_rot" if memory_keys_pre_rotated else "mem_kv_raw"
            fn = _get_compiled(mode, m_bucket, pf_bucket, target_gen, params, full_prompt_deliberation, per_row_pf=per_row_pf)
            out = (
                fn(params, bos_ids, pf_toks, pf_len_arr, mk, mv, mm, temp_arr, rng)
                if use_pf_call
                else fn(params, bos_ids, mk, mv, mm, temp_arr, rng)
            )
            return _slice_out(out)

        if memory_ids is None or int(jnp.asarray(memory_ids).size) == 0:
            fn = _get_compiled("none", 0, pf_bucket, target_gen, params, full_prompt_deliberation, per_row_pf=per_row_pf)
            out = (
                fn(params, bos_ids, pf_toks, pf_len_arr, temp_arr, rng)
                if use_pf_call
                else fn(params, bos_ids, temp_arr, rng)
            )
            return _slice_out(out)

        m_ids = jnp.asarray(memory_ids, dtype=jnp.int32)
        if m_ids.ndim == 1:
            m_ids = m_ids[None, :]
        if m_ids.shape[0] == 1 and B > 1:
            m_ids = jnp.broadcast_to(m_ids, (B, m_ids.shape[1]))
        Lm = int(m_ids.shape[1])
        m_bucket = _select_static_bucket(Lm, memory_buckets)
        if m_bucket > Lm:
            m_pad = jnp.full((B, m_bucket - Lm), pad_id, dtype=jnp.int32)
            m_ids = jnp.concatenate([m_ids, m_pad], axis=1)
        if mesh is not None:
            b_shard = get_batch_sharding(mesh, ndim=2)
            m_ids = jax.device_put(m_ids, b_shard)
        fn = _get_compiled("mem_ids", m_bucket, pf_bucket, target_gen, params, full_prompt_deliberation, per_row_pf=per_row_pf)
        out = (
            fn(params, bos_ids, pf_toks, pf_len_arr, m_ids, temp_arr, rng)
            if use_pf_call
            else fn(params, bos_ids, m_ids, temp_arr, rng)
        )
        return _slice_out(out)

    return generate


def generate_text_jax(
    params: Dict[str, jnp.ndarray],
    buffers: Tuple[jnp.ndarray, jnp.ndarray],
    config: ModelConfigV5,
    prompt: str,
    tokenizer: Any,
    max_new_tokens: int = 128,
    temperature: float = 0.7,
    repetition_penalty: float = 1.2,
    seed_token_id: Optional[int] = None,
    strict_act: bool = False,
    return_parsed: bool = False,
    images: Optional[jnp.ndarray] = None,
    audio: Optional[jnp.ndarray] = None,
    perceptual_inputs: Optional[jnp.ndarray] = None,
    key: Optional[jax.Array] = None,
    raw_prompt: bool = False,
    memory_ids: Optional[jnp.ndarray] = None,
    memory_kv: Optional[Tuple[jnp.ndarray, jnp.ndarray]] = None,
    memory_valid_mask: Optional[jnp.ndarray] = None,
) -> Union[str, Dict[str, Any]]:
    """
    Generates text using the 3-tier cognitive protocol in JAX:
      1. Thinking   : <think> ... </think> -> Private scratchpad
      2. Talking    : Unbounded plain text to EOS -> Fluid zero-overhead answering
      3. Tool Action: <tool_call> ... </tool_call> -> Structured external tool execution boundary
    Supports direct Pillar 2 `sensory_kv` Resonance memory injection via `memory_ids` or `memory_kv`.
    """
    from src.corpus import (
        format_stimulus_prompt,
        clean_motor_response,
        encode_no_special,
        get_bio_token_ids,
        extract_strict_act_payload,
        parse_model_output,
    )

    bio_ids = get_bio_token_ids(tokenizer)
    seed = seed_token_id  # Unbiased generation: do not force tool call by default

    formatted_prompt = format_stimulus_prompt(prompt)
    prompt_ids = encode_no_special(tokenizer, formatted_prompt)
    prompts_arr = jnp.array([prompt_ids], dtype=jnp.int32)

    # Slot query single-token optimization
    slot_keywords = (
        "analogy",
        "::",
        "is to",
        "antonym",
        "opposite of",
        "synonym",
        "what is the capital",
        "what is the past tense",
        "past tense of",
        "plural of",
        "definition of",
        "define ",
    )
    is_slot = any(kw in prompt.lower() for kw in slot_keywords)
    effective_max_tokens = min(max_new_tokens, 48) if is_slot else max_new_tokens

    gen_key = key if key is not None else jax.random.PRNGKey(42)
    pad_id_tok = getattr(tokenizer, "pad_token_id", 0) or 0
    if raw_prompt and images is None and audio is None and perceptual_inputs is None:
        raw_ids = tokenizer(prompt, return_tensors="np", add_special_tokens=True).input_ids
        token_ids = generate_causal_prefill_jax(
            params=params,
            prompt_ids=jnp.array(raw_ids, dtype=jnp.int32),
            max_new_tokens=effective_max_tokens,
            buffers=buffers,
            config=config,
            temperature=temperature,
            repetition_penalty=repetition_penalty,
            key=gen_key,
            memory_ids=memory_ids,
            memory_kv=memory_kv,
            memory_valid_mask=memory_valid_mask,
            pad_id=pad_id_tok,
        )
    else:
        logits, sampled_toks = training_rollout(
            params=params,
            prompts=prompts_arr,
            target_len=effective_max_tokens,
            buffers=buffers,
            config=config,
            pad_id=pad_id_tok,
            repetition_penalty=repetition_penalty,
            seed_token_id=seed,
            images=images,
            audio=audio,
            perceptual_inputs=perceptual_inputs,
            temperature=temperature,
            key=gen_key,
            return_tokens=True,
            memory_ids=memory_ids,
            memory_kv=memory_kv,
            memory_valid_mask=memory_valid_mask,
        )
        token_ids = [int(x) for x in sampled_toks[0]]

    if strict_act:
        return extract_strict_act_payload(token_ids, tokenizer)

    decoded = tokenizer.decode(token_ids, skip_special_tokens=False)
    # Check text-level stops: ChatML <|im_end|>, </s>
    for stop_str in ("<|im_end|>", "</s>"):
        if stop_str in decoded:
            decoded = decoded.split(stop_str)[0]

    parsed = parse_model_output(decoded)
    if return_parsed:
        return parsed

    return parsed["answer"] if parsed["answer"] else (parsed["thinking"] if parsed["thinking"] else clean_motor_response(decoded))


def generate_closed_loop_tool_jax(
    params: Dict[str, jnp.ndarray],
    buffers: Tuple[jnp.ndarray, jnp.ndarray],
    config: ModelConfigV5,
    prompt: str,
    tokenizer: Any,
    tool_executor: Optional[Any] = None,
    max_new_tokens: int = 128,
    temperature: float = 0.7,
    repetition_penalty: float = 1.2,
    key: Optional[jax.Array] = None,
) -> Dict[str, Any]:
    """
    Executes the closed-loop tool interaction specified in Section 4.2 of the plan:
      1. Prompt enters sensory encoding and initial latent deliberation (deliberate_cycles_jax).
      2. Model generates initial motor output (direct answer or structured <tool_call>).
      3. If a <tool_call> is emitted and a tool executor is provided:
         a. Host executes tool -> tool_result
         b. Closed-loop context feedback: prompt + <tool_call> ... </tool_call> + <tool_response> ... </tool_response>
         c. Model ingests updated context and generates the final natural language answer.
      4. If no tool is emitted, returns the direct answer immediately.
    """
    from src.corpus import build_tool_closed_loop_prompt, clean_motor_response, parse_model_output

    if tool_executor is None:
        try:
            from src.agentic_harness import execute_agentic_tool
            tool_executor = execute_agentic_tool
        except Exception:
            tool_executor = None

    rng1, rng2 = jax.random.split(key if key is not None else jax.random.PRNGKey(42))

    # Step 1: Initial Generation (Latent Deliberation -> Direct Answer or Tool Call)
    step1_parsed = generate_text_jax(
        params=params,
        buffers=buffers,
        config=config,
        prompt=prompt,
        tokenizer=tokenizer,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        repetition_penalty=repetition_penalty,
        return_parsed=True,
        key=rng1,
    )

    tool_calls = step1_parsed.get("tool_calls", [])
    if not tool_calls or tool_executor is None:
        # Direct answer or tool execution not available
        final_answer = step1_parsed.get("answer") or clean_motor_response(step1_parsed.get("raw", ""))
        return {
            "has_tool_call": False,
            "tool_call": None,
            "tool_response": None,
            "answer": final_answer,
            "step1_raw": step1_parsed.get("raw", ""),
        }

    # Step 2: Host Tool Execution
    tool_call = tool_calls[0]
    try:
        tool_result = str(tool_executor(tool_call))
    except Exception as e:
        tool_result = f"Error executing tool: {e}"

    # Step 3: Context Feedback Loop & Final Supervised Answer Generation
    feedback_prompt = build_tool_closed_loop_prompt(prompt, tool_call, tool_result)
    step2_parsed = generate_text_jax(
        params=params,
        buffers=buffers,
        config=config,
        prompt=feedback_prompt,
        tokenizer=tokenizer,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        repetition_penalty=repetition_penalty,
        return_parsed=True,
        key=rng2,
    )

    final_answer = step2_parsed.get("answer") or clean_motor_response(step2_parsed.get("raw", ""))
    return {
        "has_tool_call": True,
        "tool_call": tool_call,
        "tool_response": tool_result,
        "answer": final_answer,
        "step1_raw": step1_parsed.get("raw", ""),
        "step2_raw": step2_parsed.get("raw", ""),
        "feedback_prompt": feedback_prompt,
    }


def emit_tri_head_logits_jax(
    params: Dict[str, jnp.ndarray],
    h: jnp.ndarray,
    temp: float = 1.0,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """
    Simultaneously computes vocabulary logits across all three cognitive tiers in JAX:
      1. logits_think : Deliberation / Reasoning scratchpad (<think>)
      2. logits_act   : Tool actions (Coding, Calculator, Tools) (<tool_call>)
      3. logits_answer: Conversational dialogue / Response (Plain Text)
    """
    w_emb = params.get("motor.head.weight", params["sensory.embedding.weight"])
    aff_base = params["motor.affine_scale"]
    aff_think = params.get("motor.affine_think", jnp.ones_like(aff_base))
    aff_act = params.get("motor.affine_act", jnp.ones_like(aff_base))
    aff_ans = params.get("motor.affine_answer", jnp.ones_like(aff_base))

    l_think = jnp.matmul((h * (aff_base * aff_think)) / temp, w_emb.T)
    l_act = jnp.matmul((h * (aff_base * aff_act)) / temp, w_emb.T)
    l_ans = jnp.matmul((h * (aff_base * aff_ans)) / temp, w_emb.T)
    return l_think, l_act, l_ans


def compute_temporal_gates_jax(
    params: Dict[str, jnp.ndarray],
    h: jnp.ndarray,
    action_trigger: Optional[bool] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """
    Computes dynamic temporal emission probabilities for Think, Act, and Answer in JAX.
    Returns:
      (gate_think, gate_act, gate_answer) in [0.0, 1.0]
    """
    w_r = params.get("motor.temporal_router.weight")
    b_r = params.get("motor.temporal_router.bias")
    if w_r is not None and b_r is not None:
        h_feat = h if h.ndim == 2 else jnp.reshape(h, (-1, w_r.shape[1]))
        logits = jnp.matmul(h_feat, w_r.T) + b_r
        if action_trigger is True:
            logits = logits + jnp.array([0.0, 3.0, 0.0])
        elif action_trigger is False:
            logits = logits - jnp.array([0.0, 4.0, 0.0])
        gates = jax.nn.sigmoid(logits)
        return gates[:, 0], gates[:, 1], gates[:, 2]
    # Default fallback: Think active (0.8), Act selective (0.2), Answer active (0.95)
    return jnp.array([0.8]), jnp.array([0.2]), jnp.array([0.95])


def generate_tri_stream_jax(
    params: Dict[str, jnp.ndarray],
    buffers: Tuple[jnp.ndarray, jnp.ndarray],
    config: ModelConfigV5,
    prompt: str,
    tokenizer: Any,
    max_new_tokens: int = 128,
    temperature: float = 0.6,
    repetition_penalty: float = 1.15,
    phased: bool = True,
    rng_key: Optional[jax.Array] = None,
) -> Dict[str, Any]:
    """
    Simultaneous Tri-Head Cognitive Emission in JAX:
    Emits all 3 streams simultaneously from the shared manifold hidden state:
      - Head 1 (Think)  : Emits cognitive reasoning scratchpad (<think>)
      - Head 2 (Act)    : Emits tool actions (<tool_call>)
      - Head 3 (Answer) : Emits natural conversational answer (Plain Text)
    """
    import numpy as np
    from src.corpus import format_stimulus_prompt, encode_no_special

    formatted_prompt = format_stimulus_prompt(prompt)
    prompt_ids = encode_no_special(tokenizer, formatted_prompt)
    prompts_arr = jnp.array([prompt_ids], dtype=jnp.int32)
    B, L = prompts_arr.shape
    total_prompt_L = L
    target_dtype = params["sensory.embedding.weight"].dtype

    # Check prompt semantics for action triggers
    p_lower = prompt.lower()
    has_action_trigger = any(kw in p_lower for kw in (
        "python", "code", "script", "function", "def ", "calculate", "solve", "+", "-", "*", "/",
        "sqrt", "sql", "select ", "tool", "bash", "grep", "curl", "regex", "test", "assert", "datetime", "mermaid"
    ))
    is_pure_conversation = any(p_lower.strip().startswith(kw) for kw in (
        "hi", "hello", "hey", "good morning", "good evening", "how are you", "who are you",
        "what is earth", "why is the sky", "what is a pixel", "what is a computer port"
    )) and not has_action_trigger
    action_intent = True if has_action_trigger else (False if is_pure_conversation else None)

    # 1. Sensory encoding (with prompt_valid mask matching training_rollout)
    pad_id = getattr(tokenizer, "pad_token_id", 0) or 0
    prompt_valid = (prompts_arr != pad_id)[:, None, None, :]
    sensory_flux, (sensory_keys, sensory_values) = encode_sensory(
        params, prompts_arr, config=config, pos_offset=0, attn_mask=prompt_valid
    )
    mask_2d = (prompts_arr != pad_id).astype(jnp.float32)
    pos_idx = jnp.arange(L, dtype=jnp.float32)[None, :]
    last_valid_pos = jnp.max(jnp.where(mask_2d > 0.0, pos_idx, 0.0), axis=1, keepdims=True)
    recency_weights = jnp.exp(0.05 * (pos_idx - last_valid_pos)) * mask_2d
    weight_sum = jnp.maximum(jnp.sum(recency_weights, axis=1, keepdims=True), 1.0)
    prompt_centroid = (
        jnp.sum(sensory_flux.astype(jnp.float32) * recency_weights[:, :, None], axis=1) / weight_sum
    ).astype(target_dtype)

    # 2. Autonomous Temporal Decision: the model dynamically decides which heads emit
    g_th, g_ac, g_an = compute_temporal_gates_jax(params, prompt_centroid, action_trigger=action_intent)
    gate_think_val = float(g_th[0])
    gate_act_val = float(g_ac[0])
    gate_ans_val = float(g_an[0])

    emit_think = gate_think_val >= 0.35
    emit_act = gate_act_val >= 0.45
    emit_ans = gate_ans_val >= 0.35

    # 3. Concentric state & subconscious deliberation cycles
    num_shells = config.num_shells
    surface_dim = config.surface_dim
    vocab_size = config.vocab_size
    thinking_cycles = config.thinking_cycles

    radial_profile = _compute_radial_profile_jax(num_shells, config=config, dtype=jnp.float32)
    state = (jnp.broadcast_to(prompt_centroid[:, None, :], (B, num_shells, surface_dim)).astype(jnp.float32) * radial_profile).astype(target_dtype)
    state, _ = deliberate_cycles_jax(
        params,
        state,
        buffers,
        config=config,
        is_training=False,
        sensory_kv=(sensory_keys, sensory_values),
        attn_mask=prompt_valid,
    )

    plan = jnp.zeros((B, surface_dim), dtype=target_dtype)
    eos_id = getattr(tokenizer, "eos_token_id", 2) or 2

    tokens_think, tokens_act, tokens_ans = [], [], []
    fin_think = not emit_think
    fin_act = not emit_act
    fin_ans = not emit_ans

    # Keep an autoregressive KV cache with silence/BOS slot 0 prepended
    # to match teacher-forcing layout (masked out from attention).
    dummy_pad = jnp.zeros((B, 1), dtype=jnp.int32)
    _, (sil_k, sil_v) = encode_sensory(params, dummy_pad, config=config, pos_offset=total_prompt_L, is_causal=True)
    causal_keys = jnp.concatenate([sensory_keys, sil_k], axis=2)
    causal_values = jnp.concatenate([sensory_values, sil_v], axis=2)
    all_valid = jnp.concatenate([
        (prompts_arr != pad_id)[:, None, None, :],
        jnp.zeros((B, 1, 1, 1), dtype=bool)
    ], axis=-1)

    # Pre-allocated causal sensory KV cache so ALL `num_sensory_layers` run during decode
    # (matching `_emit_gen` in training_rollout instead of bypassing self-attention on L=1)
    num_heads = config.num_heads if config is not None else 8
    head_dim = surface_dim // num_heads
    num_sens_layers = max(1, int(getattr(config, "num_sensory_layers", 1)))
    sens_cache_cap = max(1, int(max_new_tokens))
    sens_k_buf = jnp.zeros((num_sens_layers, B, num_heads, sens_cache_cap, head_dim), dtype=target_dtype)
    sens_v_buf = jnp.zeros((num_sens_layers, B, num_heads, sens_cache_cap, head_dim), dtype=target_dtype)
    sens_valid = jnp.zeros((B, 1, 1, sens_cache_cap), dtype=bool)
    sens_pos_all = jnp.arange(sens_cache_cap, dtype=jnp.int32)[None, None, None, :]
    learned_temp = (
        jnp.clip(params["motor.temperature_scale"].astype(jnp.float32), 0.1, 5.0)
        if "motor.temperature_scale" in params
        else 1.0
    )

    sample_key = rng_key if rng_key is not None else jax.random.PRNGKey(0)

    def _sample_from_logits(lg: jnp.ndarray, prev_toks: List[int]) -> int:
        nonlocal sample_key
        lg_f32 = lg[0].astype(jnp.float32)
        if prev_toks:
            pt_idx = jnp.array(sorted(set(prev_toks)), dtype=jnp.int32)
            pt_vals = lg_f32[pt_idx]
            adj_vals = jnp.where(pt_vals > 0, pt_vals / repetition_penalty, pt_vals * repetition_penalty)
            lg_f32 = lg_f32.at[pt_idx].set(adj_vals)
        lg_scaled = lg_f32 / max(temperature, 1e-4)
        sample_key, sub_key = jax.random.split(sample_key)
        return int(jax.random.categorical(sub_key, lg_scaled))

    prev_thought = jnp.zeros((B, surface_dim), dtype=target_dtype)
    for t in range(max_new_tokens):
        # The cache contains the prompt plus *previous* generated tokens.
        # Every valid cached key is causal at this point; the newly sampled
        # token is appended only after this emission step.
        step_mask = all_valid
        feed = prev_thought if t > 0 else None

        _, next_state, _, plan, h = emit_step(
            params=params,
            state=state,
            sensory_kv=(causal_keys, causal_values),
            plan=plan,
            refractory_trace=None,
            step_idx=t,
            buffers=buffers,
            config=config,
            auditory_feedback=feed,
            repetition_penalty=1.0,
            attn_mask=step_mask,
            return_hidden=True,
            query_position=total_prompt_L + t,
        )

        l_th, l_ac, l_an = emit_tri_head_logits_jax(params, h, temp=learned_temp)

        tok_th = None
        tok_ac = None
        tok_an = None

        if phased and emit_think and not fin_think:
            # Phase 1: Thinking scratchpad emission (populates causal KV buffer)
            tok_th = _sample_from_logits(l_th, tokens_think)
            if tok_th == eos_id:
                fin_think = True
            else:
                tokens_think.append(tok_th)
            emitted_tok = tok_th if (tok_th is not None and tok_th != eos_id) else None
        else:
            # Phase 2 (or unphased): Action & Answer emission cross-referencing prompt + scratchpad
            if not fin_act:
                tok_ac = _sample_from_logits(l_ac, tokens_act)
                if tok_ac == eos_id:
                    fin_act = True
                else:
                    tokens_act.append(tok_ac)

            if not fin_ans:
                tok_an = _sample_from_logits(l_an, tokens_ans)
                if tok_an == eos_id:
                    fin_ans = True
                else:
                    tokens_ans.append(tok_an)

            if not phased and not fin_think:
                tok_th = _sample_from_logits(l_th, tokens_think)
                if tok_th == eos_id:
                    fin_think = True
                else:
                    tokens_think.append(tok_th)

            emitted_tok = (
                tok_an
                if not fin_ans and tok_an is not None and tok_an != eos_id
                else (
                    tok_ac
                    if not fin_act and tok_ac is not None and tok_ac != eos_id
                    else (
                        tok_th
                        if not fin_think and tok_th is not None and tok_th != eos_id
                        else None
                    )
                )
            )

        if emitted_tok is not None:
            sens_valid = sens_valid.at[:, :, :, t].set(True)
            sens_mask = sens_valid & (sens_pos_all <= t)
            tok_flux, (new_k, new_v), sens_k_buf, sens_v_buf = _encode_sensory_cached_step(
                params,
                jnp.asarray([[emitted_tok]], dtype=jnp.int32),
                total_prompt_L + t + 1,
                sens_k_buf,
                sens_v_buf,
                sens_mask,
                config=config,
                cache_slot=t,
            )
            prev_thought = tok_flux[:, 0, :].astype(target_dtype)
            causal_keys = jnp.concatenate([causal_keys, new_k.astype(target_dtype)], axis=2)
            causal_values = jnp.concatenate([causal_values, new_v.astype(target_dtype)], axis=2)
            all_valid = jnp.concatenate(
                [all_valid, jnp.ones((B, 1, 1, 1), dtype=bool)], axis=-1
            )
        else:
            prev_thought = jnp.zeros((B, surface_dim), dtype=target_dtype)

        if fin_think and fin_act and fin_ans:
            break

        state = next_state

    text_think = tokenizer.decode(tokens_think, skip_special_tokens=True).strip() if emit_think else ""
    text_act = tokenizer.decode(tokens_act, skip_special_tokens=True).strip() if emit_act else ""
    text_ans = tokenizer.decode(tokens_ans, skip_special_tokens=True).strip() if emit_ans else ""

    return {
        "thinking": text_think,
        "action": text_act,
        "answer": text_ans,
        "temporal_decisions": {
            "think": emit_think,
            "act": emit_act,
            "answer": emit_ans,
            "gates": {
                "p_think": gate_think_val,
                "p_act": gate_act_val,
                "p_ans": gate_ans_val,
            }
        }
    }
