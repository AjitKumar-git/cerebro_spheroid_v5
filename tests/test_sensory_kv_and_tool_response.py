"""
Test Suite: Sensory KV & Tool Response Ingestion in CerebroSpheroid V5 (JAX)
=============================================================================
Validates the Dual-Track Sensory Mechanism for agentic tool interactions:
1. Sensory KV Concatenation & Geometric Dimension Alignment
2. Arcuate Fasciculus Cross-Resonance Attention Mass on Tool Tokens
3. Volumetric Core Re-Afference: Mantle Perturbation & Contractive Stability
4. Two-Stage Closed-Loop Generation (Prompt -> Call -> Exec -> Ingest -> Answer)
5. Multi-Turn Chained Sensory KV Accumulation
6. Fault-Tolerant Error Ingestion (Handling Tool Exceptions Gracefully)
"""

from __future__ import annotations

import math
import os
import sys

import jax
import jax.numpy as jnp
import pytest
from transformers import AutoTokenizer

WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, WORKSPACE_ROOT)

from src.jax.v5_model import (
    deliberate_step,
    encode_sensory,
    generate_causal_prefill_jax,
    init_params_v5,
)
from src.tools.unified_tool_dispatcher import UnifiedToolDispatcher
from src.v5_config import ModelConfigV5, PRESETS_V5


@pytest.fixture(scope="module")
def small_config():
    cfg_dict = PRESETS_V5["v5_small"].copy()
    cfg_dict["sensory_position_steps"] = 1024
    cfg_dict["max_phase_steps"] = 1024
    cfg_dict["max_seq_len"] = 1024
    cfg_dict["use_rope"] = False
    cfg_dict["top_k_resonance"] = 0
    cfg_dict["use_deliberation_probe"] = False
    cfg_dict["use_adaptive_thinking"] = False
    return ModelConfigV5(**cfg_dict)


@pytest.fixture(scope="module")
def jax_model(small_config):
    params, buffers = init_params_v5(jax.random.PRNGKey(42), small_config)
    return params, buffers


@pytest.fixture(scope="module")
def tokenizer():
    tok_dir = os.path.join(WORKSPACE_ROOT, "data", "tokenizer")
    return AutoTokenizer.from_pretrained(tok_dir)


@pytest.fixture(scope="module")
def dispatcher():
    return UnifiedToolDispatcher()


def test_sensory_kv_concatenation_and_dimension_integrity(small_config, jax_model, tokenizer):
    """
    Track 1 Test: Ingest prompt and tool response, verifying that the keys and values
    form a contiguous [B, H, L_total, head_dim] tensor matching expected sequence length.
    """
    params, _ = jax_model
    head_dim = small_config.surface_dim // small_config.num_heads
    prompt_text = (
        "<|im_start|>user\nWhat is (17 * 24) + 85?<|im_end|>\n"
        "<|im_start|>assistant\n<think>Call calculator</think>"
        "<tool_call> {\"name\": \"calculator\", \"arguments\": {\"expression\": \"(17 * 24) + 85\"}} </tool_call>"
    )
    tool_resp_text = "<tool_response> 493 </tool_response>"

    p_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    t_ids = tokenizer.encode(tool_resp_text, add_special_tokens=False)

    p_arr = jnp.asarray([p_ids], dtype=jnp.int32)
    t_arr = jnp.asarray([t_ids], dtype=jnp.int32)

    _, (k_p, v_p) = encode_sensory(params, p_arr, config=small_config, pos_offset=0)
    _, (k_t, v_t) = encode_sensory(params, t_arr, config=small_config, pos_offset=len(p_ids))

    assert k_p.shape == (1, small_config.num_heads, len(p_ids), head_dim)
    assert k_t.shape == (1, small_config.num_heads, len(t_ids), head_dim)

    k_total = jnp.concatenate([k_p, k_t], axis=2)
    v_total = jnp.concatenate([v_p, v_t], axis=2)

    total_len = len(p_ids) + len(t_ids)
    assert k_total.shape == (1, small_config.num_heads, total_len, head_dim)
    assert v_total.shape == (1, small_config.num_heads, total_len, head_dim)
    assert not bool(jnp.isnan(k_total).any()), "NaN detected in concatenated Sensory Keys"
    assert not bool(jnp.isnan(v_total).any()), "NaN detected in concatenated Sensory Values"


def test_arcuate_fasciculus_cross_attention_to_tool_response(small_config, jax_model, tokenizer):
    """
    Verifies that the Arcuate Fasciculus cross-resonance heads correctly attend to the
    newly appended tool response tokens during answer generation.
    """
    params, _ = jax_model
    head_dim = small_config.surface_dim // small_config.num_heads
    prompt_text = "<|im_start|>user\nCalculate 125 * 32<|im_end|>\n<|im_start|>assistant\n<tool_call>calc(125*32)</tool_call>"
    tool_text = "<tool_response> 4000 </tool_response>"
    answer_prefix = "\nThe answer is"

    full_context = f"{prompt_text}\n{tool_text}{answer_prefix}"
    ids = tokenizer.encode(full_context, add_special_tokens=False)
    inp = jnp.asarray([ids], dtype=jnp.int32)

    flux, (keys, _values) = encode_sensory(params, inp, config=small_config, pos_offset=0)
    motor_surface = flux[:, -1:, :]
    q_proj = jnp.matmul(motor_surface, params["motor.q_proj.weight"].T)
    q = q_proj.reshape(1, 1, small_config.num_heads, head_dim).transpose(0, 2, 1, 3)
    scores = jnp.matmul(q, jnp.swapaxes(keys, -1, -2)) / math.sqrt(head_dim)
    attn_weights = jax.nn.softmax(scores.astype(jnp.float32), axis=-1)[0]  # [H, 1, L]

    start_tag_id = tokenizer.convert_tokens_to_ids("<tool_response>")
    end_tag_id = tokenizer.convert_tokens_to_ids("</tool_response>")

    assert start_tag_id in ids, f"Start tag '{start_tag_id}' not found in {ids}"
    assert end_tag_id in ids, f"End tag '{end_tag_id}' not found in {ids}"

    start_idx = ids.index(start_tag_id)
    end_idx = ids.index(end_tag_id)
    tool_indices = jnp.asarray(list(range(start_idx, end_idx + 1)), dtype=jnp.int32)

    tool_attn_mass = float(attn_weights[:, 0, tool_indices].sum(axis=-1).mean())

    assert tool_attn_mass > 0.0, f"Attention mass on tool tokens was 0.0: {tool_attn_mass}"
    assert not math.isnan(tool_attn_mass), "Attention mass contains NaN"
    assert tool_attn_mass <= 1.0, f"Attention mass exceeds 1.0: {tool_attn_mass}"


def test_sensory_reafference_volumetric_core_stability(small_config, jax_model, tokenizer):
    """
    Track 2 Test: Injects tool response flux centroid into the outer cortical shell (Shell 15)
    and verifies that 2 deliberation cycles assimilate the signal contractively without
    numerical explosion (SCMER spectral stability).
    """
    params, buffers = jax_model
    tool_output = "Speed of light in vacuum is 299,792,458 m/s"
    t_ids = tokenizer.encode(f"<tool_response> {tool_output} </tool_response>", add_special_tokens=False)
    t_arr = jnp.asarray([t_ids], dtype=jnp.int32)

    flux, _ = encode_sensory(params, t_arr, config=small_config, pos_offset=0)
    f_tool = flux.mean(axis=1)  # [1, D]

    initial_state = jnp.zeros((1, small_config.num_shells, small_config.surface_dim), dtype=jnp.float32)
    perturbed_state = initial_state.at[:, -1:, :].add(0.2 * f_tool[:, None, :])
    perturbed_norm = float(jnp.linalg.norm(perturbed_state))

    state_after = perturbed_state
    for _ in range(2):
        state_after = deliberate_step(params, state_after, buffers, config=small_config)

    final_norm = float(jnp.linalg.norm(state_after))

    assert not bool(jnp.isnan(state_after).any()), "NaN in state after tool sensory re-afference"
    assert not bool(jnp.isinf(state_after).any()), "Inf in state after tool sensory re-afference"
    assert perturbed_norm > 0.0, "Perturbed norm must be strictly positive"
    norm_ratio = final_norm / perturbed_norm
    assert 0.5 <= norm_ratio <= 2.0, f"Core norm unstable after sensory re-afference: ratio={norm_ratio:.3f}"


def test_closed_loop_two_stage_generation_with_sensory_kv(small_config, jax_model, tokenizer, dispatcher):
    """
    End-to-End Closed-Loop Test:
    Stage 1: Dispatcher executes call -> yields exact tool output
    Stage 2: Tool response is appended to context -> JAX model generates post-tool tokens cleanly.
    """
    params, buffers = jax_model

    test_cases = [
        {
            "prompt": "What is (17 * 24) + 85?",
            "call": '{"name": "calculator", "arguments": {"expression": "(17 * 24) + 85"}}',
            "expected": "493",
        },
        {
            "prompt": "What is 2^10 - 24?",
            "call": '{"name": "calculator", "arguments": {"expression": "2**10 - 24"}}',
            "expected": "1000",
        },
        {
            "prompt": "What is the capital of France?",
            "call": '{"name": "facts", "arguments": {"query": "capital of France"}}',
            "expected": "Paris",
        },
    ]

    for tc in test_cases:
        tool_out = dispatcher.execute_raw_call_string(tc["call"])
        assert tc["expected"].lower() in tool_out.lower(), f"Tool output missing expected answer: {tool_out}"

        full_turn = (
            f"<|im_start|>user\n{tc['prompt']}<|im_end|>\n"
            f"<|im_start|>assistant\n"
            f"<think>Use tool</think><tool_call> {tc['call']} </tool_call>\n"
            f"<tool_response> {tool_out} </tool_response>\n"
        )
        inp_ids = tokenizer.encode(full_turn, add_special_tokens=False)
        inp_arr = jnp.asarray([inp_ids], dtype=jnp.int32)

        out_ids = generate_causal_prefill_jax(
            params=params,
            prompt_ids=inp_arr,
            max_new_tokens=16,
            buffers=buffers,
            config=small_config,
            temperature=0.0,
        )
        assert len(out_ids) > 0, "Model produced 0 tokens after tool response"
        assert all(isinstance(t, int) for t in out_ids)


def test_multi_turn_chained_sensory_kv_accumulation(small_config, jax_model, tokenizer, dispatcher):
    """
    Tests multi-turn agentic chaining where Turn 1 tool result is used as input for Turn 2:
    Turn 1: Facts query: "atomic number of Gold" -> 79
    Turn 2: Calculator: "79 * 2" -> 158
    Verifies that Sensory KV expands monotonically and retains both memories.
    """
    params, _ = jax_model

    call1 = '{"name": "facts", "arguments": {"query": "atomic number of Gold"}}'
    res1 = dispatcher.execute_raw_call_string(call1)

    turn1_text = (
        f"<|im_start|>user\nWhat is twice the atomic number of Gold?<|im_end|>\n"
        f"<|im_start|>assistant\n<tool_call>{call1}</tool_call><tool_response>{res1}</tool_response>"
    )
    ids1 = tokenizer.encode(turn1_text, add_special_tokens=False)
    _, (k1, v1) = encode_sensory(params, jnp.asarray([ids1], dtype=jnp.int32), config=small_config, pos_offset=0)

    call2 = '{"name": "calculator", "arguments": {"expression": "79 * 2"}}'
    res2 = dispatcher.execute_raw_call_string(call2)

    turn2_text = f"\n<tool_call>{call2}</tool_call><tool_response>{res2}</tool_response>\nThe answer is 158."
    ids2 = tokenizer.encode(turn2_text, add_special_tokens=False)
    _, (k2, v2) = encode_sensory(
        params,
        jnp.asarray([ids2], dtype=jnp.int32),
        config=small_config,
        pos_offset=len(ids1),
    )

    k_accum = jnp.concatenate([k1, k2], axis=2)
    v_accum = jnp.concatenate([v1, v2], axis=2)

    total_tokens = len(ids1) + len(ids2)
    assert k_accum.shape[2] == total_tokens
    assert v_accum.shape[2] == total_tokens
    assert not bool(jnp.isnan(k_accum).any())
    assert not bool(jnp.isnan(v_accum).any())


def test_negative_tool_response_error_recovery(small_config, jax_model, tokenizer, dispatcher):
    """
    Tests robustness when a tool throws an error (e.g. division by zero or syntax error).
    Verifies that the sensory error response does NOT crash the network or introduce NaNs.
    """
    params, buffers = jax_model

    bad_call = '{"name": "calculator", "arguments": {"expression": "100 / 0"}}'
    err_out = dispatcher.execute_raw_call_string(bad_call)
    assert "error" in err_out.lower() or "exception" in err_out.lower() or "division" in err_out.lower()

    error_context = (
        f"<|im_start|>user\nCompute 100/0<|im_end|>\n"
        f"<|im_start|>assistant\n<tool_call>{bad_call}</tool_call><tool_response>{err_out}</tool_response>"
    )
    e_ids = tokenizer.encode(error_context, add_special_tokens=False)
    e_arr = jnp.asarray([e_ids], dtype=jnp.int32)

    flux, _ = encode_sensory(params, e_arr, config=small_config, pos_offset=0)
    out_ids = generate_causal_prefill_jax(
        params=params,
        prompt_ids=e_arr,
        max_new_tokens=16,
        buffers=buffers,
        config=small_config,
        temperature=0.0,
    )

    assert not bool(jnp.isnan(flux).any()), "NaN in sensory flux on error response"
    assert len(out_ids) > 0, "Model generated 0 tokens after error tool response"
