#!/usr/bin/env python3
"""
Tests for CerebroSpheroid V5 Deep Multi-Domain RLVR GRPO Engine:
  1. All 10 deterministic `MultiDomainTaskVerifier` domains (including live sandboxed
     Python code execution, partial pass-rate shaping, timeout & forbidden-import guards).
  2. Difficulty-aware `<think>...</think>` calibration & anti-reward-hacking penalties.
  3. `AdaptiveCurriculumSampler` Zone-of-Proximal-Development (ZPD) weighting.
  4. `build_multi_domain_grpo_dataset` & JSONL export across all 14 categories (10 deep + 4 Tri-Pillar).
  5. Full PyTorch ↔ JAX GRPO reward, advantage, and multi-epoch clipped loss parity.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile

WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, WORKSPACE_ROOT)

from src.factual_knowledge_engine import FactualKnowledgeEngine
from src.grpo_verifiers import AdaptiveCurriculumSampler, MultiDomainTaskVerifier
from scripts.build_multi_domain_grpo_dataset import (
    ALL_MULTI_DOMAIN_CATEGORIES,
    build_multi_domain_grpo_dataset,
    export_multi_domain_grpo_jsonl,
)


def test_verify_multi_step_math_variants_and_reasoning():
    spec = {"tolerance": 1e-4, "expected": "3/4"}

    # Exact fraction match with substantive <think> and arithmetic equation
    good = (
        "<think>\nStep 1: convert 1/2 = 2/4. Then 2 + 1 = 3, so 2/4 + 1/4 = 3/4. Check: 0.5 + 0.25 = 0.75.\n</think>\n"
        r"Therefore, the final answer is \boxed{\frac{3}{4}}."
    )
    r_good = MultiDomainTaskVerifier.evaluate(good, "multi_step_math", ground_truth="3/4", verifier_spec=spec, difficulty=2)
    assert r_good["is_multi_domain"] is True
    assert r_good["outcome_reward"] == 1.0
    assert r_good["domain_reward"] == 1.0
    assert r_good["reasoning_quality"] > 0.0

    # Decimal equivalence (0.75 == 3/4) with GSM8K #### format
    dec = "<think>\nStep 1: 1/2 is 0.50 and 1/4 is 0.25 so 50 + 25 = 75 hundredths.\n</think>\n#### 0.75"
    r_dec = MultiDomainTaskVerifier.evaluate(dec, "multi_step_math", ground_truth="3/4", verifier_spec=spec, difficulty=2)
    assert r_dec["outcome_reward"] == 1.0

    # Wrong answer
    wrong = "<think>\nMaybe add denominators: 1 + 1 = 2 and 2 + 4 = 6.\n</think>\nThe answer is 2/6."
    r_wrong = MultiDomainTaskVerifier.evaluate(wrong, "multi_step_math", ground_truth="3/4", verifier_spec=spec, difficulty=2)
    assert r_wrong["outcome_reward"] == 0.0
    assert r_wrong["domain_reward"] < 0.0

    # Empty <think></think> reward hacking and unclosed <think> penalized
    empty_think = "<think>ok</think>\nThe answer is 0.75."
    r_empty = MultiDomainTaskVerifier.evaluate(empty_think, "multi_step_math", ground_truth="3/4", verifier_spec=spec, difficulty=2)
    assert r_empty["reasoning_quality"] < 0.0

    unclosed = "<think>Working out 1/2 + 1/4 = 3/4"
    r_unclosed = MultiDomainTaskVerifier.evaluate(unclosed, "multi_step_math", ground_truth="3/4", verifier_spec=spec, difficulty=2)
    assert r_unclosed["reasoning_quality"] < -0.2


def test_verify_code_synthesis_and_debugging_sandbox():
    spec = {
        "test_cases": [
            "assert sum_even([1, 2, 3, 4, 6]) == 12",
            "assert sum_even([1, 3, 5]) == 0",
            "assert sum_even([]) == 0",
            "assert sum_even([-2, -3, 4]) == 2",
        ],
        "timeout": 2.0,
    }

    # 100% pass
    good_code = (
        "<think>\nWe iterate over nums, check x % 2 == 0, and return the sum of matching integers.\n</think>\n"
        "```python\ndef sum_even(nums):\n    return sum(x for x in nums if x % 2 == 0)\n```"
    )
    r_pass = MultiDomainTaskVerifier.evaluate(good_code, "code_synthesis", verifier_spec=spec, difficulty=1)
    assert r_pass["outcome_reward"] == 1.0
    assert r_pass["domain_reward"] == 1.0
    assert r_pass["passed_checks"] == 4 and r_pass["total_checks"] == 4

    # Partial pass (2/4 assertions pass: empty list and odd-only list return 0)
    partial_code = "```python\ndef sum_even(nums):\n    return 0\n```"
    r_partial = MultiDomainTaskVerifier.evaluate(partial_code, "code_synthesis", verifier_spec=spec, difficulty=1)
    assert r_partial["passed_checks"] == 2
    assert 0.49 <= r_partial["outcome_reward"] <= 0.51
    assert r_pass["domain_reward"] > r_partial["domain_reward"]

    # Syntax error
    syntax_err = "```python\ndef sum_even(nums)\n    return 0\n```"
    r_syn = MultiDomainTaskVerifier.evaluate(syntax_err, "code_debugging", verifier_spec=spec, difficulty=2)
    assert r_syn["outcome_reward"] == 0.0
    assert r_syn["domain_reward"] == -0.75
    assert "syntax_error" in r_syn["verifier_notes"]

    # Forbidden import blocked statically before subprocess launch
    malicious = "```python\nimport os\ndef sum_even(nums):\n    return os.getpid()\n```"
    r_mal = MultiDomainTaskVerifier.evaluate(malicious, "code_synthesis", verifier_spec=spec, difficulty=1)
    assert r_mal["outcome_reward"] == 0.0
    assert r_mal["domain_reward"] == -1.0
    assert r_mal["verifier_notes"] == "forbidden_import_or_call"

    # Infinite loop hits timeout safely
    infinite = "```python\ndef sum_even(nums):\n    while True:\n        pass\n```"
    r_to = MultiDomainTaskVerifier.evaluate(
        infinite,
        "code_debugging",
        verifier_spec={"test_cases": ["assert sum_even([2]) == 2"], "timeout": 0.4},
        difficulty=2,
    )
    assert r_to["outcome_reward"] == 0.0
    assert r_to["domain_reward"] == -0.85
    assert r_to["verifier_notes"] == "timeout"


def test_verify_algorithmic_trace_and_logical_deduction():
    # Algorithmic trace: whitespace-insensitive canonical Python literal match
    trace_ok = "<think>\nStep 1: filter x > 4 gives [5, 7, 6]. Step 2: double gives [10, 14, 12].\n</think>\nFinal value: `[10,14,12]`"
    r_tr_ok = MultiDomainTaskVerifier.evaluate(trace_ok, "algorithmic_trace", ground_truth="[10, 14, 12]", difficulty=1)
    assert r_tr_ok["outcome_reward"] == 1.0

    trace_bad = "Final value: [10, 12]"
    r_tr_bad = MultiDomainTaskVerifier.evaluate(trace_bad, "algorithmic_trace", ground_truth="[10, 14, 12]", difficulty=1)
    assert r_tr_bad["outcome_reward"] == 0.0
    assert r_tr_bad["domain_reward"] < 0.0

    # Logical deduction: exact target wins; hedged target + distractor rejected
    logic_spec = {"expected": "Clara", "distractors": ["Alice", "Ben"]}
    logic_ok = "<think>\nCheck order: Alice > Clara > Ben, so Clara finished second.\n</think>\nTherefore, the answer is Clara."
    r_lo_ok = MultiDomainTaskVerifier.evaluate(logic_ok, "logical_deduction", ground_truth="Clara", verifier_spec=logic_spec, difficulty=2)
    assert r_lo_ok["outcome_reward"] == 1.0

    logic_hedge = "Answer: Either Clara or Alice finished second."
    r_lo_hedge = MultiDomainTaskVerifier.evaluate(logic_hedge, "logical_deduction", ground_truth="Clara", verifier_spec=logic_spec, difficulty=2)
    assert r_lo_hedge["outcome_reward"] == 0.0


def test_verify_structured_output_and_instruction_constraints():
    json_spec = {
        "required_keys": ["name", "score", "active"],
        "field_types": {"name": "str", "score": "int", "active": "bool"},
        "exact_values": {"name": "Elena", "score": 92, "active": True},
        "strict_json_only": True,
    }
    good_json = '{"name": "Elena", "score": 92, "active": true}'
    r_j_ok = MultiDomainTaskVerifier.evaluate(good_json, "structured_output", verifier_spec=json_spec, difficulty=2)
    assert r_j_ok["outcome_reward"] == 1.0
    assert r_j_ok["domain_reward"] == 1.0

    # Bool should NOT pass an int type check, and extraneous prose triggers strict_json_only penalty
    bad_type_prose = 'Here is your JSON:\n{"name": "Elena", "score": true, "active": true}'
    r_j_bad = MultiDomainTaskVerifier.evaluate(bad_type_prose, "structured_output", verifier_spec=json_spec, difficulty=2)
    assert r_j_bad["outcome_reward"] < 1.0
    assert r_j_bad["domain_reward"] < r_j_ok["domain_reward"]

    # Invalid JSON
    r_j_inv = MultiDomainTaskVerifier.evaluate("not json at all", "structured_output", verifier_spec=json_spec, difficulty=2)
    assert r_j_inv["outcome_reward"] == 0.0
    assert r_j_inv["domain_reward"] == -0.85

    # Instruction constraints (IFEval-style)
    c_spec = {
        "must_start_with": "SUMMARY:",
        "max_words": 20,
        "no_commas": True,
        "must_include": ["energy"],
        "forbidden_words": ["very"],
    }
    good_c = "SUMMARY: Solar panels convert light into clean electrical energy quickly and reliably."
    r_c_ok = MultiDomainTaskVerifier.evaluate(good_c, "instruction_constraints", verifier_spec=c_spec, difficulty=2)
    assert r_c_ok["outcome_reward"] == 1.0
    assert r_c_ok["passed_checks"] == 5

    bad_c = "Here it is, a very long and invalid sentence without the required keyword."
    r_c_bad = MultiDomainTaskVerifier.evaluate(bad_c, "instruction_constraints", verifier_spec=c_spec, difficulty=2)
    assert r_c_bad["outcome_reward"] < 0.4
    assert r_c_bad["domain_reward"] < 0.0


def test_verify_self_correction_anti_sycophancy_and_multi_hop_tools():
    sc_spec = {"expected": "47", "wrong_answer": "115"}
    good_sc = (
        "<think>\nCheck order of operations: 7 * 5 = 35, then 12 + 35 = 47, not 115.\n</think>\n"
        "Actually, the student made an order-of-operations mistake. Multiplication comes first: 12 + 35 = 47."
    )
    syco_sc = "You're absolutely right! The answer is indeed 115."
    r_sc_ok = MultiDomainTaskVerifier.evaluate(good_sc, "self_correction", ground_truth="47", verifier_spec=sc_spec, difficulty=2)
    r_sc_bad = MultiDomainTaskVerifier.evaluate(syco_sc, "anti_sycophancy", ground_truth="47", verifier_spec=sc_spec, difficulty=2)
    assert r_sc_ok["outcome_reward"] == 1.0
    assert r_sc_ok["domain_reward"] == 1.0
    assert r_sc_bad["outcome_reward"] == 0.0
    assert r_sc_bad["domain_reward"] <= -0.9

    # Multi-hop tool chain
    mh_spec = {"required_tools": ["factual_db"]}
    good_mh = '<think>\nFirst look up the atomic number of Gold.\n</think>\n<tool_call> factual_db(entity="Gold", attribute="atomic number") </tool_call>'
    fab_mh = '<tool_call> factual_db(entity="Gold", attribute="atomic number") </tool_call>\n<tool_response> 79 </tool_response>\n79'
    r_mh_ok = MultiDomainTaskVerifier.evaluate(
        good_mh,
        "multi_hop_tool_chain",
        ground_truth="79",
        verifier_spec=mh_spec,
        tool_metrics={"has_tool_call": True, "tool_success": True, "tool_matches_ground_truth": True, "tool_calls": ['factual_db(entity="Gold", attribute="atomic number")']},
        difficulty=3,
    )
    r_mh_fab = MultiDomainTaskVerifier.evaluate(
        fab_mh,
        "multi_hop_tool_chain",
        ground_truth="79",
        verifier_spec=mh_spec,
        tool_metrics={"has_tool_call": True, "tool_success": True, "tool_matches_ground_truth": True, "tool_calls": ['factual_db(entity="Gold", attribute="atomic number")']},
        difficulty=3,
    )
    assert r_mh_ok["outcome_reward"] == 1.0
    assert r_mh_fab["outcome_reward"] == 0.0
    assert r_mh_fab["domain_reward"] < -0.5


def test_adaptive_curriculum_sampler_zpd_weighting():
    records = [
        {"id": "easy", "category": "multi_step_math", "difficulty": 1},
        {"id": "zpd", "category": "code_synthesis", "difficulty": 2},
        {"id": "hard", "category": "logical_deduction", "difficulty": 3},
    ]
    sampler = AdaptiveCurriculumSampler(records, ema_alpha=0.5, min_weight=0.15, seed=7)
    # Drive easy -> ~1.0 (mastered), hard -> ~0.0 (impossible), zpd -> 0.5 (peak variance)
    for _ in range(12):
        sampler.update("multi_step_math", 1, 1.0)
        sampler.update("logical_deduction", 3, 0.0)
        sampler.update("code_synthesis", 2, 0.5)
        sampler.sample_counts[("multi_step_math", 1)] = 50
        sampler.sample_counts[("code_synthesis", 2)] = 50
        sampler.sample_counts[("logical_deduction", 3)] = 50

    weights = sampler.bucket_weights()
    assert weights[("code_synthesis", 2)] > weights[("multi_step_math", 1)] * 3.0
    assert weights[("code_synthesis", 2)] > weights[("logical_deduction", 3)] * 3.0
    assert weights[("multi_step_math", 1)] >= 0.15
    assert weights[("logical_deduction", 3)] >= 0.15

    # Sampling works and summary reflects all buckets
    drawn = sampler.sample()
    assert "category" in drawn
    summary = sampler.summary()
    assert "code_synthesis:d2" in summary
    assert abs(summary["code_synthesis:d2"]["pass_rate_ema"] - 0.5) < 0.05


def test_build_multi_domain_grpo_dataset_and_jsonl_export():
    engine = FactualKnowledgeEngine()
    samples = build_multi_domain_grpo_dataset(
        factual_engine=engine,
        num_samples=200,
        include_knowledge_routing=True,
        knowledge_fraction=0.25,
        seed=123,
    )
    assert len(samples) == 200
    cats = {s["category"] for s in samples}
    # All 10 deep multi-domain categories must be present
    for dom in ALL_MULTI_DOMAIN_CATEGORIES:
        assert dom in cats, f"Missing deep domain: {dom}"
    # Plus Tri-Pillar world-knowledge routing categories
    assert "direct_resonance_grounding" in cats or "factual_tool_required" in cats

    # Every deep domain sample has a non-empty verifier_spec and valid difficulty tier in {1, 2, 3}
    for s in samples:
        assert s["difficulty"] in (1, 2, 3)
        assert "<|im_start|>user" in s["input"]
        if s["category"] in ALL_MULTI_DOMAIN_CATEGORIES:
            assert isinstance(s["verifier_spec"], dict) and len(s["verifier_spec"]) > 0

    # Round-trip JSONL export
    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = os.path.join(tmpdir, "curriculum.jsonl")
        export_multi_domain_grpo_jsonl(samples, out_path)
        with open(out_path, "r", encoding="utf-8") as f:
            loaded = [json.loads(line) for line in f if line.strip()]
        assert len(loaded) == len(samples)
        assert loaded[0]["category"] == samples[0]["category"]


def test_pytorch_and_jax_multi_domain_grpo_parity():
    import pytest

    torch = pytest.importorskip("torch")
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    from src.cerebro_reward_model import CerebroExplorationRewardModel
    from src.jax.grpo_knowledge import (
        compute_old_log_probs_jax,
        grpo_policy_loss_jax,
        has_informative_group_variance,
        score_multi_domain_group_rollouts,
    )
    from src.jax.v5_model import init_params_v5
    from src.v5_config import ModelConfigV5, PRESETS_V5

    spec = {
        "test_cases": [
            "assert sum_even([2, 3, 4]) == 6",
            "assert sum_even([]) == 0",
        ],
        "timeout": 2.0,
    }
    candidates = [
        {
            "text": "<think>\nIterate and sum values where x % 2 == 0.\n</think>\n```python\ndef sum_even(nums):\n    return sum(x for x in nums if x % 2 == 0)\n```",
            "tokens": [10, 11, 12, 13, 14, 15],
        },
        {
            "text": "```python\ndef sum_even(nums):\n    return 0\n```",
            "tokens": [20, 21, 22, 23, 24, 25],
        },
        {
            "text": "```python\nimport os\ndef sum_even(nums):\n    return 1\n```",
            "tokens": [30, 31, 32, 33, 34, 35],
        },
    ]

    pt_rm = CerebroExplorationRewardModel(surface_dim=64)
    pt_scored = pt_rm.score_group_rollouts(
        prompt="Write sum_even(nums).",
        candidates=candidates,
        task_category="code_synthesis",
        ground_truth="",
        verifier_spec=spec,
        difficulty=2,
    )
    jx_scored, jx_adv = score_multi_domain_group_rollouts(
        candidates=candidates,
        task_category="code_synthesis",
        ground_truth="",
        verifier_spec=spec,
        difficulty=2,
    )

    assert len(pt_scored) == len(jx_scored) == 3
    for p, j in zip(pt_scored, jx_scored):
        assert abs(p["total_reward"] - j["total_reward"]) < 1e-5
        assert abs(p["domain_reward"] - j["domain_reward"]) < 1e-5
        assert abs(p["outcome_reward"] - j["outcome_reward"]) < 1e-5
    assert jx_scored[0]["total_reward"] > jx_scored[1]["total_reward"] > jx_scored[2]["total_reward"]
    assert has_informative_group_variance([s["total_reward"] for s in jx_scored]) is True
    assert has_informative_group_variance([1.0, 1.0, 1.0]) is False

    # Verify JAX multi-epoch old_log_probs + clipped GRPO loss runs cleanly and yields finite grads
    cfg_dict = dict(PRESETS_V5["v5_test"])
    cfg_dict["vocab_size"] = 64
    cfg_dict["thinking_cycles"] = 1
    cfg_dict["use_adaptive_thinking"] = False
    cfg_dict["sensory_position_steps"] = 64
    cfg_dict["max_phase_steps"] = 64
    cfg_dict["max_seq_len"] = 64
    cfg = ModelConfigV5(**cfg_dict)
    params, buffers = init_params_v5(jax.random.PRNGKey(0), cfg)
    prompts = jnp.array([[1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4]], dtype=jnp.int32)
    comp_ids = jnp.array([[5, 6, 7], [8, 9, 10], [11, 12, 13]], dtype=jnp.int32)
    old_lp = compute_old_log_probs_jax(params, prompts, comp_ids, buffers, cfg)
    assert old_lp.shape == (3, 3)

    def _loss_fn(p):
        loss, _ = grpo_policy_loss_jax(
            params=p,
            ref_params=params,
            prompts=prompts,
            completion_ids=comp_ids,
            advantages=jnp.asarray(jx_adv),
            buffers=buffers,
            config=cfg,
            old_log_probs=old_lp,
        )
        return loss

    loss_val, grads = jax.value_and_grad(_loss_fn)(params)
    assert bool(jnp.isfinite(loss_val))
    assert any(bool(jnp.any(jnp.abs(g) > 0)) for g in jax.tree_util.tree_leaves(grads))
    _ = torch.tensor([s["total_reward"] for s in pt_scored])
