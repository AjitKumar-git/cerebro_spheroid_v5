"""
Tests for CerebroSpheroid V5 Exploration Reward Model
====================================================
Verifies:
1. RunningMeanStd (Welford's online normalization)
2. CerebroCuriosityRND (Representation novelty & familiarity decay via predictor updates)
3. ConcentricManifoldExplorer (Shell effective rank, radial flow, and entropy bonuses)
4. TrajectoryDiversityEvaluator (Intra-group leave-one-out n-gram and embedding dispersion)
5. ProcessVerificationEvaluator (Hypothesis exploration, step verification, ground truth extraction)
6. AntiDegenerationGuardrails (Repetition loops and length bounds)
7. CerebroExplorationRewardModel (End-to-end composite rollout scoring, group scoring, save/load)
"""

import os
import tempfile
import torch
import pytest

from src.cerebro_reward_model import (
    RunningMeanStd,
    RNDTargetNetwork,
    RNDPredictorNetwork,
    CerebroCuriosityRND,
    ConcentricManifoldExplorer,
    TrajectoryDiversityEvaluator,
    ProcessVerificationEvaluator,
    ToolExecutionEvaluator,
    ProtocolAndFormattingEvaluator,
    AntiDegenerationGuardrails,
    CerebroExplorationRewardModel,
)


def test_running_mean_std():
    rms = RunningMeanStd(shape=())
    x1 = torch.tensor([10.0, 20.0, 30.0])
    rms.update(x1)
    assert rms.count > 3.0
    assert torch.isclose(rms.mean, torch.tensor(20.0), atol=1e-2)

    # Normalize a batch
    x_test = torch.tensor([20.0, 50.0])
    normed = rms.normalize(x_test, clamp_min=-3.0, clamp_max=3.0)
    assert normed.shape == (2,)
    assert torch.isclose(normed[0], torch.tensor(0.0), atol=0.2)
    assert normed[1] > 0.0
    assert normed[1] <= 3.0


def test_curiosity_rnd_novelty_and_decay():
    torch.manual_seed(42)
    in_dim = 128
    out_dim = 64
    rnd = CerebroCuriosityRND(in_dim=in_dim, out_dim=out_dim, lr=1e-3)

    # Generate familiar vs novel representations
    familiar_proto = torch.randn(1, in_dim)
    familiar_states = familiar_proto + 0.05 * torch.randn(32, in_dim)
    novel_states = torch.randn(8, in_dim) + 5.0  # distinct region

    # Initial novelty
    initial_familiar_novelty = rnd.compute_novelty(familiar_states).mean().item()
    initial_novel_novelty = rnd.compute_novelty(novel_states).mean().item()
    assert initial_familiar_novelty > 0.0
    assert initial_novel_novelty > 0.0

    # Train predictor network on familiar states
    for _ in range(30):
        rnd.update_predictor(familiar_states)

    # After training, familiar states should have lower novelty error than novel states
    post_familiar_novelty = rnd.compute_novelty(familiar_states).mean().item()
    post_novel_novelty = rnd.compute_novelty(novel_states).mean().item()

    assert post_familiar_novelty < post_novel_novelty


def test_concentric_manifold_explorer_collapse_vs_rich():
    K = 16
    D = 64
    explorer = ConcentricManifoldExplorer()

    # Case 1: Degenerate collapsed state (rank 1 across all shells, no radial flow)
    base_vec = torch.randn(1, D)
    collapsed_state = base_vec.repeat(K, 1)  # [K, D] all shells identical

    metrics_collapsed = explorer.evaluate_manifold_exploration(collapsed_state)
    assert metrics_collapsed["radial_flow"] == pytest.approx(0.0, abs=1e-5)
    assert metrics_collapsed["effective_rank"] == pytest.approx(1.0, abs=0.2)

    # Case 2: Rich orthogonal multi-shell state with active radial flow
    rich_state = torch.randn(K, D)
    # Add radial wave propagation gradient
    for k in range(K):
        rich_state[k] = rich_state[k] * (1.0 + 0.1 * k)

    metrics_rich = explorer.evaluate_manifold_exploration(rich_state)
    assert metrics_rich["radial_flow"] > 0.5
    assert metrics_rich["effective_rank"] > metrics_collapsed["effective_rank"]
    assert metrics_rich["manifold_reward"] > metrics_collapsed["manifold_reward"]
    assert 0.0 <= metrics_rich["shell_entropy"] <= 1.0


def test_trajectory_diversity_evaluator():
    evaluator = TrajectoryDiversityEvaluator()

    # Identical tokens
    toks_a = [10, 20, 30, 40, 50, 60]
    toks_b = [10, 20, 30, 40, 50, 60]
    dist_same = evaluator.compute_jaccard_distance(toks_a, toks_b, n=3)
    assert dist_same == 0.0

    # Completely disjoint tokens
    toks_c = [100, 200, 300, 400, 500, 600]
    dist_diff = evaluator.compute_jaccard_distance(toks_a, toks_c, n=3)
    assert dist_diff == 1.0

    # Group diversity evaluation
    candidates_tokens = [
        [1, 2, 3, 4, 5, 6, 7],
        [1, 2, 3, 4, 5, 6, 7],  # duplicate
        [10, 20, 30, 40, 50, 60],  # novel
        [100, 200, 300, 400, 500],  # novel
    ]
    rewards = evaluator.evaluate_group_diversity(candidates_tokens)
    assert len(rewards) == 4
    # The duplicate pair (indices 0 and 1) should have lower average distance than index 2 or 3
    assert rewards[0] < rewards[2]
    assert rewards[1] < rewards[3]


def test_process_verification_evaluator():
    evaluator = ProcessVerificationEvaluator()

    # Text with hypothesis exploration and self-correction
    rich_reasoning_text = (
        "Let us consider the problem. Alternatively, another approach is to assume x = 5. "
        "Checking if substituting back into equation 1 holds: 5*2 = 10. "
        "Wait, that's incorrect because the right side is 12. Let's recompute. "
        "So x must be 6. This confirms the solution. Therefore, the answer is 6."
    )

    res = evaluator.evaluate_process_and_verification(
        text=rich_reasoning_text,
        ground_truth="6"
    )

    assert res["hypothesis_exploration"] > 0.0
    assert res["step_verification"] > 0.0
    assert res["self_correction"] > 0.0
    assert res["process_reward"] > 0.4
    assert res["outcome_reward"] == 1.0  # Extracted answer 6 matches ground truth

    # Flat rote answer without reasoning or verification
    rote_text = "The answer is 6."
    res_rote = evaluator.evaluate_process_and_verification(
        text=rote_text,
        ground_truth="6"
    )
    assert res_rote["hypothesis_exploration"] == 0.0
    assert res_rote["step_verification"] == 0.0
    assert res_rote["self_correction"] == 0.0
    assert res_rote["process_reward"] == 0.0
    assert res_rote["outcome_reward"] == 1.0


def test_anti_degeneration_guardrails():
    guard = AntiDegenerationGuardrails()

    # Repetition loop
    stutter_tokens = [42, 99, 105] * 20  # high n-gram repetition
    rep_penalty = guard.check_repetition_penalty(stutter_tokens, n=3, threshold=0.25)
    assert rep_penalty > 0.0

    # Diverse non-repeating tokens
    diverse_tokens = list(range(100))
    no_penalty = guard.check_repetition_penalty(diverse_tokens, n=3, threshold=0.25)
    assert no_penalty == 0.0

    # Length bounds
    too_short = guard.check_length_penalty(length=5, min_len=16)
    assert too_short > 0.0

    too_long = guard.check_length_penalty(length=2000, max_len=1024)
    assert too_long > 0.0

    good_len = guard.check_length_penalty(length=128, min_len=16, max_len=1024)
    assert good_len == 0.0


def test_cerebro_exploration_reward_model_end_to_end():
    surface_dim = 128
    K = 16
    reward_model = CerebroExplorationRewardModel(
        surface_dim=surface_dim,
        rnd_out_dim=64,
        rnd_lr=1e-3,
    )

    # 1. Single trajectory score
    prompt = "What is the square root of 144?"
    response = "Let's verify: 12 * 12 = 144. This confirms the answer is 12."
    token_ids = list(range(1, 35))
    hidden_repr = torch.randn(surface_dim)
    concentric_state = torch.randn(K, surface_dim)

    score_dict = reward_model.score_single_trajectory(
        prompt=prompt,
        response_text=response,
        token_ids=token_ids,
        hidden_representation=hidden_repr,
        concentric_state=concentric_state,
        ground_truth="12",
    )

    assert "total_reward" in score_dict
    assert score_dict["outcome_reward"] == 1.0
    assert score_dict["process_reward"] > 0.0
    assert score_dict["curiosity_novelty"] > 0.0
    assert score_dict["manifold_exploration"] > 0.0
    assert score_dict["penalty"] == 0.0

    # 2. Group rollouts scoring (GRPO style)
    candidates = [
        {
            "text": "The answer is 12.",
            "tokens": [1, 2, 3, 4],  # too short
            "hidden": torch.randn(surface_dim),
            "state": torch.randn(K, surface_dim),
        },
        {
            "text": "Alternatively, suppose 12 * 12 = 144. Checking if true. The answer is 12.",
            "tokens": list(range(10, 45)),
            "hidden": torch.randn(surface_dim),
            "state": torch.randn(K, surface_dim),
        },
        {
            "text": "Suppose x = 11, 11*11=121. Wait, that contradicts 144. Let's recompute: 12*12=144. The answer is 12.",
            "tokens": list(range(100, 150)),
            "hidden": torch.randn(surface_dim),
            "state": torch.randn(K, surface_dim),
        },
        {
            "text": "Gibberish repeating word word word word word word word word word.",
            "tokens": [42, 99, 105] * 15,
            "hidden": torch.randn(surface_dim),
            "state": torch.randn(K, surface_dim),
        },
    ]

    scored_group = reward_model.score_group_rollouts(
        prompt=prompt,
        candidates=candidates,
        ground_truth="12",
    )
    assert len(scored_group) == 4
    for cand_score in scored_group:
        assert "diversity_reward" in cand_score
        assert "total_reward" in cand_score

    # Candidate 2 (with exploration and verification) should score higher than candidate 0 (too short)
    # and candidate 3 (repeating gibberish)
    assert scored_group[2]["total_reward"] > scored_group[0]["total_reward"]
    assert scored_group[2]["total_reward"] > scored_group[3]["total_reward"]

    # 3. Curiosity Predictor State Updates
    loss = reward_model.update_curiosity_with_visited_states(torch.randn(16, surface_dim))
    assert isinstance(loss, float)
    assert loss >= 0.0

    # 4. Checkpoint Save and Load
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
        ckpt_path = tmp.name

    try:
        reward_model.save_checkpoint(ckpt_path)
        assert os.path.exists(ckpt_path)

        new_model = CerebroExplorationRewardModel(surface_dim=surface_dim, rnd_out_dim=64)
        new_model.load_checkpoint(ckpt_path)

        # Check parameter equality
        for p1, p2 in zip(reward_model.curiosity_rnd.predictor.parameters(), new_model.curiosity_rnd.predictor.parameters()):
            assert torch.allclose(p1, p2)
        assert torch.allclose(reward_model.curiosity_rnd.running_stats.mean, new_model.curiosity_rnd.running_stats.mean)
    finally:
        if os.path.exists(ckpt_path):
            os.remove(ckpt_path)


def test_grpo_loss_computation_and_policy_gradient():
    from scripts.train_cerebro_grpo_exploration import compute_grpo_loss
    from src.spheroid_v5 import CerebroSpheroidV5, ModelConfigV5, PRESETS_V5

    cfg = ModelConfigV5(**PRESETS_V5['v5_small'])
    cfg.use_rope = False
    cfg.top_k_resonance = 0

    policy = CerebroSpheroidV5(cfg)
    ref = CerebroSpheroidV5(cfg)
    ref.eval()

    G = 4
    L_p = 8
    L_c = 12

    prompt_ids = torch.randint(1, 1000, (G, L_p))
    completion_ids = torch.randint(1, 1000, (G, L_c))
    advantages = torch.tensor([1.5, -0.5, 0.2, -1.2])

    loss, metrics = compute_grpo_loss(
        policy_model=policy,
        ref_model=ref,
        prompt_ids=prompt_ids,
        completion_ids=completion_ids,
        advantages=advantages,
        clip_ratio=0.20,
        kl_coef=0.04,
        pad_id=0,
    )

    assert torch.is_tensor(loss)
    assert not torch.isnan(loss)
    assert not torch.isinf(loss)
    assert "policy_loss" in metrics
    assert "kl_div" in metrics
    assert "mean_ratio" in metrics

    # Verify backward pass computes valid finite gradients
    loss.backward()
    has_grad = False
    for p in policy.parameters():
        if p.grad is not None:
            assert torch.all(torch.isfinite(p.grad))
            has_grad = True
    assert has_grad


def test_tool_execution_evaluator():
    evaluator = ToolExecutionEvaluator()

    # 1. Matching calculator tool execution
    cand_match = (
        "Calling the calculator to compute 17 * 24 + 85...\n"
        "<tool_call>calc(17 * 24 + 85)</tool_call>\n"
        "Waiting for tool execution..."
    )
    res_match = evaluator.evaluate_tool_execution(cand_match, ground_truth="493")
    assert res_match["has_tool_call"] is True
    assert res_match["tool_success"] is True
    assert res_match["tool_matches_ground_truth"] is True
    assert res_match["tool_reward"] == 1.0

    # 2. Non-crashing factual tool execution
    cand_factual = "<tool_call>factual('capital of Germany')</tool_call>"
    res_factual = evaluator.evaluate_tool_execution(cand_factual, ground_truth="Berlin")
    assert res_factual["has_tool_call"] is True
    assert res_factual["tool_success"] is True
    assert res_factual["tool_matches_ground_truth"] is True

    # 3. Errored / unparseable tool call
    cand_err = "<tool_call>calc(///invalid syntax///)</tool_call>"
    res_err = evaluator.evaluate_tool_execution(cand_err, ground_truth="42")
    assert res_err["has_tool_call"] is True
    assert res_err["tool_success"] is False
    assert res_err["tool_reward"] < 0.0

    # 4. No tool call
    cand_none = "The answer is simply 42 without any external tools."
    res_none = evaluator.evaluate_tool_execution(cand_none, ground_truth="42")
    assert res_none["has_tool_call"] is False
    assert res_none["tool_reward"] == 0.0


def test_protocol_and_formatting_evaluator():
    evaluator = ProtocolAndFormattingEvaluator()

    # 1. Compliant 3-tier formatting with temporal, waiting, and grounded phrasing
    good_text = (
        "<think>Let's evaluate the prompt and prepare the tool.</think>\n"
        "Calling the calculator to compute this. Waiting for tool response...\n"
        "<tool_call>calc(400 * 0.35)</tool_call>\n"
        "<tool_response>140</tool_response>\n"
        "The tool has responded. Calling the calculator yielded 140, so the answer is 140."
    )
    res_good = evaluator.evaluate_protocol_and_formatting(good_text)
    assert res_good["format_reward"] > 0.5
    assert res_good["balanced_tags"] > 0.0
    assert res_good["temporal_cues"] > 0.0
    assert res_good["waiting_cues"] > 0.0
    assert res_good["grounded_phrasing"] > 0.0
    assert res_good["unbalanced_penalty"] == 0.0
    assert res_good["legacy_tag_penalty"] == 0.0

    # 2. Unbalanced / legacy tags
    bad_text = (
        "<think>Unclosed thinking block\n"
        "<tool_use>calc(10 + 5)</tool_use>\n"
        "<observation>15</observation>"
    )
    res_bad = evaluator.evaluate_protocol_and_formatting(bad_text)
    assert res_bad["unbalanced_penalty"] > 0.0
    assert res_bad["legacy_tag_penalty"] > 0.0
    assert res_bad["format_reward"] < 0.0


def test_task_specific_grpo_reward_routing():
    reward_model = CerebroExplorationRewardModel(surface_dim=64, rnd_out_dim=32)

    # 1. tool_calling with synthetic tool (db_lookup) + penalty for hallucinating <tool_response>
    good_tc = (
        "Calling the database to look up sensor_hub_62...\n"
        "<tool_call> db_lookup('sensor_hub_62') </tool_call>\n"
        "Waiting for tool execution..."
    )
    hallucinated_tc = (
        "<tool_call> db_lookup('sensor_hub_62') </tool_call>\n"
        "<tool_response> DELTA-884 </tool_response>\n"
        "The tool has responded. The answer is DELTA-884."
    )
    res_good_tc = reward_model.score_single_trajectory(
        prompt="Look up sensor_hub_62",
        response_text=good_tc,
        token_ids=list(range(20)),
        task_category="tool_calling",
        expected_tool_call="db_lookup('sensor_hub_62')",
    )
    res_hall_tc = reward_model.score_single_trajectory(
        prompt="Look up sensor_hub_62",
        response_text=hallucinated_tc,
        token_ids=list(range(20)),
        task_category="tool_calling",
        expected_tool_call="db_lookup('sensor_hub_62')",
    )
    assert res_good_tc["tool_success"] is True
    assert res_good_tc["tool_matches_ground_truth"] is True
    assert res_good_tc["outcome_reward"] == 1.0
    assert res_good_tc["format_reward"] > res_hall_tc["format_reward"]
    assert res_good_tc["total_reward"] > res_hall_tc["total_reward"]

    # 2. sensory_kv_needle_grounding (tool already ran in prompt; grounded answer wins)
    good_kv = "The tool has responded. The answer is DELTA-884."
    redundant_kv = "<tool_call>db_lookup('sensor_hub_62')</tool_call> Waiting for tool response..."
    res_good_kv = reward_model.score_single_trajectory(
        prompt="Look up sensor_hub_62",
        response_text=good_kv,
        token_ids=list(range(20)),
        ground_truth="DELTA-884",
        task_category="sensory_kv_needle_grounding",
    )
    res_red_kv = reward_model.score_single_trajectory(
        prompt="Look up sensor_hub_62",
        response_text=redundant_kv,
        token_ids=list(range(20)),
        ground_truth="DELTA-884",
        task_category="sensory_kv_needle_grounding",
    )
    assert res_good_kv["outcome_reward"] == 1.0
    assert res_good_kv["total_reward"] > res_red_kv["total_reward"]

    # 3. pulsating_waiting_loop (must wait, not fabricate tool_call or answer)
    good_wait = "Still waiting for the tool to respond. The background process is running."
    bad_wait = "<tool_call>factual('capital')</tool_call> The answer is Berlin."
    res_good_wait = reward_model.score_single_trajectory(
        prompt="Has the tool responded yet?",
        response_text=good_wait,
        token_ids=list(range(20)),
        task_category="pulsating_waiting_loop",
    )
    res_bad_wait = reward_model.score_single_trajectory(
        prompt="Has the tool responded yet?",
        response_text=bad_wait,
        token_ids=list(range(20)),
        task_category="pulsating_waiting_loop",
    )
    assert res_good_wait["outcome_reward"] == 1.0
    assert res_bad_wait["outcome_reward"] == 0.0
    assert res_good_wait["total_reward"] > res_bad_wait["total_reward"]

    # 4. factual_conceptual (paraphrased overlap gets >0 outcome reward, no tool bias)
    ref_concept = (
        "A transformer uses self-attention by projecting input embeddings into queries, keys, and values, "
        "computing scaled dot-product compatibility scores and taking a softmax-weighted sum."
    )
    good_concept = (
        "Self-attention projects embeddings into queries, keys, and values, "
        "then computes scaled dot-product scores with softmax weights."
    )
    res_concept = reward_model.score_single_trajectory(
        prompt="How does self-attention work?",
        response_text=good_concept,
        token_ids=list(range(20)),
        ground_truth=ref_concept,
        task_category="factual_conceptual",
    )
    assert res_concept["outcome_reward"] > 0.5


def test_load_exploration_dataset_task_filtering():
    from scripts.train_cerebro_grpo_exploration import load_exploration_dataset

    ds_path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "data",
        "consolidated",
        "02_agentic_tools",
        "agentic_tools_sensory_grounded.jsonl",
    )
    if not os.path.exists(ds_path):
        pytest.skip("Consolidated dataset not present")

    tc_recs = load_exploration_dataset(ds_path, max_samples=50, categories=["tool_calling"])
    assert len(tc_recs) > 0
    assert all(r["category"] == "tool_calling" for r in tc_recs)
    assert all(not r["ground_truth"].startswith("[Unknown Tool:") for r in tc_recs)
    assert any(r["expected_tool_call"] for r in tc_recs)

    wait_recs = load_exploration_dataset(ds_path, max_samples=50, categories=["pulsating_waiting_loop"])
    assert len(wait_recs) > 0
    assert all(r["category"] == "pulsating_waiting_loop" for r in wait_recs)
    assert all(r["ground_truth"] == "" for r in wait_recs)


def test_unsloth_inspired_reward_shaping_and_tag_guards():
    # 1. Word-boundary GT matching: "7" must not match "17" as exact outcome=1.0
    res_fp = ProcessVerificationEvaluator.evaluate_process_and_verification(
        text="We have 17 items, so the answer is 17.",
        ground_truth="7",
    )
    assert res_fp["outcome_reward"] < 1.0
    assert res_fp["outcome_reward"] == pytest.approx(0.15)  # numeric-type shaping

    res_exact = ProcessVerificationEvaluator.evaluate_process_and_verification(
        text="We have 7 items, so the answer is 7.",
        ground_truth="7",
    )
    assert res_exact["outcome_reward"] == 1.0

    # 2. Exact-1 tag count & ordering
    clean_ordered = "<think>Plan step</think>\nCalling the calculator...\n<tool_call>calc(2+2)</tool_call>"
    dup_spam = "<think>A</think><think>B</think>\n<tool_call>calc(2+2)</tool_call>"
    reversed_order = "<tool_call>calc(2+2)</tool_call>\n<think>Late thought</think>"

    r_clean = ProtocolAndFormattingEvaluator.evaluate_protocol_and_formatting(clean_ordered, task_category="tool_calling")
    r_dup = ProtocolAndFormattingEvaluator.evaluate_protocol_and_formatting(dup_spam, task_category="tool_calling")
    r_rev = ProtocolAndFormattingEvaluator.evaluate_protocol_and_formatting(reversed_order, task_category="tool_calling")

    assert r_clean["format_reward"] > r_dup["format_reward"]
    assert r_clean["format_reward"] > r_rev["format_reward"]

    # 3. Trailing-chatter penalty after </tool_call> on tool_calling
    chatter = clean_ordered + " " + ("extra rambling text " * 15)
    r_chatter = ProtocolAndFormattingEvaluator.evaluate_protocol_and_formatting(chatter, task_category="tool_calling")
    assert r_clean["format_reward"] > r_chatter["format_reward"]


def test_lexical_dictionary_grpo_verifier_and_dataset():
    from src.grpo_verifiers import MultiDomainTaskVerifier
    from scripts.build_multi_domain_grpo_dataset import build_multi_domain_grpo_dataset

    reward_model = CerebroExplorationRewardModel(surface_dim=64, rnd_out_dim=32)

    # D1: Antonym with trap word
    good_ant = reward_model.score_single_trajectory(
        prompt="What is an antonym of 'hot'?",
        response_text="The antonym is cold.",
        token_ids=list(range(10, 30)),
        ground_truth="cold",
        task_category="lexical_dictionary",
        verifier_spec={"subtask": "antonym", "word": "hot", "acceptable_answers": ["cold"], "excluded_words": ["scorching"]},
        difficulty=1,
    )
    trap_ant = reward_model.score_single_trajectory(
        prompt="What is an antonym of 'hot'?",
        response_text="The antonym is scorching.",
        token_ids=list(range(10, 30)),
        ground_truth="cold",
        task_category="lexical_dictionary",
        verifier_spec={"subtask": "antonym", "word": "hot", "acceptable_answers": ["cold"], "excluded_words": ["scorching"]},
        difficulty=1,
    )
    assert good_ant["outcome_reward"] == 1.0
    assert trap_ant["outcome_reward"] == 0.0
    assert good_ant["total_reward"] > trap_ant["total_reward"]

    # D2: Definition / affix meaning
    res_def = MultiDomainTaskVerifier.evaluate(
        text="<think>Analyze morpheme meaning.</think> The prefix 'un-' means not or the opposite of.",
        task_category="lexical_dictionary",
        ground_truth="Not; contrary to; opposite of.",
        verifier_spec={"subtask": "affix_meaning", "word": "un-", "required_keywords": ["not", "contrary", "opposite"]},
        difficulty=2,
    )
    assert res_def["is_multi_domain"] is True
    assert res_def["outcome_reward"] == 1.0

    # D3: Define and use in an illustrative sentence
    res_d3_good = MultiDomainTaskVerifier.evaluate(
        text=(
            "<think>Ephemeral is an adjective meaning brief.</think>\n"
            "Ephemeral means lasting for a very short time or transitory. "
            "For example, desert wildflowers are ephemeral after a brief spring rain."
        ),
        task_category="lexical_dictionary",
        ground_truth="lasting for a very short time; transitory",
        verifier_spec={"subtask": "define_and_use", "word": "ephemeral", "required_keywords": ["short", "time", "transitory"]},
        difficulty=3,
    )
    res_d3_no_ex = MultiDomainTaskVerifier.evaluate(
        text="It means lasting for a very short time or transitory.",
        task_category="lexical_dictionary",
        ground_truth="lasting for a very short time; transitory",
        verifier_spec={"subtask": "define_and_use", "word": "ephemeral", "required_keywords": ["short", "time", "transitory"]},
        difficulty=3,
    )
    assert res_d3_good["outcome_reward"] == 1.0
    assert res_d3_good["outcome_reward"] > res_d3_no_ex["outcome_reward"]

    # Dataset builder generates D1, D2, D3 lexical_dictionary records from expanded bank
    from scripts.build_multi_domain_grpo_dataset import _CURATED_DICTIONARY_BANK
    assert len(_CURATED_DICTIONARY_BANK) >= 100

    res_verb = MultiDomainTaskVerifier.evaluate(
        text="The past tense is drank.",
        task_category="lexical_dictionary",
        ground_truth="drank",
        verifier_spec={"subtask": "past_simple", "word": "drink", "acceptable_answers": ["drank"], "excluded_words": []},
        difficulty=1,
    )
    assert res_verb["outcome_reward"] == 1.0

    samples = build_multi_domain_grpo_dataset(
        num_samples=30,
        include_knowledge_routing=False,
        domains=["lexical_dictionary"],
        seed=7,
    )
    assert len(samples) == 30
    assert all(s["category"] == "lexical_dictionary" for s in samples)
    assert {s["difficulty"] for s in samples} == {1, 2, 3}





