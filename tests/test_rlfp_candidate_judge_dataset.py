import json
import os

from scripts.build_rlfp_candidate_judge_dataset import (
    build_interaction_record,
    compute_rlfp_reward,
    export_kaggle_dataset,
    parse_judge_feedback,
    verify_candidate_deterministically,
)


def test_all_failure_group_preserves_rlfp_signal():
    item = {
        "id": "math_01",
        "category": "multi_step_math",
        "difficulty": 1,
        "prompt": "What is 14 * 6?",
        "input": "<|im_start|>user\nWhat is 14 * 6?<|im_end|>\n<|im_start|>assistant\n",
        "ground_truth": "84",
        "verifier_spec": {"expected": "84", "tolerance": 1e-4},
    }

    # Both candidates fail outcome, but candidate A has structured <think> steps while B is empty/broken
    cand_a = "<think>14 * 6 = 80 + 4? Let me check: 10*6=60, 4*6=20.</think>\n80"
    cand_b = "999"

    det_a = verify_candidate_deterministically(cand_a, item)
    det_b = verify_candidate_deterministically(cand_b, item)
    assert det_a["outcome_reward"] == 0.0
    assert det_b["outcome_reward"] == 0.0

    jfb_a = parse_judge_feedback(
        '{"verdict": "FAIL", "process_score": 0.65, "failure_mode": "arithmetic_error", "critique": "4*6 is 24, not 20."}',
        outcome_reward=det_a["outcome_reward"],
    )
    jfb_b = parse_judge_feedback(
        '{"verdict": "FAIL", "process_score": 0.05, "failure_mode": "hallucination", "critique": "No reasoning steps."}',
        outcome_reward=det_b["outcome_reward"],
    )

    r_a = compute_rlfp_reward(det_a["outcome_reward"], jfb_a["process_score"], det_a["reasoning_quality"])
    r_b = compute_rlfp_reward(det_b["outcome_reward"], jfb_b["process_score"], det_b["reasoning_quality"])
    assert r_a > r_b

    rec = build_interaction_record(
        item,
        [
            {"text": cand_a, **det_a, **jfb_a, "rlfp_reward": r_a},
            {"text": cand_b, **det_b, **jfb_b, "rlfp_reward": r_b},
        ],
    )
    assert rec["has_failure"] is True
    assert rec["has_pass"] is False
    assert rec["chosen"] == cand_a
    assert rec["rejected"] == cand_b
    assert set(rec["failure_modes"]) == {"arithmetic_error", "hallucination"}


def test_export_kaggle_dataset_writes_metadata_and_jsonl(tmp_path):
    out_dir = str(tmp_path / "kaggle_rlfp")
    interactions = [{"id": "1", "prompt": "Test", "candidates": []}]
    jsonl_path = export_kaggle_dataset(
        output_dir=out_dir,
        interactions=interactions,
        kaggle_slug="ajit/cerebro-v5-rlfp",
        push_to_kaggle=False,
    )
    assert os.path.exists(jsonl_path)
    meta_path = os.path.join(out_dir, "dataset-metadata.json")
    assert os.path.exists(meta_path)
    meta = json.load(open(meta_path, "r", encoding="utf-8"))
    assert meta["id"] == "ajit/cerebro-v5-rlfp"
