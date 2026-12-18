import json

from scripts.build_dee_filtered_grpo_dataset import (
    build_verified_grpo_record,
    extract_json_object,
    filter_records_with_dee,
)


def test_extract_json_object_handles_fences():
    raw = 'Here is the JSON:\n```json\n{"prompt": "Test", "difficulty": 1}\n```'
    parsed = extract_json_object(raw)
    assert parsed == {"prompt": "Test", "difficulty": 1}


def test_build_verified_grpo_record_all_categories():
    math_rec = build_verified_grpo_record(
        {
            "prompt": "A factory produces 14 widgets per hour for 6 hours. How many widgets in total?",
            "python_solve": "print(14 * 6)",
            "difficulty": 1,
        },
        category="multi_step_math",
        idx=0,
    )
    assert math_rec is not None
    assert math_rec["ground_truth"] == "84"
    assert math_rec["verifier_spec"]["expected"] == "84"

    code_rec = build_verified_grpo_record(
        {
            "prompt": "Write a Python function `double_evens(nums)` returning doubled even numbers.",
            "reference_code": "def double_evens(nums):\n    return [x * 2 for x in nums if x % 2 == 0]",
            "test_cases": [
                "assert double_evens([1, 2, 3, 4]) == [4, 8]",
                "assert double_evens([]) == []",
            ],
            "difficulty": 1,
        },
        category="code_synthesis",
        idx=1,
    )
    assert code_rec is not None
    assert code_rec["category"] == "code_synthesis"

    # Broken code must be rejected
    bad_code_rec = build_verified_grpo_record(
        {
            "prompt": "Write a Python function `add_one(x)` that adds 1 to x.",
            "reference_code": "def add_one(x):\n    return x - 1",
            "test_cases": [
                "assert add_one(2) == 3",
                "assert add_one(0) == 1",
            ],
            "difficulty": 1,
        },
        category="code_synthesis",
        idx=2,
    )
    assert bad_code_rec is None

    trace_rec = build_verified_grpo_record(
        {
            "prompt": "What does `xs = [1, 2, 3]; print(sum(x * x for x in xs))` print?",
            "python_code": "xs = [1, 2, 3]\nprint(sum(x * x for x in xs))",
            "difficulty": 1,
        },
        category="algorithmic_trace",
        idx=3,
    )
    assert trace_rec is not None
    assert trace_rec["ground_truth"] == "14"

    json_rec = build_verified_grpo_record(
        {
            "prompt": "Extract name and count as JSON from: Alice bought 3 apples.",
            "required_keys": ["name", "count"],
            "reference_json": {"name": "Alice", "count": 3},
            "difficulty": 1,
        },
        category="structured_output",
        idx=4,
    )
    assert json_rec is not None
    assert json.loads(json_rec["ground_truth"]) == {"name": "Alice", "count": 3}


def test_filter_records_with_dee_thresholds():
    records = [
        {"id": "1", "prompt": "human-style math problem"},
        {"id": "2", "prompt": "ai-slop template problem"},
    ]

    def fake_dee(text: str) -> float:
        return 0.85 if "ai-slop" in text else 0.22

    kept, rejected = filter_records_with_dee(records, dee_scorer=fake_dee, max_ai_prob=0.55)
    assert rejected == 1
    assert len(kept) == 1
    assert kept[0]["id"] == "1"
    assert kept[0]["dee_ai_prob"] == 0.22
