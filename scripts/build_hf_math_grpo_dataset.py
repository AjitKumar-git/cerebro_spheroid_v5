#!/usr/bin/env python3
"""
Builds a verifiable GRPO/RLVR prompt dataset from Hugging Face `openai/gsm8k`
in the exact JSONL schema expected by `scripts/train_cerebro_grpo_exploration.py`
and `src/grpo_verifiers.py` (`MultiDomainTaskVerifier`).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional

WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, WORKSPACE_ROOT)


def extract_gsm8k_answer(answer_text: str) -> Optional[str]:
    """Extracts and normalizes the final numeric answer after `####` in GSM8K."""
    m = re.search(r"####\s*([^\n]+)", answer_text)
    if not m:
        return None
    raw = m.group(1).strip()
    # Normalize commas and leading currency symbols so numeric parsing is exact
    cleaned = raw.replace(",", "").lstrip("$").strip()
    return cleaned if cleaned else None


def estimate_gsm8k_difficulty(answer_text: str) -> int:
    """Maps GSM8K reasoning step count to difficulty tier 1 (easy), 2 (medium), or 3 (hard)."""
    steps = [ln for ln in answer_text.splitlines() if ln.strip() and not ln.strip().startswith("####")]
    if len(steps) <= 3:
        return 1
    if len(steps) <= 5:
        return 2
    return 3


def build_gsm8k_grpo_records(
    split: str = "train",
    max_samples: int = 0,
    max_prompt_chars: int = 900,
    max_difficulty: int = 3,
) -> List[Dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split=split)
    records: List[Dict[str, Any]] = []

    for row in ds:
        question = str(row.get("question", "")).strip()
        answer = str(row.get("answer", "")).strip()
        if not question or not answer:
            continue
        if max_prompt_chars > 0 and len(question) > max_prompt_chars:
            continue

        gt = extract_gsm8k_answer(answer)
        if not gt:
            continue

        diff = estimate_gsm8k_difficulty(answer)
        if diff > max_difficulty:
            continue

        records.append({
            "prompt": question,
            "formatted_input": f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n",
            "ground_truth": gt,
            "category": "multi_step_math",
            "difficulty": diff,
            "verifier_spec": {
                "expected": gt,
                "tolerance": 1e-4,
                "source": f"openai/gsm8k:{split}",
            },
        })
        if max_samples > 0 and len(records) >= max_samples:
            break

    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Build GSM8K GRPO JSONL dataset from Hugging Face.")
    parser.add_argument("--split", type=str, default="train", choices=["train", "test"], help="GSM8K split")
    parser.add_argument("--max-samples", type=int, default=0, help="Cap total samples (0 = all)")
    parser.add_argument("--max-prompt-chars", type=int, default=900, help="Filter prompts longer than N chars")
    parser.add_argument("--max-difficulty", type=int, default=3, choices=[1, 2, 3], help="Max difficulty tier (1..3)")
    parser.add_argument(
        "--out-jsonl",
        type=str,
        default=os.path.join(WORKSPACE_ROOT, "data", "sft", "gsm8k_grpo.jsonl"),
        help="Output JSONL path",
    )
    args = parser.parse_args()

    records = build_gsm8k_grpo_records(
        split=args.split,
        max_samples=args.max_samples,
        max_prompt_chars=args.max_prompt_chars,
        max_difficulty=args.max_difficulty,
    )

    out_path = os.path.abspath(args.out_jsonl)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    d_counts = {d: sum(1 for r in records if r["difficulty"] == d) for d in (1, 2, 3)}
    print(f"Wrote {len(records):,} GSM8K GRPO prompts to {out_path} | D1={d_counts[1]:,}, D2={d_counts[2]:,}, D3={d_counts[3]:,}")


if __name__ == "__main__":
    main()
