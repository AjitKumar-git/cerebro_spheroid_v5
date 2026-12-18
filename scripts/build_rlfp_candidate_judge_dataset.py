#!/usr/bin/env python3
"""
CerebroSpheroid V5: RLFP Candidate + Grounded Judge Dataset Builder & Kaggle Exporter
=====================================================================================

Uses your own CerebroSpheroid V5 model (`v5_small`) as the **candidate generator**
and a larger open-weights model (e.g., `microsoft/phi-4` on 2x T4) as a
**privileged-grounded judge** to produce an RLFP (Reinforcement Learning with
Failure & Process Feedback) dataset.

Every interaction — including failures — is preserved as training signal:
  1. Candidate Rollouts: `v5_small` generates K rollouts per prompt.
  2. Deterministic Grounding: `MultiDomainTaskVerifier` grades outcome_reward,
     domain_reward, and <think> reasoning_quality against known ground truth.
  3. Grounded Frontier Judge: scores process quality in [0, 1], classifies the
     `failure_mode` (e.g., arithmetic_error, logic_gap, format_violation,
     hallucination, looping_or_truncated), and writes a concise critique.
  4. RLFP Reward & Pairs: combines outcome + process + reasoning quality so even
     all-fail groups retain reward variance, and extracts (chosen, rejected) pairs.
  5. Kaggle Export: writes `interactions.jsonl` + `dataset-metadata.json` (and
     optionally runs `kaggle datasets create/version` via `--push-to-kaggle`).

Usage:
  python3 scripts/build_rlfp_candidate_judge_dataset.py \
    --candidate-ckpt checkpoints/v5_small_25B_final.pt \
    --dataset-jsonl data/sft/multi_domain_grpo_curriculum.jsonl \
    --judge-model microsoft/phi-4 \
    --num-prompts 200 \
    --num-rollouts 8 \
    --output-dir /kaggle/working/v5_small_rlfp_dataset \
    --kaggle-slug your-username/cerebro-v5-small-rlfp-interactions
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import subprocess
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, WORKSPACE_ROOT)

from src.grpo_verifiers import MultiDomainTaskVerifier

VALID_FAILURE_MODES: Tuple[str, ...] = (
    "none",
    "arithmetic_error",
    "logic_gap",
    "format_violation",
    "hallucination",
    "looping_or_truncated",
    "empty_or_refusal",
    "syntax_or_runtime_error",
    "other",
)

_JUDGE_SYSTEM_PROMPT = (
    "You are a strict, objective RLFP (Reinforcement Learning with Failure & Process Feedback) "
    "judge. You are given a task prompt, the verified ground truth, the deterministic verifier "
    "result, and a candidate model's rollout. Do NOT rewrite the answer in your own style. "
    "Evaluate the candidate's reasoning process and failure mode, and return ONLY a single JSON object "
    "with keys: verdict ('PASS'|'PARTIAL'|'FAIL'), process_score (float 0.0 to 1.0), "
    f"failure_mode (one of {list(VALID_FAILURE_MODES)}), and critique (1-2 concise sentences)."
)


def extract_json_dict(raw_text: str) -> Optional[Dict[str, Any]]:
    text = (raw_text or "").strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if m:
        text = m.group(1).strip()
    else:
        s, e = text.find("{"), text.rfind("}")
        if s != -1 and e > s:
            text = text[s : e + 1]
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def verify_candidate_deterministically(
    candidate_text: str,
    item: Dict[str, Any],
) -> Dict[str, Any]:
    """Dispatches candidate rollout to the matching deterministic MultiDomainTaskVerifier."""
    cat = str(item.get("category", "multi_step_math"))
    gt = item.get("ground_truth")
    spec = item.get("verifier_spec") or {}
    diff = int(item.get("difficulty", 1) or 1)

    if cat == "multi_step_math":
        return MultiDomainTaskVerifier.verify_multi_step_math(candidate_text, ground_truth=gt, verifier_spec=spec, difficulty=diff)
    if cat in ("code_synthesis", "code_debugging"):
        return MultiDomainTaskVerifier.verify_code_task(candidate_text, category=cat, ground_truth=gt, verifier_spec=spec, difficulty=diff)
    if cat == "algorithmic_trace":
        return MultiDomainTaskVerifier.verify_algorithmic_trace(candidate_text, ground_truth=gt, verifier_spec=spec, difficulty=diff)
    if cat == "logical_deduction":
        return MultiDomainTaskVerifier.verify_logical_deduction(candidate_text, ground_truth=gt, verifier_spec=spec, difficulty=diff)
    if cat == "structured_output":
        return MultiDomainTaskVerifier.verify_structured_output(candidate_text, ground_truth=gt, verifier_spec=spec, difficulty=diff)
    if cat == "instruction_constraints":
        return MultiDomainTaskVerifier.verify_instruction_constraints(candidate_text, ground_truth=gt, verifier_spec=spec, difficulty=diff)
    if cat in ("self_correction", "anti_sycophancy"):
        return MultiDomainTaskVerifier.verify_self_correction_or_anti_sycophancy(candidate_text, category=cat, ground_truth=gt, verifier_spec=spec, difficulty=diff)
    if cat == "multi_hop_tool_chain":
        return MultiDomainTaskVerifier.verify_multi_hop_tool_chain(candidate_text, ground_truth=gt, verifier_spec=spec, difficulty=diff)

    # Fallback: minimal reasoning quality check
    return {
        "is_multi_domain": False,
        "outcome_reward": 0.0,
        "domain_reward": 0.0,
        "reasoning_quality": MultiDomainTaskVerifier._evaluate_reasoning_depth(candidate_text, cat, difficulty=diff),
        "passed_checks": 0,
        "total_checks": 1,
        "verifier_notes": f"fallback_category={cat}",
    }


def compute_rlfp_reward(
    outcome_reward: float,
    process_score: float,
    reasoning_quality: float,
) -> float:
    """Combines outcome, judge process score, and <think> quality so failures retain gradient signal."""
    raw = 0.55 * float(outcome_reward) + 0.35 * float(process_score) + 0.25 * float(reasoning_quality)
    return round(max(-0.5, min(1.15, raw)), 4)


def parse_judge_feedback(
    raw_judge_text: str,
    outcome_reward: float,
) -> Dict[str, Any]:
    """Parses grounded judge output with safe deterministic fallback."""
    parsed = extract_json_dict(raw_judge_text) or {}
    verdict = str(parsed.get("verdict", "")).upper().strip()
    if verdict not in ("PASS", "PARTIAL", "FAIL"):
        verdict = "PASS" if outcome_reward >= 0.99 else ("PARTIAL" if outcome_reward > 0.0 else "FAIL")

    try:
        proc = float(parsed.get("process_score", 0.9 if outcome_reward >= 0.99 else 0.15))
    except Exception:
        proc = 0.9 if outcome_reward >= 0.99 else 0.15
    proc = round(max(0.0, min(1.0, proc)), 4)

    f_mode = str(parsed.get("failure_mode", "none" if verdict == "PASS" else "other")).strip().lower()
    if f_mode not in VALID_FAILURE_MODES:
        f_mode = "none" if verdict == "PASS" else "other"

    critique = str(parsed.get("critique", "")).strip() or (
        "Candidate reached verified ground truth." if verdict == "PASS" else "Candidate failed deterministic verification."
    )
    return {
        "verdict": verdict,
        "process_score": proc,
        "failure_mode": f_mode,
        "critique": critique,
    }


def build_interaction_record(
    item: Dict[str, Any],
    scored_candidates: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Packages all candidate rollouts + judge critiques (including all-fail groups) into an RLFP record."""
    ordered = sorted(scored_candidates, key=lambda c: c["rlfp_reward"], reverse=True)
    best = ordered[0] if ordered else None
    worst = ordered[-1] if ordered else None
    has_spread = bool(best and worst and (best["rlfp_reward"] - worst["rlfp_reward"]) > 1e-4)

    return {
        "id": item.get("id", ""),
        "category": item.get("category", ""),
        "difficulty": int(item.get("difficulty", 1) or 1),
        "prompt": item.get("prompt", ""),
        "input": item.get("input", ""),
        "ground_truth": item.get("ground_truth", ""),
        "verifier_spec": item.get("verifier_spec", {}),
        "num_candidates": len(ordered),
        "has_pass": any(c["outcome_reward"] >= 0.99 for c in ordered),
        "has_failure": any(c["outcome_reward"] < 0.99 for c in ordered),
        "failure_modes": sorted({c["failure_mode"] for c in ordered if c["failure_mode"] != "none"}),
        "best_rlfp_reward": best["rlfp_reward"] if best else 0.0,
        "worst_rlfp_reward": worst["rlfp_reward"] if worst else 0.0,
        "chosen": best["text"] if has_spread and best else None,
        "rejected": worst["text"] if has_spread and worst else None,
        "candidates": list(ordered),
    }


def generate_v5_candidate_rollouts(
    checkpoint_path: str,
    items: Sequence[Dict[str, Any]],
    num_rollouts: int = 8,
    max_new_tokens: int = 256,
    temperature: float = 0.85,
    top_p: float = 0.92,
    preset: str = "v5_small",
) -> List[List[str]]:
    """Generates K candidate rollouts per prompt using your JAXCerebroEngine model."""
    from src.corpus import build_tokenizer
    from src.jax.eval_runtime import JAXCerebroEngine

    tok_dir = os.path.join(WORKSPACE_ROOT, "data", "tokenizer")
    tokenizer = build_tokenizer(tok_dir if os.path.exists(tok_dir) else "llama")

    print(f"🧠 Loading candidate model `{checkpoint_path}` (preset={preset})...")
    engine = JAXCerebroEngine.from_checkpoint(checkpoint_path, default_preset=preset, dtype="auto")
    all_rollouts: List[List[str]] = []

    for idx, item in enumerate(items):
        chat_prompt = item.get("input") or f"<|im_start|>user\n{item['prompt']}<|im_end|>\n<|im_start|>assistant\n"
        rollouts: List[str] = []
        for _ in range(num_rollouts):
            out = engine.generate_text(
                chat_prompt,
                tokenizer=tokenizer,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                raw_prompt=True,
            )
            rollouts.append(str(out))
        all_rollouts.append(rollouts)
        if (idx + 1) % 20 == 0:
            print(f"  [Candidates {idx + 1}/{len(items)}] generated {len(all_rollouts) * num_rollouts} rollouts")

    del engine
    gc.collect()
    return all_rollouts


def make_hf_judge_fn(
    judge_model: str,
    load_in_4bit: bool = False,
) -> Callable[[Dict[str, Any], str, Dict[str, Any]], Dict[str, Any]]:
    """Loads a grounded frontier open-weights judge across available GPUs (e.g., 2x T4)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"⚖️ Loading grounded judge `{judge_model}` (4bit={load_in_4bit})...")
    tokenizer = AutoTokenizer.from_pretrained(judge_model)
    kwargs: Dict[str, Any] = {"device_map": "auto", "torch_dtype": torch.float16}
    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(judge_model, **kwargs)
    model.eval()

    def _judge(item: Dict[str, Any], candidate_text: str, det: Dict[str, Any]) -> Dict[str, Any]:
        user_msg = (
            f"TASK PROMPT:\n{item.get('prompt', '')}\n\n"
            f"VERIFIED GROUND TRUTH:\n{item.get('ground_truth', '')}\n\n"
            f"DETERMINISTIC VERIFIER:\noutcome_reward={det.get('outcome_reward', 0.0)}, "
            f"notes={det.get('verifier_notes', '')}\n\n"
            f"CANDIDATE ROLLOUT:\n{candidate_text[:2000]}"
        )
        messages = [
            {"role": "system", "content": _JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=192,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen = out_ids[0][inputs["input_ids"].shape[1] :]
        decoded = tokenizer.decode(gen, skip_special_tokens=True)
        return parse_judge_feedback(decoded, outcome_reward=float(det.get("outcome_reward", 0.0)))

    return _judge


def export_kaggle_dataset(
    output_dir: str,
    interactions: Sequence[Dict[str, Any]],
    kaggle_slug: Optional[str] = None,
    title: str = "CerebroSpheroid V5 RLFP Candidate-Judge Interactions",
    push_to_kaggle: bool = False,
) -> str:
    """Writes interactions.jsonl + dataset-metadata.json and optionally pushes to Kaggle Datasets."""
    os.makedirs(output_dir, exist_ok=True)
    jsonl_path = os.path.join(output_dir, "interactions.jsonl")
    with open(jsonl_path, "w", encoding="utf-8") as wf:
        for row in interactions:
            wf.write(json.dumps(row, ensure_ascii=False) + "\n")

    slug = kaggle_slug or "user/cerebro-v5-rlfp-interactions"
    meta_path = os.path.join(output_dir, "dataset-metadata.json")
    metadata = {
        "title": title,
        "id": slug,
        "licenses": [{"name": "apache-2.0"}],
    }
    with open(meta_path, "w", encoding="utf-8") as mf:
        json.dump(metadata, mf, indent=2)

    if push_to_kaggle:
        if not kaggle_slug or "/" not in kaggle_slug:
            raise ValueError("--kaggle-slug must be `<username>/<dataset-slug>` when --push-to-kaggle is set.")
        create_cmd = ["kaggle", "datasets", "create", "-p", output_dir, "--dir-mode", "zip"]
        proc = subprocess.run(create_cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            # If dataset already exists, create a new version instead
            ver_cmd = ["kaggle", "datasets", "version", "-p", output_dir, "-m", "Add RLFP candidate-judge interactions", "--dir-mode", "zip"]
            ver_proc = subprocess.run(ver_cmd, capture_output=True, text=True)
            if ver_proc.returncode != 0:
                raise RuntimeError(f"Kaggle upload failed:\ncreate: {proc.stderr}\nversion: {ver_proc.stderr}")
            print(f"☁️ Updated Kaggle Dataset `{kaggle_slug}`")
        else:
            print(f"☁️ Created Kaggle Dataset `{kaggle_slug}`")

    return jsonl_path


def parse_args(args_list: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build RLFP Candidate+Judge interaction dataset & export to Kaggle.")
    parser.add_argument("--candidate-ckpt", type=str, default="checkpoints/v5_small_25B_final.pt")
    parser.add_argument("--preset", type=str, default="v5_small")
    parser.add_argument("--dataset-jsonl", type=str, default="data/sft/multi_domain_grpo_curriculum.jsonl")
    parser.add_argument("--judge-model", type=str, default="microsoft/phi-4")
    parser.add_argument("--difficulties", type=str, default="1,2", help="Comma-separated difficulty tiers to include (e.g. 1,2).")
    parser.add_argument("--num-prompts", type=int, default=200)
    parser.add_argument("--num-rollouts", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--output-dir", type=str, default="data/rlfp/v5_small_interactions")
    parser.add_argument("--kaggle-slug", type=str, default="")
    parser.add_argument("--push-to-kaggle", action="store_true")
    return parser.parse_args(args_list)


def main() -> None:
    args = parse_args()
    allowed_diffs = {int(d.strip()) for d in args.difficulties.split(",") if d.strip()}
    with open(args.dataset_jsonl, "r", encoding="utf-8") as rf:
        all_items = [json.loads(line) for line in rf if line.strip()]
    items = [it for it in all_items if int(it.get("difficulty", 1) or 1) in allowed_diffs][: args.num_prompts]
    print(f"📥 Selected {len(items)} prompts (difficulties={sorted(allowed_diffs)}) from {args.dataset_jsonl}")

    rollouts_per_item = generate_v5_candidate_rollouts(
        checkpoint_path=args.candidate_ckpt,
        items=items,
        num_rollouts=args.num_rollouts,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        preset=args.preset,
    )

    judge_fn = make_hf_judge_fn(args.judge_model, load_in_4bit=args.load_in_4bit)

    interactions: List[Dict[str, Any]] = []
    for item, rollouts in zip(items, rollouts_per_item):
        scored_cands: List[Dict[str, Any]] = []
        for text in rollouts:
            det = verify_candidate_deterministically(text, item)
            jfb = judge_fn(item, text, det)
            rlfp_r = compute_rlfp_reward(det["outcome_reward"], jfb["process_score"], det["reasoning_quality"])
            scored_cands.append({
                "text": text,
                "outcome_reward": det["outcome_reward"],
                "domain_reward": det["domain_reward"],
                "reasoning_quality": det["reasoning_quality"],
                "verifier_notes": det["verifier_notes"],
                "verdict": jfb["verdict"],
                "process_score": jfb["process_score"],
                "failure_mode": jfb["failure_mode"],
                "critique": jfb["critique"],
                "rlfp_reward": rlfp_r,
            })
        interactions.append(build_interaction_record(item, scored_cands))

    out_path = export_kaggle_dataset(
        output_dir=args.output_dir,
        interactions=interactions,
        kaggle_slug=args.kaggle_slug or None,
        push_to_kaggle=args.push_to_kaggle,
    )
    pass_cnt = sum(1 for r in interactions if r["has_pass"])
    fail_cnt = sum(1 for r in interactions if r["has_failure"])
    print(f"✅ Saved {len(interactions)} RLFP interactions (with_pass={pass_cnt}, with_failure={fail_cnt}) -> {out_path}")


if __name__ == "__main__":
    main()
