#!/usr/bin/env python3
"""
🏆 CerebroSpheroid V5: Official Academic & Industry Benchmark Harness
=====================================================================
Follows the official EleutherAI LM Evaluation Harness / Hugging Face Lighteval standard
used for benchmarking frontier models (SmolLM2-135M, Llama-3, MobileLLM):

Supported Standardized Benchmarks:
1. ARC-Challenge (allenai/ai2_arc, test split: 1,172 questions): Hard multi-step science
2. ARC-Easy      (allenai/ai2_arc, test split: 2,376 questions): Elementary science deduction
3. HellaSwag     (Rowan/hellaswag, val split: 10,042 questions): Physical commonsense continuation
4. MMLU          (cais/mmlu, test split: 14,042 questions): STEM, Humanities, Social Sci
5. Winogrande    (allenai/winogrande, val split: 1,267 questions): Coreference resolution
6. OpenBookQA    (allenai/openbookqa, test split: 500 questions): Open book scientific QA
7. GSM8K         (openai/gsm8k, test split: 1,319 problems): Multi-step math (Exact Match)

Metrics Reported:
- Accuracy (acc): Unnormalized log-likelihood ranking
- Normalized Accuracy (acc_norm): Per-token length-normalized log-likelihood (Open LLM Leaderboard standard)
- Standard Error (stderr): sqrt(p * (1 - p) / N) with 95% Confidence Interval
- Exact Match (EM): Generative numerical answer extraction for math

Usage:
  # Quick 50-sample diagnostic across all tasks:
  python3 scripts/benchmark_industry_standard.py --checkpoint checkpoints/v5_small_sft_best.pt --samples 50

  # Rigorous 500-sample benchmark:
  python3 scripts/benchmark_industry_standard.py --checkpoint checkpoints/v5_small_sft_best.pt --samples 500

  # Specific task evaluation:
  python3 scripts/benchmark_industry_standard.py --tasks arc_challenge,hellaswag --samples 100

  # Full academic evaluation (all thousands of questions):
  python3 scripts/benchmark_industry_standard.py --full
"""

import os
import sys

# Ensure clean user-owned cache directory before importing Hugging Face libraries
HF_CACHE_DIR = os.path.expanduser("~/.cache_hf_user")
os.environ["HF_HOME"] = HF_CACHE_DIR
os.environ["HF_DATASETS_CACHE"] = os.path.join(HF_CACHE_DIR, "datasets")
os.environ["TRANSFORMERS_CACHE"] = os.path.join(HF_CACHE_DIR, "transformers")
os.makedirs(HF_CACHE_DIR, exist_ok=True)

import re
import math
import time
import json
import argparse
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import jax

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from datasets import load_dataset

from src.corpus import build_tokenizer, format_stimulus_prompt
from src.jax.checkpoint import discover_latest_checkpoint
from src.jax.eval_runtime import JAXCerebroEngine

LOCAL_CACHE_DIR = os.path.join(REPO_ROOT, "data", "benchmark_cache")
os.makedirs(LOCAL_CACHE_DIR, exist_ok=True)

# Published SmolLM2-135M reference scores (Hugging Face technical report)
SMOLLM2_135M_REF = {
    "arc_challenge": 34.1,
    "arc_easy": 52.8,
    "hellaswag": 42.1,
    "mmlu": 31.5,
    "winogrande": 51.5,
    "openbookqa": 37.8,
    "gsm8k": 4.2,
}

RANDOM_BASELINE = {
    "arc_challenge": 25.0,
    "arc_easy": 25.0,
    "hellaswag": 25.0,
    "mmlu": 25.0,
    "winogrande": 50.0,
    "openbookqa": 25.0,
    "gsm8k": 0.0,
}


# ==============================================================================
# 1. DATASET LOADERS WITH LOCAL JSON CACHING
# ==============================================================================

def load_arc_dataset(split_name: str = "ARC-Challenge", limit: Optional[int] = 50, split: str = "test") -> List[Dict[str, Any]]:
    """Loads ARC from allenai/ai2_arc."""
    cache_tag = f"all" if limit is None or limit <= 0 else str(limit)
    split_prefix = "" if split == "test" else f"{split}_"
    cache_file = os.path.join(LOCAL_CACHE_DIR, f"{split_name.lower()}_{split_prefix}{cache_tag}.json")
    all_cache_file = os.path.join(LOCAL_CACHE_DIR, f"{split_name.lower()}_{split_prefix}all.json")
    if os.path.exists(cache_file):
        try:
            with open(cache_file, "r") as f:
                return json.load(f)
        except Exception:
            pass
    elif os.path.exists(all_cache_file):
        try:
            with open(all_cache_file, "r") as f:
                items = json.load(f)
                return items[:limit] if limit and limit > 0 else items
        except Exception:
            pass

    print(f"  📥 Loading {cache_tag} items from allenai/ai2_arc ({split_name}, {split} split)...")
    split_str = f"{split}[:{limit}]" if limit and limit > 0 else split
    ds = load_dataset("allenai/ai2_arc", split_name, split=split_str)
    items = []
    label_map = {"1": "A", "2": "B", "3": "C", "4": "D"}

    for row in ds:
        q = row.get("question", "").strip()
        choices_raw = row.get("choices", {})
        texts = choices_raw.get("text", [])
        labels = [label_map.get(str(lbl), str(lbl)) for lbl in choices_raw.get("label", [])]
        ans = label_map.get(str(row.get("answerKey", "")), str(row.get("answerKey", "")))

        if len(texts) >= 2 and ans in labels:
            items.append({
                "question": q,
                "choices": texts,
                "labels": labels,
                "answer_idx": labels.index(ans),
                "answer_key": ans,
            })

    try:
        with open(cache_file, "w") as f:
            json.dump(items, f, indent=2)
    except Exception:
        pass
    return items


def _clean_hellaswag_text(text: str) -> str:
    """Standard EleutherAI lm-evaluation-harness cleanup for WikiHow/ActivityNet markers in HellaSwag."""
    t = text.strip()
    t = t.replace(" [title]", ". ")
    t = re.sub(r"\[.*?\]", "", t)
    t = t.replace("  ", " ")
    t = re.sub(r"\s+\.", ".", t)
    return t.strip()


def load_hellaswag_dataset(limit: Optional[int] = 100) -> List[Dict[str, Any]]:
    """Loads HellaSwag from Rowan/hellaswag validation split."""
    cache_tag = f"all" if limit is None or limit <= 0 else str(limit)
    cache_file = os.path.join(LOCAL_CACHE_DIR, f"hellaswag_{cache_tag}.json")
    all_cache_file = os.path.join(LOCAL_CACHE_DIR, "hellaswag_all.json")
    if os.path.exists(cache_file):
        try:
            with open(cache_file, "r") as f:
                items = json.load(f)
                for it in items:
                    it["context"] = _clean_hellaswag_text(it.get("context", ""))
                    it["choices"] = [_clean_hellaswag_text(c) for c in it.get("choices", [])]
                return items
        except Exception:
            pass
    elif os.path.exists(all_cache_file):
        try:
            with open(all_cache_file, "r") as f:
                items = json.load(f)
                items = items[:limit] if limit and limit > 0 else items
                for it in items:
                    it["context"] = _clean_hellaswag_text(it.get("context", ""))
                    it["choices"] = [_clean_hellaswag_text(c) for c in it.get("choices", [])]
                return items
        except Exception:
            pass

    print(f"  📥 Loading {cache_tag} items from Rowan/hellaswag (validation split)...")
    split_str = f"validation[:{limit}]" if limit and limit > 0 else "validation"
    ds = load_dataset("Rowan/hellaswag", split=split_str)
    items = []

    for row in ds:
        ctx_a = str(row.get("ctx_a", "")).strip()
        ctx_b = str(row.get("ctx_b", "")).strip()
        act_lbl = str(row.get("activity_label", "")).strip()
        if ctx_a and ctx_b:
            ctx_b_cap = (ctx_b[0].upper() + ctx_b[1:]) if ctx_b else ""
            raw_ctx = f"{act_lbl}: {ctx_a} {ctx_b_cap}" if act_lbl else f"{ctx_a} {ctx_b_cap}"
        else:
            raw_ctx = row.get("ctx", "")
        ctx = _clean_hellaswag_text(raw_ctx)
        endings = [_clean_hellaswag_text(e) for e in row.get("endings", [])]
        lbl = str(row.get("label", "")).strip()
        if ctx and len(endings) == 4 and lbl.isdigit():
            ans_idx = int(lbl)
            if 0 <= ans_idx < 4:
                items.append({
                    "context": ctx,
                    "choices": endings,
                    "answer_idx": ans_idx,
                })

    try:
        with open(cache_file, "w") as f:
            json.dump(items, f, indent=2)
    except Exception:
        pass
    return items


def load_mmlu_dataset(limit: Optional[int] = 100) -> List[Dict[str, Any]]:
    """Loads MMLU across all subjects from cais/mmlu test split."""
    cache_tag = f"all" if limit is None or limit <= 0 else str(limit)
    cache_file = os.path.join(LOCAL_CACHE_DIR, f"mmlu_{cache_tag}.json")
    all_cache_file = os.path.join(LOCAL_CACHE_DIR, "mmlu_all.json")
    if os.path.exists(cache_file):
        try:
            with open(cache_file, "r") as f:
                return json.load(f)
        except Exception:
            pass
    elif os.path.exists(all_cache_file):
        try:
            with open(all_cache_file, "r") as f:
                items = json.load(f)
                return items[:limit] if limit and limit > 0 else items
        except Exception:
            pass

    print(f"  📥 Loading {cache_tag} items from cais/mmlu (test split)...")
    split_str = f"test[:{limit}]" if limit and limit > 0 else "test"
    ds = load_dataset("cais/mmlu", "all", split=split_str)
    items = []

    for row in ds:
        q = row.get("question", "").strip()
        choices = row.get("choices", [])
        ans = row.get("answer", None)
        if q and len(choices) == 4 and ans is not None and 0 <= int(ans) < 4:
            items.append({
                "question": q,
                "choices": choices,
                "answer_idx": int(ans),
                "subject": row.get("subject", "general"),
            })

    try:
        with open(cache_file, "w") as f:
            json.dump(items, f, indent=2)
    except Exception:
        pass
    return items


def load_winogrande_dataset(limit: Optional[int] = 50) -> List[Dict[str, Any]]:
    """Loads Winogrande from allenai/winogrande validation split."""
    cache_tag = f"all" if limit is None or limit <= 0 else str(limit)
    cache_file = os.path.join(LOCAL_CACHE_DIR, f"winogrande_{cache_tag}.json")
    all_cache_file = os.path.join(LOCAL_CACHE_DIR, "winogrande_all.json")
    if os.path.exists(cache_file):
        try:
            with open(cache_file, "r") as f:
                return json.load(f)
        except Exception:
            pass
    elif os.path.exists(all_cache_file):
        try:
            with open(all_cache_file, "r") as f:
                items = json.load(f)
                return items[:limit] if limit and limit > 0 else items
        except Exception:
            pass

    print(f"  📥 Loading {cache_tag} items from allenai/winogrande (validation split)...")
    split_str = f"validation[:{limit}]" if limit and limit > 0 else "validation"
    ds = load_dataset("allenai/winogrande", "winogrande_xl", split=split_str)
    items = []

    for row in ds:
        sent = row.get("sentence", "").strip()
        opt1 = row.get("option1", "").strip()
        opt2 = row.get("option2", "").strip()
        ans = str(row.get("answer", "")).strip()
        if sent and opt1 and opt2 and ans in ("1", "2"):
            items.append({
                "sentence": sent,
                "choices": [opt1, opt2],
                "answer_idx": int(ans) - 1,
            })

    try:
        with open(cache_file, "w") as f:
            json.dump(items, f, indent=2)
    except Exception:
        pass
    return items


def load_openbookqa_dataset(limit: Optional[int] = 50) -> List[Dict[str, Any]]:
    """Loads OpenBookQA from allenai/openbookqa test split."""
    cache_tag = f"all" if limit is None or limit <= 0 else str(limit)
    cache_file = os.path.join(LOCAL_CACHE_DIR, f"openbookqa_{cache_tag}.json")
    all_cache_file = os.path.join(LOCAL_CACHE_DIR, "openbookqa_all.json")
    if os.path.exists(cache_file):
        try:
            with open(cache_file, "r") as f:
                return json.load(f)
        except Exception:
            pass
    elif os.path.exists(all_cache_file):
        try:
            with open(all_cache_file, "r") as f:
                items = json.load(f)
                return items[:limit] if limit and limit > 0 else items
        except Exception:
            pass

    print(f"  📥 Loading {cache_tag} items from allenai/openbookqa (test split)...")
    split_str = f"test[:{limit}]" if limit and limit > 0 else "test"
    ds = load_dataset("allenai/openbookqa", "additional", split=split_str)
    items = []
    label_map = {"A": 0, "B": 1, "C": 2, "D": 3}

    for row in ds:
        q = row.get("question_stem", "").strip()
        choices_raw = row.get("choices", {})
        texts = choices_raw.get("text", [])
        ans = str(row.get("answerKey", "")).strip().upper()
        if q and len(texts) == 4 and ans in label_map:
            items.append({
                "question": q,
                "choices": texts,
                "answer_idx": label_map[ans],
                "answer_key": ans,
            })

    try:
        with open(cache_file, "w") as f:
            json.dump(items, f, indent=2)
    except Exception:
        pass
    return items


def load_gsm8k_dataset(limit: Optional[int] = 25) -> List[Dict[str, Any]]:
    """Loads GSM8K from openai/gsm8k test split."""
    cache_tag = f"all" if limit is None or limit <= 0 else str(limit)
    cache_file = os.path.join(LOCAL_CACHE_DIR, f"gsm8k_{cache_tag}.json")
    all_cache_file = os.path.join(LOCAL_CACHE_DIR, "gsm8k_all.json")
    if os.path.exists(cache_file):
        try:
            with open(cache_file, "r") as f:
                return json.load(f)
        except Exception:
            pass
    elif os.path.exists(all_cache_file):
        try:
            with open(all_cache_file, "r") as f:
                items = json.load(f)
                return items[:limit] if limit and limit > 0 else items
        except Exception:
            pass

    print(f"  📥 Loading {cache_tag} items from openai/gsm8k (test split)...")
    split_str = f"test[:{limit}]" if limit and limit > 0 else "test"
    ds = load_dataset("openai/gsm8k", "main", split=split_str)
    items = []

    for row in ds:
        q = row.get("question", "").strip()
        ans_raw = row.get("answer", "")
        if "####" in ans_raw:
            num = ans_raw.split("####")[-1].strip().replace(",", "")
            items.append({
                "question": q,
                "solution": ans_raw,
                "target_number": num,
            })

    try:
        with open(cache_file, "w") as f:
            json.dump(items, f, indent=2)
    except Exception:
        pass
    return items


# ==============================================================================
# 2. STANDARDIZED EVALUATION KERNEL (acc & acc_norm)
# ==============================================================================

def _encode_prompt_with_bos(tokenizer: Any, prompt_str: str, max_ctx: int) -> List[int]:
    """Encodes prompt and ensures BOS prefix + left-truncation to fit max_ctx."""
    toks = tokenizer.encode(prompt_str, add_special_tokens=False)
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if bos_id is not None and (not toks or toks[0] != bos_id):
        toks = [int(bos_id)] + toks
    if len(toks) > max_ctx:
        toks = ([int(bos_id)] + toks[-(max_ctx - 1):]) if bos_id is not None else toks[-max_ctx:]
    return toks


def _encode_prompt_and_continuation(
    tokenizer: Any,
    prompt_str: str,
    choice_str: str,
    max_ctx: int,
) -> Tuple[List[int], List[int]]:
    """Encodes `(prompt_str, choice_str)` into `(prompt_ids, continuation_ids)` without SentencePiece double-space (`▁▁`) artifacts.

    Tokenizes `ctx + " " + cont` as a single contiguous string and slices at the longest common prefix
    with `ctx`, eliminating the spurious leading space token (`29871` / `'▁'`) that SentencePiece
    `Prepend('▁')` emits when encoding a space-prefixed continuation string in isolation.
    """
    ctx = prompt_str.rstrip()
    cont = choice_str.strip()
    if not cont:
        return _encode_prompt_with_bos(tokenizer, ctx, max_ctx), []

    ctx_raw = tokenizer.encode(ctx, add_special_tokens=False)
    full_raw = tokenizer.encode(f"{ctx} {cont}", add_special_tokens=False)

    split_idx = 0
    max_lcp = min(len(ctx_raw), len(full_raw))
    while split_idx < max_lcp and ctx_raw[split_idx] == full_raw[split_idx]:
        split_idx += 1

    p_base = full_raw[:split_idx] if split_idx > 0 else ctx_raw
    cont_ids = full_raw[split_idx:]
    if not cont_ids:
        cont_ids = tokenizer.encode(cont, add_special_tokens=False)

    bos_id = getattr(tokenizer, "bos_token_id", None)
    if bos_id is not None and (not p_base or p_base[0] != bos_id):
        p_ids = [int(bos_id)] + list(p_base)
    else:
        p_ids = list(p_base)
    if len(p_ids) > max_ctx:
        p_ids = ([int(bos_id)] + p_ids[-(max_ctx - 1):]) if bos_id is not None else p_ids[-max_ctx:]
    return p_ids, list(cont_ids)


def score_multiple_choice(
    engine: JAXCerebroEngine,
    tokenizer: Any,
    prompt: str,
    choices: List[str],
    device: Optional[Any] = None,
    protocol: str = "stim_act",
    include_labels: bool = False,
) -> Tuple[int, int, List[float], List[float]]:
    """
    Standard EleutherAI / Lighteval log-likelihood multiple choice scoring in pure JAX.
    Computes both unnormalized cross-entropy (-sum_logprob) and per-token length-normalized
    cross-entropy (-avg_logprob) using power-of-2 bucketed XLA-JIT scoring.
    Returns (pred_unnorm, pred_norm, losses_unnorm, losses_norm).
    """
    del device
    if protocol == "stim_act":
        prompt_str = format_stimulus_prompt(prompt) + " <act>"
    else:
        prompt_str = prompt.rstrip()

    max_ctx = max(128, int(getattr(engine.config, "max_seq_len", 2048)) - 64)
    pad_id = getattr(tokenizer, "pad_token_id", 0) or 0
    letters = ["A", "B", "C", "D"][:len(choices)]

    losses_unnorm: List[float] = []
    losses_norm: List[float] = []
    for idx, ch in enumerate(choices):
        lbl = letters[idx] if idx < len(letters) else str(idx + 1)
        comp_str = f"{lbl}) {ch.strip()}" if include_labels else ch.strip()
        p_toks, ct = _encode_prompt_and_continuation(tokenizer, prompt_str, comp_str, max_ctx)
        if not ct:
            p_toks, ct = _encode_prompt_and_continuation(tokenizer, prompt_str, lbl, max_ctx)
        if not ct:
            losses_unnorm.append(999.0)
            losses_norm.append(999.0)
            continue
        sum_lp, avg_lp = engine.score_continuation(p_toks, ct, pad_id=pad_id)
        losses_unnorm.append(-float(sum_lp))
        losses_norm.append(-float(avg_lp))

    pred_unnorm = int(np.argmin(np.asarray(losses_unnorm, dtype=np.float64)))
    pred_norm = int(np.argmin(np.asarray(losses_norm, dtype=np.float64)))
    return pred_unnorm, pred_norm, losses_unnorm, losses_norm


def score_winogrande_cloze(
    engine: JAXCerebroEngine,
    tokenizer: Any,
    sentence: str,
    choices: List[str],
    protocol: str = "raw",
) -> Tuple[int, int, List[float], List[float]]:
    """Standard EleutherAI Winogrande partial-evaluation: score suffix given prefix + option."""
    if "_" not in sentence:
        return score_multiple_choice(engine, tokenizer, sentence, choices, protocol=protocol, include_labels=False)

    prefix, suffix = sentence.split("_", 1)
    prefix = prefix.rstrip()
    suffix = suffix.lstrip()
    max_ctx = max(128, int(getattr(engine.config, "max_seq_len", 2048)) - 64)
    pad_id = getattr(tokenizer, "pad_token_id", 0) or 0
    cont_str = suffix if suffix else "."

    losses_unnorm: List[float] = []
    losses_norm: List[float] = []
    for ch in choices:
        ctx_str = f"{prefix} {ch.strip()}".strip()
        if protocol == "stim_act":
            ctx_str = format_stimulus_prompt(ctx_str) + " <act>"
        p_toks, ct = _encode_prompt_and_continuation(tokenizer, ctx_str, cont_str, max_ctx)
        if not ct:
            return score_multiple_choice(engine, tokenizer, sentence, choices, protocol=protocol, include_labels=False)
        sum_lp, avg_lp = engine.score_continuation(p_toks, ct, pad_id=pad_id)
        losses_unnorm.append(-float(sum_lp))
        losses_norm.append(-float(avg_lp))

    pred_unnorm = int(np.argmin(np.asarray(losses_unnorm, dtype=np.float64)))
    pred_norm = int(np.argmin(np.asarray(losses_norm, dtype=np.float64)))
    return pred_unnorm, pred_norm, losses_unnorm, losses_norm


def _normalize_numeric_str(num_str: str) -> str:
    """Normalizes extracted numerical strings by stripping commas and redundant trailing '.0'."""
    cleaned = num_str.replace(",", "").strip()
    if "." in cleaned:
        try:
            val = float(cleaned)
            if val.is_integer():
                return str(int(val))
        except ValueError:
            pass
    return cleaned


def extract_numerical_answer(text: str) -> Optional[str]:
    """Extracts numerical answer from generative chain-of-thought (handles commas and decimals)."""
    m = re.search(r"####\s*\$?(-?\d[\d,]*(?:\.\d+)?)", text)
    if m:
        return _normalize_numeric_str(m.group(1))
    m2 = re.search(r"(?:answer is|equals?|=)\s*\$?(-?\d[\d,]*(?:\.\d+)?)", text, re.IGNORECASE)
    if m2:
        return _normalize_numeric_str(m2.group(1))
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    if nums:
        return _normalize_numeric_str(nums[-1])
    return None


def calculate_stderr(accuracy_pct: float, n: int) -> float:
    """Computes standard error of the mean percentage: sqrt(p * (1 - p) / N) * 100."""
    if n <= 1:
        return 0.0
    p = accuracy_pct / 100.0
    se = math.sqrt(max(0.0, p * (1.0 - p)) / n) * 100.0
    return se


# ==============================================================================
# 3. MAIN BENCHMARK ENGINE
# ==============================================================================

def _format_arc_fewshot_prefix(fewshot_items: List[Dict[str, Any]], protocol: str = "raw") -> str:
    """Builds a few-shot prefix of solved ARC examples matching the active prompt protocol."""
    if not fewshot_items:
        return ""
    blocks = []
    for ex in fewshot_items:
        ans_idx = int(ex["answer_idx"])
        ans_text = ex["choices"][ans_idx].strip()
        q_text = f"Question: {ex['question']}\nAnswer:"
        if protocol == "stim_act":
            blocks.append(f"{format_stimulus_prompt(q_text)} <act> {ans_text} </act>")
        else:
            blocks.append(f"{q_text} {ans_text}")
    return "\n\n".join(blocks) + "\n\n"


def _build_arc_prompt(fs_prefix: str, question: str, protocol: str) -> Tuple[str, str]:
    """Builds ARC prompt and effective scoring protocol so multi-turn few-shot examples are not double-wrapped."""
    q_block = f"Question: {question}\nAnswer:"
    if not fs_prefix:
        return q_block, protocol
    if protocol == "stim_act":
        return f"{fs_prefix}{format_stimulus_prompt(q_block)} <act>", "raw"
    return f"{fs_prefix}{q_block}", protocol


def run_academic_benchmark_suite(
    checkpoint_path: str,
    tasks: List[str],
    samples_per_task: Optional[int] = 50,
    protocol: str = "auto",
    device_str: Optional[str] = None,
    export_json: Optional[str] = None,
    dtype: str = "auto",
    mp_size: int = 1,
    num_fewshot: int = 0,
):
    del device_str
    print("\n" + "=" * 98)
    print("🏆 CEREBROSPHEROID V5: OFFICIAL ACADEMIC BENCHMARK BATTERY (PURE JAX)")
    print(f"Checkpoint : {os.path.basename(checkpoint_path)}")
    print("Harness    : EleutherAI LM Evaluation Harness / Hugging Face Lighteval Standard")
    print("=" * 98)

    devs = jax.devices()
    device = f"{jax.default_backend().upper()} x{len(devs)} ({devs[0].device_kind})" if devs else jax.default_backend().upper()
    print(f"⚙️ JAX Device Mesh  : {device} (mp_size={mp_size})")

    tok_dir = os.path.join(REPO_ROOT, "data", "tokenizer")
    tokenizer = build_tokenizer(tok_dir if os.path.exists(tok_dir) else "llama")

    model = JAXCerebroEngine.from_checkpoint(
        checkpoint_path,
        default_preset="v5_small",
        dtype=dtype,
        mp_size=mp_size,
    )
    cfg = model.config
    meta = model.meta or {}
    step = meta.get("step", meta.get("global_step", "Final"))
    loss = meta.get("loss", meta.get("train_loss", meta.get("eval_loss", "unknown")))
    print(f"✓ Model Loaded    : Step {step} | Loss: {loss}")
    print(f"✓ Architecture    : {cfg.num_shells} concentric shells, {cfg.surface_dim}D surface, {cfg.thinking_cycles} cycles")

    if protocol == "auto":
        is_sft = "sft" in os.path.basename(checkpoint_path).lower() or model._is_sft_checkpoint()
        active_protocol = "stim_act" if is_sft else "raw"
    else:
        active_protocol = protocol
    print(f"✓ Prompt Protocol : {active_protocol.upper()} ({'<stim>...</stim><act>' if active_protocol == 'stim_act' else 'Raw Completion'})\n")

    results_summary: Dict[str, Dict[str, Any]] = {}
    details_log: Dict[str, List[Any]] = {}

    start_total = time.time()

    # --------------------------------------------------------------------------
    # 1. ARC-Challenge
    # --------------------------------------------------------------------------
    if "all" in tasks or "arc_challenge" in tasks:
        print(f"🔬 [Task] Evaluating ARC-Challenge (allenai/ai2_arc test split, {num_fewshot}-shot)...")
        items = load_arc_dataset("ARC-Challenge", limit=samples_per_task)
        fs_prefix = _format_arc_fewshot_prefix(
            load_arc_dataset("ARC-Challenge", limit=num_fewshot, split="train"),
            protocol=active_protocol,
        ) if num_fewshot > 0 else ""
        corr_u, corr_n = 0, 0
        details = []

        t0 = time.time()
        for idx, item in enumerate(items, 1):
            prompt, eff_proto = _build_arc_prompt(fs_prefix, item["question"], active_protocol)
            pu, pn, _, _ = score_multiple_choice(model, tokenizer, prompt, item["choices"], device, protocol=eff_proto)
            ok_u = (pu == item["answer_idx"])
            ok_n = (pn == item["answer_idx"])
            if ok_u: corr_u += 1
            if ok_n: corr_n += 1
            details.append({"q": item["question"][:60], "target": item["answer_key"], "pred": item["labels"][pn], "correct": ok_n})
            if idx % 25 == 0 or idx == len(items):
                print(f"   [{idx}/{len(items)}] Current acc_norm: {(corr_n/idx)*100:.1f}%...")

        acc = (corr_u / max(1, len(items))) * 100.0
        acc_norm = (corr_n / max(1, len(items))) * 100.0
        se = calculate_stderr(acc_norm, len(items))
        results_summary["arc_challenge"] = {"acc": acc, "acc_norm": acc_norm, "stderr": se, "n": len(items), "time_sec": time.time() - t0}
        details_log["arc_challenge"] = details
        print(f"   ✓ ARC-Challenge : {acc_norm:.1f}% ± {se:.1f}% acc_norm ({corr_n}/{len(items)})\n")

    # --------------------------------------------------------------------------
    # 2. ARC-Easy
    # --------------------------------------------------------------------------
    if "all" in tasks or "arc_easy" in tasks:
        print(f"🔬 [Task] Evaluating ARC-Easy (allenai/ai2_arc test split, {num_fewshot}-shot)...")
        items = load_arc_dataset("ARC-Easy", limit=samples_per_task)
        fs_prefix = _format_arc_fewshot_prefix(
            load_arc_dataset("ARC-Easy", limit=num_fewshot, split="train"),
            protocol=active_protocol,
        ) if num_fewshot > 0 else ""
        corr_u, corr_n = 0, 0
        details = []

        t0 = time.time()
        for idx, item in enumerate(items, 1):
            prompt, eff_proto = _build_arc_prompt(fs_prefix, item["question"], active_protocol)
            pu, pn, _, _ = score_multiple_choice(model, tokenizer, prompt, item["choices"], device, protocol=eff_proto)
            ok_u = (pu == item["answer_idx"])
            ok_n = (pn == item["answer_idx"])
            if ok_u: corr_u += 1
            if ok_n: corr_n += 1
            details.append({"q": item["question"][:60], "target": item["answer_key"], "pred": item["labels"][pn], "correct": ok_n})
            if idx % 25 == 0 or idx == len(items):
                print(f"   [{idx}/{len(items)}] Current acc_norm: {(corr_n/idx)*100:.1f}%...")

        acc = (corr_u / max(1, len(items))) * 100.0
        acc_norm = (corr_n / max(1, len(items))) * 100.0
        se = calculate_stderr(acc_norm, len(items))
        results_summary["arc_easy"] = {"acc": acc, "acc_norm": acc_norm, "stderr": se, "n": len(items), "time_sec": time.time() - t0}
        details_log["arc_easy"] = details
        print(f"   ✓ ARC-Easy      : {acc_norm:.1f}% ± {se:.1f}% acc_norm ({corr_n}/{len(items)})\n")

    # --------------------------------------------------------------------------
    # 3. HellaSwag
    # --------------------------------------------------------------------------
    if "all" in tasks or "hellaswag" in tasks:
        print(f"🔬 [Task] Evaluating HellaSwag (Rowan/hellaswag validation split)...")
        items = load_hellaswag_dataset(limit=samples_per_task)
        corr_u, corr_n = 0, 0
        details = []

        t0 = time.time()
        for idx, item in enumerate(items, 1):
            prompt = item["context"]
            pu, pn, _, _ = score_multiple_choice(model, tokenizer, prompt, item["choices"], device, protocol=active_protocol)
            ok_u = (pu == item["answer_idx"])
            ok_n = (pn == item["answer_idx"])
            if ok_u: corr_u += 1
            if ok_n: corr_n += 1
            details.append({"ctx": item["context"][:60], "target": item["answer_idx"], "pred": pn, "correct": ok_n})
            if idx % 25 == 0 or idx == len(items):
                print(f"   [{idx}/{len(items)}] Current acc_norm: {(corr_n/idx)*100:.1f}%...")

        acc = (corr_u / max(1, len(items))) * 100.0
        acc_norm = (corr_n / max(1, len(items))) * 100.0
        se = calculate_stderr(acc_norm, len(items))
        results_summary["hellaswag"] = {"acc": acc, "acc_norm": acc_norm, "stderr": se, "n": len(items), "time_sec": time.time() - t0}
        details_log["hellaswag"] = details
        print(f"   ✓ HellaSwag     : {acc_norm:.1f}% ± {se:.1f}% acc_norm ({corr_n}/{len(items)})\n")

    # --------------------------------------------------------------------------
    # 4. MMLU
    # --------------------------------------------------------------------------
    if "all" in tasks or "mmlu" in tasks:
        print(f"🔬 [Task] Evaluating MMLU (cais/mmlu test split across STEM & Humanities)...")
        items = load_mmlu_dataset(limit=samples_per_task)
        corr_u, corr_n = 0, 0
        details = []

        t0 = time.time()
        for idx, item in enumerate(items, 1):
            if active_protocol == "raw" and num_fewshot == 0:
                # Lighteval mmlu_cloze formulation used for 0-shot base models (SmolLM2-135M ref)
                prompt = f"Question: {item['question'].strip()}\nAnswer:"
                pu, pn, _, _ = score_multiple_choice(model, tokenizer, prompt, item["choices"], device, protocol=active_protocol, include_labels=False)
            else:
                letters = ["A", "B", "C", "D"][:len(item["choices"])]
                opts_str = "\n".join(f"{lbl}. {ch.strip()}" for lbl, ch in zip(letters, item["choices"]))
                prompt = f"{item['question'].strip()}\n{opts_str}\nAnswer:"
                pu, pn, _, _ = score_multiple_choice(model, tokenizer, prompt, letters, device, protocol=active_protocol, include_labels=False)
            ok_u = (pu == item["answer_idx"])
            ok_n = (pn == item["answer_idx"])
            if ok_u: corr_u += 1
            if ok_n: corr_n += 1
            details.append({"q": item["question"][:60], "target": item["answer_idx"], "pred": pn, "correct": ok_n})
            if idx % 25 == 0 or idx == len(items):
                print(f"   [{idx}/{len(items)}] Current acc_norm: {(corr_n/idx)*100:.1f}%...")

        acc = (corr_u / max(1, len(items))) * 100.0
        acc_norm = (corr_n / max(1, len(items))) * 100.0
        se = calculate_stderr(acc_norm, len(items))
        results_summary["mmlu"] = {"acc": acc, "acc_norm": acc_norm, "stderr": se, "n": len(items), "time_sec": time.time() - t0}
        details_log["mmlu"] = details
        print(f"   ✓ MMLU          : {acc_norm:.1f}% ± {se:.1f}% acc_norm ({corr_n}/{len(items)})\n")

    # --------------------------------------------------------------------------
    # 5. Winogrande
    # --------------------------------------------------------------------------
    if "all" in tasks or "winogrande" in tasks:
        print(f"🔬 [Task] Evaluating Winogrande (allenai/winogrande validation split)...")
        items = load_winogrande_dataset(limit=samples_per_task)
        corr_u, corr_n = 0, 0
        details = []

        t0 = time.time()
        for idx, item in enumerate(items, 1):
            pu, pn, _, _ = score_winogrande_cloze(model, tokenizer, item["sentence"], item["choices"], protocol=active_protocol)
            ok_u = (pu == item["answer_idx"])
            ok_n = (pn == item["answer_idx"])
            if ok_u: corr_u += 1
            if ok_n: corr_n += 1
            details.append({"s": item["sentence"][:60], "target": item["answer_idx"], "pred": pn, "correct": ok_n})
            if idx % 25 == 0 or idx == len(items):
                print(f"   [{idx}/{len(items)}] Current acc_norm: {(corr_n/idx)*100:.1f}%...")

        acc = (corr_u / max(1, len(items))) * 100.0
        acc_norm = (corr_n / max(1, len(items))) * 100.0
        se = calculate_stderr(acc_norm, len(items))
        results_summary["winogrande"] = {"acc": acc, "acc_norm": acc_norm, "stderr": se, "n": len(items), "time_sec": time.time() - t0}
        details_log["winogrande"] = details
        print(f"   ✓ Winogrande    : {acc_norm:.1f}% ± {se:.1f}% acc_norm ({corr_n}/{len(items)})\n")

    # --------------------------------------------------------------------------
    # 6. OpenBookQA
    # --------------------------------------------------------------------------
    if "all" in tasks or "openbookqa" in tasks:
        print(f"🔬 [Task] Evaluating OpenBookQA (allenai/openbookqa test split)...")
        items = load_openbookqa_dataset(limit=samples_per_task)
        corr_u, corr_n = 0, 0
        details = []

        t0 = time.time()
        for idx, item in enumerate(items, 1):
            q_stem = item["question"].strip()
            if active_protocol == "raw" and not q_stem.endswith("?"):
                # EleutherAI lm-evaluation-harness openbookqa standard: direct question_stem completion
                prompt = q_stem
            else:
                prompt = f"Question: {q_stem}\nAnswer:"
            pu, pn, _, _ = score_multiple_choice(model, tokenizer, prompt, item["choices"], device, protocol=active_protocol, include_labels=False)
            ok_u = (pu == item["answer_idx"])
            ok_n = (pn == item["answer_idx"])
            if ok_u: corr_u += 1
            if ok_n: corr_n += 1
            details.append({"q": item["question"][:60], "target": item["answer_idx"], "pred": pn, "correct": ok_n})
            if idx % 25 == 0 or idx == len(items):
                print(f"   [{idx}/{len(items)}] Current acc_norm: {(corr_n/idx)*100:.1f}%...")

        acc = (corr_u / max(1, len(items))) * 100.0
        acc_norm = (corr_n / max(1, len(items))) * 100.0
        se = calculate_stderr(acc_norm, len(items))
        results_summary["openbookqa"] = {"acc": acc, "acc_norm": acc_norm, "stderr": se, "n": len(items), "time_sec": time.time() - t0}
        details_log["openbookqa"] = details
        print(f"   ✓ OpenBookQA    : {acc_norm:.1f}% ± {se:.1f}% acc_norm ({corr_n}/{len(items)})\n")

    # --------------------------------------------------------------------------
    # 7. GSM8K (Generative CoT Exact Match)
    # --------------------------------------------------------------------------
    if "all" in tasks or "gsm8k" in tasks:
        print(f"🔬 [Task] Evaluating GSM8K (openai/gsm8k test split, Generative Exact Match)...")
        items = load_gsm8k_dataset(limit=samples_per_task)
        corr_em = 0
        details = []

        t0 = time.time()
        for idx, item in enumerate(items, 1):
            if active_protocol == "stim_act":
                prompt_str = format_stimulus_prompt(f"Solve this math problem: {item['question']}") + " <act> "
            else:
                prompt_str = f"Question: {item['question']}\nAnswer: Let's calculate step by step:"

            gen_ans = str(
                model.generate_text(
                    prompt=prompt_str,
                    tokenizer=tokenizer,
                    max_new_tokens=128,
                    temperature=0.0,
                    repetition_penalty=1.15,
                    raw_prompt=True,
                )
            ).strip()
            extracted = extract_numerical_answer(gen_ans)
            target = _normalize_numeric_str(str(item["target_number"]))
            is_em = (extracted is not None and extracted == target)
            if is_em: corr_em += 1
            details.append({"q": item["question"][:60], "target": target, "pred": extracted, "correct": is_em})

        em_pct = (corr_em / max(1, len(items))) * 100.0
        se = calculate_stderr(em_pct, len(items))
        results_summary["gsm8k"] = {"acc": em_pct, "acc_norm": em_pct, "stderr": se, "n": len(items), "time_sec": time.time() - t0}
        details_log["gsm8k"] = details
        print(f"   ✓ GSM8K Exact Match : {em_pct:.1f}% ± {se:.1f}% ({corr_em}/{len(items)})\n")

    # --------------------------------------------------------------------------
    # Grand Comparison Table
    # --------------------------------------------------------------------------
    print("=" * 100)
    print("📊 OFFICIAL ACADEMIC BENCHMARK SCOREBOARD (Standardized EleutherAI / Lighteval Battery)")
    print("=" * 100)
    headers = f"{'Benchmark Task':<20} | {'N Samples':<10} | {'CerebroSpheroid (acc_norm)':<28} | {'Random Chance':<14} | {'SmolLM2-135M Ref':<16}"
    print(headers)
    print("-" * 100)

    all_acc_norms = []
    all_smollm_refs = []

    for t_name, data in results_summary.items():
        an = data["acc_norm"]
        se = data["stderr"]
        n = data["n"]
        rc = RANDOM_BASELINE.get(t_name, 25.0)
        s_ref = SMOLLM2_135M_REF.get(t_name, 0.0)

        all_acc_norms.append(an)
        all_smollm_refs.append(s_ref)

        val_str = f"{an:>5.1f}% ± {se:>4.1f}%"
        print(f"{t_name:<20} | {n:<10} | {val_str:<28} | {rc:>5.1f}%        | {s_ref:>5.1f}%")

    print("-" * 100)
    comp_cerebro = sum(all_acc_norms) / max(1, len(all_acc_norms))
    comp_smollm = sum(all_smollm_refs) / max(1, len(all_smollm_refs))
    print(f"{'COMPOSITE AVERAGE':<20} | {'—':<10} | {comp_cerebro:>5.1f}%                     | {'—':<14} | {comp_smollm:>5.1f}%")
    print("=" * 100)

    elapsed_total = time.time() - start_total
    print(f"\n⏱️ Total Benchmark Evaluation Time: {elapsed_total:.1f} seconds ({elapsed_total/60:.2f} minutes)")

    if export_json:
        out_data = {
            "metadata": {
                "checkpoint": os.path.basename(checkpoint_path),
                "step": step,
                "loss": loss,
                "protocol": active_protocol,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "device": str(device),
            },
            "summary": results_summary,
            "details": details_log,
        }
        os.makedirs(os.path.dirname(os.path.abspath(export_json)), exist_ok=True)
        with open(export_json, "w") as f:
            json.dump(out_data, f, indent=2)
        print(f"💾 Full Results Exported to: {export_json}\n")

    return results_summary, details_log


def main():
    parser = argparse.ArgumentParser(description="Official Academic Benchmark Battery for CerebroSpheroid V5 (Pure JAX)")
    default_ckpt = discover_latest_checkpoint(os.path.join(REPO_ROOT, "checkpoints"))[0] or "checkpoints/v5_micro_latest.safetensors"
    parser.add_argument("--checkpoint", type=str, default=default_ckpt, help="Path to .safetensors, .safetensors.zip, or .pt checkpoint")
    parser.add_argument("--tasks", type=str, default="all", help="Comma-separated tasks: arc_challenge,arc_easy,hellaswag,mmlu,winogrande,openbookqa,gsm8k,all")
    parser.add_argument("--samples", type=int, default=50, help="Number of questions per benchmark (e.g. 50, 100, 500)")
    parser.add_argument("--full", action="store_true", help="Evaluate full official dataset splits (thousands of questions)")
    parser.add_argument("--protocol", type=str, choices=["auto", "stim_act", "raw"], default="auto", help="Prompt formatting protocol")
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "bf16", "fp16", "fp32"], help="JAX compute dtype")
    parser.add_argument("--mp-size", type=int, default=1, help="Tensor parallel shards across multiple TPUs/GPUs")
    parser.add_argument("--num-fewshot", type=int, default=0, help="Number of few-shot examples prepended for ARC tasks (e.g. 25)")
    parser.add_argument("--export-json", type=str, default="eval/results/academic_benchmark_results.json", help="Path to export full JSON results")

    args = parser.parse_args()

    ckpt_path = os.path.join(REPO_ROOT, args.checkpoint) if not os.path.isabs(args.checkpoint) else args.checkpoint
    task_list = [t.strip().lower() for t in args.tasks.split(",")]
    samples = None if args.full else args.samples

    run_academic_benchmark_suite(
        checkpoint_path=ckpt_path,
        tasks=task_list,
        samples_per_task=samples,
        protocol=args.protocol,
        export_json=args.export_json,
        dtype=args.dtype,
        mp_size=args.mp_size,
        num_fewshot=args.num_fewshot,
    )


if __name__ == "__main__":
    main()
