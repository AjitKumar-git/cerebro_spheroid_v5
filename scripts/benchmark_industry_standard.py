#!/usr/bin/env python3
"""
🏆 CerebroSpheroid V5: Official Academic & Industry Benchmark Harness
=====================================================================
Powered directly by EleutherAI's `lm-evaluation-harness` (`lm_eval`)
wrapping `JAXCerebroEngine` in `lm_eval.api.model.LM`, compared against
published `SmolLM2-360M` reference scores.

Supported Standardized Benchmarks (via `lm_eval`):
1. ARC-Challenge (`arc_challenge`): Hard multi-step science
2. ARC-Easy      (`arc_easy`): Elementary science deduction
3. HellaSwag     (`hellaswag`): Physical commonsense continuation
4. MMLU          (`mmlu`): STEM, Humanities, Social Sciences
5. Winogrande    (`winogrande`): Coreference resolution
6. OpenBookQA    (`openbookqa`): Open book scientific QA
7. GSM8K         (`gsm8k`): Multi-step math (Exact Match)

Usage:
  # Quick 50-sample diagnostic across all tasks:
  python3 scripts/benchmark_industry_standard.py --checkpoint checkpoints/v5_small_bioflo_221000.pt --samples 50

  # 200-sample benchmark:
  python3 scripts/benchmark_industry_standard.py --checkpoint checkpoints/v5_small_bioflo_221000.pt --samples 200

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
from tqdm import tqdm

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import lm_eval
from lm_eval.api.model import LM
from lm_eval.utils import make_table

from src.corpus import build_tokenizer, format_stimulus_prompt
from src.jax.checkpoint import discover_latest_checkpoint
from src.jax.eval_runtime import JAXCerebroEngine

DEFAULT_ALL_TASKS = [
    "arc_challenge",
    "arc_easy",
    "hellaswag",
    "mmlu",
    "winogrande",
    "openbookqa",
    "gsm8k",
]

# Published SmolLM2-360M reference scores (Hugging Face Lighteval technical report)
SMOLLM2_360M_REF = {
    "arc_challenge": 38.0,
    "arc_easy": 68.1,
    "hellaswag": 54.5,
    "mmlu": 35.8,
    "winogrande": 52.5,
    "openbookqa": 37.4,
    "gsm8k": 7.4,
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
# 1. PURE-PYTHON TOKENIZATION & FORMATTING HELPERS
# ==============================================================================

def _clean_hellaswag_text(text: str) -> str:
    """Standard EleutherAI lm-evaluation-harness cleanup for WikiHow/ActivityNet markers in HellaSwag."""
    t = text.strip()
    t = t.replace(" [title]", ". ")
    t = re.sub(r"\[.*?\]", "", t)
    t = t.replace("  ", " ")
    t = re.sub(r"\s+\.", ".", t)
    return t.strip()


def _encode_prompt_with_bos(tokenizer: Any, prompt_str: str, max_ctx: int) -> List[int]:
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


# ==============================================================================
# 2. ELEUTHERAI LM-EVALUATION-HARNESS ADAPTER (PURE JAX)
# ==============================================================================

class CerebroSpheroidLM(LM):
    """EleutherAI lm-evaluation-harness adapter for CerebroSpheroid V5 (Pure JAX)."""

    def __init__(
        self,
        engine: JAXCerebroEngine,
        tokenizer: Any,
        protocol: str = "raw",
        max_gen_toks: int = 128,
    ):
        super().__init__()
        self.engine = engine
        self.tokenizer = tokenizer
        self.protocol = protocol
        self.pad_id = getattr(tokenizer, "pad_token_id", 0) or 0
        self.bos_id = getattr(tokenizer, "bos_token_id", None)
        self.eos_id = getattr(tokenizer, "eos_token_id", 2) or 2
        self._max_length = max(256, int(getattr(engine.config, "max_seq_len", 2048)) - 64)
        self._max_gen_toks = int(max_gen_toks)

    @property
    def eot_token_id(self) -> int:
        return int(self.eos_id)

    @property
    def max_length(self) -> int:
        return self._max_length

    @property
    def max_gen_toks(self) -> int:
        return self._max_gen_toks

    @property
    def batch_size(self) -> int:
        return 1

    @property
    def device(self) -> str:
        return "jax"

    def tok_encode(self, string: str, **kwargs) -> List[int]:
        del kwargs
        return list(self.tokenizer.encode(string, add_special_tokens=False))

    def tok_decode(self, tokens: List[int], **kwargs) -> str:
        del kwargs
        return self.tokenizer.decode(tokens, skip_special_tokens=True)

    def _format_context(self, context: str) -> str:
        if self.protocol == "stim_act" and "<stim>" not in context:
            return format_stimulus_prompt(context) + " <act>"
        return context

    def _encode_pair(self, context: str, continuation: str) -> Tuple[List[int], List[int]]:
        ctx = self._format_context(context)
        if not ctx:
            ctx_enc = [int(self.bos_id)] if self.bos_id is not None else [1]
            cont_enc = self.tok_encode(continuation)
            return ctx_enc, cont_enc
        return _encode_prompt_and_continuation(self.tokenizer, ctx, continuation, self._max_length)

    def loglikelihood(self, requests) -> List[Tuple[float, bool]]:
        results: List[Tuple[float, bool]] = []
        for req in tqdm(requests, desc="lm_eval loglikelihood", leave=False):
            context, continuation = req.args
            ctx_ids, cont_ids = self._encode_pair(context, continuation)
            if not cont_ids:
                results.append((0.0, True))
                continue
            sum_lp, _ = self.engine.score_continuation(ctx_ids, cont_ids, pad_id=self.pad_id)
            results.append((float(sum_lp), False))
        return results

    def loglikelihood_rolling(self, requests) -> List[float]:
        results: List[float] = []
        bos = [int(self.bos_id)] if self.bos_id is not None else [1]
        win = max(64, self._max_length - 16)
        for req in tqdm(requests, desc="lm_eval loglikelihood_rolling", leave=False):
            (text,) = req.args
            toks = self.tok_encode(text)
            if not toks:
                results.append(0.0)
                continue
            total_lp = 0.0
            for start in range(0, len(toks), win):
                chunk = toks[start : start + win]
                sum_lp, _ = self.engine.score_continuation(bos, chunk, pad_id=self.pad_id)
                total_lp += float(sum_lp)
            results.append(total_lp)
        return results

    def generate_until(self, requests) -> List[str]:
        results: List[str] = []
        for req in tqdm(requests, desc="lm_eval generate_until", leave=False):
            context, gen_kwargs = req.args
            gen_kwargs = dict(gen_kwargs or {})
            max_new = int(gen_kwargs.get("max_gen_toks", self._max_gen_toks))
            until = gen_kwargs.get("until", [])
            if isinstance(until, str):
                until = [until]
            prompt_str = self._format_context(context)
            text = self.engine.generate_text(
                prompt=prompt_str,
                tokenizer=self.tokenizer,
                max_new_tokens=max_new,
                temperature=0.0,
                repetition_penalty=1.0,
                raw_prompt=True,
            )
            if isinstance(text, dict):
                text = text.get("answer", "") or text.get("raw", "")
            for stop in until:
                if stop and stop in text:
                    text = text.split(stop, 1)[0]
            results.append(text)
        return results


def _extract_task_score(task_res: Dict[str, Any]) -> Tuple[float, float, str]:
    """Extracts primary percentage score, stderr, and metric name from an lm_eval task result dict."""
    preferred_keys = (
        ("acc_norm,none", "acc_norm_stderr,none", "acc_norm"),
        ("acc,none", "acc_stderr,none", "acc"),
        ("exact_match,strict-match", "exact_match_stderr,strict-match", "exact_match"),
        ("exact_match,flexible-extract", "exact_match_stderr,flexible-extract", "exact_match"),
        ("exact_match,none", "exact_match_stderr,none", "exact_match"),
    )
    for val_k, err_k, label in preferred_keys:
        if val_k in task_res and isinstance(task_res[val_k], (int, float)):
            val = float(task_res[val_k]) * 100.0
            err = float(task_res.get(err_k, 0.0) or 0.0) * 100.0
            return val, err, label
    return 0.0, 0.0, "acc"


# ==============================================================================
# 3. MAIN BENCHMARK ENGINE (ELEUTHERAI LM-EVAL)
# ==============================================================================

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
    adaptive_halting: bool = False,
):
    del device_str
    print("\n" + "=" * 98)
    print("🏆 CEREBROSPHEROID V5: OFFICIAL ACADEMIC BENCHMARK BATTERY (ELEUTHERAI LM-EVAL)")
    print(f"Checkpoint : {os.path.basename(checkpoint_path)}")
    print("Harness    : EleutherAI lm-evaluation-harness (Pure JAX)")
    print("=" * 98)

    devs = jax.devices()
    device = f"{jax.default_backend().upper()} x{len(devs)} ({devs[0].device_kind})" if devs else jax.default_backend().upper()
    print(f"⚙️ JAX Device Mesh  : {device} (mp_size={mp_size})")

    tok_dir = os.path.join(REPO_ROOT, "data", "tokenizer")
    tokenizer = build_tokenizer(tok_dir if os.path.exists(tok_dir) else "llama")

    engine = JAXCerebroEngine.from_checkpoint(
        checkpoint_path,
        default_preset="v5_small",
        dtype=dtype,
        mp_size=mp_size,
    )
    if adaptive_halting:
        _orig_build_eval_cfg = engine._build_eval_config
        def _adaptive_eval_cfg():
            c = _orig_build_eval_cfg()
            c.use_adaptive_thinking = True
            return c
        engine._build_eval_config = _adaptive_eval_cfg
        engine._score_jit_cache.clear()
    cfg = engine.config
    meta = engine.meta or {}
    step = meta.get("step", meta.get("global_step", "Final"))
    loss = meta.get("loss", meta.get("train_loss", meta.get("eval_loss", "unknown")))
    print(f"✓ Model Loaded    : Step {step} | Loss: {loss}")
    print(f"✓ Architecture    : {cfg.num_shells} concentric shells, {cfg.surface_dim}D surface, {cfg.thinking_cycles} cycles (adaptive_halting={adaptive_halting})")

    if protocol == "auto":
        active_protocol = "stim_act" if engine._is_sft_checkpoint() else "raw"
    else:
        active_protocol = protocol
    print(f"✓ Prompt Protocol : {active_protocol.upper()} ({'Stimulus-Action' if active_protocol == 'stim_act' else 'Raw Completion'})\n")

    expanded_tasks: List[str] = []
    for t in tasks:
        if t == "all":
            expanded_tasks.extend(DEFAULT_ALL_TASKS)
        elif t not in expanded_tasks:
            expanded_tasks.append(t)

    # Keep max_new_tokens=128 parity for generative benchmarks
    lm = CerebroSpheroidLM(
        engine=engine,
        tokenizer=tokenizer,
        protocol=active_protocol,
        max_gen_toks=128,
    )

    start_total = time.time()
    out = lm_eval.simple_evaluate(
        model=lm,
        tasks=expanded_tasks,
        num_fewshot=num_fewshot,
        limit=samples_per_task,
        log_samples=False,
    )
    elapsed_total = time.time() - start_total

    print("\n" + make_table(out))

    raw_results = out.get("results", {})
    n_samples_map = out.get("n-samples", {})
    results_summary: Dict[str, Dict[str, Any]] = {}

    print("\n" + "=" * 100)
    print("📊 OFFICIAL ACADEMIC BENCHMARK SCOREBOARD (EleutherAI lm-eval vs SmolLM2-360M)")
    print("=" * 100)
    headers = f"{'Benchmark Task':<20} | {'N Samples':<10} | {'CerebroSpheroid (primary)':<28} | {'Random Chance':<14} | {'SmolLM2-360M Ref':<16}"
    print(headers)
    print("-" * 100)

    all_scores: List[float] = []
    all_refs: List[float] = []
    for t_name in expanded_tasks:
        t_res = raw_results.get(t_name, {})
        score, se, metric_name = _extract_task_score(t_res)
        n_info = n_samples_map.get(t_name, {})
        n_eff = n_info.get("effective", samples_per_task or "full") if isinstance(n_info, dict) else (samples_per_task or "full")
        rc = RANDOM_BASELINE.get(t_name, 25.0)
        s_ref = SMOLLM2_360M_REF.get(t_name, 0.0)

        results_summary[t_name] = {
            "metric": metric_name,
            "score": score,
            "acc_norm": score,
            "stderr": se,
            "n": n_eff,
            "raw": t_res,
        }
        all_scores.append(score)
        all_refs.append(s_ref)
        val_str = f"{score:>5.1f}% ± {se:>4.1f}% ({metric_name})"
        print(f"{t_name:<20} | {str(n_eff):<10} | {val_str:<28} | {rc:>5.1f}%        | {s_ref:>5.1f}%")

    print("-" * 100)
    comp_cerebro = sum(all_scores) / max(1, len(all_scores))
    comp_smollm = sum(all_refs) / max(1, len(all_refs))
    print(f"{'COMPOSITE AVERAGE':<20} | {'—':<10} | {comp_cerebro:>5.1f}%                     | {'—':<14} | {comp_smollm:>5.1f}%")
    print("=" * 100)
    print(f"\n⏱️ Total Benchmark Evaluation Time: {elapsed_total:.1f} seconds ({elapsed_total/60:.2f} minutes)")

    if export_json:
        out_data = {
            "metadata": {
                "checkpoint": os.path.basename(checkpoint_path),
                "step": step,
                "loss": loss,
                "protocol": active_protocol,
                "harness": "eleutherai_lm_eval",
                "num_fewshot": num_fewshot,
                "limit": samples_per_task,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "device": str(device),
                "elapsed_sec": elapsed_total,
            },
            "summary": results_summary,
            "lm_eval_results": raw_results,
        }
        os.makedirs(os.path.dirname(os.path.abspath(export_json)), exist_ok=True)
        with open(export_json, "w") as f:
            json.dump(out_data, f, indent=2, default=str)
        print(f"💾 Full Results Exported to: {export_json}\n")

    return results_summary, raw_results


def main():
    parser = argparse.ArgumentParser(description="Official Academic Benchmark Battery for CerebroSpheroid V5 (EleutherAI lm-eval)")
    default_ckpt = discover_latest_checkpoint(os.path.join(REPO_ROOT, "checkpoints"))[0] or "checkpoints/v5_micro_latest.safetensors"
    parser.add_argument("--checkpoint", type=str, default=default_ckpt, help="Path to .safetensors, .safetensors.zip, or .pt checkpoint")
    parser.add_argument("--tasks", type=str, default="all", help="Comma-separated lm_eval tasks (e.g. arc_challenge,arc_easy,hellaswag,mmlu,winogrande,openbookqa,gsm8k,all)")
    parser.add_argument("--samples", type=int, default=50, help="Number of questions per benchmark (e.g. 50, 100, 500)")
    parser.add_argument("--full", action="store_true", help="Evaluate full official dataset splits (thousands of questions)")
    parser.add_argument("--protocol", type=str, choices=["auto", "stim_act", "raw"], default="auto", help="Prompt formatting protocol")
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "bf16", "fp16", "fp32"], help="JAX compute dtype")
    parser.add_argument("--mp-size", type=int, default=1, help="Tensor parallel shards across multiple TPUs/GPUs")
    parser.add_argument("--num-fewshot", type=int, default=0, help="Number of few-shot examples (default: 0)")
    parser.add_argument("--adaptive-halting", action="store_true", help="Enable use_adaptive_thinking during eval for checkpoints trained with adaptive halting")
    parser.add_argument("--export-json", type=str, default="eval/results/academic_benchmark_results.json", help="Path to export full JSON results")

    args = parser.parse_args()

    ckpt_path = os.path.join(REPO_ROOT, args.checkpoint) if not os.path.isabs(args.checkpoint) else args.checkpoint
    task_list = [t.strip().lower() for t in args.tasks.split(",") if t.strip()]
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
        adaptive_halting=args.adaptive_halting,
    )


if __name__ == "__main__":
    main()
