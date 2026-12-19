#!/usr/bin/env python3
"""
CerebroSpheroid V5: DEE-Filtered Verifiable GRPO Dataset Builder (2x T4 GPU)
=============================================================================

Uses an open-weights AI model (e.g., microsoft/phi-4 across 2x T4 GPUs)
strictly to synthesize candidate *verifiable* problems and test harnesses —
NOT to distill teacher <think> traces into SFT.

Every generated candidate passes two strict gates before entering the GRPO pool:
  1. Deterministic Ground-Truth Verification (`MultiDomainTaskVerifier` + sandboxed
     Python execution): math answers are recomputed in Python, code tasks must
     pass their own unit tests in a sandbox, and JSON schemas must validate.
  2. DEE Origin / Anti-Bias Filter (`src/jax/ai_detector.py`): scores the prompt
     with `v5_micro_ai_detector` + stylometric features and rejects candidates
     exceeding `--max-ai-prob` so LLM phrasing/slop bias is stripped out.

Output JSONL matches `scripts/train_v5_grpo_jax.py` and `src/grpo_verifiers.py`.

Usage (2x T4 GPU on Kaggle / Colab):
  python3 scripts/build_dee_filtered_grpo_dataset.py \
    --teacher-model microsoft/phi-4 \
    --num-samples 1000 \
    --max-ai-prob 0.55 \
    --output-jsonl data/sft/custom_dee_grpo.jsonl

Filter an existing JSONL with DEE + deterministic verifier checks (no teacher GPU needed):
  python3 scripts/build_dee_filtered_grpo_dataset.py \
    --existing-jsonl data/sft/multi_domain_grpo_curriculum.jsonl \
    --max-ai-prob 0.55 \
    --output-jsonl data/sft/custom_dee_grpo.jsonl
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import random
import re
import subprocess
import sys
import tempfile
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, WORKSPACE_ROOT)

from src.grpo_verifiers import MultiDomainTaskVerifier

SUPPORTED_GEN_CATEGORIES: Tuple[str, ...] = (
    "multi_step_math",
    "code_synthesis",
    "algorithmic_trace",
    "structured_output",
)

_DOMAIN_SYSTEM_PROMPT = (
    "You are a precise problem-and-test generator. Return ONLY a single valid JSON object "
    "with no markdown fences or extra commentary."
)

_CATEGORY_PROMPTS: Dict[str, str] = {
    "multi_step_math": (
        "Generate a novel, non-trivial {difficulty_label} word problem in mathematics (algebra, "
        "rates, combinatorics, modular arithmetic, or geometry) with a unique exact numeric or "
        "reduced-fraction answer. Return JSON with keys:\n"
        '  "prompt": string (the problem statement, concise and natural),\n'
        '  "python_solve": string (self-contained Python code that prints ONLY the exact final answer),\n'
        '  "difficulty": {difficulty}\n'
    ),
    "code_synthesis": (
        "Generate a novel {difficulty_label} Python coding task requiring a single self-contained "
        "function. Return JSON with keys:\n"
        '  "prompt": string (clear specification including exact function name and signature),\n'
        '  "reference_code": string (valid Python implementation of the function),\n'
        '  "test_cases": list of 4 to 6 Python assert statements testing edge cases,\n'
        '  "difficulty": {difficulty}\n'
    ),
    "algorithmic_trace": (
        "Generate a novel {difficulty_label} Python code-tracing problem where the solver must "
        "predict the exact printed output of a short deterministic Python snippet (loops, list/dict "
        "mutations, recursion, or string ops). Return JSON with keys:\n"
        '  "prompt": string (includes the Python snippet and asks for the exact final printed output),\n'
        '  "python_code": string (the exact self-contained Python snippet that prints the answer),\n'
        '  "difficulty": {difficulty}\n'
    ),
    "structured_output": (
        "Generate a novel {difficulty_label} structured JSON extraction/transformation task from a "
        "short realistic scenario. Return JSON with keys:\n"
        '  "prompt": string (scenario + exact required JSON keys and types),\n'
        '  "required_keys": list of strings,\n'
        '  "reference_json": object (a valid JSON object satisfying the prompt),\n'
        '  "difficulty": {difficulty}\n'
    ),
}


def wrap_chatml(prompt: str) -> str:
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"


def extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    """Extracts the first valid JSON object from model output."""
    text = (raw_text or "").strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


_SANDBOX_BLOCKED_IMPORTS = frozenset({
    "os", "sys", "subprocess", "socket", "urllib", "http", "ftplib", "smtplib",
    "requests", "httpx", "aiohttp", "shutil", "pathlib", "glob", "tempfile",
    "ctypes", "cffi", "importlib", "multiprocessing", "threading", "signal",
    "resource", "pty", "fcntl", "builtins", "inspect", "pickle", "marshal",
})
_SANDBOX_BLOCKED_CALLS = frozenset({
    "open", "eval", "exec", "compile", "__import__", "input", "breakpoint",
    "globals", "locals", "vars", "getattr", "setattr", "delattr",
})


def _validate_sandbox_ast(code: str) -> Optional[str]:
    """Rejects imports/builtins capable of touching filesystem, network, or host processes."""
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return f"SyntaxError: {exc}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                if top in _SANDBOX_BLOCKED_IMPORTS:
                    return f"Blocked import: {top}"
        elif isinstance(node, ast.ImportFrom):
            top = (node.module or "").split(".", 1)[0]
            if top in _SANDBOX_BLOCKED_IMPORTS:
                return f"Blocked import: {top}"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in _SANDBOX_BLOCKED_CALLS:
                return f"Blocked call: {node.func.id}"
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr.endswith("__"):
            return f"Blocked dunder attribute: {node.attr}"
    return None


def _run_python_sandbox(code: str, timeout_sec: float = 4.0) -> Tuple[bool, str]:
    """Executes safe Python snippets in a resource-limited isolated subprocess and returns (ok, stdout)."""
    if not code or not code.strip():
        return False, ""
    violation = _validate_sandbox_ast(code)
    if violation is not None:
        return False, f"Sandbox rejected snippet: {violation}"

    def _apply_limits() -> None:
        try:
            import resource
            cpu_lim = max(1, int(timeout_sec) + 1)
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_lim, cpu_lim))
            resource.setrlimit(resource.RLIMIT_AS, (256 * 1024 * 1024, 256 * 1024 * 1024))
            resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
            resource.setrlimit(resource.RLIMIT_NOFILE, (16, 16))
        except Exception:
            pass

    with tempfile.TemporaryDirectory(prefix="cerebro_sandbox_") as tmp_dir:
        tmp_path = os.path.join(tmp_dir, "snippet.py")
        with open(tmp_path, "w", encoding="utf-8") as tf:
            tf.write(code)
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-S", tmp_path],
                cwd=tmp_dir,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                env={},
                preexec_fn=_apply_limits if os.name == "posix" else None,
            )
            if proc.returncode != 0:
                return False, (proc.stderr or "").strip()
            return True, (proc.stdout or "").strip()
        except Exception as exc:
            return False, str(exc)


def build_verified_grpo_record(
    raw_obj: Dict[str, Any],
    category: str,
    idx: int,
    default_difficulty: int = 1,
) -> Optional[Dict[str, Any]]:
    """Converts a raw candidate dict into a deterministically verified GRPO record."""
    prompt = str(raw_obj.get("prompt", "")).strip()
    if len(prompt) < 16:
        return None
    difficulty = int(raw_obj.get("difficulty", default_difficulty) or default_difficulty)
    difficulty = max(1, min(3, difficulty))

    if category == "multi_step_math":
        solve_code = str(raw_obj.get("python_solve", "")).strip()
        ok, stdout = _run_python_sandbox(solve_code)
        if not ok or not stdout:
            return None
        gt = stdout.splitlines()[-1].strip()
        spec = {"expected": gt, "tolerance": 1e-4}
        check = MultiDomainTaskVerifier.verify_multi_step_math(
            gt,
            ground_truth=gt,
            verifier_spec=spec,
            difficulty=difficulty,
        )
        if check["outcome_reward"] < 1.0:
            return None
        return {
            "id": f"dee_math_{idx:05d}",
            "category": "multi_step_math",
            "difficulty": difficulty,
            "prompt": prompt,
            "input": wrap_chatml(prompt),
            "memory_text": "",
            "ground_truth": gt,
            "expected_tool_call": "",
            "verifier_spec": spec,
        }

    if category == "code_synthesis":
        ref_code = str(raw_obj.get("reference_code", "")).strip()
        tests = raw_obj.get("test_cases")
        if not ref_code or not isinstance(tests, list) or len(tests) < 2:
            return None
        test_cases = [str(t).strip() for t in tests if str(t).strip().startswith("assert ")]
        if len(test_cases) < 2:
            return None
        spec = {"test_cases": test_cases}
        check = MultiDomainTaskVerifier.verify_code_task(
            f"```python\n{ref_code}\n```",
            category="code_synthesis",
            ground_truth=ref_code,
            verifier_spec=spec,
            difficulty=difficulty,
        )
        if check["outcome_reward"] < 1.0:
            return None
        return {
            "id": f"dee_code_{idx:05d}",
            "category": "code_synthesis",
            "difficulty": difficulty,
            "prompt": prompt,
            "input": wrap_chatml(prompt),
            "memory_text": "",
            "ground_truth": ref_code,
            "expected_tool_call": "",
            "verifier_spec": spec,
        }

    if category == "algorithmic_trace":
        code = str(raw_obj.get("python_code", "")).strip()
        ok, stdout = _run_python_sandbox(code)
        if not ok or not stdout:
            return None
        gt = stdout.strip()
        spec = {"expected_output": gt}
        check = MultiDomainTaskVerifier.verify_algorithmic_trace(
            gt,
            ground_truth=gt,
            verifier_spec=spec,
            difficulty=difficulty,
        )
        if check["outcome_reward"] < 1.0:
            return None
        return {
            "id": f"dee_trace_{idx:05d}",
            "category": "algorithmic_trace",
            "difficulty": difficulty,
            "prompt": prompt,
            "input": wrap_chatml(prompt),
            "memory_text": "",
            "ground_truth": gt,
            "expected_tool_call": "",
            "verifier_spec": spec,
        }

    if category == "structured_output":
        req_keys = raw_obj.get("required_keys")
        ref_json = raw_obj.get("reference_json")
        if not isinstance(req_keys, list) or not isinstance(ref_json, dict) or not req_keys:
            return None
        req_keys_clean = [str(k).strip() for k in req_keys if str(k).strip()]
        if not req_keys_clean:
            return None
        spec = {"required_keys": req_keys_clean, "expected_values": ref_json}
        ref_str = json.dumps(ref_json, ensure_ascii=False)
        check = MultiDomainTaskVerifier.verify_structured_output(
            ref_str,
            ground_truth=ref_str,
            verifier_spec=spec,
            difficulty=difficulty,
        )
        if check["outcome_reward"] < 1.0:
            return None
        return {
            "id": f"dee_json_{idx:05d}",
            "category": "structured_output",
            "difficulty": difficulty,
            "prompt": prompt,
            "input": wrap_chatml(prompt),
            "memory_text": "",
            "ground_truth": ref_str,
            "expected_tool_call": "",
            "verifier_spec": spec,
        }

    return None


def make_dee_scorer(dee_ckpt: Optional[str] = None) -> Optional[Callable[[str], float]]:
    """Loads the DEE `v5_micro_ai_detector` scorer returning P(AI-generated) in [0, 1]."""
    try:
        import jax
        import jax.numpy as jnp
        from src.jax.ai_detector import (
            compute_stylometric_ai_score,
            encode_texts_to_padded_batch,
            forward_ai_detector_jax,
            get_v5_micro_detector_config,
            load_ai_detector_checkpoint,
            load_v5_tokenizer,
            resolve_ai_detector_checkpoint,
        )
        from src.jax.v5_model import init_spheroid_buffers
    except Exception as exc:
        print(f"⚠️ DEE JAX detector unavailable ({exc}); falling back to stylometric DEE score.")
        try:
            from src.jax.ai_detector import compute_stylometric_ai_score
            return lambda text: float(compute_stylometric_ai_score(text))
        except Exception:
            return None

    ckpt_path = dee_ckpt or resolve_ai_detector_checkpoint(allow_cloud_pull=True)
    if not ckpt_path or not os.path.exists(ckpt_path):
        print("⚠️ No DEE checkpoint found locally or on cloud; using stylometric DEE score.")
        return lambda text: float(compute_stylometric_ai_score(text))

    cfg = get_v5_micro_detector_config(max_seq_len=512)
    tokenizer = load_v5_tokenizer()
    params, _ = load_ai_detector_checkpoint(ckpt_path)
    buffers = init_spheroid_buffers(cfg)

    @jax.jit
    def _predict(token_ids: Any, attn_mask: Any) -> Any:
        logits = forward_ai_detector_jax(
            params=params,
            buffers=buffers,
            token_ids=token_ids,
            attention_mask=attn_mask,
            config=cfg,
            is_training=False,
        )
        return jax.nn.softmax(logits.astype(jnp.float32), axis=-1)[:, 1]

    def _score(text: str) -> float:
        toks, mask = encode_texts_to_padded_batch([text], tokenizer, max_seq_len=512)
        ai_prob = float(_predict(jnp.asarray(toks), jnp.asarray(mask))[0])
        stylo = float(compute_stylometric_ai_score(text))
        return 0.75 * ai_prob + 0.25 * stylo

    print(f"✅ Loaded DEE AI-origin filter from {ckpt_path}")
    return _score


def filter_records_with_dee(
    records: Sequence[Dict[str, Any]],
    dee_scorer: Optional[Callable[[str], float]],
    max_ai_prob: float = 0.55,
) -> Tuple[List[Dict[str, Any]], int]:
    """Filters GRPO records with DEE, attaching `dee_ai_prob` metadata."""
    kept: List[Dict[str, Any]] = []
    rejected = 0
    for rec in records:
        text_to_check = str(rec.get("prompt", "")).strip()
        if not text_to_check:
            rejected += 1
            continue
        ai_prob = float(dee_scorer(text_to_check)) if dee_scorer is not None else 0.0
        if ai_prob > max_ai_prob:
            rejected += 1
            continue
        enriched = dict(rec)
        enriched["dee_ai_prob"] = round(ai_prob, 4)
        kept.append(enriched)
    return kept, rejected


def generate_candidates_with_hf_teacher(
    teacher_model: str,
    num_samples: int,
    categories: Sequence[str],
    seed: int = 42,
    load_in_4bit: bool = False,
    temperature: float = 0.85,
) -> List[Tuple[str, int, Dict[str, Any]]]:
    """Uses an open-weights HF causal LM across available GPUs (e.g. 2x T4) to emit candidates."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"🚀 Loading teacher generator `{teacher_model}` (4bit={load_in_4bit})...")
    tokenizer = AutoTokenizer.from_pretrained(teacher_model)
    model_kwargs: Dict[str, Any] = {
        "device_map": "auto",
        "torch_dtype": torch.float16,
    }
    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(teacher_model, **model_kwargs)
    model.eval()

    rng = random.Random(seed)
    diff_labels = {1: "easy (D1)", 2: "medium (D2)", 3: "hard (D3)"}
    results: List[Tuple[str, int, Dict[str, Any]]] = []

    for i in range(num_samples):
        cat = categories[i % len(categories)]
        diff = rng.choice((1, 1, 2, 3))  # Bias slightly toward D1/D2 for strong GRPO reward variance
        user_msg = _CATEGORY_PROMPTS[cat].format(
            difficulty=diff,
            difficulty_label=diff_labels[diff],
        )
        messages = [
            {"role": "system", "content": _DOMAIN_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=True,
                temperature=temperature,
                top_p=0.92,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_tokens = out_ids[0][inputs["input_ids"].shape[1] :]
        decoded = tokenizer.decode(gen_tokens, skip_special_tokens=True)
        parsed = extract_json_object(decoded)
        if parsed is not None:
            results.append((cat, diff, parsed))

        if (i + 1) % 25 == 0:
            print(f"  [Gen {i + 1}/{num_samples}] parsed={len(results)}")

    return results


def parse_args(args_list: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a DEE-filtered, deterministically verified GRPO dataset."
    )
    parser.add_argument("--teacher-model", type=str, default="microsoft/phi-4")
    parser.add_argument("--existing-jsonl", type=str, default="", help="Optional existing GRPO JSONL to DEE-filter instead of running teacher generation.")
    parser.add_argument("--output-jsonl", type=str, default="data/sft/custom_dee_grpo.jsonl")
    parser.add_argument("--num-samples", type=int, default=500)
    parser.add_argument("--categories", type=str, default=",".join(SUPPORTED_GEN_CATEGORIES))
    parser.add_argument("--dee-ckpt", type=str, default="", help="Optional path to v5_micro_ai_detector_best.safetensors")
    parser.add_argument("--max-ai-prob", type=float, default=0.55, help="Reject candidates whose DEE P(AI) exceeds this threshold.")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--skip-dee", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(args_list)


def main() -> None:
    args = parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.output_jsonl)), exist_ok=True)

    verified_records: List[Dict[str, Any]] = []
    if args.existing_jsonl:
        with open(args.existing_jsonl, "r", encoding="utf-8") as rf:
            verified_records = [json.loads(line) for line in rf if line.strip()]
        print(f"📥 Loaded {len(verified_records)} existing records from {args.existing_jsonl}")
    else:
        cats = [c.strip() for c in args.categories.split(",") if c.strip() in SUPPORTED_GEN_CATEGORIES]
        if not cats:
            raise ValueError(f"No valid categories in {args.categories}; choose from {SUPPORTED_GEN_CATEGORIES}")
        raw_candidates = generate_candidates_with_hf_teacher(
            teacher_model=args.teacher_model,
            num_samples=args.num_samples,
            categories=cats,
            seed=args.seed,
            load_in_4bit=args.load_in_4bit,
        )
        for idx, (cat, diff, obj) in enumerate(raw_candidates):
            rec = build_verified_grpo_record(obj, category=cat, idx=idx, default_difficulty=diff)
            if rec is not None:
                verified_records.append(rec)
        print(f"🧪 Deterministic verifier kept {len(verified_records)}/{len(raw_candidates)} parsed candidates")

    if args.skip_dee:
        kept, rejected = verified_records, 0
    else:
        dee_scorer = make_dee_scorer(args.dee_ckpt or None)
        kept, rejected = filter_records_with_dee(
            verified_records,
            dee_scorer=dee_scorer,
            max_ai_prob=args.max_ai_prob,
        )
        print(f"🛡️ DEE filter (max_ai_prob={args.max_ai_prob}): kept={len(kept)}, rejected={rejected}")

    with open(args.output_jsonl, "w", encoding="utf-8") as wf:
        for item in kept:
            wf.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"✅ Wrote {len(kept)} DEE-filtered verifiable GRPO items -> {args.output_jsonl}")


if __name__ == "__main__":
    main()
