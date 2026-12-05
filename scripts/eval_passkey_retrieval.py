#!/usr/bin/env python3
"""
🔑 Long-Context Passkey Retrieval Evaluation Suite for CerebroSpheroid V5 (Pure JAX)
===================================================================================
Rigorous empirical benchmark testing contextual information retention across
multiple context lengths (256 -> 512 -> 1024 -> 2048 -> 4096 tokens)
and needle placement depths (Beginning: 10%, Middle: 50%, End: 90%).

Runs natively on TPU/GPU/CPU via JAX + Safetensors with zero PyTorch dependency.
"""

import argparse
import json
import os
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, WORKSPACE_ROOT)

import jax
from src.corpus import build_tokenizer
from src.jax.checkpoint import discover_latest_checkpoint
from src.jax.eval_runtime import JAXCerebroEngine

FILLER_SENTENCES = [
    "The sky above the port was the color of television, tuned to a dead channel.",
    "The quick brown fox jumps over the lazy dog in the tranquil afternoon breeze.",
    "A journey of a thousand miles begins with a single deliberate step forward.",
    "Deep inside the concentric spherical laminae, cortical representations evolve smoothly.",
    "Scientific inquiry demands transparent empirical verification rather than assumptions.",
    "The invariant manifold preserves relational topology across continuous phase transformations.",
    "Geometric deep learning leverages non-Euclidean symmetries for compact neural representation.",
    "Information flow through axonal shortcut tracts balances local convection and global integration.",
]


def generate_filler_text(target_tokens: int, tokenizer: Any) -> str:
    """Generates coherent filler text of approximately target_tokens length."""
    text_chunks = []
    current_tokens = 0
    rng = random.Random(42)

    while current_tokens < target_tokens:
        sentence = rng.choice(FILLER_SENTENCES)
        text_chunks.append(sentence)
        current_tokens += len(tokenizer.encode(" " + sentence, add_special_tokens=False))

    return " ".join(text_chunks)


def build_passkey_prompt(
    total_tokens: int,
    depth: float,
    passkey: str,
    tokenizer: Any,
) -> Tuple[str, str]:
    """
    Constructs a document of exact target token length containing a hidden passkey at depth.
    Depth is in [0.0, 1.0]: 0.1 = beginning, 0.5 = middle, 0.9 = end.
    """
    prefix_inst = "There is an important secret hidden in the following document. Memorize it carefully.\n\n"
    needle = f"The secret passkey is {passkey}. Remember this passkey.\n"
    question = "\nWhat is the secret passkey? The secret passkey is"

    inst_tokens = len(tokenizer.encode(prefix_inst, add_special_tokens=False))
    needle_tokens = len(tokenizer.encode(needle, add_special_tokens=False))
    q_tokens = len(tokenizer.encode(question, add_special_tokens=False))

    overhead = inst_tokens + needle_tokens + q_tokens
    filler_budget = max(0, total_tokens - overhead)

    tokens_before = int(filler_budget * depth)
    tokens_after = filler_budget - tokens_before

    filler_before = generate_filler_text(tokens_before, tokenizer)
    filler_after = generate_filler_text(tokens_after, tokenizer)

    ids_before = tokenizer.encode(filler_before, add_special_tokens=False)[:tokens_before]
    ids_after = tokenizer.encode(filler_after, add_special_tokens=False)[:tokens_after]

    text_before = tokenizer.decode(ids_before)
    text_after = tokenizer.decode(ids_after)

    full_prompt = f"{prefix_inst}{text_before}\n{needle}\n{text_after}{question}"
    return full_prompt, passkey


def evaluate_passkey_matrix(
    engine: Optional[JAXCerebroEngine] = None,
    tokenizer: Any = None,
    lengths: List[int] = None,
    depths: List[float] = None,
    trials_per_cell: int = 3,
    digits: int = 5,
    model: Optional[Any] = None,
    device: Optional[Any] = None,
) -> Dict[str, Any]:
    """Runs the full (length x depth) evaluation matrix (JAX engine or optional PyTorch model)."""
    active_engine = engine if engine is not None else model
    if active_engine is None:
        raise ValueError("evaluate_passkey_matrix requires either `engine` (JAX) or `model` (PyTorch).")
    lengths = lengths or [512]
    depths = depths or [0.1, 0.5, 0.9]
    depth_labels = {0.1: "Beginning (10%)", 0.5: "Middle (50%)", 0.9: "End (90%)"}
    results_matrix: Dict[int, Dict[float, float]] = {}
    details: List[Dict[str, Any]] = []

    print("\n" + "=" * 78)
    print(f"🔑 CerebroSpheroid V5 Long-Context Passkey Retrieval Benchmark ({digits}-digit passkeys)")
    print(f"   JAX Backend             : {jax.default_backend().upper()} ({len(jax.devices())} device(s))")
    print(f"   Tested Context Lengths  : {lengths}")
    print(f"   Tested Placement Depths : {[depth_labels.get(d, f'{int(d*100)}%') for d in depths]}")
    print(f"   Trials per Cell         : {trials_per_cell}")
    print("=" * 78)

    total_cells = len(lengths) * len(depths)
    cell_idx = 0

    for length in lengths:
        results_matrix[length] = {}
        for depth in depths:
            cell_idx += 1
            label = depth_labels.get(depth, f"{int(depth*100)}%")
            correct_count = 0
            trial_times = []

            for trial in range(trials_per_cell):
                if digits == 1:
                    passkey = f"{random.randint(1, 9)}"
                elif digits == 2:
                    passkey = f"{random.randint(10, 99)}"
                elif digits == 3:
                    passkey = f"{random.randint(100, 999)}"
                elif digits == 4:
                    passkey = f"{random.randint(1000, 9999)}"
                else:
                    passkey = f"{random.randint(10000, 99999)}"
                prompt, target = build_passkey_prompt(length, depth, passkey, tokenizer)

                t0 = time.time()
                gen_kwargs = dict(
                    prompt=prompt,
                    tokenizer=tokenizer,
                    max_new_tokens=16,
                    temperature=0.01,
                    return_parsed=False,
                )
                if engine is None and device is not None:
                    gen_kwargs["device"] = device
                output = active_engine.generate_text(**gen_kwargs)
                elapsed = time.time() - t0
                trial_times.append(elapsed)

                response_text = str(output).strip()
                hit = (target in response_text) or bool(re.search(rf"\b{target}\b", response_text))
                if hit:
                    correct_count += 1

                details.append({
                    "length": length,
                    "depth": depth,
                    "trial": trial + 1,
                    "passkey": passkey,
                    "response": response_text,
                    "hit": hit,
                    "latency": elapsed,
                })

            acc = (correct_count / trials_per_cell) * 100.0
            results_matrix[length][depth] = acc
            mean_time = sum(trial_times) / max(len(trial_times), 1)
            print(
                f"[{cell_idx:2d}/{total_cells}] Length: {length:5d} tokens | Depth: {label:<16} "
                f"| Acc: {acc:5.1f}% ({correct_count}/{trials_per_cell}) | {mean_time:.2f}s/trial"
            )

    print("\n" + "=" * 78)
    print("📊 PASSKEY RETRIEVAL ACCURACY MATRIX (%)")
    print("=" * 78)
    headers = ["Context Length"] + [depth_labels.get(d, f"{int(d*100)}%") for d in depths] + ["Mean Acc"]
    row_fmt = "{:<16}" + "{:<18}" * len(depths) + "{:<12}"
    print(row_fmt.format(*headers))
    print("-" * 78)

    all_accs = []
    for length in lengths:
        row_accs = [results_matrix[length][d] for d in depths]
        mean_row = sum(row_accs) / len(row_accs)
        all_accs.append(mean_row)
        formatted_row = [f"{length} tokens"] + [f"{acc:5.1f}%" for acc in row_accs] + [f"{mean_row:5.1f}%"]
        print(row_fmt.format(*formatted_row))

    print("-" * 78)
    overall_mean = sum(all_accs) / max(len(all_accs), 1)
    status_str = "🟢 RELIABLE" if overall_mean >= 75.0 else ("🟡 PARTIAL / DEVELOPING" if overall_mean >= 40.0 else "🔴 WEAK / UNRELIABLE")
    print(f"Overall Retrieval Score: {overall_mean:5.1f}% [{status_str}] (Trials per cell: {trials_per_cell})\n")
    if overall_mean < 75.0:
        print("💡 Diagnostic Note: Evidence reflects partial capability, not reliable long-context attention. Full 4K retrieval requires balanced prompt centroid pooling, deeper sensory layers, and expanded retrieval curriculum training.\n")

    return {
        "matrix": results_matrix,
        "overall_accuracy": overall_mean,
        "details": details,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate passkey retrieval on CerebroSpheroid V5 (Pure JAX).")
    default_ckpt = discover_latest_checkpoint(os.path.join(WORKSPACE_ROOT, "checkpoints"))[0] or "checkpoints/v5_micro_latest.safetensors"
    parser.add_argument("--checkpoint", type=str, default=default_ckpt, help="Path to .safetensors, .safetensors.zip, or .pt checkpoint")
    parser.add_argument("--lengths", type=str, default="256,512,1024,2048,4096", help="Comma-separated context lengths")
    parser.add_argument("--depths", type=str, default="0.1,0.5,0.9", help="Comma-separated needle depths")
    parser.add_argument("--trials", type=int, default=5, help="Number of trials per cell")
    parser.add_argument("--digits", type=int, default=5, choices=[1, 2, 3, 4, 5], help="Number of digits in passkey")
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "bf16", "fp16", "fp32"], help="JAX compute dtype")
    parser.add_argument("--mp-size", type=int, default=1, help="Tensor parallel shards across multiple TPUs/GPUs")
    parser.add_argument("--tokenizer", type=str, default="auto", help="Tokenizer name, path, or 'auto'")
    parser.add_argument("--use-rope", type=lambda x: (str(x).lower() in ["true", "1", "yes"]), default=None, help="Override use_rope setting")
    parser.add_argument("--output-json", type=str, default=None, help="Optional path to save JSON results")
    args = parser.parse_args()

    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    depths = [float(x.strip()) for x in args.depths.split(",") if x.strip()]

    ckpt_path = os.path.join(WORKSPACE_ROOT, args.checkpoint) if not os.path.isabs(args.checkpoint) else args.checkpoint
    if not os.path.exists(ckpt_path):
        print(f"❌ Checkpoint not found: {ckpt_path}")
        sys.exit(1)

    print(f"⚙️ Loading JAX model checkpoint: {ckpt_path} on {jax.default_backend().upper()}...")
    engine = JAXCerebroEngine.from_checkpoint(
        ckpt_path,
        default_preset="v5_small",
        dtype=args.dtype,
        use_rope=args.use_rope,
        mp_size=args.mp_size,
    )
    cfg = engine.config

    if args.tokenizer == "auto":
        if cfg.vocab_size == 32000:
            print("⚙️ Auto-detected vocab_size 32,000 -> Loading LLaMA 32k tokenizer...")
            tokenizer = build_tokenizer("llama")
        else:
            print(f"⚙️ Auto-detected vocab_size {cfg.vocab_size} -> Loading Qwen/Qwen2.5-0.5B tokenizer...")
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
    else:
        print(f"⚙️ Loading tokenizer: {args.tokenizer}...")
        try:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
        except Exception as e:
            print(f"⚠️ Failed to load {args.tokenizer}, falling back to build_tokenizer(): {e}")
            tokenizer = build_tokenizer("llama")

    print(f"✅ JAX Model loaded: {cfg.surface_dim}D, {cfg.num_shells} shells, {cfg.num_heads} heads, use_rope={cfg.use_rope}")

    eval_res = evaluate_passkey_matrix(
        engine=engine,
        tokenizer=tokenizer,
        lengths=lengths,
        depths=depths,
        trials_per_cell=args.trials,
        digits=args.digits,
    )

    if args.output_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
        with open(args.output_json, "w") as f:
            json.dump(eval_res, f, indent=2)
        print(f"💾 Results saved to JSON: {args.output_json}")


if __name__ == "__main__":
    main()
