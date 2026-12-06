#!/usr/bin/env python3
"""
🧠 CerebroSpheroid V5: Procedural Tri-Pillar Knowledge SFT & GRPO Dataset Builder
==================================================================================
Synthesizes procedural routing & grounding training traces for `v5_micro` (41M)
so parametric weights learn *how to reason and retrieve* while `FACTUAL_DB` and
`sensory_kv` hold *what to retrieve*:

  Four Balanced Procedural Trace Families:
    1. direct_resonance_grounding : Fact is injected into `memory_text` (`sensory_kv`)
                                    alongside distractors -> answer directly, NO <tool_call>.
    2. factual_tool_required      : Fact is absent from `memory_text` -> <think> +
                                    <tool_call> factual_db(...) / kv_get(...) / sql_query(...).
    3. closed_loop_kv_extract     : <tool_response> exact_value </tool_response> present ->
                                    faithful verbatim extraction, zero hallucination.
    4. knowledge_abstention       : Fact absent from both `memory_text` and DB -> calibrated
                                    abstention rather than fabrication.

  - Blends real `kv_facts` (17 built-in tables + any imported JSON/CSV/Parquet KV files)
    with randomized zero-prior synthetic KV needles so the model cannot memorize priors.
  - Mixes ~10% FineWeb-Edu replay to prevent catastrophic forgetting on `v5_micro`.
  - Exports both ChatML SFT Parquet and GRPO prompt JSONL.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import string
import sys
from typing import Any, Dict, List, Optional, Tuple

WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, WORKSPACE_ROOT)

from src.factual_knowledge_engine import FactualKnowledgeEngine

_SYNTH_PREFIXES = (
    "Orion", "Vesper", "Helios", "Kestrel", "Aether", "Cobalt", "Zephyr",
    "Boreal", "Quasar", "Solstice", "Cygnus", "Meridian", "Lyra", "Tarsus",
)
_SYNTH_ATTRIBUTES = (
    "access code", "calibration offset", "primary port", "docking bay",
    "checksum tag", "sector frequency", "firmware build", "vault key",
)
_FALLBACK_REPLAY_SAMPLES = [
    (
        "Explain briefly why photosynthesis is essential for life on Earth.",
        "Photosynthesis converts sunlight, water, and carbon dioxide into glucose and oxygen, forming the primary energy base of most food webs and replenishing atmospheric oxygen.",
    ),
    (
        "Write a Python function that returns True if a string is a palindrome.",
        "```python\ndef is_palindrome(text: str) -> bool:\n    cleaned = ''.join(ch.lower() for ch in text if ch.isalnum())\n    return cleaned == cleaned[::-1]\n```",
    ),
    (
        "What is the difference between speed and velocity in physics?",
        "Speed is a scalar quantity measuring how fast an object moves regardless of direction, whereas velocity is a vector quantity that includes both speed and direction of motion.",
    ),
    (
        "Summarize how binary search achieves O(log n) lookup time.",
        "Binary search compares the target against the middle element of a sorted array and discards half of the remaining search interval on every step, reducing n elements to 1 in at most log2(n) comparisons.",
    ),
]


def _make_zero_prior_kv(rng: random.Random, idx: int) -> Dict[str, Any]:
    """Generates a zero-prior synthetic (entity, attribute, value) triple."""
    entity = f"{rng.choice(_SYNTH_PREFIXES)}-{rng.randint(100, 999)}{rng.choice(string.ascii_uppercase)}"
    attribute = rng.choice(_SYNTH_ATTRIBUTES)
    val_kind = rng.choice(("code", "hex", "num", "port"))
    if val_kind == "code":
        value = f"{rng.choice(['K', 'Z', 'M', 'V', 'Q'])}{rng.randint(1000, 9999)}-{rng.choice(string.ascii_uppercase)}{rng.randint(10, 99)}"
    elif val_kind == "hex":
        value = "0x" + "".join(rng.choices("0123456789abcdef", k=6))
    elif val_kind == "port":
        value = str(rng.randint(1024, 65000))
    else:
        value = f"{rng.uniform(1.1, 999.9):.2f} Hz"

    key = f"{entity.lower()}::{attribute.lower()}"
    fact_text = f"{entity} {attribute}: {value}."
    return {
        "fact_id": -(idx + 1),
        "key": key,
        "entity": entity,
        "attribute": attribute,
        "value": value,
        "domain": "synthetic_zero_prior",
        "fact_text": fact_text,
        "is_zero_prior": True,
    }


def _question_for_fact(fact: Dict[str, Any], rng: random.Random) -> str:
    ent = fact["entity"]
    attr = fact["attribute"]
    templates = (
        f"What is the {attr} of {ent}?",
        f"Tell me the {attr} for {ent}.",
        f"Retrieve {ent}'s {attr}.",
    )
    return rng.choice(templates)


def _format_tool_call_for_fact(fact: Dict[str, Any], rng: random.Random) -> str:
    ent = fact["entity"].replace('"', '\\"')
    attr = fact["attribute"].replace('"', '\\"')
    key = fact["key"].replace('"', '\\"')
    style = rng.choice(("factual_db_kw", "kv_get", "sql_kv"))
    if style == "factual_db_kw":
        return f'factual_db(entity="{ent}", attribute="{attr}")'
    if style == "kv_get":
        return f'kv_get(key="{key}")'
    safe_k = key.replace("'", "''")
    return f"sql_query(\"SELECT value FROM kv_facts WHERE key='{safe_k}';\")"


def _load_replay_pairs(replay_path: Optional[str], num_replay: int, rng: random.Random) -> List[Dict[str, Any]]:
    """Loads ~10% FineWeb-Edu or general prose replay samples to prevent forgetting."""
    pairs: List[Tuple[str, str]] = []
    if replay_path and os.path.exists(replay_path):
        try:
            if replay_path.endswith(".parquet"):
                import pyarrow.parquet as pq
                rows = pq.read_table(replay_path).to_pylist()
            elif replay_path.endswith(".jsonl"):
                with open(replay_path, "r", encoding="utf-8") as f:
                    rows = [json.loads(line) for line in f if line.strip()]
            else:
                with open(replay_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                rows = data if isinstance(data, list) else []
            for r in rows:
                p = str(r.get("prompt") or r.get("question") or "").strip()
                a = str(r.get("output") or r.get("answer") or r.get("response") or r.get("text") or "").strip()
                if p and a:
                    pairs.append((p, a))
                elif a and len(a) > 80:
                    pairs.append(("Continue and explain the following educational topic concisely.", a[:512]))
        except Exception:
            pairs = []

    if not pairs:
        pairs = list(_FALLBACK_REPLAY_SAMPLES)

    out: List[Dict[str, Any]] = []
    for i in range(max(0, int(num_replay))):
        p, a = pairs[i % len(pairs)]
        out.append({
            "id": f"replay_{i:06d}",
            "mode": "replay",
            "category": "factual_conceptual",
            "prompt": p,
            "memory_text": "",
            "expected_tool_call": "",
            "ground_truth": a,
            "is_zero_prior": False,
            "input": f"<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n",
            "output": a,
        })
    return out


def build_procedural_knowledge_dataset(
    factual_engine: Optional[FactualKnowledgeEngine] = None,
    num_samples: int = 4000,
    zero_prior_ratio: float = 0.5,
    replay_ratio: float = 0.10,
    replay_path: Optional[str] = None,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Synthesizes the 4-mode procedural routing + grounding dataset plus ~10% replay.
    """
    rng = random.Random(seed)
    engine = factual_engine or FactualKnowledgeEngine()
    real_facts = engine.get_all_kv_facts()
    for f in real_facts:
        f.setdefault("is_zero_prior", False)

    n_replay = int(round(num_samples * max(0.0, min(0.5, replay_ratio))))
    n_core = max(4, int(num_samples) - n_replay)
    per_mode = max(1, n_core // 4)
    modes = (
        ["direct_resonance"] * per_mode
        + ["tool_required"] * per_mode
        + ["closed_loop_extract"] * per_mode
        + ["abstain"] * (n_core - 3 * per_mode)
    )
    rng.shuffle(modes)

    # Pre-generate synthetic zero-prior pool for distractors & needles
    synth_pool = [_make_zero_prior_kv(rng, i) for i in range(max(128, n_core // 2))]
    distractor_pool = real_facts + synth_pool

    def _pick_fact(idx: int) -> Dict[str, Any]:
        use_synth = (not real_facts) or (rng.random() < zero_prior_ratio)
        if use_synth:
            return _make_zero_prior_kv(rng, idx + len(synth_pool))
        return rng.choice(real_facts)

    def _pick_distractors(exclude_key: str, count: int = 2) -> List[str]:
        picks: List[str] = []
        attempts = 0
        while len(picks) < count and attempts < 20:
            attempts += 1
            cand = rng.choice(distractor_pool)
            if cand["key"] != exclude_key and cand["fact_text"] not in picks:
                picks.append(cand["fact_text"])
        return picks

    samples: List[Dict[str, Any]] = []
    for idx, mode in enumerate(modes):
        fact = _pick_fact(idx)
        q = _question_for_fact(fact, rng)
        ent, attr, val = fact["entity"], fact["attribute"], fact["value"]
        is_zp = bool(fact.get("is_zero_prior", False))
        distractors = _pick_distractors(fact["key"], count=2)

        if mode == "direct_resonance":
            # Target fact IS in sensory_kv alongside distractors -> direct grounded answer, NO tool call
            mem_items = distractors + [fact["fact_text"]]
            rng.shuffle(mem_items)
            memory_text = "[Memory] " + " ".join(mem_items)
            ans_templates = (
                f"The {attr} of {ent} is {val}.",
                f"<think>\nThe verified {attr} for {ent} is already present in memory context: {val}.\n</think>\nThe {attr} of {ent} is {val}.",
                f"{ent}'s {attr} is {val}.",
            )
            output = rng.choice(ans_templates)
            samples.append({
                "id": f"proc_res_{idx:06d}",
                "mode": mode,
                "category": "direct_resonance_grounding",
                "prompt": q,
                "memory_text": memory_text,
                "expected_tool_call": "",
                "ground_truth": val,
                "is_zero_prior": is_zp,
                "input": f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n",
                "output": output,
            })

        elif mode == "tool_required":
            # Target fact is ABSENT from sensory_kv -> emit <think> + <tool_call>
            memory_text = "[Memory] " + " ".join(distractors) if rng.random() < 0.7 else ""
            tc = _format_tool_call_for_fact(fact, rng)
            output = (
                f"<think>\nThe {attr} of {ent} is not present in memory context. "
                f"Querying the knowledge database for exact lookup.\n</think>\n"
                f"<tool_call> {tc} </tool_call>"
            )
            samples.append({
                "id": f"proc_tool_{idx:06d}",
                "mode": mode,
                "category": "factual_tool_required",
                "prompt": q,
                "memory_text": memory_text,
                "expected_tool_call": tc,
                "ground_truth": val,
                "is_zero_prior": is_zp,
                "input": f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n",
                "output": output,
            })

        elif mode == "closed_loop_extract":
            # <tool_response> already holds exact DB value -> extract verbatim with zero hallucination
            tc = _format_tool_call_for_fact(fact, rng)
            closed_in = (
                f"<|im_start|>user\n{q}<|im_end|>\n"
                f"<|im_start|>assistant\n"
                f"<think>\nQuerying the knowledge database for {ent} ({attr}).\n</think>\n"
                f"<tool_call> {tc} </tool_call>\n"
                f"<tool_response> {val} </tool_response>\n"
            )
            ans_templates = (
                f"After querying the knowledge database, the {attr} of {ent} is {val}.",
                f"The database returned {val}, so the {attr} of {ent} is {val}.",
                f"The {attr} of {ent} is {val}.",
            )
            samples.append({
                "id": f"proc_ext_{idx:06d}",
                "mode": mode,
                "category": "closed_loop_kv_extract",
                "prompt": q,
                "memory_text": "",
                "expected_tool_call": "",
                "ground_truth": val,
                "is_zero_prior": is_zp,
                "input": closed_in,
                "output": rng.choice(ans_templates),
            })

        else:  # abstain
            # Missing in BOTH sensory_kv and FACTUAL_DB -> calibrated abstention
            missing_fact = _make_zero_prior_kv(rng, idx + 100000)
            m_ent, m_attr, m_key = missing_fact["entity"], missing_fact["attribute"], missing_fact["key"]
            m_q = _question_for_fact(missing_fact, rng)
            tc = _format_tool_call_for_fact(missing_fact, rng)
            memory_text = "[Memory] " + " ".join(distractors)
            closed_in = (
                f"<|im_start|>user\n{m_q}<|im_end|>\n"
                f"<|im_start|>assistant\n"
                f"<think>\nChecking the knowledge database for {m_ent} ({m_attr}).\n</think>\n"
                f"<tool_call> {tc} </tool_call>\n"
                f"<tool_response> [No matching KV fact found for '{m_key}'] </tool_response>\n"
            )
            abstentions = (
                f"I could not find a verified record for the {m_attr} of {m_ent} in the available memory or knowledge database.",
                f"No matching record for {m_ent}'s {m_attr} was found in the knowledge database, so this value is unknown.",
                f"The {m_attr} of {m_ent} is not available in the verified knowledge store.",
            )
            samples.append({
                "id": f"proc_abs_{idx:06d}",
                "mode": mode,
                "category": "knowledge_abstention",
                "prompt": m_q,
                "memory_text": memory_text,
                "expected_tool_call": "",
                "ground_truth": "",
                "is_zero_prior": True,
                "input": closed_in,
                "output": rng.choice(abstentions),
            })

    samples.extend(_load_replay_pairs(replay_path, n_replay, rng))
    rng.shuffle(samples)
    return samples


def export_procedural_knowledge_datasets(
    samples: List[Dict[str, Any]],
    sft_parquet_path: str,
    grpo_jsonl_path: Optional[str] = None,
) -> Tuple[str, Optional[str]]:
    """Writes SFT Parquet shard and optional GRPO prompt JSONL."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    os.makedirs(os.path.dirname(os.path.abspath(sft_parquet_path)), exist_ok=True)
    cols = [
        "id", "mode", "category", "prompt", "memory_text",
        "expected_tool_call", "ground_truth", "is_zero_prior", "input", "output",
    ]
    table = pa.Table.from_pydict({c: [s[c] for s in samples] for c in cols})
    pq.write_table(table, sft_parquet_path, compression="zstd")

    if grpo_jsonl_path:
        os.makedirs(os.path.dirname(os.path.abspath(grpo_jsonl_path)), exist_ok=True)
        with open(grpo_jsonl_path, "w", encoding="utf-8") as f:
            for s in samples:
                if s["mode"] == "replay":
                    continue
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
    return sft_parquet_path, grpo_jsonl_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build CerebroSpheroid V5 procedural knowledge SFT + GRPO datasets.")
    parser.add_argument("--db-path", type=str, default=None, help="Path to SQLite factual DB.")
    parser.add_argument("--import-kv", type=str, nargs="*", default=None, help="Optional JSON/CSV/Parquet KV files to ingest first.")
    parser.add_argument("--num-samples", type=int, default=4000, help="Total number of SFT samples to generate.")
    parser.add_argument("--zero-prior-ratio", type=float, default=0.5, help="Fraction of synthetic zero-prior needles.")
    parser.add_argument("--replay-ratio", type=float, default=0.10, help="Fraction of FineWeb-Edu replay samples.")
    parser.add_argument("--replay-path", type=str, default=None, help="Optional Parquet/JSONL replay corpus path.")
    parser.add_argument(
        "--out-sft",
        type=str,
        default=os.path.join(WORKSPACE_ROOT, "data", "sft", "world_knowledge_procedural_sft.parquet"),
    )
    parser.add_argument(
        "--out-grpo",
        type=str,
        default=os.path.join(WORKSPACE_ROOT, "data", "sft", "world_knowledge_grpo_prompts.jsonl"),
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    engine = FactualKnowledgeEngine(db_path=args.db_path)
    if args.import_kv:
        for kv_file in args.import_kv:
            count = engine.ingest_kv_file(kv_file)
            print(f"✓ Ingested {count:,} KV facts from {kv_file}")

    samples = build_procedural_knowledge_dataset(
        factual_engine=engine,
        num_samples=args.num_samples,
        zero_prior_ratio=args.zero_prior_ratio,
        replay_ratio=args.replay_ratio,
        replay_path=args.replay_path,
        seed=args.seed,
    )
    sft_path, grpo_path = export_procedural_knowledge_datasets(samples, args.out_sft, args.out_grpo)
    print(f"✓ Wrote {len(samples):,} procedural SFT samples to {sft_path}")
    if grpo_path:
        print(f"✓ Wrote GRPO decision-boundary prompts to {grpo_path}")


if __name__ == "__main__":
    main()
