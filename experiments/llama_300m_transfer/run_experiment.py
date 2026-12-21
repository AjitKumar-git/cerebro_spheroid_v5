#!/usr/bin/env python3
"""
Isolated Experiment: MicroLlama-300M Weight Transfer into CerebroSpheroid V5 (v5_small)
=====================================================================================
Tests whether transferring weights from a 300M-class Llama (keeeeenw/MicroLlama,
vocab=32000, hidden=1024, 12 layers) into matching CerebroSpheroid V5 slots
(while retaining all non-Llama weights from v5_small_25B_final.pt) improves or
degrades performance vs. the native 25B-token trained base.

Does NOT modify any main checkpoint or training file.
"""

import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import jax
import jax.numpy as jnp
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from datasets import load_dataset
from transformers import AutoModelForCausalLM

from src.corpus import build_tokenizer
from src.jax.eval_runtime import JAXCerebroEngine


BASE_CKPT = os.path.join(REPO_ROOT, "checkpoints", "v5_small_25B_final.pt")
LLAMA_MODEL_ID = "keeeeenw/MicroLlama"
OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")


def _select_top_swiglu_channels(
    gate_w: np.ndarray,  # (inter, hidden)
    up_w: np.ndarray,    # (inter, hidden)
    down_w: np.ndarray,  # (hidden, inter)
    target_inter: int = 2048,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Selects top `target_inter` SwiGLU channels by L2 product importance."""
    if gate_w.shape[0] <= target_inter:
        return gate_w, up_w, down_w
    down_norm = np.linalg.norm(down_w, axis=0)
    in_norm = np.linalg.norm(gate_w, axis=1) + np.linalg.norm(up_w, axis=1)
    scores = down_norm * in_norm
    top_idx = np.sort(np.argsort(scores)[-target_inter:])
    return gate_w[top_idx], up_w[top_idx], down_w[:, top_idx]


def _expand_gqa_kv(w: np.ndarray, num_kv_heads: int = 4, num_q_heads: int = 16) -> np.ndarray:
    """Expands GQA K/V projection (kv_heads*hd, hidden) -> (q_heads*hd, hidden)."""
    if w.shape[0] == w.shape[1]:
        return w
    hd = w.shape[0] // num_kv_heads
    rep = num_q_heads // num_kv_heads
    w_heads = w.reshape(num_kv_heads, hd, w.shape[1])
    w_rep = np.repeat(w_heads, rep, axis=0)
    return w_rep.reshape(num_q_heads * hd, w.shape[1])


def build_hybrid_params(base_params: Dict[str, jnp.ndarray]) -> Tuple[Dict[str, jnp.ndarray], Dict[str, int]]:
    """Clones base_params and transplants MicroLlama-300M weights into matching slots."""
    print(f"Downloading / loading {LLAMA_MODEL_ID}...")
    llama = AutoModelForCausalLM.from_pretrained(LLAMA_MODEL_ID, torch_dtype="auto")
    sd = {k: v.detach().float().cpu().numpy() for k, v in llama.state_dict().items()}
    del llama

    hybrid = {k: v for k, v in base_params.items()}
    stats = {"transferred_tensors": 0, "kept_from_25b_base": 0}
    transferred_keys = set()

    def _assign(key: str, arr: np.ndarray):
        dtype = base_params[key].dtype
        assert tuple(arr.shape) == tuple(base_params[key].shape), (
            f"Shape mismatch for {key}: got {arr.shape}, expected {base_params[key].shape}"
        )
        hybrid[key] = jnp.asarray(arr, dtype=dtype)
        transferred_keys.add(key)

    # 1. Token Embedding (32000, 1024)
    _assign("sensory.embedding.weight", sd["model.embed_tokens.weight"])

    # 2. Sensory base layer <- Llama layer 0
    _assign("sensory.norm_in.weight", sd["model.layers.0.input_layernorm.weight"])
    _assign("sensory.ctx_norm.weight", sd["model.layers.0.post_attention_layernorm.weight"])
    _assign("sensory.q_self.weight", sd["model.layers.0.self_attn.q_proj.weight"])
    _assign("sensory.k_self.weight", _expand_gqa_kv(sd["model.layers.0.self_attn.k_proj.weight"]))
    _assign("sensory.v_self.weight", _expand_gqa_kv(sd["model.layers.0.self_attn.v_proj.weight"]))
    _assign("sensory.out_self.weight", sd["model.layers.0.self_attn.o_proj.weight"])

    g0, u0, d0 = _select_top_swiglu_channels(
        sd["model.layers.0.mlp.gate_proj.weight"],
        sd["model.layers.0.mlp.up_proj.weight"],
        sd["model.layers.0.mlp.down_proj.weight"],
        target_inter=2048,
    )
    _assign("sensory.swiglu.fc_gate.weight", g0)
    _assign("sensory.swiglu.fc_val.weight", u0)
    _assign("sensory.swiglu.fc_down.weight", d0)

    # 3. Sensory extra layers 0..2 <- Llama layers 1..3
    for i in range(3):
        l_idx = i + 1
        pfx = f"sensory_dnn.extra_layers.{i}."
        lp = f"model.layers.{l_idx}."
        _assign(f"{pfx}norm1.weight", sd[f"{lp}input_layernorm.weight"])
        _assign(f"{pfx}norm2.weight", sd[f"{lp}post_attention_layernorm.weight"])
        _assign(f"{pfx}q_proj.weight", sd[f"{lp}self_attn.q_proj.weight"])
        _assign(f"{pfx}k_proj.weight", _expand_gqa_kv(sd[f"{lp}self_attn.k_proj.weight"]))
        _assign(f"{pfx}v_proj.weight", _expand_gqa_kv(sd[f"{lp}self_attn.v_proj.weight"]))
        _assign(f"{pfx}out_proj.weight", sd[f"{lp}self_attn.o_proj.weight"])
        gi, ui, di = _select_top_swiglu_channels(
            sd[f"{lp}mlp.gate_proj.weight"],
            sd[f"{lp}mlp.up_proj.weight"],
            sd[f"{lp}mlp.down_proj.weight"],
            target_inter=2048,
        )
        _assign(f"{pfx}swiglu.fc_gate.weight", gi)
        _assign(f"{pfx}swiglu.fc_val.weight", ui)
        _assign(f"{pfx}swiglu.fc_down.weight", di)

    # 4. Core concentric shells 0..11 <- Llama layers 0..11 MLP & post-attn norm
    #    Shells 12..15 + all radial/shortcut/sync_inward/motor/stems stay from 25B base!
    intra_norm = np.array(base_params["core.intra_norms.weight"], dtype=np.float32)
    w_gate = np.array(base_params["core.intra_swiglu.w_gate"], dtype=np.float32)
    w_val = np.array(base_params["core.intra_swiglu.w_val"], dtype=np.float32)
    w_down = np.array(base_params["core.intra_swiglu.w_down"], dtype=np.float32)

    for s_idx in range(12):
        lp = f"model.layers.{s_idx}."
        intra_norm[s_idx] = sd[f"{lp}post_attention_layernorm.weight"]
        gs, us, ds = _select_top_swiglu_channels(
            sd[f"{lp}mlp.gate_proj.weight"],
            sd[f"{lp}mlp.up_proj.weight"],
            sd[f"{lp}mlp.down_proj.weight"],
            target_inter=2048,
        )
        # core.intra_swiglu shapes: w_gate/w_val (16, 1024, 2048), w_down (16, 2048, 1024)
        w_gate[s_idx] = gs.T
        w_val[s_idx] = us.T
        w_down[s_idx] = ds.T

    _assign("core.intra_norms.weight", intra_norm)
    _assign("core.intra_swiglu.w_gate", w_gate)
    _assign("core.intra_swiglu.w_val", w_val)
    _assign("core.intra_swiglu.w_down", w_down)

    stats["transferred_tensors"] = len(transferred_keys)
    stats["kept_from_25b_base"] = len(base_params) - len(transferred_keys)
    return hybrid, stats


def eval_wikitext_ppl(engine: JAXCerebroEngine, tokenizer: Any, max_texts: int = 20) -> Dict[str, float]:
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    texts = [x["text"].strip() for x in ds if len(x["text"].strip()) > 200][:max_texts]
    total_nll = 0.0
    total_toks = 0
    bos_id = getattr(tokenizer, "bos_token_id", 1) or 1
    for txt in texts:
        ids = tokenizer.encode(txt, add_special_tokens=False)[:254]
        if len(ids) < 16:
            continue
        sum_lp, avg_lp = engine.score_continuation([bos_id], ids, full_prompt_deliberation=False)
        total_nll += -sum_lp
        total_toks += len(ids)
    mean_nll = total_nll / max(1, total_toks)
    ppl = math.exp(min(20.0, mean_nll))
    return {"mean_nll": mean_nll, "perplexity": ppl, "tokens": total_toks}


def eval_arc_easy(engine: JAXCerebroEngine, tokenizer: Any, n_samples: int = 50) -> Dict[str, float]:
    ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
    bos_id = getattr(tokenizer, "bos_token_id", 1) or 1
    correct_raw = 0
    correct_norm = 0
    total = 0
    for item in list(ds)[:n_samples]:
        q = f"Question: {item['question']}\nAnswer:"
        p_ids = [bos_id] + tokenizer.encode(q, add_special_tokens=False)
        choices = item["choices"]["text"]
        labels = item["choices"]["label"]
        ans_key = item["answerKey"]
        gold_idx = labels.index(ans_key) if ans_key in labels else 0

        raw_scores, norm_scores = [], []
        for ch in choices:
            c_ids = tokenizer.encode(" " + ch, add_special_tokens=False)
            s_lp, a_lp = engine.score_continuation(p_ids, c_ids, full_prompt_deliberation=False)
            raw_scores.append(s_lp)
            norm_scores.append(a_lp)

        if int(np.argmax(raw_scores)) == gold_idx:
            correct_raw += 1
        if int(np.argmax(norm_scores)) == gold_idx:
            correct_norm += 1
        total += 1
    return {
        "acc": (correct_raw / max(1, total)) * 100.0,
        "acc_norm": (correct_norm / max(1, total)) * 100.0,
        "n": total,
    }


def eval_hellaswag(engine: JAXCerebroEngine, tokenizer: Any, n_samples: int = 50) -> Dict[str, float]:
    ds = load_dataset("Rowan/hellaswag", split="validation")
    bos_id = getattr(tokenizer, "bos_token_id", 1) or 1
    correct_raw = 0
    correct_norm = 0
    total = 0
    for item in list(ds)[:n_samples]:
        ctx = item["ctx"].strip()
        p_ids = [bos_id] + tokenizer.encode(ctx, add_special_tokens=False)
        gold_idx = int(item["label"])
        raw_scores, norm_scores = [], []
        for end in item["endings"]:
            c_ids = tokenizer.encode(" " + end.strip(), add_special_tokens=False)
            s_lp, a_lp = engine.score_continuation(p_ids, c_ids, full_prompt_deliberation=False)
            raw_scores.append(s_lp)
            norm_scores.append(a_lp)
        if int(np.argmax(raw_scores)) == gold_idx:
            correct_raw += 1
        if int(np.argmax(norm_scores)) == gold_idx:
            correct_norm += 1
        total += 1
    return {
        "acc": (correct_raw / max(1, total)) * 100.0,
        "acc_norm": (correct_norm / max(1, total)) * 100.0,
        "n": total,
    }


def run_eval_suite(name: str, engine: JAXCerebroEngine, tokenizer: Any) -> Dict[str, Any]:
    t0 = time.time()
    print(f"\n--- Evaluating: {name} ---")
    wt = eval_wikitext_ppl(engine, tokenizer, max_texts=20)
    print(f"  WikiText-2 (20 passages): NLL={wt['mean_nll']:.4f}, PPL={wt['perplexity']:.2f}")
    arc = eval_arc_easy(engine, tokenizer, n_samples=50)
    print(f"  ARC-Easy (n=50):          acc={arc['acc']:.1f}%, acc_norm={arc['acc_norm']:.1f}%")
    hs = eval_hellaswag(engine, tokenizer, n_samples=50)
    print(f"  HellaSwag (n=50):         acc={hs['acc']:.1f}%, acc_norm={hs['acc_norm']:.1f}%")
    sample = engine.generate_text(
        "The capital of France is",
        tokenizer=tokenizer,
        max_new_tokens=24,
        temperature=0.0,
    )
    print(f"  Greedy sample ('The capital of France is'): {sample!r}")
    return {
        "name": name,
        "wikitext2": wt,
        "arc_easy": arc,
        "hellaswag": hs,
        "sample_generation": sample,
        "elapsed_s": round(time.time() - t0, 2),
    }


def main():
    tokenizer = build_tokenizer("llama")
    print(f"Loading 25B Base checkpoint: {BASE_CKPT}")
    base_engine = JAXCerebroEngine.from_checkpoint(BASE_CKPT, dtype="bf16")

    base_res = run_eval_suite("CerebroSpheroid v5_small (25B Base)", base_engine, tokenizer)

    hybrid_params, transfer_stats = build_hybrid_params(base_engine.params)
    print(f"Transfer stats: {transfer_stats}")
    hybrid_engine = JAXCerebroEngine(
        params=hybrid_params,
        buffers=base_engine.buffers,
        config=base_engine.config,
        meta=base_engine.meta,
        mesh=base_engine.mesh,
    )
    hybrid_res = run_eval_suite("Hybrid (MicroLlama-300M + 25B Base)", hybrid_engine, tokenizer)

    results = {
        "base_checkpoint": BASE_CKPT,
        "llama_source": LLAMA_MODEL_ID,
        "transfer_stats": transfer_stats,
        "baseline_25b": base_res,
        "hybrid_llama_300m": hybrid_res,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved experiment results to {OUT_JSON}")


if __name__ == "__main__":
    main()
