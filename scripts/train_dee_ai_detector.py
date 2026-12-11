#!/usr/bin/env python3
"""
CerebroSpheroid V5 Micro -> DEE Human-vs-AI Origin Detector Trainer
====================================================================

Fine-tunes the compact `v5_micro` foundation model (~41M parameters, trained
on 10B tokens) into a calibrated Human-vs-AI text origin classifier for the
Discrete Evidence Engine (DEE) to prevent model collapse during dataset curation.

Two-Phase Anti-Collapse Training Schedule:
  Phase 1 — Head-Only Warmup (default: Steps 0..300):
    Freezes all 41M pretrained `v5_micro` backbone weights and trains ONLY
    `classifier.norm.weight`, `classifier.fc1.*`, and `classifier.head.*`.
    Aligns the binary discriminator cleanly to `v5_micro`'s sensory + 8-shell
    deliberation representations without distorting language features.

  Phase 2 — Full Backbone Low-LR Fine-Tuning (Steps 300..total_steps):
    Unfreezes the full `v5_micro` backbone with cosine LR decay (`lr=1e-4` ->
    `min_lr=1e-5`), label smoothing (`0.05`), and length-matched sampling so
    the detector cannot cheat using document length.

  Post-Training Calibration:
    Fits scalar `classifier.temperature` on the held-out validation split to
    minimize Negative Log-Likelihood (NLL) and logs Accuracy, Precision,
    Recall, F1, Human False-Positive Rate (FPR), and ROC-AUC.

Usage (CLI):
  python scripts/train_dee_ai_detector.py
  python scripts/train_dee_ai_detector.py --human-jsonl human.jsonl --ai-jsonl ai.jsonl --total-steps 2000
  python scripts/train_dee_ai_detector.py --base-ckpt /path/to/v5_micro_best.pt --output checkpoints/v5_micro_ai_detector_best.safetensors
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, WORKSPACE_ROOT)

from src.jax.ai_detector import (
    AI_DETECTOR_HEAD_KEYS,
    AI_DETECTOR_PRESET,
    AI_DETECTOR_SYNC_MODEL,
    DEFAULT_AI_THRESHOLD,
    encode_texts_to_padded_batch,
    get_v5_micro_detector_config,
    load_v5_tokenizer,
    save_ai_detector_checkpoint,
)


DEFAULT_HUMAN_SOURCES: Tuple[Tuple[str, Optional[str], str], ...] = (
    ("AjitKumar-Bio/DeepWeb", "stage1_fundamental", "train"),
    ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train"),
)

DEFAULT_AI_SOURCES: Tuple[Tuple[str, Optional[str], str], ...] = (
    ("AjitKumar-Bio/DeepSynth", None, "train"),
    ("HuggingFaceTB/cosmopedia", "web_samples_v2", "train"),
)


def compute_binary_classification_metrics(
    labels: Sequence[int],
    ai_probs: Sequence[float],
    threshold: float = DEFAULT_AI_THRESHOLD,
) -> Dict[str, float]:
    """Pure-Python binary evaluation metrics (Accuracy, Precision, Recall, F1, Human-FPR, ROC-AUC)."""
    n = min(len(labels), len(ai_probs))
    if n == 0:
        return {
            "count": 0.0,
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "human_fpr": 0.0,
            "roc_auc": 0.5,
        }

    tp = fp = tn = fn = 0
    for y, p in zip(labels[:n], ai_probs[:n]):
        pred = 1 if float(p) >= threshold else 0
        if y == 1 and pred == 1:
            tp += 1
        elif y == 0 and pred == 1:
            fp += 1
        elif y == 0 and pred == 0:
            tn += 1
        else:
            fn += 1

    accuracy = (tp + tn) / float(n)
    precision = tp / float(max(tp + fp, 1))
    recall = tp / float(max(tp + fn, 1))
    f1 = (2.0 * precision * recall) / max(precision + recall, 1e-12)
    human_fpr = fp / float(max(fp + tn, 1))

    # Exact rank-based ROC-AUC (handles ties cleanly)
    pairs = sorted(zip([float(p) for p in ai_probs[:n]], [int(y) for y in labels[:n]]), key=lambda x: x[0])
    n_pos = sum(1 for _, y in pairs if y == 1)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        roc_auc = 0.5
    else:
        rank_sum = 0.0
        i = 0
        while i < n:
            j = i + 1
            while j < n and pairs[j][0] == pairs[i][0]:
                j += 1
            avg_rank = 0.5 * ((i + 1) + j)
            pos_in_tie = sum(1 for k in range(i, j) if pairs[k][1] == 1)
            rank_sum += pos_in_tie * avg_rank
            i = j
        roc_auc = (rank_sum - (n_pos * (n_pos + 1) / 2.0)) / float(n_pos * n_neg)

    return {
        "count": float(n),
        "accuracy": round(accuracy, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "human_fpr": round(human_fpr, 6),
        "roc_auc": round(roc_auc, 6),
    }


def length_match_human_ai_pairs(
    human_texts: Sequence[str],
    ai_texts: Sequence[str],
    min_chars: int = 160,
    max_chars: int = 4000,
    seed: int = 42,
) -> List[Tuple[str, int]]:
    """Balances and length-matches human (label=0) and AI (label=1) examples.

    Trimming paired human/AI documents to comparable character windows removes
    spurious document-length shortcuts so `v5_micro` learns authentic stylistic
    and distributional differences.
    """
    rng = random.Random(seed)
    h_clean = [t.strip() for t in human_texts if len((t or "").strip()) >= min_chars]
    a_clean = [t.strip() for t in ai_texts if len((t or "").strip()) >= min_chars]
    rng.shuffle(h_clean)
    rng.shuffle(a_clean)

    n_pairs = min(len(h_clean), len(a_clean))
    dataset: List[Tuple[str, int]] = []
    for i in range(n_pairs):
        ht = h_clean[i][:max_chars]
        at = a_clean[i][:max_chars]
        target_len = min(len(ht), len(at))
        # Keep slight natural variation (+/- 15%) around matched span
        jitter_h = min(len(ht), max(min_chars, int(target_len * rng.uniform(0.90, 1.10))))
        jitter_a = min(len(at), max(min_chars, int(target_len * rng.uniform(0.90, 1.10))))
        dataset.append((ht[:jitter_h], 0))
        dataset.append((at[:jitter_a], 1))

    rng.shuffle(dataset)
    return dataset


def _extract_text_from_record(rec: Dict[str, Any]) -> str:
    for key in ("text", "content", "response", "output", "document", "body"):
        val = rec.get(key)
        if isinstance(val, str) and len(val.strip()) >= 80:
            return val.strip()
    if "instruction" in rec and "output" in rec:
        return str(rec["output"]).strip()
    return ""


def _load_texts_from_jsonl(path: str, max_samples: int) -> List[str]:
    out: List[str] = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if len(out) >= max_samples:
                break
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                txt = _extract_text_from_record(obj) if isinstance(obj, dict) else str(obj)
                if len(txt) >= 120:
                    out.append(txt)
            except Exception:
                continue
    return out


def _stream_hf_texts(
    sources: Sequence[Tuple[str, Optional[str], str]],
    max_samples: int,
    hf_token: Optional[str] = None,
) -> List[str]:
    from datasets import load_dataset

    collected: List[str] = []
    per_source = max(1, math.ceil(max_samples / max(1, len(sources))))
    for repo, cfg, split in sources:
        if len(collected) >= max_samples:
            break
        try:
            ds = load_dataset(
                repo,
                name=cfg,
                split=split,
                streaming=True,
                token=hf_token or None,
            )
            taken = 0
            for item in ds:
                txt = _extract_text_from_record(item)
                if len(txt) >= 160:
                    collected.append(txt)
                    taken += 1
                    if taken >= per_source or len(collected) >= max_samples:
                        break
        except Exception as exc:
            print(f"⚠️ [AI Detector Data] Skipping source {repo} ({cfg}): {exc}")
    return collected


def _resolve_base_v5_micro_ckpt(
    base_ckpt: Optional[str],
    output_dir: str,
    cloud_url: str,
    cloud_token: Optional[str],
    cloud_sync: bool,
) -> Optional[str]:
    if base_ckpt and os.path.exists(base_ckpt):
        return base_ckpt
    cache_path = os.path.join(output_dir, "v5_micro_foundation_10B.pt")
    if os.path.exists(cache_path):
        return cache_path
    if not cloud_sync:
        return None
    from src.cloud_sync import get_sync_token, pull_checkpoint

    tok = get_sync_token(cloud_token)
    os.makedirs(output_dir, exist_ok=True)
    print("🌐 [DEE AI Detector] Fetching trained 10B-token v5_micro foundation checkpoint from bioflo.in...")
    if pull_checkpoint(cache_path, target_type="best", model=AI_DETECTOR_PRESET, url=cloud_url, token=tok) and os.path.exists(cache_path):
        return cache_path
    if pull_checkpoint(cache_path, target_type="latest", model=AI_DETECTOR_PRESET, url=cloud_url, token=tok) and os.path.exists(cache_path):
        return cache_path
    return None


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, peak_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return peak_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train CerebroSpheroid v5_micro Human-vs-AI Origin Detector for DEE (Anti-Model-Collapse)"
    )
    parser.add_argument("--base-ckpt", type=str, default=None, help="Local 10B v5_micro checkpoint (auto-pulled if omitted)")
    parser.add_argument("--human-jsonl", type=str, default=None, help="Local JSONL file of authentic human-authored documents")
    parser.add_argument("--ai-jsonl", type=str, default=None, help="Local JSONL file of AI-generated documents")
    parser.add_argument("--max-samples-per-class", type=int, default=20000, help="Samples per class (human & AI) to load")
    parser.add_argument("--val-fraction", type=float, default=0.10, help="Held-out validation fraction (default: 0.10)")
    parser.add_argument("--max-seq-len", type=int, default=512, help="Max token sequence length per document (default: 512)")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size (default: 32)")
    parser.add_argument("--total-steps", type=int, default=2500, help="Total training steps (default: 2500)")
    parser.add_argument("--head-warmup-steps", type=int, default=300, help="Phase 1 steps training only classifier.* head")
    parser.add_argument("--head-lr", type=float, default=1e-3, help="Phase 1 head-only learning rate (default: 1e-3)")
    parser.add_argument("--lr", type=float, default=1e-4, help="Phase 2 full-backbone fine-tuning LR (default: 1e-4)")
    parser.add_argument("--min-lr", type=float, default=1e-5, help="Phase 2 cosine floor LR (default: 1e-5)")
    parser.add_argument("--weight-decay", type=float, default=1e-2, help="AdamW weight decay (default: 1e-2)")
    parser.add_argument("--label-smoothing", type=float, default=0.05, help="Cross-entropy label smoothing (default: 0.05)")
    parser.add_argument("--threshold", type=float, default=DEFAULT_AI_THRESHOLD, help="Operating AI detection threshold (default: 0.70)")
    parser.add_argument("--eval-interval", type=int, default=250, help="Evaluate validation metrics every N steps")
    parser.add_argument("--dtype", type=str, default="bf16", help="Compute dtype: bf16, fp16, fp32 (default: bf16)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output", type=str, default="checkpoints/v5_micro_ai_detector/v5_micro_ai_detector_best.safetensors", help="Output .safetensors path")
    parser.add_argument("--no-cloud-sync", action="store_true", help="Disable bioflo.in download/upload")
    parser.add_argument("--upload-to-cloud", action="store_true", help="Push best detector checkpoint to bioflo.in under v5_micro_ai_detector")
    parser.add_argument("--cloud-url", type=str, default="https://bioflo.in/api/cerebro/sync.php")
    return parser


def train_v5_micro_ai_detector(args: argparse.Namespace) -> Dict[str, Any]:
    """Runs the 2-phase JAX training + temperature calibration loop for the DEE v5_micro detector."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from src.jax.ai_detector import (
        compute_ai_detector_loss_jax,
        forward_ai_detector_jax,
        init_ai_detector_params,
    )
    from src.jax.checkpoint import infer_v5_config_from_checkpoint, load_jax_checkpoint

    out_path = os.path.abspath(args.output)
    out_dir = os.path.dirname(out_path)
    os.makedirs(out_dir, exist_ok=True)

    dtype_map = {"bf16": jnp.bfloat16, "bfloat16": jnp.bfloat16, "fp16": jnp.float16, "float16": jnp.float16, "fp32": jnp.float32}
    compute_dtype = dtype_map.get(str(args.dtype).lower(), jnp.bfloat16)

    # 1. Load or warm-start `v5_micro` backbone
    base_ckpt = _resolve_base_v5_micro_ckpt(
        base_ckpt=args.base_ckpt,
        output_dir=out_dir,
        cloud_url=args.cloud_url,
        cloud_token=None,
        cloud_sync=not args.no_cloud_sync,
    )
    rng_key = jax.random.PRNGKey(int(args.seed))
    if base_ckpt and os.path.exists(base_ckpt):
        cfg = infer_v5_config_from_checkpoint(base_ckpt, default_preset=AI_DETECTOR_PRESET)
        cfg.use_selective_loss = False
        cfg.use_energy_regularization = False
        cfg.use_adaptive_thinking = False
        cfg.num_mtp_heads = 1
        base_params, base_buffers, cfg, _meta = load_jax_checkpoint(
            base_ckpt, config=cfg, target_dtype=compute_dtype, default_preset=AI_DETECTOR_PRESET
        )
        params, buffers, cfg = init_ai_detector_params(
            rng_key, config=cfg, base_params=base_params, base_buffers=base_buffers, dtype=compute_dtype
        )
        print(f"✓ Warm-started v5_micro AI detector from {base_ckpt}")
    else:
        cfg = get_v5_micro_detector_config(max_seq_len=args.max_seq_len)
        params, buffers, cfg = init_ai_detector_params(rng_key, config=cfg, dtype=compute_dtype)
        print("⚠️ Training v5_micro AI detector from fresh weights (no base checkpoint found)")

    # 2. Load balanced human vs AI corpora
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if args.human_jsonl:
        human_texts = _load_texts_from_jsonl(args.human_jsonl, args.max_samples_per_class)
    else:
        human_texts = _stream_hf_texts(DEFAULT_HUMAN_SOURCES, args.max_samples_per_class, hf_token=hf_token)

    if args.ai_jsonl:
        ai_texts = _load_texts_from_jsonl(args.ai_jsonl, args.max_samples_per_class)
    else:
        ai_texts = _stream_hf_texts(DEFAULT_AI_SOURCES, args.max_samples_per_class, hf_token=hf_token)

    paired = length_match_human_ai_pairs(human_texts, ai_texts, seed=int(args.seed))
    if len(paired) < 20:
        raise RuntimeError(f"Insufficient length-matched training examples ({len(paired)}). Provide --human-jsonl and --ai-jsonl.")

    n_val = max(4, int(len(paired) * float(args.val_fraction)))
    val_data = paired[:n_val]
    train_data = paired[n_val:]
    print(f"📚 Dataset ready: {len(train_data):,} train / {len(val_data):,} val length-matched Human vs AI docs")

    tokenizer = load_v5_tokenizer(vocab_size=int(cfg.vocab_size))

    # 3. Pure-JAX AdamW state (FP32 master weights + FP32 moments prevent BF16 ULP underflow)
    master_p = {k: v.astype(jnp.float32) for k, v in params.items()}
    m_state = {k: jnp.zeros_like(v, dtype=jnp.float32) for k, v in params.items()}
    v_state = {k: jnp.zeros_like(v, dtype=jnp.float32) for k, v in params.items()}
    head_keys = set(AI_DETECTOR_HEAD_KEYS)

    def _build_train_step(train_backbone: bool):
        @jax.jit
        def _step(p, mp, b, m, v, step_idx, lr_val, ids, mask, labels):
            def loss_fn(curr_p):
                return compute_ai_detector_loss_jax(
                    curr_p,
                    b,
                    ids,
                    mask,
                    labels,
                    cfg,
                    label_smoothing=float(args.label_smoothing),
                )

            (loss, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(p)
            # Global L2 gradient clip at 1.0
            sq_norm = sum(jnp.sum(jnp.square(g.astype(jnp.float32))) for g in grads.values())
            gnorm = jnp.sqrt(sq_norm + 1e-8)
            clip_scale = jnp.minimum(1.0, 1.0 / gnorm)

            b1, b2, eps = 0.9, 0.999, 1e-8
            bc1 = 1.0 - jnp.power(b1, step_idx + 1)
            bc2 = 1.0 - jnp.power(b2, step_idx + 1)
            wd = float(args.weight_decay)

            new_p = {}
            new_mp = {}
            new_m = {}
            new_v = {}
            for k, val in p.items():
                if (not train_backbone) and (k not in head_keys):
                    new_p[k] = val
                    new_mp[k] = mp[k]
                    new_m[k] = m[k]
                    new_v[k] = v[k]
                    continue
                if k == "classifier.temperature":
                    new_p[k] = val
                    new_mp[k] = mp[k]
                    new_m[k] = m[k]
                    new_v[k] = v[k]
                    continue
                g = grads[k].astype(jnp.float32) * clip_scale
                mk = b1 * m[k] + (1.0 - b1) * g
                vk = b2 * v[k] + (1.0 - b2) * jnp.square(g)
                m_hat = mk / bc1
                v_hat = vk / bc2
                val_f32 = mp[k]
                decay = wd if val.ndim >= 2 else 0.0
                updated = val_f32 - lr_val * (m_hat / (jnp.sqrt(v_hat) + eps) + decay * val_f32)
                new_mp[k] = updated
                new_p[k] = updated.astype(val.dtype)
                new_m[k] = mk
                new_v[k] = vk
            return new_p, new_mp, new_m, new_v, metrics

        return _step

    @jax.jit
    def _eval_logits(p, b, ids, mask):
        return forward_ai_detector_jax(p, b, ids, mask, cfg, is_training=False)

    step_head_only = _build_train_step(train_backbone=False)
    step_full = _build_train_step(train_backbone=True)

    def _evaluate(curr_p) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
        all_logits = []
        all_labels = []
        for s in range(0, len(val_data), args.batch_size):
            batch = val_data[s : s + args.batch_size]
            ids_np, mask_np = encode_texts_to_padded_batch(
                [x[0] for x in batch], tokenizer=tokenizer, max_seq_len=args.max_seq_len, vocab_size=int(cfg.vocab_size)
            )
            logits_b = np.asarray(_eval_logits(curr_p, buffers, jnp.asarray(ids_np), jnp.asarray(mask_np)), dtype=np.float32)
            all_logits.append(logits_b)
            all_labels.extend(x[1] for x in batch)
        logits_cat = np.concatenate(all_logits, axis=0)
        exps = np.exp(logits_cat - np.max(logits_cat, axis=-1, keepdims=True))
        ai_probs = (exps[:, 1] / np.sum(exps, axis=-1)).tolist()
        metrics = compute_binary_classification_metrics(all_labels, ai_probs, threshold=float(args.threshold))
        return metrics, logits_cat, np.asarray(all_labels, dtype=np.int32)

    rng = random.Random(int(args.seed))
    best_auc = -1.0
    best_metrics: Dict[str, float] = {}
    t0 = time.time()

    print("=" * 80)
    print("🛡️  TRAINING CEREBROSPHEROID V5_MICRO DEE HUMAN-VS-AI DETECTOR")
    print(f"    Phase 1 (Head Warmup) : Steps 0..{args.head_warmup_steps} | LR={args.head_lr:.1e}")
    print(f"    Phase 2 (Full Model)  : Steps {args.head_warmup_steps}..{args.total_steps} | LR={args.lr:.1e}->{args.min_lr:.1e}")
    print("=" * 80)

    for step in range(int(args.total_steps)):
        batch = [train_data[rng.randrange(len(train_data))] for _ in range(int(args.batch_size))]
        ids_np, mask_np = encode_texts_to_padded_batch(
            [x[0] for x in batch], tokenizer=tokenizer, max_seq_len=args.max_seq_len, vocab_size=int(cfg.vocab_size)
        )
        labels_np = np.asarray([x[1] for x in batch], dtype=np.int32)

        in_phase1 = step < int(args.head_warmup_steps)
        if in_phase1:
            lr_val = _cosine_lr(step, max(1, args.head_warmup_steps), min(50, args.head_warmup_steps // 4), args.head_lr, args.head_lr * 0.2)
            params, master_p, m_state, v_state, mtr = step_head_only(
                params, master_p, buffers, m_state, v_state, jnp.asarray(step, dtype=jnp.float32), jnp.asarray(lr_val, dtype=jnp.float32),
                jnp.asarray(ids_np), jnp.asarray(mask_np), jnp.asarray(labels_np),
            )
        else:
            p2_step = step - int(args.head_warmup_steps)
            p2_total = max(1, int(args.total_steps) - int(args.head_warmup_steps))
            lr_val = _cosine_lr(p2_step, p2_total, min(100, p2_total // 10), args.lr, args.min_lr)
            params, master_p, m_state, v_state, mtr = step_full(
                params, master_p, buffers, m_state, v_state, jnp.asarray(step, dtype=jnp.float32), jnp.asarray(lr_val, dtype=jnp.float32),
                jnp.asarray(ids_np), jnp.asarray(mask_np), jnp.asarray(labels_np),
            )

        if step % 50 == 0 or step == int(args.total_steps) - 1:
            phase_tag = "P1-Head" if in_phase1 else "P2-Full"
            print(
                f"[{phase_tag}] Step {step:5d}/{args.total_steps} | Loss={float(mtr['loss']):.4f} "
                f"| Acc={float(mtr['accuracy'])*100:.1f}% | LR={lr_val:.2e} | {time.time()-t0:.1f}s"
            )

        if (step + 1) % int(args.eval_interval) == 0 or step == int(args.total_steps) - 1:
            val_metrics, val_logits, val_labels = _evaluate(params)
            print(
                f"🔍 [Val @ Step {step+1}] AUC={val_metrics['roc_auc']:.4f} | F1={val_metrics['f1']:.4f} "
                f"| Acc={val_metrics['accuracy']*100:.2f}% | Human-FPR={val_metrics['human_fpr']*100:.2f}%"
            )
            if val_metrics["roc_auc"] > best_auc:
                best_auc = val_metrics["roc_auc"]
                # Post-hoc temperature scaling grid search minimizing validation NLL
                best_t = 1.0
                best_nll = float("inf")
                for t_cand in (0.5, 0.7, 0.85, 1.0, 1.15, 1.35, 1.6, 2.0, 2.5):
                    scaled = val_logits / t_cand
                    scaled = scaled - np.max(scaled, axis=-1, keepdims=True)
                    log_p = scaled - np.log(np.sum(np.exp(scaled), axis=-1, keepdims=True))
                    nll = float(-np.mean(log_p[np.arange(len(val_labels)), val_labels]))
                    if nll < best_nll:
                        best_nll = nll
                        best_t = t_cand
                params["classifier.temperature"] = jnp.asarray([best_t], dtype=jnp.float32)
                master_p["classifier.temperature"] = params["classifier.temperature"]
                best_metrics = {**val_metrics, "temperature": best_t, "val_nll": round(best_nll, 6)}
                save_ai_detector_checkpoint(out_path, params, buffers, cfg, metrics=best_metrics, force_bf16=True)
                print(f"💾 Saved new best DEE v5_micro AI detector -> {out_path} (AUC={best_auc:.4f}, T={best_t:.2f})")

    if args.upload_to_cloud and not args.no_cloud_sync and os.path.exists(out_path):
        try:
            from src.cloud_sync import get_sync_token, push_checkpoint
            tok = get_sync_token(None)
            push_checkpoint(out_path, target_type="best", model=AI_DETECTOR_SYNC_MODEL, url=args.cloud_url, token=tok)
            print(f"☁️ Uploaded best DEE v5_micro AI detector to bioflo.in [{AI_DETECTOR_SYNC_MODEL}]")
        except Exception as exc:
            print(f"⚠️ Cloud upload skipped/failed: {exc}")

    return best_metrics


def main(argv: Optional[List[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    metrics = train_v5_micro_ai_detector(args)
    print(json.dumps({"status": "complete", "output": args.output, "best_metrics": metrics}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
