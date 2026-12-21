#!/usr/bin/env python3
"""
Official EleutherAI lm-evaluation-harness runner for CerebroSpheroid V5 (Pure JAX).

Wraps `JAXCerebroEngine` in `lm_eval.api.model.LM` and invokes `lm_eval.simple_evaluate`
directly so all prompt formatting, few-shot sampling, and metric aggregation come
verbatim from EleutherAI's `lm-eval` library.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from tqdm import tqdm

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import lm_eval
from lm_eval.api.model import LM
from lm_eval.utils import make_table

from src.corpus import build_tokenizer
from src.jax.eval_runtime import JAXCerebroEngine


class CerebroSpheroidLM(LM):
    """EleutherAI lm-evaluation-harness adapter for CerebroSpheroid V5 (Pure JAX)."""

    def __init__(
        self,
        checkpoint_path: str,
        dtype: str = "auto",
        mp_size: int = 1,
        max_gen_toks: int = 256,
    ):
        super().__init__()
        self.engine = JAXCerebroEngine.from_checkpoint(
            checkpoint_path,
            default_preset="v5_small",
            dtype=dtype,
            mp_size=mp_size,
        )
        tok_dir = os.path.join(REPO_ROOT, "data", "tokenizer")
        self.tokenizer = build_tokenizer(tok_dir if os.path.exists(tok_dir) else "llama")
        self.pad_id = getattr(self.tokenizer, "pad_token_id", 0) or 0
        self.bos_id = getattr(self.tokenizer, "bos_token_id", None)
        self.eos_id = getattr(self.tokenizer, "eos_token_id", 2) or 2
        self._max_length = max(256, int(getattr(self.engine.config, "max_seq_len", 2048)) - 64)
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

    def _encode_pair(self, context: str, continuation: str) -> Tuple[List[int], List[int]]:
        """Encodes (context, continuation) without SentencePiece boundary artifacts."""
        n_spaces = len(context) - len(context.rstrip(" "))
        if n_spaces > 0:
            continuation = context[-n_spaces:] + continuation
            context = context[:-n_spaces]

        if context:
            whole_enc = self.tok_encode(context + continuation)
            ctx_enc = self.tok_encode(context)
            ctx_len = len(ctx_enc)
            if ctx_len > len(whole_enc) or whole_enc[:ctx_len] != ctx_enc:
                cont_enc = self.tok_encode(continuation)
            else:
                cont_enc = whole_enc[ctx_len:]
        else:
            ctx_enc = [int(self.bos_id)] if self.bos_id is not None else [1]
            cont_enc = self.tok_encode(continuation)

        if self.bos_id is not None and (not ctx_enc or ctx_enc[0] != int(self.bos_id)):
            ctx_enc = [int(self.bos_id)] + ctx_enc

        if len(ctx_enc) + len(cont_enc) > self._max_length:
            max_ctx = max(1, self._max_length - len(cont_enc))
            if self.bos_id is not None and max_ctx > 1:
                ctx_enc = [int(self.bos_id)] + ctx_enc[-(max_ctx - 1) :]
            else:
                ctx_enc = ctx_enc[-max_ctx:]
        return ctx_enc, cont_enc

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
            text = self.engine.generate_text(
                prompt=context,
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


def main():
    parser = argparse.ArgumentParser(description="Run EleutherAI lm-evaluation-harness on CerebroSpheroid V5 (Pure JAX)")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .safetensors, .safetensors.zip, or .pt checkpoint")
    parser.add_argument("--tasks", type=str, default="arc_challenge,arc_easy,hellaswag,winogrande,openbookqa", help="Comma-separated lm-eval task names")
    parser.add_argument("--num-fewshot", type=int, default=0, help="Number of few-shot examples (default: 0)")
    parser.add_argument("--limit", type=int, default=200, help="Max samples per task (0 or negative for full dataset)")
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    parser.add_argument("--mp-size", type=int, default=1)
    parser.add_argument("--export-json", type=str, default=None, help="Optional path to save lm_eval results JSON")
    args = parser.parse_args()

    ckpt_path = os.path.join(REPO_ROOT, args.checkpoint) if not os.path.isabs(args.checkpoint) else args.checkpoint
    task_list = [t.strip() for t in args.tasks.split(",") if t.strip()]
    limit: Optional[int] = None if (args.limit is None or args.limit <= 0) else int(args.limit)

    t0 = time.time()
    lm = CerebroSpheroidLM(checkpoint_path=ckpt_path, dtype=args.dtype, mp_size=args.mp_size)
    out = lm_eval.simple_evaluate(
        model=lm,
        tasks=task_list,
        num_fewshot=args.num_fewshot,
        limit=limit,
        log_samples=False,
    )
    elapsed = time.time() - t0
    print("\n" + make_table(out))
    print(f"\nElapsed: {elapsed:.1f}s ({elapsed / 60:.2f}m)")

    if args.export_json:
        out_path = os.path.join(REPO_ROOT, args.export_json) if not os.path.isabs(args.export_json) else args.export_json
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        meta = lm.engine.meta or {}
        serializable = {
            "checkpoint": os.path.basename(ckpt_path),
            "step": meta.get("step", meta.get("global_step")),
            "loss": meta.get("loss", meta.get("eval_loss")),
            "tasks": task_list,
            "num_fewshot": args.num_fewshot,
            "limit": limit,
            "elapsed_sec": elapsed,
            "results": out.get("results", {}),
        }
        with open(out_path, "w") as f:
            json.dump(serializable, f, indent=2, default=str)
        print(f"Exported to: {out_path}")


if __name__ == "__main__":
    main()
