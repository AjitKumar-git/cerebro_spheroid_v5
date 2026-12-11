#!/usr/bin/env python3
"""
DEE `v5_micro` Human-vs-AI Origin Classifier Worker & CLI.
==========================================================

Provides both:
  1. Persistent `--jsonl-stdio` batch bridge used by the Rust DEE binary
     (`dee detect-ai`, `dee filter --ai-model ...`, `dee pipeline --ai-model ...`),
     loading the `v5_micro` model ONCE per DEE run and scoring batches over
     stdin/stdout JSONL with immediate flushing.
  2. Standalone CLI for inspecting a text string, CSV, or JSONL dataset directly.

Protocol (`--jsonl-stdio`):
  Request line (JSON):
    {"texts": ["doc 1 ...", "doc 2 ..."]}
    OR {"id": "doc_1", "text": "doc 1 ..."}
  Response line (JSON):
    {"results": [{"ai_probability": 0.12, "human_probability": 0.88, ...}]}
    OR {"id": "doc_1", "ai_probability": 0.12, "human_probability": 0.88, ...}
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.jax.ai_detector import (
    AI_DETECTOR_PRESET,
    DEFAULT_AI_THRESHOLD,
    V5MicroAiDetector,
)


def run_jsonl_stdio_worker(detector: V5MicroAiDetector, out_stream: Optional[Any] = None) -> int:
    """Persistent stdin->stdout JSONL batch loop for Rust DEE IPC.

    Writes strictly to ``out_stream`` (the original stdout saved prior to redirecting
    ``sys.stdout`` to ``sys.stderr``) so library/checkpoint banners cannot corrupt JSONL IPC.
    """
    ipc_out = out_stream if out_stream is not None else sys.stdout
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except Exception as exc:
            ipc_out.write(json.dumps({"error": f"Invalid JSON request: {exc}"}) + "\n")
            ipc_out.flush()
            continue

        if isinstance(payload, dict) and isinstance(payload.get("texts"), list):
            texts = [str(t or "") for t in payload["texts"]]
            preds = detector.classify_batch(texts)
            resp = {
                "model_variant": AI_DETECTOR_PRESET,
                "mode": detector.mode,
                "results": [p.to_dict() for p in preds],
            }
            ipc_out.write(json.dumps(resp) + "\n")
            ipc_out.flush()
        elif isinstance(payload, dict) and "text" in payload:
            pred = detector.classify_text(str(payload.get("text") or ""))
            out = pred.to_dict()
            if "id" in payload:
                out["id"] = payload["id"]
            ipc_out.write(json.dumps(out) + "\n")
            ipc_out.flush()
        else:
            ipc_out.write(json.dumps({"error": "Expected JSON object with 'texts' list or 'text' field"}) + "\n")
            ipc_out.flush()
    return 0


def _extract_texts_from_file(input_path: Path, text_column: Optional[str] = None) -> List[str]:
    suffix = input_path.suffix.lower()
    if suffix == ".jsonl":
        texts: List[str] = []
        candidates = ("text", "content", "response", "output", "document", "body")
        with input_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if text_column and text_column in obj:
                    texts.append(str(obj[text_column] or ""))
                else:
                    found = ""
                    for c in candidates:
                        if c in obj and obj[c]:
                            found = str(obj[c])
                            break
                    texts.append(found)
        return texts

    if suffix == ".csv":
        texts = []
        with input_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh)
            fieldnames = reader.fieldnames or []
            col = text_column
            if not col:
                for cand in ("text", "content", "document", "body", "raw_text", "article"):
                    for f in fieldnames:
                        if f.lower() == cand:
                            col = f
                            break
                    if col:
                        break
            if not col and fieldnames:
                col = fieldnames[0]
            for row in reader:
                texts.append(str(row.get(col or "", "") or ""))
        return texts

    return [input_path.read_text(encoding="utf-8", errors="replace")]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="DEE CerebroSpheroid v5_micro Human-vs-AI Origin Classifier"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Path to fine-tuned v5_micro_ai_detector.safetensors or base v5_micro checkpoint",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        help="Optional path to LLaMA-32k tokenizer directory",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_AI_THRESHOLD,
        help=f"AI-origin probability threshold for flagging AI text (default: {DEFAULT_AI_THRESHOLD})",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for v5_micro neural inference (default: 32)",
    )
    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=512,
        help="Maximum token length per document (default: 512)",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        help="Inference precision: auto, bf16, fp16, fp32 (default: auto)",
    )
    parser.add_argument(
        "--auto-download",
        action="store_true",
        help="Auto-fetch v5_micro_ai_detector (or base v5_micro) checkpoint from bioflo.in if local path missing",
    )
    parser.add_argument(
        "--strict-neural",
        action="store_true",
        help="Fail instead of falling back to stylometric scorer if JAX or checkpoint is unavailable",
    )
    parser.add_argument(
        "--jsonl-stdio",
        action="store_true",
        help="Run as a persistent JSONL stdin/stdout batch worker for the Rust DEE engine",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Raw text string or path to a .txt/.csv/.jsonl file to classify",
    )
    parser.add_argument(
        "--column",
        type=str,
        default=None,
        help="Optional text column name for CSV/JSONL input",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional JSON output report path",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    ipc_out = sys.stdout
    if args.jsonl_stdio:
        # Redirect sys.stdout -> sys.stderr before initializing the detector so
        # checkpoint loader / cloud sync status banners never pollute the Rust JSONL pipe.
        sys.stdout = sys.stderr

    detector = V5MicroAiDetector(
        checkpoint_path=args.model,
        tokenizer_path=args.tokenizer,
        max_seq_len=args.max_seq_len,
        batch_size=args.batch_size,
        threshold=args.threshold,
        dtype=args.dtype,
        auto_download=args.auto_download,
        strict_neural=args.strict_neural,
    )

    if args.jsonl_stdio:
        return run_jsonl_stdio_worker(detector, out_stream=ipc_out)

    if not args.input:
        print("Provide --input <text-or-file> or --jsonl-stdio.", file=sys.stderr)
        return 2

    in_path = Path(args.input)
    if in_path.exists() and in_path.is_file():
        texts = _extract_texts_from_file(in_path, text_column=args.column)
    else:
        texts = [args.input]

    preds = detector.classify_batch(texts)
    ai_count = sum(1 for p in preds if p.ai_probability >= args.threshold)
    human_count = len(preds) - ai_count
    report: Dict[str, Any] = {
        "model_variant": AI_DETECTOR_PRESET,
        "mode": detector.mode,
        "checkpoint": detector.checkpoint_path,
        "threshold": args.threshold,
        "total_documents": len(preds),
        "human_documents": human_count,
        "ai_documents": ai_count,
        "ai_ratio": round(ai_count / float(max(len(preds), 1)), 6),
        "results": [p.to_dict() for p in preds],
    }

    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
