#!/usr/bin/env python3
"""
CLI Utility for CerebroSpheroid V5 Master KV Bank Database.

Supports:
  - list            : Inspect persisted KV banks, byte sizes, and checkpoint versions.
  - export-manifest : Emit a portable `manifest.json` for CDN / R2 / S3 / HF Hub distribution.
  - sync            : Incrementally download missing or updated `.safetensors` KV banks from a manifest.
  - pack-text       : Pack a skill, system prompt, workspace context, or domain KB text file into a bank.
  - repack          : Re-pack stale banks from stored `raw_text` for a new checkpoint.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.hf_utils import get_hf_token  # noqa: E402
from src.kv_bank_store import MasterKVBankStore, VALID_BANK_KINDS, VALID_WIRE_DTYPES  # noqa: E402


def _load_runtime_and_encoder(
    backend: str,
    checkpoint_path: str,
    tokenizer_dir: Optional[str],
    preset: str = "v5_small",
) -> Tuple[Any, Any, Optional[Any], Optional[Any], Optional[Any]]:
    """Loads tokenizer, SensoryEncoderAdapter, and PyTorch model or JAX params."""
    from transformers import AutoTokenizer
    from src.sensory_memory_retriever import SensoryEncoderAdapter

    tok_src = tokenizer_dir or str(REPO_ROOT / "data" / "tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(tok_src, local_files_only=Path(tok_src).exists())

    if backend == "torch":
        import torch
        from src.pytorch.spheroid_v5 import CerebroSpheroidV5, infer_v5_config_from_checkpoint

        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        cfg = infer_v5_config_from_checkpoint(ckpt, default_preset=preset)
        model = CerebroSpheroidV5(cfg)
        state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
        model.load_state_dict(state, strict=False)
        model.eval()
        encoder = SensoryEncoderAdapter.from_torch(model)
        return tokenizer, encoder, model, None, cfg

    from src.jax.checkpoint import load_jax_checkpoint
    from src.v5_config import ModelConfigV5, PRESETS_V5

    cfg = ModelConfigV5(**PRESETS_V5[preset])
    params, _, _ = load_jax_checkpoint(checkpoint_path, config=cfg)
    encoder = SensoryEncoderAdapter.from_jax(params, cfg)
    return tokenizer, encoder, None, params, cfg


def cmd_list(args: argparse.Namespace) -> None:
    with MasterKVBankStore(args.store_dir) as store:
        banks = store.list_banks(kind=args.kind, domain=args.domain, checkpoint_id=args.checkpoint_id)
        if args.json:
            print(json.dumps([b.__dict__ for b in banks], indent=2))
            return
        total_bytes = sum(b.byte_size for b in banks)
        print(f"Master KV Bank Store: {store.root_dir} ({len(banks)} banks, {total_bytes / 1024:.1f} KiB total)")
        for b in banks:
            rot = "pre-rot" if b.pre_rotated else "composable"
            print(
                f"  - {b.bank_id:32s} | {b.kind:13s} | {b.domain:12s} | "
                f"{b.num_tokens:4d} tok | {b.wire_dtype:4s} | {rot:10s} | "
                f"{b.byte_size / 1024:6.1f} KiB | ckpt={b.checkpoint_id}"
            )


def cmd_export_manifest(args: argparse.Namespace) -> None:
    with MasterKVBankStore(args.store_dir) as store:
        out_path = store.write_manifest(
            manifest_path=args.output,
            base_url=args.base_url,
            include_raw_text=args.include_raw_text,
            include_query_vec=not args.no_query_vec,
            checkpoint_id=args.checkpoint_id,
        )
        print(f"Exported KV bank manifest to {out_path}")


def cmd_sync(args: argparse.Namespace) -> None:
    token = None
    if args.use_hf_token or "huggingface.co" in (args.manifest or "").lower():
        token = get_hf_token()
    kinds = [k.strip() for k in args.kinds.split(",") if k.strip()] if args.kinds else None
    domains = [d.strip() for d in args.domains.split(",") if d.strip()] if args.domains else None
    allowed_hosts = [h.strip() for h in args.allowed_hosts.split(",") if h.strip()] if args.allowed_hosts else None

    manifest_source: Any = args.manifest
    if not str(args.manifest).startswith(("http://", "https://")):
        manifest_source = json.loads(Path(args.manifest).read_text(encoding="utf-8"))

    with MasterKVBankStore(args.store_dir) as store:
        stats = store.sync_from_manifest(
            manifest_source=manifest_source,
            base_url=args.base_url,
            kinds=kinds,
            domains=domains,
            checkpoint_id=args.checkpoint_id,
            auth_token=token,
            allowed_hosts=allowed_hosts,
            allow_insecure_http=args.allow_insecure_http,
        )
        print(
            f"Sync complete: downloaded={stats['downloaded']}, "
            f"up_to_date={stats['up_to_date']}, skipped={stats['skipped']}"
        )


def cmd_pack_text(args: argparse.Namespace) -> None:
    raw_text = Path(args.input_file).read_text(encoding="utf-8") if args.input_file else (args.text or "")
    if not raw_text.strip():
        raise ValueError("Provide either --input-file or --text with non-empty content.")

    tokenizer, encoder, torch_model, jax_params, cfg = _load_runtime_and_encoder(
        backend=args.backend,
        checkpoint_path=args.checkpoint,
        tokenizer_dir=args.tokenizer_dir,
        preset=args.preset,
    )
    with MasterKVBankStore(args.store_dir) as store:
        rec = store.pack_and_store_text(
            bank_id=args.bank_id,
            raw_text=raw_text,
            kind=args.kind,
            domain=args.domain,
            tokenizer=tokenizer,
            encoder=encoder,
            torch_model=torch_model,
            jax_params=jax_params,
            config=cfg,
            max_tokens=args.max_tokens,
            wire_dtype=args.wire_dtype,
            pre_rotate=args.pre_rotate,
            memory_buckets=None,
        )
        print(
            f"Packed {rec.bank_id} ({rec.kind}/{rec.domain}): {rec.num_tokens} tokens, "
            f"{rec.byte_size / 1024:.1f} KiB ({rec.wire_dtype}, pre_rotated={rec.pre_rotated}) -> {rec.shard_relpath}"
        )


def cmd_repack(args: argparse.Namespace) -> None:
    tokenizer, encoder, torch_model, jax_params, cfg = _load_runtime_and_encoder(
        backend=args.backend,
        checkpoint_path=args.checkpoint,
        tokenizer_dir=args.tokenizer_dir,
        preset=args.preset,
    )
    with MasterKVBankStore(args.store_dir) as store:
        stats = store.repack_for_checkpoint(
            tokenizer=tokenizer,
            encoder=encoder,
            torch_model=torch_model,
            jax_params=jax_params,
            config=cfg,
            max_tokens=args.max_tokens,
            force=args.force,
        )
        print(
            f"Repack complete: checked={stats['checked']}, "
            f"repacked={stats['repacked']}, skipped={stats['skipped']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="CerebroSpheroid V5 Master KV Bank Store CLI")
    parser.add_argument("--store-dir", type=str, default="./data/kv_banks", help="Root directory for Master KV Bank Store")
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List persisted KV banks")
    p_list.add_argument("--kind", choices=VALID_BANK_KINDS, default=None)
    p_list.add_argument("--domain", type=str, default=None)
    p_list.add_argument("--checkpoint-id", type=str, default=None)
    p_list.add_argument("--json", action="store_true")
    p_list.set_defaults(func=cmd_list)

    p_exp = sub.add_parser("export-manifest", help="Export manifest.json for remote sync")
    p_exp.add_argument("--output", type=str, default=None, help="Output manifest path (default: <store-dir>/manifest.json)")
    p_exp.add_argument("--base-url", type=str, default="", help="Public CDN / Hub base URL hosting shards/")
    p_exp.add_argument("--include-raw-text", action="store_true")
    p_exp.add_argument("--no-query-vec", action="store_true")
    p_exp.add_argument("--checkpoint-id", type=str, default=None)
    p_exp.set_defaults(func=cmd_export_manifest)

    p_sync = sub.add_parser("sync", help="Incrementally sync banks from a manifest URL or local JSON")
    p_sync.add_argument("manifest", type=str, help="HTTPS manifest.json URL or local manifest path")
    p_sync.add_argument("--base-url", type=str, default=None, help="Override base URL for shards/")
    p_sync.add_argument("--kinds", type=str, default=None, help="Comma-separated bank kinds to sync")
    p_sync.add_argument("--domains", type=str, default=None, help="Comma-separated domains to sync")
    p_sync.add_argument("--checkpoint-id", type=str, default=None, help="Only sync banks matching checkpoint_id")
    p_sync.add_argument("--allowed-hosts", type=str, default=None, help="Comma-separated host allowlist")
    p_sync.add_argument("--allow-insecure-http", action="store_true")
    p_sync.add_argument("--use-hf-token", action="store_true", help="Attach unified HF Bearer token")
    p_sync.set_defaults(func=cmd_sync)

    p_pack = sub.add_parser("pack-text", help="Pack raw text or file into a persistent KV bank")
    p_pack.add_argument("--bank-id", required=True)
    p_pack.add_argument("--kind", choices=VALID_BANK_KINDS, default="skill")
    p_pack.add_argument("--domain", type=str, default="general")
    p_pack.add_argument("--input-file", type=str, default=None)
    p_pack.add_argument("--text", type=str, default=None)
    p_pack.add_argument("--backend", choices=("torch", "jax"), default="torch")
    p_pack.add_argument("--checkpoint", required=True)
    p_pack.add_argument("--tokenizer-dir", type=str, default=None)
    p_pack.add_argument("--preset", type=str, default="v5_small")
    p_pack.add_argument("--max-tokens", type=int, default=256)
    p_pack.add_argument("--wire-dtype", choices=VALID_WIRE_DTYPES, default="bf16")
    p_pack.add_argument("--pre-rotate", action="store_true", help="Pre-rotate keys (only for single-bank standalone use)")
    p_pack.set_defaults(func=cmd_pack_text)

    p_repack = sub.add_parser("repack", help="Re-pack stale banks from stored raw_text for a new checkpoint")
    p_repack.add_argument("--backend", choices=("torch", "jax"), default="torch")
    p_repack.add_argument("--checkpoint", required=True)
    p_repack.add_argument("--tokenizer-dir", type=str, default=None)
    p_repack.add_argument("--preset", type=str, default="v5_small")
    p_repack.add_argument("--max-tokens", type=int, default=256)
    p_repack.add_argument("--force", action="store_true")
    p_repack.set_defaults(func=cmd_repack)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
