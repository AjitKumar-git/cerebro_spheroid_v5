#!/usr/bin/env python3
"""
Hugging Face Hub Dataset Maintenance & Repair Utility for AjitKumar-Bio Datasets.

Provides safe, dry-run-first maintenance operations for live Hub dataset issues:
  1. --fix-deepsft-card:
     Uploads a YAML-configured dataset card (in-memory, never writing a local README.md)
     for AjitKumar-Bio/DeepSFT declaring configs: default, coding, general_chat, math, reasoning.
  2. --fix-frontier-parquet:
     Re-serializes AjitKumar-Bio/cerebro-spheroid-v5-frontier-reasoning-tools-100k's
     data/train.parquet with bounded row groups (default 10,000 rows) + page index so
     streaming RSS stays low and Hugging Face Dataset Viewer succeeds without 501 errors.
     Optionally removes the duplicate raw JSONL copy when --prune-duplicate-jsonl is passed.
  3. --backfill-deepcode-lang:
     Detects and backfills the `language` column on AjitKumar-Bio/DeepCode Parquet shards
     where `language` is missing or `"unknown"`.

Runs in dry-run preview mode by default; pass `--apply` to commit changes to the Hub.
"""

from __future__ import annotations

import argparse
import io
import re
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.hf_utils import get_hf_token  # noqa: E402

DEEPSFT_REPO = "AjitKumar-Bio/DeepSFT"
FRONTIER_REPO = "AjitKumar-Bio/cerebro-spheroid-v5-frontier-reasoning-tools-100k"
DEEPCODE_REPO = "AjitKumar-Bio/DeepCode"

FRONTIER_PARQUET_PATH = "data/train.parquet"
FRONTIER_DUPLICATE_JSONL = "frontier_100k_spheroid_format.jsonl"


def build_deepsft_dataset_card() -> str:
    """Constructs the Hugging Face Hub dataset card with YAML domain configs for AjitKumar-Bio/DeepSFT."""
    return (
        "---\n"
        "license: apache-2.0\n"
        "task_categories:\n"
        "- text-generation\n"
        "- conversational\n"
        "language:\n"
        "- en\n"
        "configs:\n"
        "- config_name: default\n"
        "  default: true\n"
        "  data_files:\n"
        "  - split: train\n"
        "    path: data/*/*.parquet\n"
        "  - split: validation\n"
        "    path: validation/*/*.parquet\n"
        "- config_name: coding\n"
        "  data_files:\n"
        "  - split: train\n"
        "    path: data/coding/*.parquet\n"
        "  - split: validation\n"
        "    path: validation/coding/*.parquet\n"
        "- config_name: general_chat\n"
        "  data_files:\n"
        "  - split: train\n"
        "    path: data/general_chat/*.parquet\n"
        "  - split: validation\n"
        "    path: validation/general_chat/*.parquet\n"
        "- config_name: math\n"
        "  data_files:\n"
        "  - split: train\n"
        "    path: data/math/*.parquet\n"
        "  - split: validation\n"
        "    path: validation/math/*.parquet\n"
        "- config_name: reasoning\n"
        "  data_files:\n"
        "  - split: train\n"
        "    path: data/reasoning/*.parquet\n"
        "  - split: validation\n"
        "    path: validation/reasoning/*.parquet\n"
        "- config_name: agentic\n"
        "  data_files:\n"
        "  - split: train\n"
        "    path: data/agentic/*.parquet\n"
        "  - split: validation\n"
        "    path: validation/agentic/*.parquet\n"
        "- config_name: anti_sycophancy\n"
        "  data_files:\n"
        "  - split: train\n"
        "    path: data/anti_sycophancy/*.parquet\n"
        "  - split: validation\n"
        "    path: validation/anti_sycophancy/*.parquet\n"
        "---\n\n"
        "# AjitKumar-Bio/DeepSFT\n\n"
        "Frontier multi-domain supervised fine-tuning (SFT) corpus organized into six domain subsets:\n"
        "`reasoning`, `coding`, `math`, `agentic`, `general_chat`, and `anti_sycophancy` (with 99% train / 1% held-out validation).\n\n"
        "Each row provides OpenAI/ChatML-compatible `messages` (`[{role, content}, ...]`), canonical ChatML `text`,\n"
        "`tools`, `difficulty`, `quality_score`, `language`, `has_thinking`, `has_tool_calls`, `num_turns`, and `token_estimate`.\n"
    )


def detect_code_language(code: str) -> str:
    """Fast deterministic programming language detector for DeepCode `language` backfill."""
    if not code or not isinstance(code, str):
        return "unknown"

    sample = code[:6000]
    lower = sample.lower()
    scores: Dict[str, int] = {
        "python": 0,
        "rust": 0,
        "typescript": 0,
        "javascript": 0,
        "c_cpp": 0,
        "java": 0,
        "go": 0,
        "sql": 0,
        "bash": 0,
        "html": 0,
        "css": 0,
    }

    # Strong shebang / directive cues
    first_line = sample.lstrip().splitlines()[0] if sample.strip() else ""
    if first_line.startswith("#!"):
        fl = first_line.lower()
        if "python" in fl:
            return "python"
        if "bash" in fl or "/sh" in fl or "zsh" in fl:
            return "bash"
        if "node" in fl:
            return "javascript"

    # Python
    if re.search(r"(?m)^\s*def\s+[A-Za-z_]\w*\s*\(", sample):
        scores["python"] += 4
    if re.search(r"(?m)^\s*(?:from\s+\S+\s+import\s+|import\s+[A-Za-z_]\w*)", sample):
        scores["python"] += 2
    if re.search(r"(?m)^\s*class\s+[A-Za-z_]\w*.*:\s*$", sample):
        scores["python"] += 3
    if "elif " in sample or "self." in sample or "__init__" in sample or 'if __name__ == "__main__"' in sample:
        scores["python"] += 3

    # Rust
    if re.search(r"(?m)^\s*(?:pub\s+)?fn\s+[A-Za-z_]\w*", sample):
        scores["rust"] += 4
    if "let mut " in sample or "impl " in sample or "use std::" in sample or "println!(" in sample or "#[derive(" in sample:
        scores["rust"] += 3
    if "->" in sample and "match " in sample and "::" in sample:
        scores["rust"] += 2

    # TypeScript / JavaScript
    if re.search(r"\binterface\s+[A-Z]\w*\s*\{", sample) or re.search(r":\s*(?:string|number|boolean|Promise<|Record<)", sample):
        scores["typescript"] += 4
    if re.search(r"\b(?:export\s+)?(?:async\s+)?function\s+\w+\s*\(", sample) or "console.log(" in sample or "=>" in sample:
        scores["javascript"] += 3
        scores["typescript"] += 2
    if re.search(r"(?m)^\s*(?:const|let)\s+[A-Za-z_]\w*\s*=", sample):
        scores["javascript"] += 2
        scores["typescript"] += 1
    if "module.exports" in sample or "require(" in sample:
        scores["javascript"] += 3

    # C / C++
    if re.search(r"(?m)^\s*#include\s*[<\"][^>\"]+[>\"]", sample):
        scores["c_cpp"] += 5
    if "std::" in sample or "int main(" in sample or "printf(" in sample or "nullptr" in sample or "template<" in sample:
        scores["c_cpp"] += 3

    # Java
    if "public static void main(" in sample or "System.out.println" in sample or re.search(r"(?m)^\s*public\s+class\s+\w+", sample):
        scores["java"] += 5
    if re.search(r"(?m)^\s*import\s+java\.", sample):
        scores["java"] += 4

    # Go
    if re.search(r"(?m)^\s*package\s+[a-z]\w*\s*$", sample) and ("func " in sample or "import (" in sample):
        scores["go"] += 5
    if "fmt.Println" in sample or " := " in sample or "go func(" in sample:
        scores["go"] += 3

    # SQL
    if re.search(r"\bSELECT\b.+\bFROM\b", sample, re.IGNORECASE | re.DOTALL):
        scores["sql"] += 4
    if re.search(r"\b(?:CREATE\s+TABLE|INSERT\s+INTO|ALTER\s+TABLE|GROUP\s+BY|INNER\s+JOIN)\b", sample, re.IGNORECASE):
        scores["sql"] += 3

    # Bash / Shell
    if re.search(r"(?m)^\s*(?:export\s+\w+=|set\s+-[euo]+|echo\s+|fi\s*$|done\s*$)", sample):
        scores["bash"] += 3

    # HTML / CSS
    if "<html" in lower or "<!doctype html" in lower or ("<div" in lower and "</div>" in lower):
        scores["html"] += 4
    if re.search(r"(?m)^[.#]?[a-zA-Z0-9_-]+\s*\{[^}]*(?:color|display|margin|padding|font-size)\s*:", sample):
        scores["css"] += 4

    best_lang, best_score = max(scores.items(), key=lambda kv: kv[1])
    if best_score < 3:
        return "unknown"
    # Disambiguate TypeScript over JavaScript when TS-specific annotations scored higher
    if best_lang == "javascript" and scores["typescript"] > scores["javascript"]:
        return "typescript"
    return best_lang


def repack_parquet_row_groups(
    src_path: Path,
    dst_path: Path,
    row_group_size: int = 10_000,
    compression: str = "zstd",
) -> Dict[str, int]:
    """Re-serializes a Parquet file into bounded row groups with page indexes."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(str(src_path))
    row_groups_before = pf.num_row_groups
    schema = pf.schema_arrow
    total_rows = 0

    writer = pq.ParquetWriter(
        str(dst_path),
        schema,
        compression=compression,
        write_page_index=True,
    )
    try:
        for batch in pf.iter_batches(batch_size=row_group_size):
            import pyarrow as pa
            tbl = pa.Table.from_batches([batch], schema=schema)
            writer.write_table(tbl, row_group_size=row_group_size)
            total_rows += len(batch)
    finally:
        writer.close()

    out_pf = pq.ParquetFile(str(dst_path))
    return {
        "rows": total_rows,
        "row_groups_before": row_groups_before,
        "row_groups_after": out_pf.num_row_groups,
        "size_before": src_path.stat().st_size,
        "size_after": dst_path.stat().st_size,
    }


def fix_deepsft_card(api, apply: bool) -> None:
    """Uploads YAML-configured README.md dataset card to AjitKumar-Bio/DeepSFT (in-memory only)."""
    card = build_deepsft_dataset_card()
    print(f"\n[DeepSFT Card] Target: {DEEPSFT_REPO}/README.md ({len(card)} bytes, 5 configs: default, coding, general_chat, math, reasoning)")
    if not apply:
        print("  [DRY-RUN] Would upload in-memory README.md with YAML configs. Pass --apply to commit.")
        return

    from huggingface_hub import CommitOperationAdd

    api.create_commit(
        repo_id=DEEPSFT_REPO,
        repo_type="dataset",
        operations=[
            CommitOperationAdd(
                path_in_repo="README.md",
                path_or_fileobj=io.BytesIO(card.encode("utf-8")),
            )
        ],
        commit_message="Add dataset card with YAML configs (default, coding, general_chat, math, reasoning)",
    )
    print(f"  [APPLIED] Uploaded README.md to {DEEPSFT_REPO}")


def fix_frontier_parquet(
    api,
    apply: bool,
    row_group_size: int = 10_000,
    compression: str = "zstd",
    prune_duplicate_jsonl: bool = False,
) -> None:
    """Repacks frontier-100k data/train.parquet into bounded row groups so HF Viewer & low-RAM streaming work cleanly."""
    print(f"\n[Frontier Parquet] Target: {FRONTIER_REPO}/{FRONTIER_PARQUET_PATH} (row_group_size={row_group_size}, compression={compression})")
    if not apply:
        msg = "  [DRY-RUN] Would repack data/train.parquet with bounded row groups + page index"
        if prune_duplicate_jsonl:
            msg += f" and delete duplicate {FRONTIER_DUPLICATE_JSONL}"
        print(msg + ". Pass --apply to commit.")
        return

    from huggingface_hub import CommitOperationAdd, CommitOperationDelete

    with tempfile.TemporaryDirectory(prefix="frontier_repack_") as tmpdir:
        tmp = Path(tmpdir)
        local_src = Path(
            api.hf_hub_download(
                repo_id=FRONTIER_REPO,
                repo_type="dataset",
                filename=FRONTIER_PARQUET_PATH,
                local_dir=str(tmp / "src"),
            )
        )
        local_dst = tmp / "train_repacked.parquet"
        stats = repack_parquet_row_groups(
            local_src,
            local_dst,
            row_group_size=row_group_size,
            compression=compression,
        )
        print(
            f"  Repacked {stats['rows']:,} rows: row_groups {stats['row_groups_before']} -> {stats['row_groups_after']}, "
            f"size {stats['size_before'] / (1024 * 1024):.1f} MB -> {stats['size_after'] / (1024 * 1024):.1f} MB"
        )
        ops = [CommitOperationAdd(path_in_repo=FRONTIER_PARQUET_PATH, path_or_fileobj=str(local_dst))]
        if prune_duplicate_jsonl:
            ops.append(CommitOperationDelete(path_in_repo=FRONTIER_DUPLICATE_JSONL))
        api.create_commit(
            repo_id=FRONTIER_REPO,
            repo_type="dataset",
            operations=ops,
            commit_message=(
                f"Repack {FRONTIER_PARQUET_PATH} into {stats['row_groups_after']} row groups "
                f"(row_group_size={row_group_size}, write_page_index=True)"
            ),
        )
        print(f"  [APPLIED] Committed repacked {FRONTIER_PARQUET_PATH} to {FRONTIER_REPO}")


def backfill_deepcode_lang(
    api,
    apply: bool,
    max_shards: int = 10,
    row_group_size: int = 16_384,
    compression: str = "zstd",
) -> None:
    """Backfills missing/unknown `language` entries in AjitKumar-Bio/DeepCode Parquet shards."""
    tree = list(api.list_repo_tree(DEEPCODE_REPO, repo_type="dataset", recursive=True))
    parquet_paths = sorted(
        item.path for item in tree if getattr(item, "path", "").endswith(".parquet")
    )
    selected = parquet_paths[: max(1, int(max_shards))] if max_shards > 0 else parquet_paths
    print(f"\n[DeepCode Language Backfill] Found {len(parquet_paths)} shards in {DEEPCODE_REPO}; inspecting {len(selected)} shard(s)")

    if not apply:
        print("  [DRY-RUN] Would scan selected DeepCode shards and backfill `language == 'unknown'` rows. Pass --apply to commit.")
        return

    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import CommitOperationAdd

    for shard_path in selected:
        with tempfile.TemporaryDirectory(prefix="deepcode_lang_") as tmpdir:
            tmp = Path(tmpdir)
            local_src = Path(
                api.hf_hub_download(
                    repo_id=DEEPCODE_REPO,
                    repo_type="dataset",
                    filename=shard_path,
                    local_dir=str(tmp / "src"),
                )
            )
            pf = pq.ParquetFile(str(local_src))
            local_dst = tmp / "updated.parquet"
            writer = None
            target_schema = None
            updated_rows = 0
            total_rows = 0

            try:
                for batch in pf.iter_batches(batch_size=row_group_size):
                    df = batch.to_pandas()
                    total_rows += len(df)
                    if "text" not in df.columns:
                        continue
                    if "language" not in df.columns:
                        df["language"] = "unknown"
                    langs = df["language"].fillna("unknown").astype(str).tolist()
                    texts = df["text"].fillna("").astype(str).tolist()
                    new_langs: List[str] = []
                    for cur_lang, txt in zip(langs, texts):
                        if not cur_lang or cur_lang.strip().lower() == "unknown":
                            detected = detect_code_language(txt)
                            if detected != "unknown":
                                updated_rows += 1
                            new_langs.append(detected)
                        else:
                            new_langs.append(cur_lang)
                    df["language"] = new_langs
                    tbl = pa.Table.from_pandas(df, preserve_index=False)
                    if writer is None:
                        target_schema = tbl.schema
                        writer = pq.ParquetWriter(
                            str(local_dst),
                            target_schema,
                            compression=compression,
                            write_page_index=True,
                        )
                    else:
                        tbl = tbl.cast(target_schema, safe=False)
                    writer.write_table(tbl, row_group_size=row_group_size)
            finally:
                if writer is not None:
                    writer.close()

            if updated_rows > 0 and local_dst.exists():
                api.create_commit(
                    repo_id=DEEPCODE_REPO,
                    repo_type="dataset",
                    operations=[CommitOperationAdd(path_in_repo=shard_path, path_or_fileobj=str(local_dst))],
                    commit_message=f"Backfill language metadata on {shard_path} ({updated_rows}/{total_rows} rows classified)",
                )
                print(f"  [APPLIED] {shard_path}: classified {updated_rows:,}/{total_rows:,} previously unknown rows")
            else:
                print(f"  [SKIPPED] {shard_path}: 0 rows needed language backfill")


def main() -> None:
    parser = argparse.ArgumentParser(description="Maintenance & repair tool for live AjitKumar-Bio Hugging Face datasets")
    parser.add_argument("--fix-deepsft-card", action="store_true", help="Upload YAML-configured dataset card to AjitKumar-Bio/DeepSFT")
    parser.add_argument("--fix-frontier-parquet", action="store_true", help="Repack frontier-100k data/train.parquet into bounded row groups")
    parser.add_argument("--prune-duplicate-jsonl", action="store_true", help="Also delete duplicate frontier_100k_spheroid_format.jsonl during --fix-frontier-parquet")
    parser.add_argument("--backfill-deepcode-lang", action="store_true", help="Detect & backfill language column on DeepCode shards")
    parser.add_argument("--all", action="store_true", help="Run all three repair operations")
    parser.add_argument("--row-group-size", type=int, default=10_000, help="Target Parquet row group size for frontier repack")
    parser.add_argument("--max-shards", type=int, default=10, help="Max DeepCode shards to process per run (0 = all)")
    parser.add_argument("--compression", type=str, default="zstd", choices=["zstd", "snappy", "gzip"], help="Parquet compression codec")
    parser.add_argument("--apply", action="store_true", help="Commit changes to Hugging Face Hub (default is dry-run preview)")
    parser.add_argument("--dry-run", action="store_true", help="Explicitly force dry-run preview mode")
    args = parser.parse_args()

    do_deepsft = args.all or args.fix_deepsft_card
    do_frontier = args.all or args.fix_frontier_parquet
    do_deepcode = args.all or args.backfill_deepcode_lang
    apply = bool(args.apply) and not bool(args.dry_run)

    if not (do_deepsft or do_frontier or do_deepcode):
        parser.print_help()
        return

    token = get_hf_token()
    if apply and not token:
        raise RuntimeError("HF_TOKEN is required when --apply is set (configure HF_TOKEN env var or hf_utils).")

    api = None
    if apply or do_deepcode:
        from huggingface_hub import HfApi
        api = HfApi(token=token)

    if do_deepsft:
        fix_deepsft_card(api, apply=apply)
    if do_frontier:
        fix_frontier_parquet(
            api,
            apply=apply,
            row_group_size=args.row_group_size,
            compression=args.compression,
            prune_duplicate_jsonl=args.prune_duplicate_jsonl,
        )
    if do_deepcode:
        backfill_deepcode_lang(
            api,
            apply=apply,
            max_shards=args.max_shards,
            compression=args.compression,
        )


if __name__ == "__main__":
    main()
