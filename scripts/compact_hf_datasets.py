#!/usr/bin/env python3
"""
Atomic Parquet Shard Compaction Script for Hugging Face Datasets.

Merges tiny Parquet shards in AjitKumar-Bio/{DeepWeb,DeepMath,DeepCode,DeepSynth,DeepSFT}
into ~150 MB shards per stage/domain while normalizing schemas, dropping null/empty text rows,
writing HF-Viewer-friendly row groups (with page indexes), and committing additions + deletions
atomically via HfApi.create_commit.
"""

import argparse
import re
import shutil
import sys
from pathlib import Path
from typing import List, Optional, Tuple

try:
    import pandas as pd
except ImportError:
    pd = None  # type: ignore

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:
    pa = None  # type: ignore
    pq = None  # type: ignore

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.hf_utils import get_hf_token  # noqa: E402

DEFAULT_REPOS = [
    "AjitKumar-Bio/DeepWeb",
    "AjitKumar-Bio/DeepMath",
    "AjitKumar-Bio/DeepCode",
    "AjitKumar-Bio/DeepSynth",
]

DEFAULT_STAGES = [
    "stage1_fundamental",
    "stage2_intermediate",
    "stage3_advanced",
    "stage4_research",
]

DEEPSFT_STAGES = [
    "coding",
    "general_chat",
    "math",
    "reasoning",
]


def is_sft_repo(repo_id: str) -> bool:
    """Returns True if repo_id is a conversational/SFT messages dataset such as AjitKumar-Bio/DeepSFT."""
    return repo_id.strip().lower().endswith("deepsft")


def get_stages_for_repo(repo_id: str, explicit_stages: Optional[List[str]] = None) -> List[str]:
    """Resolves stage/domain folders for a dataset repository."""
    if explicit_stages:
        return list(explicit_stages)
    if is_sft_repo(repo_id):
        return list(DEEPSFT_STAGES)
    return list(DEFAULT_STAGES)


def normalize_dataframe(df: "pd.DataFrame", is_code: bool = False, is_sft: bool = False) -> "pd.DataFrame":
    """Normalizes shard columns cleanly without converting null/NaN text values to literal 'nan'."""
    if pd is None:
        raise RuntimeError("pandas is required for normalize_dataframe")

    df = df.copy()

    if is_sft:
        if "messages" in df.columns:
            df = df[df["messages"].notna()].copy()
            df = df[df["messages"].map(lambda m: hasattr(m, "__len__") and len(m) > 0)].copy()
        if "id" not in df.columns:
            df["id"] = [f"sft_{i}" for i in range(len(df))]
        else:
            df["id"] = df["id"].fillna("").astype(str)
        if "domain" not in df.columns:
            df["domain"] = "general_chat"
        else:
            df["domain"] = df["domain"].fillna("general_chat").astype(str)
        if "source" not in df.columns:
            df["source"] = "deepsft"
        else:
            df["source"] = df["source"].fillna("deepsft").astype(str)
        if "has_thinking" in df.columns:
            df["has_thinking"] = df["has_thinking"].fillna(False).astype(bool)
        if "num_turns" in df.columns:
            df["num_turns"] = pd.to_numeric(df["num_turns"], errors="coerce").fillna(0).astype("int64")
        preferred = [c for c in ("id", "messages", "domain", "source", "has_thinking", "num_turns") if c in df.columns]
        extra = [c for c in df.columns if c not in preferred]
        return df[preferred + extra].reset_index(drop=True)

    # Pretraining schema: drop null or whitespace-only text rows BEFORE casting to str
    if "text" not in df.columns:
        return df.iloc[0:0].copy()

    valid_mask = df["text"].notna()
    df = df[valid_mask].copy()
    df["text"] = df["text"].astype(str)
    df = df[df["text"].str.strip().str.len() > 0].copy()

    if "id" not in df.columns:
        df["id"] = [f"row_{i}" for i in range(len(df))]
    else:
        missing_id = df["id"].isna()
        if missing_id.any():
            fallback_ids = [f"row_{i}" for i in range(len(df))]
            df["id"] = df["id"].where(~missing_id, fallback_ids)
        df["id"] = df["id"].astype(str)

    if "source" not in df.columns:
        df["source"] = "legacy"
    else:
        df["source"] = df["source"].fillna("legacy").astype(str)

    if "word_count" not in df.columns:
        df["word_count"] = df["text"].str.split().str.len().astype("int64")
    else:
        wc = pd.to_numeric(df["word_count"], errors="coerce").fillna(0).astype("int64")
        recomputed = df["text"].str.split().str.len().astype("int64")
        df["word_count"] = wc.where(wc > 0, recomputed)

    cols = ["id", "text", "source", "word_count"]
    if is_code:
        if "language" not in df.columns:
            df["language"] = "unknown"
        else:
            df["language"] = df["language"].fillna("unknown").astype(str)
        cols = ["id", "text", "source", "language", "word_count"]

    return df[cols].reset_index(drop=True)


def plan_batches(
    files: List[Tuple[str, int]],
    target_bytes: int,
    max_files_per_batch: int,
) -> List[List[Tuple[str, int]]]:
    """Groups small parquet files into batches up to target_bytes."""
    threshold = int(target_bytes * 0.80)
    small_files = [(p, sz) for p, sz in sorted(files) if sz < threshold]
    batches: List[List[Tuple[str, int]]] = []
    cur_batch: List[Tuple[str, int]] = []
    cur_bytes = 0

    for path, sz in small_files:
        cur_batch.append((path, sz))
        cur_bytes += sz
        if cur_bytes >= target_bytes or len(cur_batch) >= max_files_per_batch:
            if len(cur_batch) >= 2:
                batches.append(cur_batch)
            cur_batch = []
            cur_bytes = 0

    if len(cur_batch) >= 2:
        batches.append(cur_batch)
    return batches


def next_compact_index(all_paths: List[str]) -> int:
    """Finds the next unused compact_XXXXX index."""
    max_idx = 0
    for p in all_paths:
        m = re.search(r"compact_(\d+)\.parquet$", p)
        if m:
            max_idx = max(max_idx, int(m.group(1)))
    return max_idx + 1


def compact_stage(
    api,
    repo_id: str,
    stage: str,
    stage_files: List[Tuple[str, int]],
    target_mb: float,
    max_files_per_batch: int,
    work_dir: Path,
    dry_run: bool,
    row_group_size: int = 16_384,
    compression: str = "zstd",
) -> None:
    """Compacts small shards for a single repository stage using bounded-memory streaming ParquetWriter."""
    target_bytes = int(target_mb * 1024 * 1024)
    batches = plan_batches(stage_files, target_bytes, max_files_per_batch)
    total_mb = sum(sz for _, sz in stage_files) / (1024 * 1024)

    print(f"  [{stage}] {len(stage_files)} files ({total_mb:.1f} MB) -> {len(batches)} compaction batches planned")
    if dry_run or not batches:
        return

    if pa is None or pq is None or pd is None:
        raise RuntimeError("pyarrow and pandas are required to execute compaction")

    from huggingface_hub import CommitOperationAdd, CommitOperationDelete

    is_code = repo_id.lower().endswith("deepcode")
    is_sft = is_sft_repo(repo_id)
    compact_idx = next_compact_index([p for p, _ in stage_files])
    stage_work = work_dir / repo_id.replace("/", "_") / stage
    stage_work.mkdir(parents=True, exist_ok=True)

    try:
        for b_num, batch in enumerate(batches, start=1):
            out_name = f"compact_{compact_idx:05d}.parquet"
            compact_idx += 1
            out_local = stage_work / out_name
            writer = None
            target_schema = None
            total_rows = 0

            try:
                for remote_path, _ in batch:
                    local_file = api.hf_hub_download(
                        repo_id=repo_id,
                        repo_type="dataset",
                        filename=remote_path,
                        local_dir=str(stage_work / "dl"),
                    )
                    pf = pq.ParquetFile(local_file)
                    for rb in pf.iter_batches(batch_size=row_group_size):
                        norm_df = normalize_dataframe(rb.to_pandas(), is_code=is_code, is_sft=is_sft)
                        if len(norm_df) == 0:
                            continue
                        table = pa.Table.from_pandas(norm_df, preserve_index=False)
                        if writer is None:
                            target_schema = table.schema
                            writer = pq.ParquetWriter(
                                str(out_local),
                                target_schema,
                                compression=compression,
                                write_page_index=True,
                            )
                        else:
                            table = table.cast(target_schema, safe=False)
                        writer.write_table(table, row_group_size=row_group_size)
                        total_rows += len(norm_df)
                    Path(local_file).unlink(missing_ok=True)
            finally:
                if writer is not None:
                    writer.close()

            if total_rows == 0 or not out_local.exists():
                print(f"    Batch {b_num}/{len(batches)}: skipped (0 valid non-empty rows)")
                shutil.rmtree(stage_work / "dl", ignore_errors=True)
                continue

            remote_out = f"data/{stage}/{out_name}"
            ops = [CommitOperationAdd(path_in_repo=remote_out, path_or_fileobj=str(out_local))]
            for remote_path, _ in batch:
                ops.append(CommitOperationDelete(path_in_repo=remote_path))

            out_mb = out_local.stat().st_size / (1024 * 1024)
            api.create_commit(
                repo_id=repo_id,
                repo_type="dataset",
                operations=ops,
                commit_message=f"Compact {len(batch)} shards into {remote_out} ({total_rows} rows, {out_mb:.1f} MB)",
            )
            print(f"    Batch {b_num}/{len(batches)}: merged {len(batch)} files -> {remote_out} ({total_rows:,} rows, {out_mb:.1f} MB)")

            out_local.unlink(missing_ok=True)
            shutil.rmtree(stage_work / "dl", ignore_errors=True)
    finally:
        shutil.rmtree(stage_work, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description="Compact tiny HuggingFace Parquet shards into 150MB+ shards")
    parser.add_argument("--repos", type=str, default=",".join(DEFAULT_REPOS), help="Comma-separated HF dataset repos")
    parser.add_argument(
        "--stages",
        type=str,
        default="auto",
        help="Comma-separated stage/domain folders, or 'auto' to pick stage1..4 / DeepSFT domains per repo",
    )
    parser.add_argument("--target-mb", type=float, default=150.0, help="Target compacted shard size in MB")
    parser.add_argument("--max-files-per-batch", type=int, default=200, help="Max source shards to merge in one commit")
    parser.add_argument("--row-group-size", type=int, default=16_384, help="Parquet row group size for streaming efficiency")
    parser.add_argument("--compression", type=str, default="zstd", choices=["zstd", "snappy", "gzip"], help="Parquet compression codec")
    parser.add_argument("--work-dir", type=Path, default=Path("./tmp_compact"), help="Temporary local scratch directory")
    parser.add_argument("--dry-run", action="store_true", help="Print compaction plan without modifying HuggingFace")
    args = parser.parse_args()

    token = get_hf_token()
    if not token:
        raise RuntimeError("Could not resolve HF_TOKEN from environment or unified hf_utils resolver.")

    from huggingface_hub import HfApi
    api = HfApi(token=token)

    repos = [r.strip() for r in args.repos.split(",") if r.strip()]
    explicit_stages = None if args.stages.strip().lower() == "auto" else [s.strip() for s in args.stages.split(",") if s.strip()]

    for repo_id in repos:
        stages = get_stages_for_repo(repo_id, explicit_stages=explicit_stages)
        print(f"\n=== Inspecting {repo_id} (stages: {', '.join(stages)}) ===")
        tree = list(api.list_repo_tree(repo_id, repo_type="dataset", recursive=True))
        by_stage: dict[str, list[tuple[str, int]]] = {s: [] for s in stages}
        for item in tree:
            if hasattr(item, "size") and item.size is not None and item.path.endswith(".parquet"):
                parts = item.path.split("/")
                if len(parts) >= 3 and parts[1] in by_stage:
                    by_stage[parts[1]].append((item.path, item.size))

        for stage in stages:
            compact_stage(
                api=api,
                repo_id=repo_id,
                stage=stage,
                stage_files=by_stage[stage],
                target_mb=args.target_mb,
                max_files_per_batch=args.max_files_per_batch,
                work_dir=args.work_dir,
                dry_run=args.dry_run,
                row_group_size=args.row_group_size,
                compression=args.compression,
            )


if __name__ == "__main__":
    main()
