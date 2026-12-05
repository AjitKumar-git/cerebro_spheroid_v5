#!/usr/bin/env python3
"""
Atomic Parquet Shard Compaction Script for Hugging Face Pretraining Datasets.

Merges thousands of tiny Parquet shards in AjitKumar-Bio/{DeepWeb,DeepMath,DeepCode,DeepSynth}
into ~150 MB shards per curriculum stage while normalizing the schema
(['id', 'text', 'source', 'word_count'] + 'language' for DeepCode) and committing
additions + deletions atomically via HfApi.create_commit.
"""

import argparse
import re
import shutil
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.hf_utils import fetch_hf_token_from_website  # noqa: E402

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


def normalize_dataframe(df: pd.DataFrame, is_code: bool) -> pd.DataFrame:
    """Normalizes shard columns to a unified schema across legacy and enriched shards."""
    if "id" not in df.columns:
        df["id"] = [f"row_{i}" for i in range(len(df))]
    if "text" not in df.columns:
        df["text"] = ""
    df["id"] = df["id"].astype(str)
    df["text"] = df["text"].astype(str)

    if "source" not in df.columns:
        df["source"] = "legacy"
    else:
        df["source"] = df["source"].fillna("legacy").astype(str)

    if "word_count" not in df.columns:
        df["word_count"] = df["text"].str.split().str.len().astype("int64")
    else:
        df["word_count"] = pd.to_numeric(df["word_count"], errors="coerce").fillna(0).astype("int64")

    cols = ["id", "text", "source", "word_count"]
    if is_code:
        if "language" not in df.columns:
            df["language"] = "unknown"
        else:
            df["language"] = df["language"].fillna("unknown").astype(str)
        cols = ["id", "text", "source", "language", "word_count"]

    return df[cols]


def plan_batches(
    files: list[tuple[str, int]],
    target_bytes: int,
    max_files_per_batch: int,
) -> list[list[tuple[str, int]]]:
    """Groups small parquet files into batches up to target_bytes."""
    threshold = int(target_bytes * 0.80)
    small_files = [(p, sz) for p, sz in sorted(files) if sz < threshold]
    batches: list[list[tuple[str, int]]] = []
    cur_batch: list[tuple[str, int]] = []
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


def next_compact_index(all_paths: list[str]) -> int:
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
    stage_files: list[tuple[str, int]],
    target_mb: float,
    max_files_per_batch: int,
    work_dir: Path,
    dry_run: bool,
) -> None:
    """Compacts small shards for a single repository stage."""
    target_bytes = int(target_mb * 1024 * 1024)
    batches = plan_batches(stage_files, target_bytes, max_files_per_batch)
    total_mb = sum(sz for _, sz in stage_files) / (1024 * 1024)

    print(f"  [{stage}] {len(stage_files)} files ({total_mb:.1f} MB) -> {len(batches)} compaction batches planned")
    if dry_run or not batches:
        return

    from huggingface_hub import CommitOperationAdd, CommitOperationDelete

    is_code = repo_id.lower().endswith("deepcode")
    compact_idx = next_compact_index([p for p, _ in stage_files])
    stage_work = work_dir / repo_id.replace("/", "_") / stage
    stage_work.mkdir(parents=True, exist_ok=True)

    try:
        for b_num, batch in enumerate(batches, start=1):
            dfs = []
            for remote_path, _ in batch:
                local_file = api.hf_hub_download(
                    repo_id=repo_id,
                    repo_type="dataset",
                    filename=remote_path,
                    local_dir=str(stage_work / "dl"),
                )
                tbl = pq.read_table(local_file)
                dfs.append(normalize_dataframe(tbl.to_pandas(), is_code=is_code))

            merged_df = pd.concat(dfs, ignore_index=True)
            out_name = f"compact_{compact_idx:05d}.parquet"
            compact_idx += 1
            out_local = stage_work / out_name
            merged_df.to_parquet(out_local, compression="snappy", index=False)

            remote_out = f"data/{stage}/{out_name}"
            ops = [CommitOperationAdd(path_in_repo=remote_out, path_or_fileobj=str(out_local))]
            for remote_path, _ in batch:
                ops.append(CommitOperationDelete(path_in_repo=remote_path))

            out_mb = out_local.stat().st_size / (1024 * 1024)
            api.create_commit(
                repo_id=repo_id,
                repo_type="dataset",
                operations=ops,
                commit_message=f"Compact {len(batch)} shards into {remote_out} ({len(merged_df)} rows, {out_mb:.1f} MB)",
            )
            print(f"    Batch {b_num}/{len(batches)}: merged {len(batch)} files -> {remote_out} ({len(merged_df):,} rows, {out_mb:.1f} MB)")

            out_local.unlink(missing_ok=True)
            shutil.rmtree(stage_work / "dl", ignore_errors=True)
    finally:
        shutil.rmtree(stage_work, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description="Compact tiny HuggingFace Parquet shards into 150MB+ shards")
    parser.add_argument("--repos", type=str, default=",".join(DEFAULT_REPOS), help="Comma-separated HF dataset repos")
    parser.add_argument("--stages", type=str, default=",".join(DEFAULT_STAGES), help="Comma-separated stage folders")
    parser.add_argument("--target-mb", type=float, default=150.0, help="Target compacted shard size in MB")
    parser.add_argument("--max-files-per-batch", type=int, default=200, help="Max source shards to merge in one commit")
    parser.add_argument("--work-dir", type=Path, default=Path("./tmp_compact"), help="Temporary local scratch directory")
    parser.add_argument("--dry-run", action="store_true", help="Print compaction plan without modifying HuggingFace")
    args = parser.parse_args()

    token = fetch_hf_token_from_website()
    if not token:
        raise RuntimeError("Could not resolve HF_TOKEN from environment or website vault.")

    from huggingface_hub import HfApi
    api = HfApi(token=token)

    repos = [r.strip() for r in args.repos.split(",") if r.strip()]
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]

    for repo_id in repos:
        print(f"\n=== Inspecting {repo_id} ===")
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
            )


if __name__ == "__main__":
    main()
