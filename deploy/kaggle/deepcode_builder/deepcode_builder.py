#!/usr/bin/env python3
"""
DeepCode Dataset Builder (Enriched Multi-Source Code & Logic Ingestion Engine).
Streams high-quality educational & production source code (smollm-corpus/starcoder,
the-stack-v2-train-smollm, Python-Code-Large, Evol-Instruct-Code, the-stack-dedup),
applies the Discrete Evidence Engine (DEE) for Code AST validation, syntax integrity,
balanced brackets, and comment density filtering, buffers into 100MB+ Parquet shards,
and commits them atomically to Hugging Face (AjitKumar-Bio/DeepCode).
"""

import os
import sys
import re
import csv
import json
import time
import shutil
import argparse
import subprocess
import urllib.request
from pathlib import Path
import pandas as pd


DEFAULT_ENRICHED_SOURCES = [
    ("codeparrot/codeparrot-clean", "default", "train"),
    ("nvidia/OpenCodeInstruct", "default", "train"),
    ("ise-uiuc/Magicoder-OSS-Instruct-75K", "default", "train"),
    ("ise-uiuc/Magicoder-Evol-Instruct-110K", "default", "train"),
    ("m-a-p/CodeFeedback-Filtered-Instruction", "default", "train"),
    ("ajibawa-2023/Python-Code-Large", "default", "train"),
    ("nickrosh/Evol-Instruct-Code-80k-v1", "default", "train"),
    ("bigcode/the-stack-dedup", "default", "train"),
]


def fetch_hf_token_from_website() -> str:
    """Fetches HF authentication token dynamically from env, Kaggle Secrets, or website vault."""
    env_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if env_token and env_token.strip().startswith("hf_"):
        return env_token.strip()

    sync_token = os.environ.get("BIOFLO_SYNC_TOKEN") or os.environ.get("CEREBRO_SYNC_TOKEN") or ""
    try:
        from kaggle_secrets import UserSecretsClient
        client = UserSecretsClient()
        for key in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
            try:
                val = client.get_secret(key)
                if val and val.strip().startswith("hf_"):
                    return val.strip()
            except Exception:
                pass
        if not sync_token:
            for key in ("BIOFLO_SYNC_TOKEN", "CEREBRO_SYNC_TOKEN"):
                try:
                    val = client.get_secret(key)
                    if val and val.strip():
                        sync_token = val.strip()
                        break
                except Exception:
                    pass
    except Exception:
        pass

    url = "https://bioflo.in/api/cerebro/sync.php?action=get_config&model=v5_small&device=backup_hf_token"
    headers = {"User-Agent": "DeepCode-Dataset-Builder/2.0"}
    if sync_token:
        headers["Authorization"] = f"Bearer {sync_token}"
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            tok = data.get("config", {}).get("dtype", "") or data.get("token") or data.get("value")
            if tok and tok.strip().startswith("hf_"):
                return tok.strip()
    except Exception as e:
        print(f"Warning: Website token fetch error: {e}")
    return ""


def run_dee_pipeline(dee_bin: Path, input_csv: Path, output_dir: Path, lsh_state_path: Path | None = None) -> dict:
    """Executes multi-threaded DEE pipeline on a chunk CSV with optional persistent LSH state."""
    cmd = [str(dee_bin), "pipeline", str(input_csv), "-o", str(output_dir)]
    if lsh_state_path is not None:
        cmd.extend(["--lsh-state", str(lsh_state_path)])
    start = time.time()
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 and lsh_state_path is not None and "--lsh-state" in (res.stderr or ""):
        cmd = [str(dee_bin), "pipeline", str(input_csv), "-o", str(output_dir)]
        res = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.time() - start
    if res.returncode != 0:
        print(f"DEE Pipeline error: {res.stderr}")
        raise RuntimeError(f"DEE execution failed: {res.stderr}")
    return {"elapsed": elapsed, "stdout": res.stdout}


def get_disk_status_gb(path: Path) -> tuple[float, float, float]:
    """Returns (total_gb, used_gb, free_gb) for the filesystem holding path."""
    stat = shutil.disk_usage(path)
    return stat.total / (1024 ** 3), stat.used / (1024 ** 3), stat.free / (1024 ** 3)


def has_substantive_code(text: str) -> bool:
    """Heuristic filter rejecting minified assets or non-code trivialities."""
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    if len(lines) < 5:
        return False
    if any(len(line) > 1500 for line in lines):
        return False
    code_keywords = ["def ", "class ", "import ", "fn ", "struct ", "impl ", "return", "for ", "while ", "let ", "const ", "var ", "function "]
    return any(kw in text for kw in code_keywords)


def extract_code_text(item: dict) -> str:
    """Extracts code or code-instruction text from heterogeneous HF schemas."""
    text = item.get("content", "") or item.get("text", "") or item.get("code", "")
    if text:
        return text
    if "problem" in item and "solution" in item:
        return f"# Problem:\n# {item['problem']}\n\n{item['solution']}"
    if "instruction" in item and "response" in item:
        return f"# Instruction:\n# {item['instruction']}\n\n{item['response']}"
    if "query" in item and "answer" in item:
        return f"# Query:\n# {item['query']}\n\n{item['answer']}"
    if "instruction" in item and "output" in item:
        return f"# Instruction:\n# {item['instruction']}\n\n{item['output']}"
    if "input" in item and "output" in item:
        return f"# Problem:\n# {item['input']}\n\n{item['output']}"
    return ""


def parse_sources(sources_arg: str, dataset_arg: str, subset_arg: str, split_arg: str) -> list[tuple[str, str, str]]:
    """Parses --sources into a list of (repo, config, split) tuples."""
    if dataset_arg and dataset_arg != "enriched":
        return [(dataset_arg, subset_arg, split_arg)]
    if not sources_arg or sources_arg.strip().lower() == "enriched":
        return list(DEFAULT_ENRICHED_SOURCES)
    parsed = []
    for entry in sources_arg.split(","):
        parts = [p.strip() for p in entry.strip().split("|")]
        if parts and parts[0]:
            repo = parts[0]
            cfg = parts[1] if len(parts) > 1 and parts[1] else "default"
            spl = parts[2] if len(parts) > 2 and parts[2] else "train"
            parsed.append((repo, cfg, spl))
    return parsed or list(DEFAULT_ENRICHED_SOURCES)


def main():
    parser = argparse.ArgumentParser(description="DeepCode Dataset Builder - Enriched Code & Logic Curation Engine")
    parser.add_argument("--dataset", type=str, default="enriched", help="Single source HF dataset override (default: 'enriched' multi-source)")
    parser.add_argument("--subset", type=str, default="default", help="Dataset subset or language config")
    parser.add_argument("--sources", type=str, default="enriched", help="Comma-separated repo|config|split list or 'enriched'")
    parser.add_argument("--languages", type=str, default="rust,typescript,go,cpp,c,java,javascript,python", help="Comma-separated code languages for the-stack")
    parser.add_argument("--data-dir", type=str, default="", help="Optional specific data_dir in dataset")
    parser.add_argument("--split", type=str, default="train", help="Dataset split")
    parser.add_argument("--max-documents", type=int, default=0, help="Maximum documents to ingest (0 = stream until disk threshold or end)")
    parser.add_argument("--skip-docs", type=int, default=0, help="Number of matching source documents to skip before ingesting")
    parser.add_argument("--start-chunk-index", type=int, default=-1, help="Starting shard index (-1 = auto-detect max existing shard + 1 on HF)")
    parser.add_argument("--chunk-size", type=int, default=10000, help="Chunk size for DEE batch processing")
    parser.add_argument("--target-shard-mb", type=float, default=120.0, help="Target uncompressed text buffer MB per stage before writing Parquet shard")
    parser.add_argument("--output-dir", type=Path, default=Path("/kaggle/working/deepcode" if Path("/kaggle/working").exists() else "deepcode_output"), help="Output directory")
    parser.add_argument("--hf-repo", type=str, default="", help="Destination Hugging Face repository (e.g. AjitKumar-Bio/DeepCode)")
    parser.add_argument("--upload-to-hf", action="store_true", default=True, help="Directly upload shards to Hugging Face")
    parser.add_argument("--delete-uploaded-local", action="store_true", default=True, help="Delete local Parquet after upload to preserve disk space")
    parser.add_argument("--disk-limit-gb", type=float, default=18.5, help="Maximum used disk space in GB before graceful halt (0 = disable)")
    parser.add_argument("--min-free-gb", type=float, default=1.5, help="Minimum free disk space in GB before graceful halt")
    parser.add_argument("--dee-binary", type=Path, default=Path("./dee"), help="Path to compiled DEE binary")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = args.output_dir / "temp_scratch"
    temp_dir.mkdir(parents=True, exist_ok=True)

    parquet_root = args.output_dir / "parquet_shards"
    stage_dirs = {
        "stage1_fundamental": parquet_root / "stage1_fundamental",
        "stage2_intermediate": parquet_root / "stage2_intermediate",
        "stage3_advanced": parquet_root / "stage3_advanced",
        "stage4_research": parquet_root / "stage4_research",
    }
    for sdir in stage_dirs.values():
        sdir.mkdir(parents=True, exist_ok=True)

    # 1. Resolve DEE binary
    dee_bin = args.dee_binary
    if not dee_bin.exists():
        for p in [Path("/kaggle/input/deepweb-builder-tool/dee"), Path("./dee"), Path("./tools/dee/target/release/dee"), Path("/kaggle/working/dee")]:
            if p.exists():
                dee_bin = p
                break
        else:
            print("DEE binary not found locally. Attempting build...")
            subprocess.run(["cargo", "build", "--release", "--manifest-path", "tools/dee/Cargo.toml"], check=True)
            dee_bin = Path("tools/dee/target/release/dee")

    os.chmod(dee_bin, 0o755)
    print(f"DEE Code AST Engine Binary: {dee_bin.resolve()}")

    # 2. Authenticate Hugging Face & Setup Target Repo
    hf_token = fetch_hf_token_from_website()
    hf_api = None
    hf_repo_id = args.hf_repo

    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
        try:
            from huggingface_hub import HfApi
            hf_api = HfApi(token=hf_token)
            user_info = hf_api.whoami()
            username = user_info.get("name", "AjitKumar-Bio")
            if not hf_repo_id:
                hf_repo_id = f"{username}/DeepCode"
            hf_api.create_repo(repo_id=hf_repo_id, repo_type="dataset", exist_ok=True, private=False)
            print(f"Connected to Hugging Face: {username} -> Repo: https://huggingface.co/datasets/{hf_repo_id}")
        except Exception as e:
            print(f"Warning: Hugging Face setup issue: {e}")
            hf_api = None

    shard_indices = {k: max(0, args.start_chunk_index) for k in stage_dirs}
    if args.start_chunk_index < 0 and hf_api and hf_repo_id:
        try:
            max_global = 0
            existing_files = hf_api.list_repo_files(repo_id=hf_repo_id, repo_type="dataset")
            for fn in existing_files:
                m = re.search(r"code_shard_(\d+)\.parquet$", fn)
                if m:
                    idx_val = int(m.group(1))
                    max_global = max(max_global, idx_val)
                    for st in stage_dirs:
                        if f"/{st}/" in fn:
                            shard_indices[st] = max(shard_indices[st], idx_val)
            for st in stage_dirs:
                if shard_indices[st] == 0:
                    shard_indices[st] = max_global
            print(f"Auto-resuming shard indices: {shard_indices}")
        except Exception as e:
            print(f"Warning: Could not auto-detect existing shards ({e}); starting at 00001")

    # 3. Stream from Hugging Face
    try:
        from datasets import load_dataset
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets", "pyarrow", "pandas", "huggingface_hub"], check=True)
        from datasets import load_dataset

    sources = parse_sources(args.sources, args.dataset, args.subset, args.split)
    print(f"Configured {len(sources)} code source streams: {sources}")

    def stream_code_items():
        if args.data_dir:
            repo, _, spl = sources[0]
            print(f"Connecting to {repo} (data_dir={args.data_dir}, split={spl}) in streaming mode...")
            ds = load_dataset(repo, data_dir=args.data_dir, split=spl, streaming=True, token=hf_token or None)
            for itm in ds:
                yield repo, itm
            return

        for repo, cfg, spl in sources:
            if "the-stack-dedup" in repo:
                langs = [l.strip() for l in args.languages.split(",") if l.strip()]
                for lang in langs:
                    lang_data_dir = f"data/{lang}"
                    print(f"Connecting to {repo} ({lang_data_dir}, split={spl}) in streaming mode...")
                    try:
                        ds = load_dataset(repo, data_dir=lang_data_dir, split=spl, streaming=True, token=hf_token or None)
                        for itm in ds:
                            itm.setdefault("lang", lang)
                            yield repo, itm
                    except Exception as e:
                        print(f"Warning: Failed streaming {repo} language {lang}: {e}")
            else:
                print(f"Connecting to {repo} (config={cfg}, split={spl}) in streaming mode...")
                try:
                    ds = load_dataset(
                        repo,
                        name=cfg if cfg not in ("default", "") else None,
                        split=spl,
                        streaming=True,
                        token=hf_token or None,
                    )
                    for itm in ds:
                        yield repo, itm
                except Exception as e:
                    print(f"Warning: Failed streaming {repo} ({cfg}): {e}")

    doc_count = 0
    skipped_count = 0
    current_chunk = []
    stage_buffers: dict[str, list[dict]] = {k: [] for k in stage_dirs}
    stage_buffer_bytes: dict[str, int] = {k: 0 for k in stage_dirs}
    target_bytes = int(args.target_shard_mb * 1024 * 1024)

    stage_doc_totals = {k: 0 for k in stage_dirs}
    total_clean_docs = 0
    uploaded_shards_count = 0
    dee_batch_idx = 0

    def _flush_stage_buffers(force: bool = False) -> int:
        nonlocal uploaded_shards_count
        commit_ops = []
        local_parquets = []
        flushed_docs = 0

        for stage_key, sdir in stage_dirs.items():
            buf = stage_buffers[stage_key]
            if not buf:
                continue
            if not force and stage_buffer_bytes[stage_key] < target_bytes:
                continue

            shard_indices[stage_key] += 1
            s_idx = shard_indices[stage_key]
            df = pd.DataFrame(buf)
            parquet_path = sdir / f"code_shard_{s_idx:05d}.parquet"
            df.to_parquet(parquet_path, compression="snappy", index=False)
            flushed_docs += len(df)
            local_parquets.append(parquet_path)

            if args.upload_to_hf and hf_api and hf_repo_id:
                from huggingface_hub import CommitOperationAdd
                repo_path = f"data/{stage_key}/code_shard_{s_idx:05d}.parquet"
                commit_ops.append(CommitOperationAdd(path_in_repo=repo_path, path_or_fileobj=str(parquet_path)))

            stage_buffers[stage_key].clear()
            stage_buffer_bytes[stage_key] = 0

        if commit_ops and hf_api and hf_repo_id:
            hf_api.create_commit(
                repo_id=hf_repo_id,
                repo_type="dataset",
                operations=commit_ops,
                commit_message=f"Upload buffered DeepCode shards ({len(commit_ops)} files, {flushed_docs} docs)",
            )
            uploaded_shards_count += len(commit_ops)
            if args.delete_uploaded_local:
                for p in local_parquets:
                    p.unlink(missing_ok=True)
        return flushed_docs

    def _process_chunk(chunk_rows: list[tuple[str, str, str, str]], idx: int) -> int:
        nonlocal total_clean_docs
        chunk_csv = temp_dir / f"code_chunk_{idx:05d}.csv"
        chunk_out_dir = temp_dir / f"out_chunk_{idx:05d}"
        chunk_out_dir.mkdir(parents=True, exist_ok=True)

        meta_map = {cid: (src, lang) for cid, _, src, lang in chunk_rows}
        with open(chunk_csv, "w", newline="", encoding="utf-8") as f:
            wtr = csv.writer(f)
            wtr.writerow(["id", "text"])
            for cid, ctext, _, _ in chunk_rows:
                wtr.writerow([cid, ctext])

        lsh_state_file = args.output_dir / "lsh_state.json"
        run_dee_pipeline(dee_bin, chunk_csv, chunk_out_dir, lsh_state_file)

        chunk_clean = 0
        for stage_key in stage_dirs:
            stage_csv = chunk_out_dir / f"{stage_key}.csv"
            if stage_csv.exists() and stage_csv.stat().st_size > 0:
                try:
                    df = pd.read_csv(stage_csv, header=None, names=["id", "text"], on_bad_lines="skip")
                    if not df.empty:
                        stage_kept = 0
                        for row_id, row_text in zip(df["id"].astype(str), df["text"].astype(str)):
                            if row_id == "id" and row_text == "text":
                                continue
                            src, lang = meta_map.get(row_id, ("unknown", "unknown"))
                            stage_buffers[stage_key].append({
                                "id": row_id,
                                "text": row_text,
                                "source": src,
                                "language": lang,
                                "word_count": len(row_text.split()),
                            })
                            stage_buffer_bytes[stage_key] += len(row_text.encode("utf-8", errors="ignore"))
                            stage_kept += 1
                        stage_doc_totals[stage_key] += stage_kept
                        total_clean_docs += stage_kept
                        chunk_clean += stage_kept
                except Exception as e:
                    print(f"Warning processing {stage_csv.name}: {e}")

        shutil.rmtree(chunk_out_dir, ignore_errors=True)
        chunk_csv.unlink(missing_ok=True)
        _flush_stage_buffers(force=False)
        return chunk_clean

    target_desc = f"{args.max_documents} docs" if args.max_documents > 0 else "Continuous until disk limit"
    print(f"Beginning Enriched DeepCode Ingestion: Target={target_desc}, Skip={args.skip_docs:,d}, TargetShard={args.target_shard_mb:.0f}MB, ChunkSize={args.chunk_size}...")
    start_all = time.time()

    for src_repo, item in stream_code_items():
        text = extract_code_text(item)
        if text and len(text.split()) >= 15 and has_substantive_code(text):
            if skipped_count < args.skip_docs:
                skipped_count += 1
                continue
            cid = str(item.get("id", f"code_{doc_count}"))
            lang = str(item.get("lang") or item.get("language") or "unknown")
            current_chunk.append((cid, text, src_repo, lang))
            doc_count += 1

            if len(current_chunk) >= args.chunk_size:
                dee_batch_idx += 1
                _process_chunk(current_chunk, dee_batch_idx)
                current_chunk.clear()

                total_gb, used_gb, free_gb = get_disk_status_gb(args.output_dir)
                elapsed = time.time() - start_all
                buf_mb = sum(stage_buffer_bytes.values()) / (1024 * 1024)
                upload_status = f" | HF Uploads: {uploaded_shards_count} shards" if hf_api else ""
                print(f"DeepCode Batch {dee_batch_idx:04d} Done | Docs: {doc_count:,d} | Clean: {total_clean_docs:,d} | Buf: {buf_mb:.1f}MB | Speed: {doc_count / max(elapsed, 0.001):.1f} d/s{upload_status} | Disk: {used_gb:.2f}GB used, {free_gb:.2f}GB free")

                if free_gb <= args.min_free_gb or (args.disk_limit_gb > 0 and used_gb >= args.disk_limit_gb):
                    print(f"\n[ALERT] Disk space safety limit reached! (Used: {used_gb:.2f}GB, Free: {free_gb:.2f}GB). Flushing buffers & halting...")
                    break

        if args.max_documents > 0 and doc_count >= args.max_documents:
            print(f"\nTarget document limit ({args.max_documents:,d}) reached.")
            break

    if current_chunk:
        dee_batch_idx += 1
        _process_chunk(current_chunk, dee_batch_idx)

    _flush_stage_buffers(force=True)
    shutil.rmtree(temp_dir, ignore_errors=True)

    total_time = time.time() - start_all
    print("\n" + "=" * 80)
    print("DEEPCODE ENRICHED PARQUET STREAMING COMPLETE")
    print(f"Total Evaluated Code Documents:  {doc_count:,d}")
    print(f"Total Clean Kept:                {total_clean_docs:,d} ({total_clean_docs/max(doc_count,1)*100:.1f}%)")
    print(f"Total Execution Time:            {total_time:.2f} seconds ({doc_count / max(total_time, 0.001):.1f} docs/sec)")
    if hf_api and hf_repo_id:
        print(f"Live Hugging Face Dataset:       https://huggingface.co/datasets/{hf_repo_id}")
        print(f"Total Uploaded Shards:           {uploaded_shards_count} parquet shards")
    print("=" * 80)


if __name__ == "__main__":
    main()
