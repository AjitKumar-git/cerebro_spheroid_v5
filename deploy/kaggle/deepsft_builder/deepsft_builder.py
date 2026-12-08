#!/usr/bin/env python3
"""
DeepSFT Dataset Builder (Modern Architecture SFT Cleaning & Curation Engine).
Streams public instruction, reasoning, coding, math, and multi-turn chat datasets,
cleans and normalizes them for CerebroSpheroid V5's modern 3-tier cognitive protocol:
  - Canonical ChatML (`<|im_start|>role\\n...<|im_end|>`) + structured `messages`
  - Unified `<think>...</think>` deliberation tags (normalizing <thought>, <|begin_of_thought|>, etc.)
  - Strict third-party identity & policy-leak sanitization (OpenAI/Claude/DeepSeek/Qwen/Google)
  - Repetition/loop filtering, turn-alternation repair, and rolling-hash deduplication
  - Domain-partitioned Snappy Parquet shards committed atomically to `AjitKumar-Bio/DeepSFT`
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd


# Verified public SFT sources: (hf_repo, config, split, domain)
DEFAULT_SFT_SOURCES = [
    ("bespokelabs/Bespoke-Stratos-17k", "default", "train", "reasoning"),
    ("open-thoughts/OpenThoughts-114k", "default", "train", "reasoning"),
    ("ise-uiuc/Magicoder-OSS-Instruct-75K", "default", "train", "coding"),
    ("ise-uiuc/Magicoder-Evol-Instruct-110K", "default", "train", "coding"),
    ("m-a-p/CodeFeedback-Filtered-Instruction", "default", "train", "coding"),
    ("nickrosh/Evol-Instruct-Code-80k-v1", "default", "train", "coding"),
    ("AI-MO/NuminaMath-CoT", "default", "train", "math"),
    ("meta-math/MetaMathQA", "default", "train", "math"),
    ("TIGER-Lab/MathInstruct", "default", "train", "math"),
    ("allenai/tulu-3-sft-mixture", "default", "train", "general_chat"),
    ("HuggingFaceH4/ultrachat_200k", "default", "train_sft", "general_chat"),
    ("teknium/OpenHermes-2.5", "default", "train", "general_chat"),
]


# ---------------------------------------------------------------------------
# Third-Party Identity & Policy Leak Sanitizer (aligned with src/identity_sanitizer.py)
# ---------------------------------------------------------------------------
FORBIDDEN_SELF_IDENTITY_REGEXES = [
    re.compile(r"\b(?:i\s*am|i'm|as)\s+(?:chatgpt|gpt-?3\.?5|gpt-?4o?|gpt-?5|qwen|deepseek|bard|gemini|llama|baichuan|chatglm|glm-4|kimi|moonshot|ernie\s*bot)\b", re.IGNORECASE),
    re.compile(r"\b(?:trained|created|developed|built|engineered)\s+by\s+(?:openai|anthropic|google|deepmind|meta|deepseek|alibaba|baidu|zhipu|moonshot|baichuan)\b", re.IGNORECASE),
    re.compile(r"\b(?:an?\s+)?(?:ai|assistant|language\s+model|large\s+language\s+model)\s+(?:trained|created|developed|built|engineered)\s+by\s+(?:openai|anthropic|google|deepmind|meta|deepseek|alibaba|baidu|zhipu|moonshot|baichuan)\b", re.IGNORECASE),
    re.compile(r"\bmy\s+(?:creators?|developers?|engineers?|team)\s+at\s+(?:openai|anthropic|google|deepmind|meta|deepseek|alibaba|baidu)\b", re.IGNORECASE),
    re.compile(r"\b(?:openai|anthropic|deepseek|alibaba|google)\s+trained\s+me\b", re.IGNORECASE),
    re.compile(r"我是(?:由)?(?:深度求索|阿里|阿里巴巴|通义千问|百川|智谱|chatglm|kimi|月之暗面|百度|文心一言)", re.IGNORECASE),
    re.compile(r"\b(?:i\s*am|i'm|as)\s+claude\b(?!\s+(?:debussy|shannon|monet|levi-strauss|perrault))", re.IGNORECASE),
]

FORBIDDEN_POLICY_BOILERPLATE = [
    re.compile(r"\baccording\s+to\s+openai(?:'s)?\s+(?:content\s+)?(?:policy|policies|guidelines)\b", re.IGNORECASE),
    re.compile(r"\bviolates?\s+openai(?:'s)?\s+(?:content\s+)?(?:policy|policies|safety\s+guidelines)\b", re.IGNORECASE),
    re.compile(r"\banthropic(?:'s)?\s+(?:acceptable\s+use\s+policy|safety\s+guidelines)\b", re.IGNORECASE),
    re.compile(r"\bmy\s+knowledge\s+cutoff\s+is\s+(?:september|october|november|december|january)\s+202[1-4]\b", re.IGNORECASE),
]

STRIPPABLE_PREAMBLE_PATTERNS = [
    re.compile(r"^(?:hello!?\s*)?(?:as\s+(?:an?\s+)?(?:ai|artificial\s+intelligence)\s+(?:language\s+model\s+)?(?:trained|developed|created)\s+by\s+(?:openai|anthropic|google|deepseek|alibaba)[^.,\n]{0,200}[.,\n]\s*)", re.IGNORECASE),
    re.compile(r"^(?:hello!?\s*)?(?:(?:i\s*am|i'm)\s+(?:an?\s+)?(?:ai|assistant|language\s+model)\s+(?:trained|developed|created)\s+by\s+(?:openai|anthropic|google|deepseek|alibaba)[^.,\n]{0,200}[.,\n]\s*)", re.IGNORECASE),
    re.compile(r"^(?:as\s+(?:chatgpt|claude|qwen|deepseek)[^.,\n]{0,200}[.,\n]\s*)", re.IGNORECASE),
]


def sanitize_text(text: str) -> tuple[bool, str]:
    """Strips benign preambles; returns (is_clean, cleaned_text)."""
    cleaned = text.strip()
    for pat in STRIPPABLE_PREAMBLE_PATTERNS:
        cleaned = pat.sub("", cleaned).strip()
    for pat in FORBIDDEN_SELF_IDENTITY_REGEXES + FORBIDDEN_POLICY_BOILERPLATE:
        if pat.search(cleaned):
            return False, ""
    return True, cleaned


def normalize_thinking_tags(text: str) -> tuple[bool, str]:
    """Normalizes heterogeneous reasoning tags into canonical <think>...</think>."""
    out = text
    out = out.replace("<|begin_of_thought|>", "<think>\n").replace("<|end_of_thought|>", "\n</think>\n")
    out = out.replace("<|begin_of_solution|>", "").replace("<|end_of_solution|>", "")
    out = re.sub(r"<(thought|reasoning)>", "<think>", out, flags=re.IGNORECASE)
    out = re.sub(r"</(thought|reasoning)>", "</think>", out, flags=re.IGNORECASE)

    open_cnt = out.count("<think>")
    close_cnt = out.count("</think>")
    if open_cnt != close_cnt:
        return False, ""
    if open_cnt > 1:
        return False, ""
    if open_cnt == 1 and out.index("<think>") > out.index("</think>"):
        return False, ""
    return True, out.strip()


def has_excessive_repetition(text: str, n: int = 5, max_dup_ratio: float = 0.40) -> bool:
    """Rejects degenerate looping text based on n-gram uniqueness."""
    words = text.split()
    if len(words) < 40:
        return False
    ngrams = [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
    if not ngrams:
        return False
    unique_ratio = len(set(ngrams)) / len(ngrams)
    return (1.0 - unique_ratio) > max_dup_ratio


def extract_messages(item: dict) -> list[dict]:
    """Normalizes heterogeneous HF SFT schemas into [{"role": ..., "content": ...}]."""
    raw_msgs = item.get("messages") or item.get("conversations")
    norm: list[dict] = []

    if isinstance(raw_msgs, list) and raw_msgs:
        for turn in raw_msgs:
            if not isinstance(turn, dict):
                continue
            role = str(turn.get("role") or turn.get("from") or "").strip().lower()
            content = str(turn.get("content") or turn.get("value") or "").strip()
            if not content:
                continue
            if role in ("system", "developer"):
                role = "system"
            elif role in ("user", "human", "prompter"):
                role = "user"
            elif role in ("assistant", "gpt", "model", "bot"):
                role = "assistant"
            else:
                continue
            norm.append({"role": role, "content": content})
    else:
        user_txt = (
            item.get("problem")
            or item.get("instruction")
            or item.get("query")
            or item.get("prompt")
            or ""
        )
        inp = str(item.get("input") or "").strip()
        if inp and user_txt:
            user_txt = f"{user_txt}\n\n{inp}"

        asst_txt = (
            item.get("generated_solution")
            or item.get("solution")
            or item.get("response")
            or item.get("output")
            or item.get("answer")
            or item.get("completion")
            or ""
        )
        if str(user_txt).strip() and str(asst_txt).strip():
            norm = [
                {"role": "user", "content": str(user_txt).strip()},
                {"role": "assistant", "content": str(asst_txt).strip()},
            ]

    if not norm:
        return []

    # Merge consecutive same-role turns and ensure valid user->assistant ending
    merged: list[dict] = []
    for m in norm:
        if merged and merged[-1]["role"] == m["role"]:
            merged[-1]["content"] = f"{merged[-1]['content']}\n\n{m['content']}"
        else:
            merged.append(m)

    while merged and merged[0]["role"] == "assistant":
        merged.pop(0)
    while merged and merged[-1]["role"] != "assistant":
        merged.pop()

    has_user = any(m["role"] == "user" for m in merged)
    has_asst = any(m["role"] == "assistant" for m in merged)
    if not (has_user and has_asst):
        return []
    return merged


def clean_and_format_sample(item: dict, source: str, domain: str) -> dict | None:
    """Cleans, sanitizes, and formats one SFT sample for modern ChatML + <think> training."""
    msgs = extract_messages(item)
    if not msgs:
        return None

    cleaned_msgs: list[dict] = []
    has_thinking = False
    total_words = 0

    for m in msgs:
        role = m["role"]
        content = m["content"].replace("\x00", "").strip()
        if len(content) < 2:
            return None

        is_clean, content = sanitize_text(content)
        if not is_clean or not content:
            return None

        if role == "assistant":
            if len(content.split()) < 4:
                return None
            ok_tags, content = normalize_thinking_tags(content)
            if not ok_tags or not content:
                return None
            if has_excessive_repetition(content):
                return None
            if "<think>" in content:
                has_thinking = True

        total_words += len(content.split())
        cleaned_msgs.append({"role": role, "content": content})

    if total_words < 12 or total_words > 24000:
        return None

    chatml_parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in cleaned_msgs]
    chatml_text = "".join(chatml_parts)

    first_user = next((m["content"] for m in cleaned_msgs if m["role"] == "user"), "")
    first_asst = next((m["content"] for m in cleaned_msgs if m["role"] == "assistant"), "")
    dedup_sig = hashlib.sha256(f"{first_user[:300]}||{first_asst[:300]}".encode("utf-8", errors="ignore")).hexdigest()[:24]

    return {
        "id": f"sft_{domain}_{dedup_sig}",
        "messages": cleaned_msgs,
        "text": chatml_text,
        "source": source,
        "domain": domain,
        "has_thinking": has_thinking,
        "num_turns": len(cleaned_msgs),
        "word_count": total_words,
        "_sig": dedup_sig,
    }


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
    headers = {"User-Agent": "DeepSFT-Dataset-Builder/1.0"}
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


def get_disk_status_gb(path: Path) -> tuple[float, float, float]:
    stat = shutil.disk_usage(path)
    return stat.total / (1024 ** 3), stat.used / (1024 ** 3), stat.free / (1024 ** 3)


def main():
    parser = argparse.ArgumentParser(description="DeepSFT Dataset Builder - Modern Architecture SFT Curation")
    parser.add_argument("--max-documents", type=int, default=0, help="Max clean SFT examples (0 = continuous)")
    parser.add_argument("--max-per-source", type=int, default=120000, help="Cap per source to keep domain balance")
    parser.add_argument("--target-shard-mb", type=float, default=100.0, help="Target uncompressed MB per domain shard")
    parser.add_argument("--output-dir", type=Path, default=Path("/kaggle/working/deepsft" if Path("/kaggle/working").exists() else "deepsft_output"))
    parser.add_argument("--hf-repo", type=str, default="AjitKumar-Bio/DeepSFT")
    parser.add_argument("--upload-to-hf", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--delete-uploaded-local", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--disk-limit-gb", type=float, default=18.5)
    parser.add_argument("--min-free-gb", type=float, default=1.5)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    parquet_root = args.output_dir / "parquet_shards"
    domains = ["reasoning", "coding", "math", "general_chat"]
    domain_dirs = {d: parquet_root / d for d in domains}
    for ddir in domain_dirs.values():
        ddir.mkdir(parents=True, exist_ok=True)

    hf_token = fetch_hf_token_from_website() if args.upload_to_hf else ""
    hf_api = None
    if args.upload_to_hf and hf_token:
        os.environ["HF_TOKEN"] = hf_token
        try:
            from huggingface_hub import HfApi
            hf_api = HfApi(token=hf_token)
            hf_api.create_repo(repo_id=args.hf_repo, repo_type="dataset", exist_ok=True, private=False)
            print(f"Connected to Hugging Face -> https://huggingface.co/datasets/{args.hf_repo}")
        except Exception as e:
            print(f"Warning: HF setup failed: {e}")
            hf_api = None

    shard_indices = {d: 0 for d in domains}
    if hf_api:
        try:
            for fn in hf_api.list_repo_files(repo_id=args.hf_repo, repo_type="dataset"):
                m = re.search(r"sft_shard_(\d+)\.parquet$", fn)
                if m:
                    idx_val = int(m.group(1))
                    for d in domains:
                        if f"/{d}/" in fn:
                            shard_indices[d] = max(shard_indices[d], idx_val)
            print(f"Auto-resuming DeepSFT shard indices: {shard_indices}")
        except Exception:
            pass

    try:
        from datasets import load_dataset
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets", "pyarrow", "pandas", "huggingface_hub"], check=True)
        from datasets import load_dataset

    buffers: dict[str, list[dict]] = {d: [] for d in domains}
    buffer_bytes: dict[str, int] = {d: 0 for d in domains}
    target_bytes = int(args.target_shard_mb * 1024 * 1024)
    seen_sigs: set[str] = set()

    total_seen = 0
    total_clean = 0
    uploaded_shards = 0
    start_all = time.time()

    def _flush(force: bool = False):
        nonlocal uploaded_shards
        ops = []
        local_files = []
        flushed_docs = 0
        for d, ddir in domain_dirs.items():
            buf = buffers[d]
            if not buf or (not force and buffer_bytes[d] < target_bytes):
                continue
            shard_indices[d] += 1
            s_idx = shard_indices[d]
            df = pd.DataFrame(buf)
            p_path = ddir / f"sft_shard_{s_idx:05d}.parquet"
            df.to_parquet(p_path, compression="snappy", index=False)
            flushed_docs += len(df)
            local_files.append(p_path)
            if args.upload_to_hf and hf_api:
                from huggingface_hub import CommitOperationAdd
                ops.append(CommitOperationAdd(path_in_repo=f"data/{d}/sft_shard_{s_idx:05d}.parquet", path_or_fileobj=str(p_path)))
            buffers[d].clear()
            buffer_bytes[d] = 0

        if ops and hf_api:
            hf_api.create_commit(
                repo_id=args.hf_repo,
                repo_type="dataset",
                operations=ops,
                commit_message=f"Upload DeepSFT shards ({len(ops)} files, {flushed_docs} examples)",
            )
            uploaded_shards += len(ops)
            if args.delete_uploaded_local:
                for p in local_files:
                    p.unlink(missing_ok=True)

    for repo, cfg, spl, domain in DEFAULT_SFT_SOURCES:
        print(f"Streaming {repo} ({cfg}/{spl}) -> domain={domain}...")
        try:
            kw = {"split": spl, "streaming": True}
            if hf_token:
                kw["token"] = hf_token
            if cfg not in ("default", ""):
                kw["name"] = cfg
            ds = load_dataset(repo, **kw)
        except Exception as e:
            print(f"Warning: Failed opening {repo} ({cfg}): {e}")
            continue

        src_clean = 0
        for item in ds:
            total_seen += 1
            cleaned = clean_and_format_sample(item, repo, domain)
            if cleaned is None:
                continue
            sig = cleaned.pop("_sig")
            if sig in seen_sigs:
                continue
            if len(seen_sigs) > 2_000_000:
                seen_sigs.clear()
            seen_sigs.add(sig)

            buffers[domain].append(cleaned)
            buffer_bytes[domain] += len(cleaned["text"].encode("utf-8", errors="ignore"))
            total_clean += 1
            src_clean += 1

            if total_clean % 5000 == 0:
                _flush(force=False)
                _, used_gb, free_gb = get_disk_status_gb(args.output_dir)
                elapsed = time.time() - start_all
                print(f"DeepSFT Progress | Clean: {total_clean:,d}/{total_seen:,d} ({total_clean/max(total_seen,1)*100:.1f}%) | HF Shards: {uploaded_shards} | Speed: {total_clean/max(elapsed,0.01):.1f} ex/s | Disk free: {free_gb:.2f}GB")
                if free_gb <= args.min_free_gb or (args.disk_limit_gb > 0 and used_gb >= args.disk_limit_gb):
                    _flush(force=True)
                    print("Disk limit reached; exiting cleanly.")
                    return

            if args.max_per_source > 0 and src_clean >= args.max_per_source:
                break
            if args.max_documents > 0 and total_clean >= args.max_documents:
                break

        _flush(force=False)
        print(f"Finished {repo}: kept {src_clean:,d} clean examples.")
        if args.max_documents > 0 and total_clean >= args.max_documents:
            break

    _flush(force=True)
    print(f"DeepSFT Build Complete: {total_clean:,d} clean examples from {total_seen:,d} evaluated | Uploaded {uploaded_shards} shards.")


if __name__ == "__main__":
    main()
