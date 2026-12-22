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
import ast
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
    ("openbmb/UltraData-Stack-v3-L2", "default", "python"),
    ("openbmb/UltraData-Stack-v3-L2", "default", "rust"),
    ("openbmb/UltraData-Stack-v3-L2", "default", "cpp"),
    ("openbmb/UltraData-Stack-v3-L2", "default", "javascript"),
    ("openbmb/UltraData-Stack-v3-L2", "default", "go"),
    ("openbmb/UltraData-Stack-v3-L2", "default", "java"),
    ("rombodawg/code_bagel", "default", "train"),
    ("codeparrot/codeparrot-clean", "default", "train"),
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


def run_dee_pipeline(
    dee_bin: Path,
    input_csv: Path,
    output_dir: Path,
    lsh_state_path: Path | None = None,
    ai_detector_model: Path | None = None,
    max_ai_prob: float = 0.70,
    purge_ai_generated: bool = False,
) -> dict:
    """Executes multi-threaded DEE pipeline on a chunk CSV with optional persistent LSH state and v5_micro AI-origin filtering."""
    cmd = [str(dee_bin), "pipeline", str(input_csv), "-o", str(output_dir)]
    if lsh_state_path is not None:
        cmd.extend(["--lsh-state", str(lsh_state_path)])
    if purge_ai_generated or ai_detector_model is not None:
        cmd.append("--purge-ai-generated")
        cmd.extend(["--max-ai-prob", f"{float(max_ai_prob):.4f}"])
        if ai_detector_model is not None:
            cmd.extend(["--ai-model", str(ai_detector_model)])
    start = time.time()
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 and any(flag in (res.stderr or "") for flag in ("--lsh-state", "--ai-model", "--purge-ai-generated", "--max-ai-prob")):
        fallback_cmd = [str(dee_bin), "pipeline", str(input_csv), "-o", str(output_dir)]
        if lsh_state_path is not None and "--lsh-state" not in (res.stderr or ""):
            fallback_cmd.extend(["--lsh-state", str(lsh_state_path)])
        res = subprocess.run(fallback_cmd, capture_output=True, text=True)
    elapsed = time.time() - start
    if res.returncode != 0:
        print(f"DEE Pipeline error: {res.stderr}")
        raise RuntimeError(f"DEE execution failed: {res.stderr}")
    return {"elapsed": elapsed, "stdout": res.stdout}


def get_disk_status_gb(path: Path) -> tuple[float, float, float]:
    """Returns (total_gb, used_gb, free_gb) for the filesystem holding path."""
    stat = shutil.disk_usage(path)
    return stat.total / (1024 ** 3), stat.used / (1024 ** 3), stat.free / (1024 ** 3)


_FENCED_BLOCK_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\n(.*?)```", re.DOTALL)
_NON_CODE_FENCE_LANGS = {"text", "txt", "plaintext", "markdown", "md", "diff", "log", "console", "output", "csv"}


def normalize_language_tag(hint: str) -> str:
    """Normalizes a language hint or fence tag into a canonical DeepCode language."""
    h = (hint or "").strip().lower()
    mapping = {
        "py": "python",
        "python": "python",
        "python3": "python",
        "rs": "rust",
        "rust": "rust",
        "ts": "typescript",
        "tsx": "typescript",
        "typescript": "typescript",
        "js": "javascript",
        "jsx": "javascript",
        "javascript": "javascript",
        "node": "javascript",
        "go": "go",
        "golang": "go",
        "cpp": "cpp",
        "c++": "cpp",
        "cxx": "cpp",
        "cc": "cpp",
        "hpp": "cpp",
        "c": "c",
        "h": "c",
        "c_cpp": "cpp",
        "java": "java",
    }
    return mapping.get(h, "")


def detect_code_language(text: str, hint: str = "") -> str:
    """Detects the canonical DeepCode language from an explicit hint, fence tag, or source tokens."""
    norm_hint = normalize_language_tag(hint)
    if norm_hint:
        return norm_hint

    fenced = _FENCED_BLOCK_RE.findall(text)
    for tag, _ in fenced:
        norm_tag = normalize_language_tag(tag)
        if norm_tag:
            return norm_tag

    has_c_include = False
    has_cpp_marker = False
    has_ts_marker = False
    has_js_marker = False

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("//") or line.startswith("/*") or line.startswith("*"):
            continue
        if line.startswith("#") and not line.startswith(("#include", "#define", "#[", "#![")):
            continue

        if (line.startswith("package ") and not line.endswith(";")) or line.startswith("func ") or " := " in line:
            return "go"
        if (
            line.startswith(("public class ", "private class ", "import java."))
            or "System.out." in line
            or "public static void main(" in line
        ):
            return "java"
        if line.startswith(("fn ", "pub fn ", "pub async fn ", "use std::", "use crate::", "impl ", "impl<", "#[derive(", "let mut ")):
            return "rust"
        if (
            line.startswith(("def ", "async def ", "elif "))
            or (line.startswith("from ") and " import " in line)
            or (line.startswith("class ") and line.endswith(":"))
        ):
            return "python"
        if line.startswith("#include "):
            has_c_include = True
            if any(hdr in line for hdr in ("<iostream>", "<vector>", "<string>", "<algorithm>", "<map>", "<memory>")):
                has_cpp_marker = True
        if line.startswith(("template<", "template <", "namespace ", "using namespace ")) or "std::" in line or "cout <<" in line:
            has_cpp_marker = True
        if (
            line.startswith(("interface ", "export interface ", "type ", "export type "))
            or ": string" in line
            or ": number" in line
            or ": boolean" in line
        ):
            has_ts_marker = True
        if (
            line.startswith(("function ", "export function ", "const ", "let ", "var "))
            or "console.log(" in line
            or "module.exports" in line
        ):
            has_js_marker = True

    if has_cpp_marker:
        return "cpp"
    if has_c_include:
        return "c"
    if has_ts_marker:
        return "typescript"
    if has_js_marker:
        return "javascript"
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("import ") and not line.endswith(";") and "{" not in line:
            return "python"
        if line.startswith("struct "):
            return "rust"
    return "unknown"


def _is_rust_lifetime(code: str, idx: int, is_rust: bool) -> bool:
    n = len(code)
    if idx + 1 >= n:
        return False
    nxt = code[idx + 1]
    if not (nxt.isalpha() or nxt == "_"):
        return False
    prev = code[idx - 1] if idx > 0 else ""
    if not (is_rust or prev in ("&", "<", ",", "+")):
        return False
    if idx + 2 < n and code[idx + 2] == "'":
        return False
    return True


def _check_balanced_delimiters(code: str, lang: str) -> tuple[bool, str]:
    """Comment-, escape-, backtick-, triple-quote-, and lifetime-aware delimiter and string scanner."""
    is_rust = lang == "rust"
    supports_backticks = lang in ("javascript", "typescript", "go", "unknown", "")
    n = len(code)
    stack: list[str] = []
    in_string = False
    in_triple = False
    delim = ""
    in_line_comment = False
    in_block_comment = False
    matching = {")": "(", "]": "[", "}": "{"}

    i = 0
    while i < n:
        ch = code[i]
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue
        if in_block_comment:
            if ch == "*" and i + 1 < n and code[i + 1] == "/":
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue
        if in_string:
            if ch == "\\" and (delim != "`" or lang != "go") and i + 1 < n:
                i += 2
                continue
            if in_triple:
                if code[i : i + 3] == delim * 3:
                    in_string = False
                    in_triple = False
                    i += 3
                    continue
            elif ch == delim:
                in_string = False
            i += 1
            continue

        if ch == "/" and i + 1 < n and code[i + 1] == "/":
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and i + 1 < n and code[i + 1] == "*":
            in_block_comment = True
            i += 2
            continue
        if ch == "#" and not (i + 1 < n and code[i + 1] in ("[", "!")):
            in_line_comment = True
            i += 1
            continue

        if ch in ('"', "'"):
            if ch == "'":
                prev_alnum = i > 0 and code[i - 1].isalnum()
                if prev_alnum or _is_rust_lifetime(code, i, is_rust):
                    i += 1
                    continue
            if code[i : i + 3] == ch * 3:
                in_string = True
                in_triple = True
                delim = ch
                i += 3
                continue
            in_string = True
            in_triple = False
            delim = ch
        elif ch == "`" and supports_backticks:
            in_string = True
            in_triple = False
            delim = "`"
        elif ch in ("(", "[", "{"):
            stack.append(ch)
        elif ch in (")", "]", "}"):
            if not stack or stack[-1] != matching[ch]:
                return False, f"Unmatched closing delimiter '{ch}'"
            stack.pop()
        i += 1

    if in_string:
        return False, "Unclosed string literal"
    if in_block_comment:
        return False, "Unclosed block comment"
    if stack:
        return False, f"Unclosed delimiters: {stack}"
    return True, "ok"


def _validate_single_block(code: str, lang: str) -> tuple[bool, str]:
    """Runs lightweight compiler / AST / syntax checks on a single code block."""
    lines = code.splitlines()
    for idx, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if stripped.startswith(("<<<<<<< ", ">>>>>>> ")) or stripped == "=======":
            return False, f"Unresolved git merge conflict marker on line {idx}"

    # Python: use built-in C-speed AST compiler (`ast.parse`)
    if lang == "python":
        try:
            with warnings_suppress():
                ast.parse(code)
            return True, "ok"
        except (SyntaxError, ValueError, TypeError) as exc:
            return False, f"Python AST compile error: {exc}"

    ok_delim, reason = _check_balanced_delimiters(code, lang)
    if not ok_delim:
        return False, reason

    if lang == "go":
        prev_unbraced_header = False
        for idx, raw_line in enumerate(lines, start=1):
            stripped = raw_line.strip()
            if not stripped or stripped.startswith(("//", "/*", "*")):
                continue
            if prev_unbraced_header and stripped.startswith("{"):
                return False, f"Go compiler error on line {idx}: newline before '{{'"
            prev_unbraced_header = (
                stripped.startswith(("func ", "type "))
                and not stripped.endswith(("{", ",", "("))
                and "{" not in stripped
            )
            if stripped.startswith("func ") and "(" not in stripped:
                return False, f"Go compiler error on line {idx}: func missing '('"

    elif lang == "rust":
        for idx, raw_line in enumerate(lines, start=1):
            stripped = raw_line.strip()
            if not stripped or stripped.startswith(("//", "/*", "*")):
                continue
            if stripped.startswith(("fn ", "pub fn ", "pub async fn ", "async fn ")) and "(" not in stripped:
                return False, f"Rust compiler error on line {idx}: fn missing '('"
            if (stripped.startswith("def ") and stripped.endswith(":")) or stripped.startswith("elif "):
                return False, f"Rust compiler error on line {idx}: invalid Python statement in Rust"

    elif lang in ("c", "cpp"):
        for idx, raw_line in enumerate(lines, start=1):
            stripped = raw_line.strip()
            if not stripped or stripped.startswith(("//", "/*", "*")):
                continue
            if stripped.startswith("#include"):
                rest = stripped[len("#include") :].strip()
                valid_inc = (rest.startswith("<") and ">" in rest) or (
                    rest.startswith('"') and len(rest) >= 3 and '"' in rest[1:]
                )
                if not valid_inc:
                    return False, f"C/C++ preprocessor error on line {idx}: malformed #include"

    elif lang == "java":
        for idx, raw_line in enumerate(lines, start=1):
            stripped = raw_line.strip()
            if not stripped or stripped.startswith(("//", "/*", "*")):
                continue
            if stripped.startswith(("package ", "import ")) and not stripped.endswith(";"):
                return False, f"Java compiler error on line {idx}: package/import missing ';'"

    elif lang in ("typescript", "javascript"):
        for idx, raw_line in enumerate(lines, start=1):
            stripped = raw_line.strip()
            if not stripped or stripped.startswith(("//", "/*", "*")):
                continue
            if stripped.startswith(("function ", "export function ", "async function ")) and "(" not in stripped:
                return False, f"JS/TS compiler error on line {idx}: function missing '('"

    return True, "ok"


class warnings_suppress:
    """Context manager suppressing SyntaxWarning during ast.parse on raw escape sequences."""

    def __enter__(self):
        import warnings
        self._ctx = warnings.catch_warnings()
        self._ctx.__enter__()
        warnings.simplefilter("ignore", SyntaxWarning)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return self._ctx.__exit__(exc_type, exc_val, exc_tb)


def validate_code_syntax(text: str, lang: str = "") -> tuple[bool, str]:
    """Validates code syntax across DeepCode languages (handles both raw code and fenced Markdown blocks)."""
    if not text or not text.strip():
        return False, "Empty code document"

    if "```" in text:
        fenced = _FENCED_BLOCK_RE.findall(text)
        if not fenced:
            return False, "Unclosed triple-backtick code fence"
        checked_any = False
        for tag, block in fenced:
            if tag.strip().lower() in _NON_CODE_FENCE_LANGS:
                continue
            if not block.strip():
                continue
            checked_any = True
            block_lang = detect_code_language(block, tag or lang)
            ok, reason = _validate_single_block(block, block_lang)
            if not ok:
                return False, reason
        return (True, "ok") if checked_any else (False, "No executable code blocks found")

    detected = detect_code_language(text, lang)
    return _validate_single_block(text, detected)


def has_substantive_code(text: str, lang: str = "") -> bool:
    """Heuristic + lightweight compiler filter rejecting minified assets, non-code trivialities, or syntax errors."""
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    if len(lines) < 5:
        return False
    if any(len(line) > 1500 for line in lines):
        return False
    code_keywords = [
        "def ", "class ", "import ", "fn ", "struct ", "impl ", "return",
        "for ", "while ", "let ", "const ", "var ", "function ", "func ",
        "package ", "#include ", "interface ", "public ",
    ]
    if not any(kw in text for kw in code_keywords):
        return False
    is_valid, _ = validate_code_syntax(text, lang)
    return is_valid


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
    parser.add_argument("--ai-detector-model", type=Path, default=None, help="Optional v5_micro AI-origin detector checkpoint to purge AI-generated text")
    parser.add_argument("--max-ai-prob", type=float, default=0.70, help="Maximum allowed P(AI-generated) before purging (default: 0.70)")
    parser.add_argument("--purge-ai-generated", action="store_true", help="Enable DEE Human-vs-AI anti-collapse filtering")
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
        run_dee_pipeline(
            dee_bin,
            chunk_csv,
            chunk_out_dir,
            lsh_state_file,
            ai_detector_model=args.ai_detector_model,
            max_ai_prob=args.max_ai_prob,
            purge_ai_generated=args.purge_ai_generated,
        )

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
        raw_lang = str(item.get("lang") or item.get("language") or "")
        lang = detect_code_language(text, raw_lang) if text else "unknown"
        if text and len(text.split()) >= 15 and has_substantive_code(text, lang):
            if skipped_count < args.skip_docs:
                skipped_count += 1
                continue
            cid = str(item.get("id", f"code_{doc_count}"))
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
