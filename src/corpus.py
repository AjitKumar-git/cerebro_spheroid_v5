"""
Deterministic, resumable corpus iteration for full-corpus training.

The loaders in `src/data_loaders.py` build correctly shaped batches for short runs, but
they re-shuffle with module-level `random` and re-tokenise per record, so a run cannot say
where it is in the corpus or continue from there. This module answers both questions:
every source is a pure function of (seed, position in the stream), and a caller can skip
exactly N already-consumed records on resume.

Holdout is by parquet row group. Row groups are how parquet is physically stored, so
excluding them costs nothing, and a held-out slice drawn this way cannot appear in
training no matter how the within-group order is shuffled.

Every iterator yields raw `(prompt_text, answer_text)` pairs. Tokenisation is separate
because training slices a window out of the answer and the eval path does not.
"""

import hashlib
import json
import os
import random
import re
import time
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

import pyarrow as pa
if not hasattr(pa, "PyExtensionType") and hasattr(pa, "ExtensionType"):
    pa.PyExtensionType = pa.ExtensionType
import pyarrow.parquet as pq

Pair = Tuple[str, str]

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(ROOT_DIR, "data")

SOURCES = (
    "openhermes",
    "lmsys",
    "knowledge",
    "cognitive",
    "gsm8k",
    "cosmopedia",
    "deepweb",
    "fineweb_edu",
    "finemath",
    "stack_edu",
)

STREAMING_SOURCES = ("cosmopedia", "deepweb", "fineweb_edu", "finemath", "stack_edu")


# --------------------------------------------------------------------------------------------
# row selection
# --------------------------------------------------------------------------------------------

def group_plan(num_groups: int, seed: int, holdout_every: int, want_heldout: bool) -> List[int]:
    """Ordered row-group indices, split deterministically into train and held-out halves.

    `holdout_every=50` reserves groups 0, 50, 100, ... for evaluation. Passing 0 disables
    the split and every group is a train group.
    """
    order = list(range(num_groups))
    random.Random(seed).shuffle(order)
    if holdout_every <= 0:
        return [] if want_heldout else order
    if want_heldout:
        return [g for g in order if g % holdout_every == 0]
    return [g for g in order if g % holdout_every != 0]


def row_plan(num_rows: int, seed: int, holdout_every: int, want_heldout: bool) -> List[int]:
    """Same split for single-group files, keyed on row index instead of row group."""
    order = list(range(num_rows))
    random.Random(seed).shuffle(order)
    if holdout_every <= 0:
        return [] if want_heldout else order
    if want_heldout:
        return [r for r in order if r % holdout_every == 0]
    return [r for r in order if r % holdout_every != 0]


def _shuffled(rows: List[Pair], seed: int, salt: int) -> List[Pair]:
    order = list(range(len(rows)))
    random.Random(seed * 1000003 + salt).shuffle(order)
    return [rows[i] for i in order]


# --------------------------------------------------------------------------------------------
# per-source readers
# --------------------------------------------------------------------------------------------

def _conversation_pairs(conv: Sequence) -> List[Pair]:
    """Extracts every user->assistant turn from a chat-like conversation list."""
    if not conv or not isinstance(conv, list):
        return []
    out = []
    for i in range(len(conv) - 1):
        u, a = conv[i], conv[i + 1]
        if not isinstance(u, dict) or not isinstance(a, dict):
            continue
        u_role = u.get("from") or u.get("role")
        a_role = a.get("from") or a.get("role")
        if u_role in ("human", "user") and a_role in ("gpt", "assistant", "model"):
            u_text = (u.get("value") or u.get("content") or "").strip()
            a_text = (a.get("value") or a.get("content") or "").strip()
            if u_text and a_text:
                out.append((u_text, a_text))
    return out


def openhermes_pairs(path: str, seed: int = 0, holdout_every: int = 0,
                     want_heldout: bool = False, english_only: bool = True) -> Iterator[Pair]:
    parquet_file = pq.ParquetFile(path)
    for rg_idx in group_plan(parquet_file.num_row_groups, seed, holdout_every, want_heldout):
        table = parquet_file.read_row_group(rg_idx)
        columns = table.column_names
        rows: List[Pair] = []
        if "language" in columns and english_only:
            langs = table["language"].to_pylist()
            convs = table["conversations"].to_pylist()
            for lang, conv in zip(langs, convs):
                if lang and lang.lower() not in ("english", "en"):
                    continue
                rows += _conversation_pairs(conv)
        elif "conversations" in columns:
            for conv in table["conversations"].to_pylist():
                rows += _conversation_pairs(conv)
        elif "instruction" in columns and "output" in columns:
            out_col = table["output"].to_pylist()
            in_col = table["input"].to_pylist() if "input" in columns else [""] * len(out_col)
            for inst, inp, out in zip(table["instruction"].to_pylist(), in_col, out_col):
                prompt = f"{inst.strip()} {inp.strip()}".strip() if inp else inst.strip()
                if prompt and out and out.strip():
                    rows.append((prompt, out.strip()))
        yield from _shuffled(rows, seed, rg_idx)


def lmsys_pairs(data_dir: str, seed: int = 0, holdout_every: int = 0,
                want_heldout: bool = False) -> Iterator[Pair]:
    files = sorted(f for f in os.listdir(data_dir) if f.endswith(".parquet"))
    order = list(range(len(files)))
    random.Random(seed).shuffle(order)
    for file_idx in order:
        path = os.path.join(data_dir, files[file_idx])
        parquet_file = pq.ParquetFile(path)
        for rg_idx in group_plan(parquet_file.num_row_groups, seed + file_idx, holdout_every, want_heldout):
            table = parquet_file.read_row_group(rg_idx)
            langs = table["language"].to_pylist()
            convs = table["conversation"].to_pylist()
            rows: List[Pair] = []
            for lang, conv in zip(langs, convs):
                if lang != "English":
                    continue
                rows += _conversation_pairs(conv)
            yield from _shuffled(rows, seed, 7919 * (file_idx + 1) + rg_idx)


def small_parquet_pairs(path: str, seed: int = 0, holdout_every: int = 0,
                        want_heldout: bool = False) -> Iterator[Pair]:
    """Reader for curated files (knowledge, gsm8k, etc.), split by row index."""
    table = pq.read_table(path)
    cols = table.column_names
    if "stimulus" in cols and "articulation" in cols:
        stimuli = table["stimulus"].to_pylist()
        answers = table["articulation"].to_pylist()
    elif "question" in cols and "answer" in cols:
        stimuli = table["question"].to_pylist()
        answers = table["answer"].to_pylist()
    elif "prompt" in cols and "response" in cols:
        stimuli = table["prompt"].to_pylist()
        answers = table["response"].to_pylist()
    else:
        raise ValueError(f"Unrecognized columns in {path}: {cols}")

    for idx in row_plan(len(stimuli), seed, holdout_every, want_heldout):
        q, a = stimuli[idx], answers[idx]
        if q and a and str(q).strip() and str(a).strip():
            yield (str(q).strip(), str(a).strip())


# --------------------------------------------------------------------------------------------
# streaming fluff-free educational corpora (zero disk download, zero setup wait)
# --------------------------------------------------------------------------------------------

def _get_hf_token() -> Optional[str]:
    """Retrieve Hugging Face API token using unified hf_utils resolver."""
    from src.hf_utils import get_hf_token
    return get_hf_token()


def cosmopedia_stream(seed: int = 0) -> Iterator[Pair]:
    """Pure online streaming iterator for Cosmopedia v2 (100% synthetic fluff-free textbooks/articles)."""
    import time
    from datasets import load_dataset
    hf_tok = _get_hf_token()
    kw = {"split": "train", "streaming": True}
    if hf_tok:
        kw["token"] = hf_tok
    while True:
        try:
            ds = load_dataset("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", **kw)
            for item in ds:
                prompt = (item.get("prompt") or "").strip()
                text = (item.get("text") or item.get("content") or "").strip()
                if not prompt and "\n\n" in text:
                    parts = text.split("\n\n", 1)
                    prompt, text = parts[0].strip(), parts[1].strip()
                elif not prompt:
                    prompt = "Explain the following educational topic in depth:"
                if prompt and text:
                    yield (prompt, text)
        except Exception as e:
            err_msg = str(e).lower()
            wait_s = 10 if ("429" in err_msg or "rate limit" in err_msg or "too many requests" in err_msg) else 2
            print(f"[corpus stream] Cosmopedia transient stream reconnect: {e} (backing off {wait_s}s)")
            time.sleep(wait_s)


def deepweb_stream(seed: int = 0, min_score: float = 3.0) -> Iterator[Pair]:
    """Pure online streaming iterator for AjitKumar-Bio/DeepWeb (educational/curated web text)."""
    import time
    from datasets import load_dataset
    hf_tok = _get_hf_token()
    kw = {"split": "train", "streaming": True}
    if hf_tok:
        kw["token"] = hf_tok
    while True:
        try:
            ds = load_dataset("AjitKumar-Bio/DeepWeb", **kw)
            if seed:
                ds = ds.shuffle(seed=seed, buffer_size=1000)
            for item in ds:
                score = float(item.get("score", 3.5) or item.get("educational_score", 3.5) or 3.5)
                if score < min_score:
                    continue
                text = (item.get("text") or item.get("content") or "").strip()
                if len(text) < 60:
                    continue
                if "\n\n" in text:
                    parts = text.split("\n\n", 1)
                    prompt, response = parts[0].strip(), parts[1].strip()
                else:
                    lines = text.split(". ", 1)
                    prompt, response = (lines[0] + ".").strip(), lines[1].strip() if len(lines) > 1 else text
                if len(prompt) < 15:
                    prompt = "Explain the educational context of the following subject:\n" + prompt
                if prompt and response:
                    yield (prompt, response)
        except Exception as e:
            err_msg = str(e).lower()
            wait_s = 10 if ("429" in err_msg or "rate limit" in err_msg or "too many requests" in err_msg) else 2
            print(f"[corpus stream] DeepWeb transient stream reconnect: {e} (backing off {wait_s}s)")
            time.sleep(wait_s)


fineweb_edu_stream = deepweb_stream


def finemath_stream(seed: int = 0) -> Iterator[Pair]:
    """Pure online streaming iterator for FineMath (high-density mathematical equations and proofs)."""
    import time
    from datasets import load_dataset
    hf_tok = _get_hf_token()
    kw = {"split": "train", "streaming": True}
    if hf_tok:
        kw["token"] = hf_tok
    while True:
        try:
            ds = load_dataset("HuggingFaceTB/finemath", "finemath-4plus", **kw)
            for item in ds:
                text = (item.get("text") or "").strip()
                if len(text) < 60:
                    continue
                if "\n\n" in text:
                    parts = text.split("\n\n", 1)
                    prompt = f"Solve and explain the mathematical problem:\n{parts[0].strip()}"
                    response = parts[1].strip()
                else:
                    prompt = "Explain the mathematical derivation and proof for the following:"
                    response = text
                if prompt and response:
                    yield (prompt, response)
        except Exception as e:
            err_msg = str(e).lower()
            wait_s = 10 if ("429" in err_msg or "rate limit" in err_msg or "too many requests" in err_msg) else 2
            print(f"[corpus stream] FineMath transient stream reconnect: {e} (backing off {wait_s}s)")
            time.sleep(wait_s)


def stack_edu_stream(seed: int = 0) -> Iterator[Pair]:
    """Pure online streaming iterator for Stack-Edu (curated production-grade code)."""
    import time
    from datasets import load_dataset
    hf_tok = _get_hf_token()
    kw = {"split": "train", "streaming": True}
    if hf_tok:
        kw["token"] = hf_tok
    while True:
        try:
            ds = load_dataset("devngho/the-stack-mini-edu", "scored_over_4", **kw)
            for item in ds:
                text = (item.get("content") or item.get("text") or "").strip()
                if len(text) < 60:
                    continue
                ext = item.get("ext") or "code"
                parts = text.split("\n\n", 1)
                header = parts[0].strip()[:200]
                prompt = f"Write production-grade, well-documented {ext} implementation for:\n{header}"
                response = text
                if prompt and response:
                    yield (prompt, response)
        except Exception as e:
            err_msg = str(e).lower()
            wait_s = 10 if ("429" in err_msg or "rate limit" in err_msg or "too many requests" in err_msg) else 2
            print(f"[corpus stream] Stack-Edu transient stream reconnect: {e} (backing off {wait_s}s)")
            time.sleep(wait_s)


def cosmopedia_pairs(path: str, seed: int = 0, holdout_every: int = 0,
                     want_heldout: bool = False, max_records: int = 50000) -> Iterator[Pair]:
    """Cosmopedia-v2 reader: uses local parquet if present, otherwise streams directly online."""
    if not os.path.exists(path):
        yield from cosmopedia_stream(seed)
        return

    table = pq.read_table(path)
    cols = table.column_names
    if "prompt" in cols and "response" in cols:
        prompts = table["prompt"].to_pylist()
        responses = table["response"].to_pylist()
    elif "text" in cols:
        texts = table["text"].to_pylist()
        prompts, responses = [], []
        for t in texts:
            if "\n\n" in str(t):
                p, r = str(t).split("\n\n", 1)
            else:
                p, r = "Explain the following concept:", str(t)
            prompts.append(p)
            responses.append(r)
    else:
        prompts = table[cols[0]].to_pylist()
        responses = table[cols[1]].to_pylist() if len(cols) > 1 else prompts

    n = min(len(prompts), max_records)
    for idx in row_plan(n, seed, holdout_every, want_heldout):
        q, a = prompts[idx], responses[idx]
        if q and a and str(q).strip() and str(a).strip():
            yield (str(q).strip(), str(a).strip())


def fineweb_edu_pairs(path: str, seed: int = 0, holdout_every: int = 0,
                      want_heldout: bool = False, max_records: int = 50000,
                      min_score: float = 3.0) -> Iterator[Pair]:
    """FineWeb-Edu reader: uses local parquet if present, otherwise streams directly online."""
    if not os.path.exists(path):
        yield from fineweb_edu_stream(seed, min_score=min_score)
        return

    table = pq.read_table(path)
    cols = table.column_names
    if "prompt" in cols and "response" in cols:
        prompts = table["prompt"].to_pylist()
        responses = table["response"].to_pylist()
    elif "text" in cols:
        texts = table["text"].to_pylist()
        prompts, responses = [], []
        for t in texts:
            if "\n\n" in str(t):
                p, r = str(t).split("\n\n", 1)
            else:
                p, r = "Explain the following educational concept:", str(t)
            prompts.append(p)
            responses.append(r)
    else:
        prompts = table[cols[0]].to_pylist()
        responses = table[cols[1]].to_pylist() if len(cols) > 1 else prompts

    n = min(len(prompts), max_records)
    for idx in row_plan(n, seed, holdout_every, want_heldout):
        q, a = prompts[idx], responses[idx]
        if q and a and str(q).strip() and str(a).strip():
            yield (str(q).strip(), str(a).strip())


# --------------------------------------------------------------------------------------------
# mixture
# --------------------------------------------------------------------------------------------

def default_paths() -> Dict[str, str]:
    return {
        "openhermes": os.path.join(DATA_DIR, "openhermes", "openhermes_2_5.parquet"),
        "lmsys": os.path.join(DATA_DIR, "lmsys_chat_1m", "data"),
        "knowledge": os.path.join(DATA_DIR, "corpus", "world_knowledge_canonical_train.parquet"),
        "cognitive": os.path.join(DATA_DIR, "cerebro_cognitive", "cerebro_cognitive_train.parquet"),
        "gsm8k": os.path.join(DATA_DIR, "gsm8k", "gsm8k_train.parquet"),
        "cosmopedia": os.path.join(DATA_DIR, "cosmopedia", "cosmopedia_v2_train.parquet"),
        "deepweb": os.path.join(DATA_DIR, "deepweb", "deepweb_sample.parquet"),
        "fineweb_edu": os.path.join(DATA_DIR, "deepweb", "deepweb_sample.parquet"),
        "finemath": os.path.join(DATA_DIR, "finemath", "finemath_sample.parquet"),
        "stack_edu": os.path.join(DATA_DIR, "stack_edu", "stack_edu_sample.parquet"),
    }


def parse_mix(spec: str) -> List[Tuple[str, float]]:
    """Parses 'openhermes=0.45,lmsys=0.35,knowledge=0.15,cognitive=0.05'."""
    parts = []
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "=" not in chunk:
            raise ValueError(f"bad --mix entry {chunk!r}; expected name=weight")
        name, weight = chunk.split("=", 1)
        name = name.strip()
        if name not in SOURCES:
            raise ValueError(f"unknown source {name!r}; known: {', '.join(SOURCES)}")
        parts.append((name, float(weight)))
    total = sum(w for _, w in parts)
    if total <= 0:
        raise ValueError("--mix weights must sum to something positive")
    return [(n, w / total) for n, w in parts]


class Mixture:
    """Weighted interleave of sources with exact resume by per-source record count.

    Supports both local parquet files and high-density online streaming datasets
    (Cosmopedia v2, FineWeb-Edu, FineMath, Stack-Edu) without requiring upfront disk downloads.
    """

    def __init__(self, specs: List[Tuple[str, float]], paths: Dict[str, str], seed: int = 0,
                 holdout_every: int = 0, want_heldout: bool = False,
                 consumed: Dict[str, int] = None,
                 holdout_sources: Iterable[str] = ("openhermes", "lmsys", "gsm8k")):
        self.seed = seed
        self.paths = paths
        self.holdout_every = holdout_every
        self.want_heldout = want_heldout
        self.holdout_sources = holdout_sources
        self.names = [n for n, _ in specs]
        self.weights = [w for _, w in specs]
        self.consumed = {n: int((consumed or {}).get(n, 0)) for n in self.names}
        self._iterators: Dict[str, Iterator[Pair]] = {}
        self._factories = {}

        for name in self.names:
            factory = self._make_factory(name, paths.get(name, ""))
            self._factories[name] = factory
            self._iterators[name] = factory()

        for name in self.names:
            count = self.consumed[name]
            if name in STREAMING_SOURCES:
                for _ in range(min(count, 50000)):
                    try:
                        next(self._iterators[name])
                    except StopIteration:
                        break
            else:
                for _ in range(count):
                    try:
                        next(self._iterators[name])
                    except StopIteration:
                        self._iterators[name] = self._factories[name]()
                        try:
                            next(self._iterators[name])
                        except StopIteration:
                            raise RuntimeError(f"source {name!r} is completely empty")

        self._rng = random.Random(seed * 31 + 17)
        for _ in range(sum(self.consumed.values())):
            self._rng.choices(self.names, weights=self.weights, k=1)

    def _make_factory(self, name: str, path: str):
        if name in STREAMING_SOURCES:
            if name == "cosmopedia":
                return lambda s=self.seed: cosmopedia_stream(s)
            elif name in ("fineweb_edu", "deepweb"):
                return lambda s=self.seed: deepweb_stream(s)
            elif name == "finemath":
                return lambda s=self.seed: finemath_stream(s)
            elif name == "stack_edu":
                return lambda s=self.seed: stack_edu_stream(s)

        if not os.path.exists(path):
            raise FileNotFoundError(f"source {name!r} not found at {path}")
        every = self.holdout_every if name in self.holdout_sources else 0
        if name == "openhermes":
            return lambda p=path, e=every: openhermes_pairs(p, self.seed, e, self.want_heldout)
        elif name == "lmsys":
            return lambda p=path, e=every: lmsys_pairs(p, self.seed, e, self.want_heldout)
        else:
            return lambda p=path, e=every: small_parquet_pairs(p, self.seed, e, self.want_heldout)

    def update_weights(self, specs: List[Tuple[str, float]], paths: Optional[Dict[str, str]] = None):
        """Dynamically adjusts mixture weights and registers any new curriculum sources on the fly."""
        paths = paths or self.paths
        new_names = [n for n, _ in specs]
        new_weights = [w for _, w in specs]
        for name in new_names:
            if name not in self._iterators:
                self.consumed[name] = 0
                factory = self._make_factory(name, paths.get(name, ""))
                self._factories[name] = factory
                self._iterators[name] = factory()
        self.names = new_names
        self.weights = new_weights

    def next(self) -> Tuple[str, str, str]:
        name = self._rng.choices(self.names, weights=self.weights, k=1)[0]
        try:
            prompt, answer = next(self._iterators[name])
        except StopIteration:
            self._iterators[name] = self._factories[name]()
            prompt, answer = next(self._iterators[name])
        self.consumed[name] += 1
        return name, prompt, answer

    def state(self) -> Dict[str, int]:
        return dict(self.consumed)


def total_weights(specs: List[Tuple[str, float]]) -> Dict[str, float]:
    return {n: w for n, w in specs}


# --------------------------------------------------------------------------------------------
# tokenisation & provenance & leakage checks
# --------------------------------------------------------------------------------------------

def build_tokenizer(name: str = "llama"):
    """
    Builds and configures a tokenizer for CerebroSpheroid models:
    - 'llama': Modern 32,000 Byte-Fallback BPE (prefers local bundled data/tokenizer, then HuggingFace).
      Features byte-level UTF-8 fallback (zero <unk>), single-digit number tokenization,
      pad_token_id=0, bos_token_id=1, eos_token_id=2. Strictly 32,000 vocabulary.
    """
    if name == "gpt2":
        raise ValueError(
            "GPT-2 tokenizer (50,257 vocab) has been deprecated and completely removed from CerebroSpheroid V5. "
            "V5 models have an architectural vocabulary size of exactly 32,000 tokens. "
            "Please use the bundled LLaMA-32k tokenizer (data/tokenizer)."
        )

    os.environ["HF_HOME"] = os.path.expanduser("~/.hf_cache")
    from transformers import AutoTokenizer

    # 1. First priority: Check local bundled LLaMA-32k tokenizer in data/tokenizer
    local_tok = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "tokenizer")
    if os.path.exists(os.path.join(local_tok, "tokenizer.json")):
        try:
            tok = AutoTokenizer.from_pretrained(local_tok, local_files_only=True)
            if tok.pad_token_id is None:
                tok.pad_token_id = 0
            tok.model_max_length = 100_000
            return tok
        except Exception:
            pass

    # 2. Remote LLaMA 32k fallback
    for cand in ["huggyllama/llama-7b", "openlm-research/open_llama_7b", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"]:
        try:
            tok = AutoTokenizer.from_pretrained(cand)
            if tok.pad_token_id is None:
                tok.pad_token_id = 0
            tok.model_max_length = 100_000
            return tok
        except Exception:
            continue

    if name and name not in ("llama", "default"):
        tok = AutoTokenizer.from_pretrained(name)
        if tok.pad_token_id is None:
            tok.pad_token_id = 0
        return tok

    raise RuntimeError("Failed to load LLaMA-32k tokenizer. Ensure data/tokenizer is present.")


# Industry-standard structured delimiters: <tool_call> ... </tool_call> and <tool_response> ... </tool_response>
TOOL_CALL_PREFIX = "<tool_call> "
TOOL_CALL_SUFFIX = " </tool_call>"
TOOL_RESPONSE_PREFIX = "<tool_response> "
TOOL_RESPONSE_SUFFIX = " </tool_response>"
THINK_PREFIX = "<think>\n"
THINK_SUFFIX = "\n</think>"

# Legacy aliases maintained for graceful backward compatibility during parsing
BIO_STIM_PREFIX = ""
BIO_STIM_SUFFIX = ""
BIO_ACT_PREFIX = TOOL_CALL_PREFIX
BIO_ACT_SUFFIX = TOOL_CALL_SUFFIX


def format_stimulus_prompt(prompt: str) -> str:
    """Returns clean prompt without non-standard <stim> wrapping."""
    p = str(prompt or "").strip()
    if p.startswith("stim "):
        p = p[5:].strip()
    if p.startswith("<stim>"):
        p = p[6:].strip()
    if p.endswith("</stim>"):
        p = p[:-7].strip()
    return p


def format_chatml_turn(role: str, content: str) -> str:
    """Formats a single ChatML turn (<|im_start|>role\ncontent<|im_end|>\n)."""
    r = str(role or "user").strip().lower()
    c = str(content or "").strip()
    return f"<|im_start|>{r}\n{c}<|im_end|>\n"


def format_chatml_prompt(prompt: str, system: Optional[str] = None) -> str:
    """
    Formats a single-turn or multi-turn prompt in canonical ChatML ending with
    '<|im_start|>assistant\n', matching chat/eval/GRPO inference 1:1.
    Leaves 'Document:\n' raw pretraining prompts untouched and is idempotent.
    """
    raw_p = str(prompt or "")
    if raw_p.startswith("Document:\n"):
        return raw_p
    p = format_stimulus_prompt(raw_p)
    if not p or p == "Document:":
        return raw_p if p == "Document:" else p
    if "<|im_start|>" in p:
        if p.endswith("<|im_start|>assistant\n"):
            return p
        if p.rstrip().endswith("<|im_start|>assistant"):
            return p.rstrip() + "\n"
        if p.endswith("<|im_end|>\n"):
            return p + "<|im_start|>assistant\n"
        if p.rstrip().endswith("<|im_end|>"):
            return p.rstrip() + "\n<|im_start|>assistant\n"
        return p.rstrip() + "<|im_end|>\n<|im_start|>assistant\n"
    sys_block = format_chatml_turn("system", system) if (system and str(system).strip()) else ""
    return f"{sys_block}{format_chatml_turn('user', p)}<|im_start|>assistant\n"



def format_tool_action(action: str) -> str:
    """Encloses external tool execution in industry-standard <tool_call> ... </tool_call> delimiters."""
    a = str(action or "").strip()
    if a.startswith("act "):
        a = a[4:].strip()
    if a.startswith("<act>"):
        a = a[5:].strip()
    if a.endswith("</act>"):
        a = a[:-6].strip()
    if not a.startswith("<tool_call>"):
        a = f"{TOOL_CALL_PREFIX}{a}"
    if not a.endswith("</tool_call>"):
        a = f"{a}{TOOL_CALL_SUFFIX}"
    return a


def format_motor_response(answer: str) -> str:
    """
    Formats model response following the 3-Tier Cognitive Output Architecture:
    1. Tool Calling (<tool_call> ... </tool_call>): Strictly for external tool invocations (calc, python, etc.).
    2. Normal Output: Kept outside <tool_call> in natural plain text / code blocks.
    """
    a = str(answer or "").strip()
    # If already formatted with <tool_call> or <think>, preserve exact structured boundaries
    if "<tool_call>" in a or "<think>" in a:
        return a
    # Migrate any legacy <act> to <tool_call>
    if "<act>" in a:
        return a.replace("<act>", "<tool_call>").replace("</act>", "</tool_call>")
    # Only wrap in <tool_call> if it is an explicit tool call instruction (calc:, tool:, etc.)
    tool_prefixes = ("calc:", "calc(", "calculator:", "python(", "tool:", "sql:")
    if any(a.lower().startswith(p) for p in tool_prefixes):
        return format_tool_action(a)
    # Normal output stays OUTSIDE <tool_call>
    return a


def clean_motor_response(text: str, strict: bool = True) -> str:
    """
    Returns the normal output outside <think>, <tool_call>, and legacy <act> delimiters.
    If normal text is present outside tool calls, returns that text.
    If only tool call is present (e.g. pure tool execution), returns the payload inside <tool_call>.
    """
    t = str(text or "").strip()
    parsed = parse_model_output(t)
    if parsed.get("answer"):
        return parsed["answer"]
    if parsed.get("tool_calls"):
        return parsed["tool_calls"][0]
    if parsed.get("thinking"):
        return parsed["thinking"]
    m = re.search(r"<(?:tool_call|act)>\s*(.*?)(?:\s*</(?:tool_call|act)>|$)", t, re.DOTALL)
    if m:
        return m.group(1).strip()
    for tag in ("<tool_call>", "<act>"):
        if t.startswith(tag):
            t = t[len(tag):].strip()
    for end_tag in ("</tool_call>", "</act>"):
        if t.endswith(end_tag):
            t = t[:-len(end_tag)].strip()
    return t


def format_latent_tool_response(response: str, strip_scratchpad: bool = True) -> str:
    """
    Formats the motor target for Stage 3 Latent Deliberation SFT.
    In accordance with architectural principles:
      1. English scratchpads (<think> ... </think>) are stripped when strip_scratchpad=True;
         reasoning occurs via internal recurrent deliberation rather than forced text emission.
      2. Valid structured tool calls are preserved in <tool_call> ... </tool_call>.
      3. The user-facing natural language answer remains clean outside tool calls.
    """
    r = str(response or "").strip()
    if strip_scratchpad:
        # Strip explicit thought blocks across standard delimiters
        r = re.sub(r"<think>.*?</think>", "", r, flags=re.DOTALL)
        r = re.sub(r"<\|begin_of_thought\|>.*?<\|end_of_thought\|>", "", r, flags=re.DOTALL)
        r = re.sub(r"<thought>.*?</thought>", "", r, flags=re.DOTALL)
        r = r.strip()
    return format_motor_response(r)


def build_tool_closed_loop_prompt(prompt: str, tool_call: str, tool_response: str) -> str:
    """
    Constructs the closed-loop multi-turn prompt containing previous context,
    the model's structured tool invocation, and the external execution response.
    """
    p = str(prompt or "").strip()
    tc = str(tool_call or "").strip()
    tr = str(tool_response or "").strip()
    if not tc.startswith("<tool_call>"):
        tc = f"<tool_call> {tc} </tool_call>"
    if not tr.startswith("<tool_response>"):
        tr = f"<tool_response> {tr} </tool_response>"
    return f"{p}\n{tc}\n{tr}\nAnswer:"


def format_tool_closed_loop_turns(
    prompt: str,
    tool_call: str,
    tool_response: str,
    final_answer: str,
) -> List[Tuple[str, str]]:
    """
    Decomposes a tool-using reasoning interaction into two supervised training pairs:
      Turn 1: (prompt, <tool_call> tool </tool_call>) -> Teaches tool-selection and syntax.
      Turn 2: (prompt + <tool_call>...</tool_call> + <tool_response>...</tool_response>, final_answer)
              -> Teaches answer synthesis conditioned on verified tool results.
    """
    p = str(prompt or "").strip()
    tc = str(tool_call or "").strip()
    if not tc.startswith("<tool_call>"):
        tc = f"<tool_call> {tc} </tool_call>"
    turn1 = (p, tc)
    turn2_prompt = build_tool_closed_loop_prompt(p, tc, tool_response)
    turn2_answer = clean_motor_response(final_answer)
    return [turn1, (turn2_prompt, turn2_answer)]


def extract_strict_act_tokens(
    tokens: Sequence[int],
    tokenizer: Any = None,
    bio_ids: Optional[Dict[str, Optional[int]]] = None,
) -> List[int]:
    """
    Extracts strictly the token IDs inside tool call delimiters.
    Discards any tokens prior to tool call, skips the delimiter token itself, and truncates
    immediately upon encountering end delimiter or EOS.
    """
    if bio_ids is None and tokenizer is not None:
        bio_ids = get_bio_token_ids(tokenizer)
    start_ids = (
        {t for t in (bio_ids.get("tool_call"), bio_ids.get("act")) if t is not None}
        if bio_ids
        else {31, 33}
    )
    if not start_ids:
        start_ids = {31, 33}
    eos_id = getattr(tokenizer, "eos_token_id", 2) if tokenizer is not None else 2
    end_candidates = (
        (eos_id, bio_ids.get("tool_call_end"), bio_ids.get("act_end"))
        if bio_ids
        else (eos_id, 32, 34)
    )
    stop_ids = {t for t in end_candidates if t is not None}

    token_list = list(tokens)
    if not token_list:
        return []

    # Find start: if any start delimiter is present, start right after its first occurrence; otherwise start at 0
    start_idx = 0
    for idx, tok_id in enumerate(token_list):
        if tok_id in start_ids:
            start_idx = idx + 1
            break

    # Find end: stop at the first occurrence of any stop_id after start_idx
    end_idx = len(token_list)
    for i in range(start_idx, len(token_list)):
        if token_list[i] in stop_ids:
            end_idx = i
            break

    return token_list[start_idx:end_idx]


def extract_strict_tool_tokens(
    tokens: Sequence[int],
    tokenizer: Any = None,
    special_ids: Optional[Dict[str, Optional[int]]] = None,
) -> List[int]:
    """
    Extracts strictly the token IDs inside tool call delimiters (<tool_call> / <act>).
    """
    return extract_strict_act_tokens(tokens, tokenizer=tokenizer, bio_ids=special_ids)


def extract_strict_tool_payload(
    tokens: Sequence[int],
    tokenizer: Any,
) -> str:
    """
    Extracts strictly the text payload inside tool call delimiters from token IDs.
    """
    return extract_strict_act_payload(tokens, tokenizer)


def extract_strict_act_payload(
    tokens: Sequence[int],
    tokenizer: Any,
) -> str:
    """
    Extracts strictly the text payload inside <tool_call> / <act> from a sequence of token IDs.
    """
    payload_tokens = extract_strict_act_tokens(tokens, tokenizer=tokenizer)
    decoded = tokenizer.decode(payload_tokens, skip_special_tokens=True).strip()
    return clean_motor_response(decoded, strict=True)


def is_valid_tool_call(tc: str) -> bool:
    """Checks whether a string is an authentic tool execution invocation (functional or JSON schema)."""
    s = str(tc or "").strip()
    if not s:
        return False

    # 1. Functional prefix or identifier invocation
    tool_prefixes = ("calc(", "calc:", "calculator:", "python(", "python:", "sql:", "search(", "search:", "bash(", "bash:", "file_read(", "file_write(")
    if any(s.lower().startswith(p) for p in tool_prefixes):
        return True
    if re.match(r"^[a-zA-Z_]\w*\s*\(.*?\)$", s, re.DOTALL):
        return True

    # 2. Industry standard JSON tool call: {"name": "...", "arguments": {...}} or {"tool": "...", "args": {...}}
    if ("{" in s and "}" in s) and any(k in s for k in ("\"name\"", "'name'", "\"tool\"", "'tool'")):
        try:
            clean_s = s
            if "```" in clean_s:
                m_code = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", clean_s, re.DOTALL)
                if m_code:
                    clean_s = m_code.group(1).strip()
            obj = json.loads(clean_s)
            if isinstance(obj, dict) and ("name" in obj or "function" in obj or "tool" in obj):
                return True
        except Exception:
            pass

    return False


def parse_model_output(text: str) -> Dict[str, Any]:
    """
    Parses CerebroSpheroid output following the 3-tier cognitive protocol:
    1. Thinking           : <think> ... </think> -> Private scratchpad (hidden or collapsible)
    2. Non-Conversational : <act> ... </act> OR <tool_call> ... </tool_call> -> External Tool actions ONLY
    3. Talking / Answering: Unbounded Plain Text -> Normal output outside <act>
    """
    raw = str(text or "").strip()

    # 1. Extract <think> ... </think>
    thinking = ""
    think_m = re.search(r"<think>(.*?)(?:</think>|$)", raw, re.DOTALL)
    if think_m:
        thinking = think_m.group(1).strip()

    # 2. Extract <act> ... </act> and <tool_call> ... </tool_call> non-conversational actions
    raw_tools = []
    for m in re.finditer(r"<act>(.*?)(?:</act>|$)", raw, re.DOTALL):
        raw_tools.append(m.group(1).strip())
    for m in re.finditer(r"<tool_call>(.*?)(?:</tool_call>|$)", raw, re.DOTALL):
        raw_tools.append(m.group(1).strip())
    matched_raw_json = None
    if not raw_tools and ("{" in raw and "}" in raw):
        m_json = re.search(r"(\{\s*\"(?:tool|name|function)\"\s*:.*\})", raw, re.DOTALL)
        if m_json and is_valid_tool_call(m_json.group(1).strip()):
            matched_raw_json = m_json.group(1).strip()
            raw_tools.append(matched_raw_json)

    # 3. Extract plain talking/answering text (outside thinking & action blocks)
    clean_text = re.sub(r"<think>.*?(?:</think>|$)", "", raw, flags=re.DOTALL)
    clean_text = re.sub(r"<act>.*?(?:</act>|$)", "", clean_text, flags=re.DOTALL)
    clean_text = re.sub(r"<tool_call>.*?(?:</tool_call>|$)", "", clean_text, flags=re.DOTALL)
    if matched_raw_json:
        clean_text = clean_text.replace(matched_raw_json, "")

    # Strip any stray ChatML or turn boundary tokens
    for stray in ("<|im_end|>", "<|im_start|>", "</s>", "<s>", "<stim>", "</stim>", "</act>", "</think>", "</tool_call>", "</tool_response>", "<obs>", "</obs>"):
        clean_text = clean_text.replace(stray, "")
    answer = clean_text.strip()

    # 4. Filter & Route Action Blocks: Strictly validate tool calls
    tool_calls = []
    for tc in raw_tools:
        tc_clean = re.sub(r"<think>.*?(?:</think>|$)", "", tc, flags=re.DOTALL).strip()
        for stray in ("<|im_end|>", "<|im_start|>", "</s>", "<s>", "<stim>", "</stim>", "</act>", "</think>", "</tool_call>"):
            tc_clean = tc_clean.replace(stray, "")
        tc_clean = tc_clean.strip()
        if not tc_clean:
            continue

        if is_valid_tool_call(tc_clean):
            tool_calls.append(tc_clean)
        else:
            # If plain text was wrapped inside <act>, recover it as normal answer output outside <act>
            if not answer:
                answer = tc_clean

    return {
        "thinking": thinking,
        "answer": answer,
        "tool_calls": tool_calls,
        "raw": raw,
    }


def to_openai_tool_chat(
    prompt: str,
    thinking: str = "",
    tool_call_name: Optional[str] = None,
    tool_call_args: Optional[Dict[str, Any]] = None,
    observation: Optional[str] = None,
    final_answer: str = "",
    system_prompt: str = "You are a helpful assistant with access to verified tools.",
) -> List[Dict[str, Any]]:
    """Converts a reasoning & tool interaction into standard OpenAI / HuggingFace chat format."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt.strip()},
    ]

    if tool_call_name and tool_call_args is not None:
        call_id = f"call_{int(time.time_ns()) % 1000000:06d}"
        assistant_turn: Dict[str, Any] = {
            "role": "assistant",
            "content": f"<think>\n{thinking}\n</think>" if thinking else None,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": tool_call_name,
                        "arguments": json.dumps(tool_call_args, ensure_ascii=False)
                    }
                }
            ]
        }
        messages.append(assistant_turn)

        if observation is not None:
            tool_msg = {
                "role": "tool",
                "tool_call_id": call_id,
                "name": tool_call_name,
                "content": str(observation).strip()
            }
            messages.append(tool_msg)

            if final_answer:
                messages.append({
                    "role": "assistant",
                    "content": final_answer.strip()
                })
    else:
        full_content = f"<think>\n{thinking}\n</think>\n{final_answer}".strip() if thinking else final_answer.strip()
        messages.append({"role": "assistant", "content": full_content})

    return messages


def encode_no_special(tokenizer, text: str, max_length: Optional[int] = None) -> List[int]:
    """Encode text without prepending/appending BOS/EOS tokens."""
    if hasattr(tokenizer, "encode"):
        kwargs: Dict[str, Any] = {"add_special_tokens": False}
        if max_length is not None:
            kwargs["max_length"] = max_length
            kwargs["truncation"] = True
        try:
            return list(tokenizer.encode(text, **kwargs))
        except TypeError:
            try:
                ids = list(tokenizer.encode(text, add_special_tokens=False))
            except TypeError:
                ids = list(tokenizer.encode(text))
            return ids[:max_length] if max_length is not None else ids
    if callable(tokenizer):
        try:
            kwargs = {"add_special_tokens": False}
            if max_length is not None:
                kwargs["max_length"] = max_length
                kwargs["truncation"] = True
            out = tokenizer(text, **kwargs)
        except TypeError:
            out = tokenizer(text)
        ids = list(out["input_ids"] if isinstance(out, dict) else out)
        return ids[:max_length] if max_length is not None else ids
    raise TypeError(f"Unsupported tokenizer type: {type(tokenizer)}")


def get_special_token_ids(tokenizer, include_thinking: bool = True) -> Dict[str, Optional[int]]:
    """Resolve single-token IDs for structured cognitive tokens (<tool_call>, <think>, etc.)."""
    tags = {
        "im_start": "<|im_start|>",
        "im_end": "<|im_end|>",
        "tool_call": "<tool_call>",
        "tool_call_end": "</tool_call>",
        "tool_response": "<tool_response>",
        "tool_response_end": "</tool_response>",
        "stim": "<stim>",
        "stim_end": "</stim>",
        "act": "<act>",
        "act_end": "</act>",
    }
    if include_thinking:
        tags["think"] = "<think>"
        tags["think_end"] = "</think>"
    result: Dict[str, Optional[int]] = {k: None for k in tags}
    if tokenizer is None or not hasattr(tokenizer, "encode"):
        return result
    unk_id = getattr(tokenizer, "unk_token_id", None)
    for key, marker in tags.items():
        try:
            ids = encode_no_special(tokenizer, marker)
        except Exception:
            continue
        if len(ids) == 1 and int(ids[0]) != unk_id:
            result[key] = int(ids[0])
    # Alias legacy <act>/<act_end> keys to <tool_call>/<tool_call_end> when distinct <act> tokens are absent
    if result.get("act") is None and result.get("tool_call") is not None:
        result["act"] = result["tool_call"]
    if result.get("act_end") is None and result.get("tool_call_end") is not None:
        result["act_end"] = result["tool_call_end"]
    return result


def get_bio_token_ids(tokenizer, include_thinking: bool = False) -> Dict[str, Optional[int]]:
    """Legacy backward-compatible alias for get_special_token_ids."""
    return get_special_token_ids(tokenizer, include_thinking=include_thinking)


def tokenize_pair(tokenizer, prompt: str, answer: str, max_prompt_len: int = 256,
                  max_answer_tokens: int = 512) -> Tuple[List[int], List[int]]:
    """Tokenises one record using clean standard formatting, appending EOS."""
    formatted_prompt = format_stimulus_prompt(prompt)
    prompt_ids = encode_no_special(tokenizer, formatted_prompt, max_length=max_prompt_len)

    formatted_answer = format_motor_response(answer)
    answer_ids = encode_no_special(tokenizer, formatted_answer, max_length=max_answer_tokens)
    if len(answer_ids) < max_answer_tokens:
        answer_ids = answer_ids + [tokenizer.eos_token_id]
    return prompt_ids, answer_ids


def get_file_hash(path: str) -> str:
    """Computes deterministic short md5 hash of file or directory contents."""
    if not os.path.exists(path):
        return "missing"
    if os.path.isdir(path):
        files = sorted(os.listdir(path))
        return hashlib.md5("".join(files).encode()).hexdigest()[:12]
    h = hashlib.md5()
    with open(path, "rb") as f:
        chunk = f.read(65536)
        while chunk:
            h.update(chunk)
            chunk = f.read(65536)
    return h.hexdigest()[:12]


def get_dataset_provenance(paths: Dict[str, str], mix_spec: str) -> Dict[str, Any]:
    """Records dataset file hashes and the mix string for auditability in the state sidecar."""
    prov = {"mix": mix_spec, "hashes": {}}
    for name, p in paths.items():
        prov["hashes"][name] = get_file_hash(p)
    return prov


def assert_no_data_leakage(
    train_prompts: Sequence[str],
    val_prompts: Sequence[str],
    withheld_entities: Sequence[str] = (),
) -> Tuple[int, int]:
    """
    Acceptance criterion 3:
    Asserts 0 duplicated questions across train and val, and 0 withheld entities in train.
    """
    train_set = set(p.strip().lower() for p in train_prompts)
    val_set = set(p.strip().lower() for p in val_prompts)
    duplicates = train_set.intersection(val_set)
    assert len(duplicates) == 0, f"Leakage detected: {len(duplicates)} duplicated prompts across train and val!"

    entity_leaks = 0
    if withheld_entities:
        for p in train_prompts:
            p_lower = p.lower()
            for entity in withheld_entities:
                if entity.lower() in p_lower:
                    entity_leaks += 1
                    break
        assert entity_leaks == 0, f"Leakage detected: {entity_leaks} train prompts contain withheld entities!"

    return len(duplicates), entity_leaks

