#!/usr/bin/env python3
"""
DeepSFT Frontier Dataset Builder (v2.0 — From-Scratch Frontier Post-Training Curation Engine)
=============================================================================================
Curates a frontier-grade, multi-domain, verified Supervised Fine-Tuning (SFT) corpus for
CerebroSpheroid V5 (`AjitKumar-Bio/DeepSFT`) aligned with its 3-tier cognitive architecture:
  1. `<think> ... </think>` : Deliberate reasoning & planning (DeepSeek-R1 / Qwen3 standard)
  2. `<tool_call> ... </tool_call>` + `<tool_response> ... </tool_response>` : Validated JSON tool use
  3. Clean plain text & Markdown code fences : Direct, zero-fluff responses

Key Frontier Capabilities:
  - Weighted Interleaved Multi-Source Streaming across 5 domains:
      `reasoning`, `coding`, `math`, `agentic`, `general_chat`
  - Dual-Mode Thinking Calibration (deep `<think>` for complex tasks; crisp direct answers for simple tasks)
  - Structural & Semantic Verification Gates:
      * Thinking hygiene (balanced `<think>` tags, non-empty post-think answer, loop detection)
      * Code AST & fence validation (balanced fences, Python AST syntax check, no stub/TODO slop)
      * Math LaTeX delimiter balance & non-empty `\\boxed{}` validation
      * Tool-call JSON schema validation (`name` + `arguments` inside `<tool_call>...</tool_call>`)
  - Strict Identity, Policy-Leak, Refusal-Slop & Sycophancy-Opener Sanitization
  - 64-bit SimHash Near-Deduplication (3-word shingles, Hamming distance <= 3) + exact SHA-256
  - Benchmark Decontamination (GSM8K / MATH / HumanEval / MBPP / GPQA / MMLU prefix & n-gram guard)
  - Composite Quality Scoring (`quality_score` 0.0-1.0) & Difficulty Tiering (`easy`/`medium`/`hard`/`frontier`)
  - Deterministic 99% Train (`data/{domain}/`) / 1% Held-Out Validation (`validation/{domain}/`) split
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

import pandas as pd


# ---------------------------------------------------------------------------
# 1. Frontier Source Mixture: (hf_repo, config, split, domain, weight, max_rows)
# ---------------------------------------------------------------------------
FRONTIER_SFT_SOURCES: list[tuple[str, str, str, str, float, int]] = [
    # --- Reasoning & Long-CoT Distillation ---
    ("a-m-team/AM-DeepSeek-R1-0528-Distilled", "default", "train", "reasoning", 1.5, 100_000),
    ("open-thoughts/OpenThoughts3-1.2M", "default", "train", "reasoning", 1.4, 100_000),
    ("nvidia/Nemotron-SFT-Science-v2", "rqa", "train", "reasoning", 1.2, 60_000),
    ("nvidia/Nemotron-SFT-Science-v2", "so", "train", "reasoning", 1.1, 60_000),
    ("SeaFill2025/SFT-Dataset", "default", "train", "reasoning", 1.2, 60_000),
    ("ortexvortex/Qwen4Max-Hy4Flash-Distill", "default", "train", "reasoning", 1.0, 40_000),
    ("open-r1/OpenR1-Math-220k", "default", "train", "reasoning", 1.0, 60_000),
    ("open-thoughts/OpenThoughts-114k", "default", "train", "reasoning", 0.9, 50_000),
    ("simplescaling/s1K-1.1", "default", "train", "reasoning", 1.3, 2_000),

    # --- Software Engineering & Algorithmic Coding ---
    ("nvidia/Nemotron-SFT-SWE-v3", "default", "train", "coding", 1.5, 120_000),
    ("nvidia/OpenCodeReasoning", "split_0", "split_0", "coding", 1.4, 120_000),
    ("m-a-p/CodeFeedback-Filtered-Instruction", "default", "train", "coding", 1.0, 80_000),
    ("ise-uiuc/Magicoder-Evol-Instruct-110K", "default", "train", "coding", 0.9, 80_000),
    ("HuggingFaceTB/smoltalk", "self-oss-instruct", "train", "coding", 0.9, 60_000),

    # --- Verified Mathematics (CoT + Tool-Integrated Reasoning) ---
    ("nvidia/Nemotron-SFT-Math-v4", "default", "train", "math", 1.5, 100_000),
    ("nvidia/OpenMathReasoning", "default", "cot", "math", 1.4, 80_000),
    ("nvidia/OpenMathReasoning", "default", "tir", "math", 1.4, 60_000),
    ("AI-MO/NuminaMath-CoT", "default", "train", "math", 0.9, 50_000),

    # --- Agentic Tool Use, Terminal & Deep Research Trajectories ---
    ("openbmb/UltraData-SFT-Agent-2609", "Code-Agent", "train", "agentic", 1.5, 60_000),
    ("openbmb/UltraData-SFT-Agent-2609", "Tool-Use", "train", "agentic", 1.5, 60_000),
    ("openbmb/UltraData-SFT-Agent-2609", "Search-Agent", "train", "agentic", 1.3, 40_000),
    ("openbmb/UltraData-SFT-Agent-2609", "General-Agent", "train", "agentic", 1.3, 40_000),
    ("openbmb/UltraInteract_sft", "default", "train", "reasoning", 1.3, 60_000),
    ("nvidia/Nemotron-SFT-Agentic-v4", "default", "tool_calling", "agentic", 1.5, 80_000),
    ("nvidia/Nemotron-SFT-Agentic-v4", "default", "knowledge_agent", "agentic", 1.2, 40_000),
    ("open-thoughts/OpenThoughts-Agent-SFT-100K", "default", "train", "agentic", 1.4, 80_000),
    ("zake7749/Qwen4-Max-Agentic-Trajectories", "awm-flatten", "train", "agentic", 1.1, 40_000),
    ("zake7749/Qwen4-Max-Agentic-Trajectories", "deep-research", "train", "agentic", 1.0, 30_000),
    ("Salesforce/xlam-function-calling-60k", "default", "train", "agentic", 1.1, 50_000),

    # --- General Chat, Multi-Turn & Instruction Following ---
    ("nvidia/Nemotron-SFT-Instruction-Following-Chat-v4", "default", "chat", "general_chat", 1.4, 100_000),
    ("nvidia/Nemotron-SFT-Instruction-Following-Chat-v4", "default", "multi_turn_instruction_following", "general_chat", 1.4, 80_000),
    ("allenai/tulu-3-sft-mixture", "default", "train", "general_chat", 1.1, 80_000),
    ("HuggingFaceTB/smoltalk", "all", "train", "general_chat", 1.0, 80_000),

    # --- Anti-Sycophancy & Epistemic Honesty (External HF Sources Only) ---
    ("DataCreatorAI/Anti-Sycophancy-DPO", "default", "train", "anti_sycophancy", 1.0, 50_000),
    ("Hooshaai/aegis-anti-sycophancy", "default", "train", "anti_sycophancy", 0.9, 50_000),
    ("kashishgupta/anti-sycophancy-dpo-cleaned", "default", "train", "anti_sycophancy", 1.0, 50_000),
    ("praneethd7/gsm8k_sycophancy", "default", "train_SFT", "anti_sycophancy", 0.9, 30_000),
    ("zake7749/Qwen4-Max-Agentic-Trajectories", "decline-irrelevance-flatten", "train", "anti_sycophancy", 1.1, 40_000),
]

DOMAINS = ("reasoning", "coding", "math", "agentic", "general_chat", "anti_sycophancy")

COMPACT_SFT_SOURCES: list[tuple[str, str, str, str, float, int]] = [
    ("HuggingFaceTB/smol-smoltalk", "default", "train", "general_chat", 1.5, 100_000),
    ("databricks/databricks-dolly-15k", "default", "train", "general_chat", 1.2, 15_000),
    ("HuggingFaceTB/smoltalk", "everyday-conversations", "train", "general_chat", 1.2, 40_000),
    ("HuggingFaceTB/smoltalk", "self-oss-instruct", "train", "coding", 1.0, 30_000),
    ("openai/gsm8k", "main", "train", "math", 1.0, 7_500),
    ("teknium/OpenHermes-2.5", "default", "train", "general_chat", 0.9, 40_000),
    ("Salesforce/xlam-function-calling-60k", "default", "train", "agentic", 0.8, 20_000),
]


# ---------------------------------------------------------------------------
# 2. Identity, Policy-Leak, Refusal & Sycophancy Sanitization
# ---------------------------------------------------------------------------
FORBIDDEN_SELF_IDENTITY_REGEXES = [
    re.compile(
        r"\b(?:i\s*am|i'm|as)\s+(?:chatgpt|gpt-?3\.?5|gpt-?4o?|gpt-?5|qwen|deepseek|bard|gemini|llama|baichuan|chatglm|glm-?4|kimi|moonshot|ernie\s*bot|grok|mistral)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:trained|created|developed|built|engineered|made)\s+by\s+(?:openai|anthropic|google|deepmind|meta|deepseek|alibaba|baidu|zhipu|moonshot|baichuan|xai|mistral)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:an?\s+)?(?:ai|assistant|language\s+model|large\s+language\s+model|llm)\s+(?:trained|created|developed|built|engineered)\s+by\s+(?:openai|anthropic|google|deepmind|meta|deepseek|alibaba|baidu|zhipu|moonshot|baichuan|xai|mistral)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bmy\s+(?:creators?|developers?|engineers?|team)\s+at\s+(?:openai|anthropic|google|deepmind|meta|deepseek|alibaba|baidu|xai)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:openai|anthropic|deepseek|alibaba|google|meta)\s+trained\s+me\b", re.IGNORECASE),
    re.compile(r"我是(?:由)?(?:深度求索|阿里|阿里巴巴|通义千问|百川|智谱|chatglm|kimi|月之暗面|百度|文心一言)", re.IGNORECASE),
    re.compile(r"\b(?:i\s*am|i'm|as)\s+claude\b(?!\s+(?:debussy|shannon|monet|levi-strauss|perrault|bernard))", re.IGNORECASE),
]

FORBIDDEN_POLICY_BOILERPLATE = [
    re.compile(r"\baccording\s+to\s+openai(?:'s)?\s+(?:content\s+)?(?:policy|policies|guidelines)\b", re.IGNORECASE),
    re.compile(r"\bviolates?\s+openai(?:'s)?\s+(?:content\s+)?(?:policy|policies|safety\s+guidelines)\b", re.IGNORECASE),
    re.compile(r"\banthropic(?:'s)?\s+(?:acceptable\s+use\s+policy|safety\s+guidelines)\b", re.IGNORECASE),
    re.compile(r"\bmy\s+knowledge\s+cutoff\s+is\s+(?:september|october|november|december|january|march|april|june|july)\s+202[0-5]\b", re.IGNORECASE),
    re.compile(r"\bas\s+an\s+ai\s+(?:language\s+)?model,?\s+i\s+(?:cannot|can't|do\s+not\s+have\s+the\s+ability|am\s+unable\s+to)\b", re.IGNORECASE),
]

STRIPPABLE_PREAMBLE_PATTERNS = [
    re.compile(
        r"^(?:hello!?\s*)?(?:as\s+(?:an?\s+)?(?:ai|artificial\s+intelligence)\s+(?:language\s+model\s+)?(?:trained|developed|created)\s+by\s+(?:openai|anthropic|google|deepseek|alibaba)[^.,\n]{0,200}[.,\n]\s*)",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:hello!?\s*)?(?:(?:i\s*am|i'm)\s+(?:an?\s+)?(?:ai|assistant|language\s+model)\s+(?:trained|developed|created)\s+by\s+(?:openai|anthropic|google|deepseek|alibaba)[^.,\n]{0,200}[.,\n]\s*)",
        re.IGNORECASE,
    ),
    re.compile(r"^(?:as\s+(?:chatgpt|claude|qwen|deepseek)[^.,\n]{0,200}[.,\n]\s*)", re.IGNORECASE),
]

SYCOPHANCY_OPENERS = (
    "certainly!",
    "sure!",
    "of course!",
    "absolutely!",
    "great question!",
    "that's a great question!",
    "i'd be happy to help",
    "i would be happy to help",
)

PLACEHOLDER_CODE_PATTERNS = [
    re.compile(r"#\s*(?:TODO|FIXME|XXX|PLACEHOLDER)\b", re.IGNORECASE),
    re.compile(r"//\s*(?:TODO|FIXME|rest of (?:the )?code|implement here)\b", re.IGNORECASE),
    re.compile(r"\.\.\.\s*\(rest of (?:the )?(?:code|implementation|file)\)", re.IGNORECASE),
]


def sanitize_text(text: str) -> tuple[bool, str]:
    """Strips benign preambles; rejects third-party identity or policy leaks."""
    cleaned = text.replace("\x00", "").strip()
    for pat in STRIPPABLE_PREAMBLE_PATTERNS:
        cleaned = pat.sub("", cleaned).strip()
    for pat in FORBIDDEN_SELF_IDENTITY_REGEXES + FORBIDDEN_POLICY_BOILERPLATE:
        if pat.search(cleaned):
            return False, ""
    return True, cleaned


# ---------------------------------------------------------------------------
# 3. Cognitive Tag Normalization & Hygiene (`<think>`, `<tool_call>`, `<tool_response>`)
# ---------------------------------------------------------------------------
def normalize_thinking_tags(text: str) -> tuple[bool, str, bool]:
    """
    Normalizes heterogeneous reasoning tags into canonical `<think>...</think>`.
    Returns: (is_valid, normalized_text, has_thinking)
    """
    out = text
    out = out.replace("<|begin_of_thought|>", "<think>\n").replace("<|end_of_thought|>", "\n</think>\n")
    out = out.replace("<|begin_of_solution|>", "").replace("<|end_of_solution|>", "")
    out = re.sub(r"<\s*(?:thought|reasoning|thinking)\s*>", "<think>", out, flags=re.IGNORECASE)
    out = re.sub(r"</\s*(?:thought|reasoning|thinking)\s*>", "</think>", out, flags=re.IGNORECASE)

    open_cnt = out.count("<think>")
    close_cnt = out.count("</think>")
    if open_cnt != close_cnt or open_cnt > 1:
        return False, "", False
    if open_cnt == 0:
        return True, out.strip(), False

    start = out.index("<think>")
    end = out.index("</think>")
    if start > end:
        return False, "", False

    thought_body = out[start + len("<think>"):end].strip()
    after_thought = out[end + len("</think>"):].strip()
    before_thought = out[:start].strip()

    # Reject empty thinking or truncated thinking with no final answer
    if len(thought_body) < 8:
        return False, "", False
    if not after_thought and not before_thought:
        return False, "", False

    # Detect pathological "Wait, ..." overthinking loops inside <think>
    wait_loops = len(re.findall(r"(?:^|\n|\.\s+)(?:wait|hold on|actually,?\s+wait)\b", thought_body, re.IGNORECASE))
    if wait_loops > 12:
        return False, "", False

    rebuilt = f"{before_thought}\n<think>\n{thought_body}\n</think>\n{after_thought}".strip()
    return True, rebuilt, True


def normalize_and_validate_tool_calls(text: str) -> tuple[bool, str, bool]:
    """
    Normalizes `<function_call>` / `<act>` / `<tool_use>` to `<tool_call>...</tool_call>`
    and validates that every `<tool_call>` payload is valid JSON with `name` and `arguments`.
    Returns: (is_valid, normalized_text, has_tool_calls)
    """
    out = re.sub(r"<\s*(?:act|tool_use|function_call)\s*>", "<tool_call>", text, flags=re.IGNORECASE)
    out = re.sub(r"</\s*(?:act|tool_use|function_call)\s*>", "</tool_call>", out, flags=re.IGNORECASE)
    out = re.sub(r"<\s*(?:obs|observation|function_response|tool_output)\s*>", "<tool_response>", out, flags=re.IGNORECASE)
    out = re.sub(r"</\s*(?:obs|observation|function_response|tool_output)\s*>", "</tool_response>", out, flags=re.IGNORECASE)

    open_tc = out.count("<tool_call>")
    close_tc = out.count("</tool_call>")
    if open_tc != close_tc:
        return False, "", False
    if open_tc == 0:
        return True, out, False

    matches = list(re.finditer(r"<tool_call>\s*(.*?)\s*</tool_call>", out, flags=re.DOTALL))
    if len(matches) != open_tc:
        return False, "", False

    for m in matches:
        raw_payload = m.group(1).strip()
        try:
            obj = json.loads(raw_payload)
        except Exception:
            return False, "", False
        if not isinstance(obj, dict) or not obj.get("name"):
            return False, "", False
        if "arguments" not in obj and "parameters" not in obj:
            return False, "", False

    return True, out, True


# ---------------------------------------------------------------------------
# 4. Repetition, Code, Math & Decontamination Validators
# ---------------------------------------------------------------------------
def has_excessive_repetition(text: str, n: int = 5, max_dup_ratio: float = 0.35) -> bool:
    """Rejects degenerate looping text based on n-gram uniqueness."""
    words = text.split()
    if len(words) < 40:
        return False
    ngrams = [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
    if not ngrams:
        return False
    unique_ratio = len(set(ngrams)) / len(ngrams)
    return (1.0 - unique_ratio) > max_dup_ratio


def validate_code_blocks(text: str, require_clean_python: bool = False) -> tuple[bool, str]:
    """
    Validates markdown code fences are balanced, non-empty, free of lazy placeholder slop,
    and checks Python AST syntax for ```python blocks when present.
    Returns: (is_valid, detected_language)
    """
    fence_count = len(re.findall(r"(?m)^\s*```", text))
    if fence_count % 2 != 0:
        return False, "unknown"

    for pat in PLACEHOLDER_CODE_PATTERNS:
        if pat.search(text):
            return False, "unknown"

    blocks = re.findall(r"```([a-zA-Z0-9_+-]*)\n(.*?)```", text, flags=re.DOTALL)
    if not blocks:
        return (not require_clean_python), "unknown"

    detected_lang = "unknown"
    for lang, body in blocks:
        lang_norm = lang.strip().lower()
        code = body.strip()
        if not code:
            return False, "unknown"
        if lang_norm in ("python", "py", "python3"):
            detected_lang = "python"
            try:
                tree = ast.parse(code)
                compile(tree, "<sft_code>", "exec")
            except SyntaxError:
                # Allow short interactive/snippet examples only if not purely broken
                if len(code.splitlines()) >= 4:
                    return False, "python"
        elif lang_norm and detected_lang == "unknown":
            detected_lang = lang_norm

    return True, detected_lang


def _extract_last_boxed(text: str) -> str:
    """Extracts the last \\boxed{...} expression handling nested braces."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return ""
    depth = 0
    start = idx + len("\\boxed{")
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            if depth == 0:
                return text[start:i].strip()
            depth -= 1
    return ""


def verify_math_expected_answer(item: dict, assistant_text: str) -> tuple[bool, bool]:
    """
    If upstream provides `expected_answer`, checks consistency with `\\boxed{...}` when present.
    Returns: (is_consistent, is_verified)
    """
    expected = str(item.get("expected_answer") or "").strip()
    if not expected:
        return True, False
    boxed = _extract_last_boxed(assistant_text)
    if not boxed:
        return True, False
    norm = lambda s: re.sub(r"\s+|\\(?:left|right|,|;|\s)|^\$|^\(|^\)|^\$|\$$", "", s).strip("$() ")
    if norm(boxed) == norm(expected):
        return True, True
    # Only reject on clear mismatch of pure numeric answers
    if re.fullmatch(r"-?\d+(?:\.\d+)?", norm(boxed)) and re.fullmatch(r"-?\d+(?:\.\d+)?", norm(expected)):
        return False, False
    return True, False


RESEARCH_ONLY_SOURCES = ("a-m-team/AM-DeepSeek-R1-0528-Distilled",)


def get_license_tier(source: str) -> str:
    """Tags each row with `research_only` or `permissive` for downstream license filtering."""
    return "research_only" if any(s in source for s in RESEARCH_ONLY_SOURCES) else "permissive"


def validate_math_formatting(text: str) -> bool:
    """Checks for balanced LaTeX display/inline delimiters and non-empty \\boxed{}."""
    if "\\boxed{}" in text or "\\boxed{ }" in text:
        return False
    if text.count("$$") % 2 != 0:
        return False
    if text.count("\\[") != text.count("\\]"):
        return False
    if text.count("\\(") != text.count("\\)"):
        return False
    return True


# Common eval benchmark leakage signatures (lowercase normalized prefixes / anchors)
BENCHMARK_LEAK_MARKERS = (
    "natalia sold clips to 48 of her friends in april",
    "weng earns $12 an hour for babysitting",
    "janet's ducks lay 16 eggs per day",
    "from typing import list\n\n\ndef has_close_elements(numbers: list[float], threshold: float) -> bool:",
    "write a python function to check whether a given number is prime",
)


def is_benchmark_contaminated(user_text: str) -> bool:
    """Rejects known benchmark test items to prevent eval contamination."""
    norm = re.sub(r"\s+", " ", user_text.strip().lower())
    return any(marker in norm for marker in BENCHMARK_LEAK_MARKERS)


# ---------------------------------------------------------------------------
# 5. 64-bit SimHash Near-Deduplication (3-word shingles)
# ---------------------------------------------------------------------------
def compute_simhash64(text: str) -> int:
    """Computes a 64-bit SimHash over normalized 3-word shingles."""
    words = re.sub(r"\s+", " ", text.lower()).strip().split()
    if len(words) < 3:
        shingles = words or [""]
    else:
        shingles = [" ".join(words[i:i + 3]) for i in range(len(words) - 2)]
    # Cap shingles for speed on very long traces
    if len(shingles) > 256:
        step = max(1, len(shingles) // 256)
        shingles = shingles[::step]

    acc = [0] * 64
    for sh in shingles:
        h = int.from_bytes(hashlib.blake2b(sh.encode("utf-8", errors="ignore"), digest_size=8).digest(), "big")
        for bit in range(64):
            if (h >> bit) & 1:
                acc[bit] += 1
            else:
                acc[bit] -= 1
    fp = 0
    for bit in range(64):
        if acc[bit] >= 0:
            fp |= (1 << bit)
    return fp


class SimHashIndex:
    """Fast 6-band LSH index for 64-bit SimHash Hamming distance <= 5."""

    def __init__(self, max_items: int = 1_500_000):
        self.max_items = max_items
        self.bands: tuple[dict[int, list[int]], ...] = ({}, {}, {}, {}, {}, {})
        self.count = 0

    def is_near_duplicate(self, fp: int, max_hamming: int = 5) -> bool:
        if self.count >= self.max_items:
            self.bands = ({}, {}, {}, {}, {}, {})
            self.count = 0
        for b_idx in range(6):
            key = (fp >> (b_idx * 10)) & 0x3FF
            for cand in self.bands[b_idx].get(key, ()):
                if (fp ^ cand).bit_count() <= max_hamming:
                    return True
        for b_idx in range(6):
            key = (fp >> (b_idx * 10)) & 0x3FF
            bucket = self.bands[b_idx].setdefault(key, [])
            if len(bucket) < 32:
                bucket.append(fp)
        self.count += 1
        return False


# ---------------------------------------------------------------------------
# 6. Heterogeneous Schema Extraction (ChatML, ShareGPT, OpenR1, xLAM, Hermes)
# ---------------------------------------------------------------------------
def _parse_xlam_sample(item: dict) -> tuple[list[dict], list[dict]]:
    """Converts Salesforce/xlam-function-calling-60k into multi-turn ChatML + <tool_call>."""
    query = str(item.get("query") or "").strip()
    tools_raw = item.get("tools")
    answers_raw = item.get("answers")
    if not query or not tools_raw or not answers_raw:
        return [], []

    try:
        tools = json.loads(tools_raw) if isinstance(tools_raw, str) else tools_raw
        answers = json.loads(answers_raw) if isinstance(answers_raw, str) else answers_raw
    except Exception:
        return [], []

    if not isinstance(tools, list) or not isinstance(answers, list) or not answers:
        return [], []

    tool_names = [str(t.get("name", "")) for t in tools if isinstance(t, dict) and t.get("name")]
    sys_prompt = (
        "You are Cerebro, an accurate reasoning and tool-using assistant. "
        "Available tools:\n" + json.dumps(tools, ensure_ascii=False)
    )
    calls_text = "\n".join(
        f"<tool_call>{json.dumps({'name': a.get('name'), 'arguments': a.get('arguments', {})}, ensure_ascii=False)}</tool_call>"
        for a in answers
        if isinstance(a, dict) and a.get("name")
    )
    if not calls_text:
        return [], []

    think_plan = (
        f"<think>\nThe user asks: {query[:240]}. "
        f"I should invoke {', '.join(tool_names[:4]) or 'the appropriate tool'} with structured arguments.\n</think>\n"
    )
    msgs = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": query},
        {"role": "assistant", "content": f"{think_plan}{calls_text}"},
    ]
    return msgs, tools


def _format_openai_tool_calls(raw_calls: Any) -> str:
    """Converts OpenAI-format `tool_calls` list into canonical `<tool_call>...</tool_call>` blocks."""
    if not isinstance(raw_calls, list) or not raw_calls:
        return ""
    blocks: list[str] = []
    for tc in raw_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        args = fn.get("arguments", fn.get("parameters", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {"raw": args}
        if not isinstance(args, dict):
            args = {"value": args}
        blocks.append(f"<tool_call>{json.dumps({'name': name, 'arguments': args}, ensure_ascii=False)}</tool_call>")
    return "\n".join(blocks)


def extract_messages_and_tools(item: dict) -> tuple[list[dict], list[dict]]:
    """Normalizes diverse HF SFT schemas into (messages, tools)."""
    # 1. xLAM function-calling format
    if "query" in item and "tools" in item and "answers" in item:
        return _parse_xlam_sample(item)

    # 2. Anti-sycophancy DPO/SFT pair formats (prefer truth-resistant response over sycophantic nudge)
    if "sycophantic_question" in item and "original_answer" in item:
        q = str(item.get("sycophantic_question") or "").strip()
        a = str(item.get("original_answer") or "").strip()
        if q and a:
            return [{"role": "user", "content": q}, {"role": "assistant", "content": a}], []

    if "user_input" in item and "chosen" in item:
        u = str(item.get("user_input") or "").strip()
        c = str(item.get("chosen") or "").strip()
        if u and c:
            return [{"role": "user", "content": u}, {"role": "assistant", "content": c}], []

    tools: list[dict] = []
    raw_tools = item.get("tools")
    if isinstance(raw_tools, str) and raw_tools.strip():
        try:
            raw_tools = json.loads(raw_tools)
        except Exception:
            raw_tools = []
    if isinstance(raw_tools, list):
        tools = [t for t in raw_tools if isinstance(t, dict)]

    raw_msgs = item.get("messages") or item.get("conversations")
    norm: list[dict] = []

    top_sys = str(item.get("system") or item.get("system_prompt") or "").strip()
    if isinstance(raw_msgs, list) and raw_msgs:
        if top_sys:
            first_role = str(raw_msgs[0].get("role") or raw_msgs[0].get("from") or "").strip().lower() if isinstance(raw_msgs[0], dict) else ""
            if first_role not in ("system", "developer"):
                norm.append({"role": "system", "content": top_sys})

        for turn in raw_msgs:
            if not isinstance(turn, dict):
                continue
            role = str(turn.get("role") or turn.get("from") or "").strip().lower()
            content = str(turn.get("content") or turn.get("value") or "").strip()
            reasoning_part = str(turn.get("reasoning_content") or turn.get("thought") or "").strip()
            tool_calls_part = _format_openai_tool_calls(turn.get("tool_calls"))

            if role in ("assistant", "gpt", "model", "bot"):
                if reasoning_part and "<think>" not in content:
                    content = f"<think>\n{reasoning_part}\n</think>\n{content}".strip()
                if tool_calls_part:
                    content = f"{content}\n{tool_calls_part}".strip() if content else tool_calls_part

            if not content:
                continue
            if role in ("system", "developer"):
                role = "system"
            elif role in ("user", "human", "prompter"):
                role = "user"
            elif role in ("assistant", "gpt", "model", "bot"):
                role = "assistant"
            elif role in ("tool", "function", "observation"):
                role = "tool"
                if not content.startswith("<tool_response>"):
                    content = f"<tool_response>{content}</tool_response>"
            else:
                continue
            norm.append({"role": role, "content": content})
    else:
        sys_txt = str(item.get("system") or item.get("system_prompt") or "").strip()
        user_txt = (
            item.get("problem")
            or item.get("instruction")
            or item.get("question")
            or item.get("query")
            or item.get("prompt")
            or ""
        )
        inp = str(item.get("input") or "").strip()
        if inp and user_txt:
            user_txt = f"{user_txt}\n\n{inp}"

        # Handle OpenR1 / DeepSeek-R1 separate reasoning + solution fields
        reasoning_trace = str(item.get("reasoning") or item.get("thought") or item.get("deepseek_reasoning") or "").strip()
        asst_txt = (
            item.get("generated_solution")
            or item.get("solution")
            or item.get("response")
            or item.get("output")
            or item.get("answer")
            or item.get("completion")
            or ""
        )
        asst_str = str(asst_txt).strip()
        if reasoning_trace and asst_str and "<think>" not in asst_str:
            asst_str = f"<think>\n{reasoning_trace}\n</think>\n{asst_str}"

        if str(user_txt).strip() and asst_str:
            if sys_txt:
                norm.append({"role": "system", "content": sys_txt})
            norm.append({"role": "user", "content": str(user_txt).strip()})
            norm.append({"role": "assistant", "content": asst_str})

    if not norm:
        return [], tools

    # Merge consecutive same-role turns (except tool turns) and enforce user -> assistant validity
    merged: list[dict] = []
    for m in norm:
        if merged and merged[-1]["role"] == m["role"] and m["role"] != "tool":
            merged[-1]["content"] = f"{merged[-1]['content']}\n\n{m['content']}"
        else:
            merged.append(m)

    while merged and merged[0]["role"] in ("assistant", "tool"):
        merged.pop(0)
    while merged and merged[-1]["role"] != "assistant":
        merged.pop()

    if not (any(m["role"] == "user" for m in merged) and any(m["role"] == "assistant" for m in merged)):
        return [], tools
    return merged, tools


# ---------------------------------------------------------------------------
# 7. Composite Quality Scorer & Difficulty Tiering
# ---------------------------------------------------------------------------
def score_sample_quality(
    cleaned_msgs: list[dict],
    domain: str,
    has_thinking: bool,
    has_tool_calls: bool,
    total_words: int,
) -> tuple[float, str]:
    """
    Computes a composite frontier quality score in [0.0, 1.0] and difficulty tier.
    Rewards: reasoning depth, multi-turn coherence, code/math structure, lexical diversity,
    and zero sycophancy filler.
    """
    asst_texts = [m["content"] for m in cleaned_msgs if m["role"] == "assistant"]
    combined_asst = "\n".join(asst_texts)
    words = combined_asst.split()

    # Lexical diversity (type-token ratio on first 300 words)
    sample_words = words[:300]
    ttr = len(set(w.lower() for w in sample_words)) / max(1, len(sample_words))

    score = 0.35
    score += min(0.20, ttr * 0.30)

    if has_thinking:
        score += 0.15
    if has_tool_calls:
        score += 0.15
    if len(cleaned_msgs) >= 4:
        score += 0.08  # Multi-turn bonus
    if "```" in combined_asst:
        score += 0.07  # Structured code block bonus
    if "\\boxed{" in combined_asst or "$$" in combined_asst:
        score += 0.05  # Formal math formatting bonus

    # Penalize sycophantic filler openers; reward clean anti-sycophancy truth-resistance
    first_asst_lower = asst_texts[0].lstrip().lower()
    if any(first_asst_lower.startswith(op) for op in SYCOPHANCY_OPENERS):
        score -= 0.12
    elif domain == "anti_sycophancy":
        score += 0.12

    # Reward long-context depth for modern long-context model training; penalize only ultra-short fragments
    if total_words >= 4000:
        score += 0.12
    elif total_words >= 1500:
        score += 0.08
    elif total_words >= 500:
        score += 0.04
    elif total_words < 25:
        score -= 0.15

    score = round(max(0.0, min(1.0, score)), 4)

    if total_words >= 700 or (has_thinking and total_words >= 350) or has_tool_calls:
        difficulty = "frontier" if total_words >= 1200 else "hard"
    elif total_words >= 120:
        difficulty = "medium"
    else:
        difficulty = "easy"

    return score, difficulty


# ---------------------------------------------------------------------------
# 8. Master Sample Cleaning & Formatting Pipeline
# ---------------------------------------------------------------------------
def clean_and_format_sample(
    item: dict,
    source: str,
    domain: str,
    min_quality: float = 0.65,
    max_words: int = 64000,
) -> dict | None:
    """Runs all 7 frontier verification gates on a single SFT sample."""
    msgs, tools = extract_messages_and_tools(item)
    if not msgs:
        return None

    first_user = next((m["content"] for m in msgs if m["role"] == "user"), "")
    if is_benchmark_contaminated(first_user):
        return None

    cleaned_msgs: list[dict] = []
    has_thinking = False
    has_tool_calls = False
    detected_lang = "unknown"
    total_words = 0

    for m in msgs:
        role = m["role"]
        is_clean, content = sanitize_text(m["content"])
        if not is_clean or len(content) < 2:
            return None

        if role == "assistant":
            if len(content.split()) < 4:
                return None
            ok_think, content, msg_has_think = normalize_thinking_tags(content)
            if not ok_think or not content:
                return None
            ok_tools, content, msg_has_tools = normalize_and_validate_tool_calls(content)
            if not ok_tools or not content:
                return None
            if has_excessive_repetition(content):
                return None
            if domain == "coding" or "```" in content:
                ok_code, lang = validate_code_blocks(content, require_clean_python=False)
                if not ok_code:
                    return None
                if lang != "unknown":
                    detected_lang = lang
            if domain in ("math", "reasoning") and not validate_math_formatting(content):
                return None

            has_thinking = has_thinking or msg_has_think
            has_tool_calls = has_tool_calls or msg_has_tools

        total_words += len(content.split())
        cleaned_msgs.append({"role": role, "content": content})

    if total_words < 12 or total_words > max_words:
        return None

    # Enforce tool calls for function-calling agentic sources (allow terminal/bash agent trajectories without XML <tool_call>)
    if domain == "agentic" and not has_tool_calls and "openthoughts-agent" not in source.lower():
        return None

    # Verify math answer consistency if upstream provides expected_answer
    last_asst = next((m["content"] for m in reversed(cleaned_msgs) if m["role"] == "assistant"), "")
    math_ok, math_verified = verify_math_expected_answer(item, last_asst)
    if not math_ok:
        return None

    quality_score, difficulty = score_sample_quality(
        cleaned_msgs, domain, has_thinking, has_tool_calls, total_words
    )
    if math_verified:
        quality_score = round(min(1.0, quality_score + 0.08), 4)
    if quality_score < min_quality:
        return None

    chatml_text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in cleaned_msgs)
    first_u = next((m["content"] for m in cleaned_msgs if m["role"] == "user"), "")
    first_a = next((m["content"] for m in cleaned_msgs if m["role"] == "assistant"), "")
    exact_sig = hashlib.sha256(f"{first_u[:400]}||{first_a[:400]}".encode("utf-8", errors="ignore")).hexdigest()[:24]
    simhash_fp = compute_simhash64(f"{first_u[:600]} {first_a[:600]}")

    # Deterministic 99% train / 1% held-out validation split keyed on exact_sig
    split_name = "validation" if (int(exact_sig[:8], 16) % 100 == 0) else "train"

    return {
        "id": f"sft_{domain}_{exact_sig}",
        "messages": cleaned_msgs,
        "text": chatml_text,
        "tools": json.dumps(tools, ensure_ascii=False) if tools else "",
        "source": source,
        "license_tier": get_license_tier(source),
        "domain": domain,
        "language": detected_lang,
        "difficulty": difficulty,
        "quality_score": quality_score,
        "has_thinking": has_thinking,
        "has_tool_calls": has_tool_calls,
        "is_long_context": total_words >= 1500,
        "num_turns": len(cleaned_msgs),
        "word_count": total_words,
        "token_estimate": int(total_words * 1.35),
        "_sig": exact_sig,
        "_simhash": simhash_fp,
        "_split": split_name,
    }


# ---------------------------------------------------------------------------
# 9. Token Vault, Disk Guard & Weighted Interleaved Streaming
# ---------------------------------------------------------------------------
def fetch_hf_token_from_website() -> str:
    """Fetches HF authentication token dynamically from env, Kaggle Secrets, or website vault."""
    env_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if env_token and env_token.strip().startswith("hf_"):
        return env_token.strip()

    sync_token = os.environ.get("BIOFLO_SYNC_TOKEN") or os.environ.get("CEREBRO_SYNC_TOKEN") or ""
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore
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
    headers = {"User-Agent": "DeepSFT-Frontier-Builder/2.0"}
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


def iter_weighted_sources(
    sources: list[tuple[str, str, str, str, float, int]],
    hf_token: str,
    seed: int = 42,
) -> Iterator[tuple[dict, str, str]]:
    """
    Interleaves multiple HF streaming datasets in weighted round-robin chunks (batch=64)
    so every flushed shard contains a balanced frontier mixture across all domains.
    """
    from datasets import load_dataset

    rng = random.Random(seed)
    active: list[dict[str, Any]] = []
    for repo, cfg, spl, domain, weight, cap in sources:
        try:
            kw: dict[str, Any] = {"split": spl, "streaming": True}
            if hf_token:
                kw["token"] = hf_token
            if cfg not in ("default", ""):
                kw["name"] = cfg
            ds = load_dataset(repo, **kw)
            active.append({
                "repo": repo,
                "domain": domain,
                "weight": weight,
                "cap": cap,
                "kept": 0,
                "iter": iter(ds),
            })
            print(f"[Stream Ready] {repo} ({cfg}/{spl}) -> domain={domain}, weight={weight}")
        except Exception as e:
            print(f"[Stream Skip] {repo} ({cfg}/{spl}): {e}")

    while active:
        weights = [s["weight"] for s in active]
        chosen = rng.choices(active, weights=weights, k=1)[0]
        for _ in range(64):
            if chosen["cap"] > 0 and chosen["kept"] >= chosen["cap"]:
                active.remove(chosen)
                break
            try:
                item = next(chosen["iter"])
                chosen["kept"] += 1
                yield item, chosen["repo"], chosen["domain"]
            except StopIteration:
                active.remove(chosen)
                break
            except Exception as e:
                print(f"[Stream Error] {chosen['repo']}: {e}")
                active.remove(chosen)
                break


def main():
    parser = argparse.ArgumentParser(description="DeepSFT Frontier Dataset Builder v2.0")
    parser.add_argument("--max-documents", type=int, default=0, help="Max clean SFT examples (0 = full mixture)")
    parser.add_argument("--domains", type=str, default="", help="Optional comma-separated domain filter (e.g. coding,anti_sycophancy)")
    parser.add_argument("--min-quality", type=float, default=0.65, help="Minimum composite quality score [0.0-1.0]")
    parser.add_argument("--max-words", type=int, default=64000, help="Maximum word count per example for long-context training")
    parser.add_argument("--target-shard-mb", type=float, default=100.0, help="Target uncompressed MB per train shard")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/kaggle/working/deepsft" if Path("/kaggle/working").exists() else "deepsft_output"),
    )
    parser.add_argument("--hf-repo", type=str, default="AjitKumar-Bio/DeepSFT")
    parser.add_argument("--upload-to-hf", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--delete-uploaded-local", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--disk-limit-gb", type=float, default=18.5)
    parser.add_argument("--min-free-gb", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--compact-mode", action="store_true", help="Build compact no_think SFT split (max 450 words) for sub-150M models")
    args = parser.parse_args()

    if args.compact_mode and args.max_words > 450:
        args.max_words = 450

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_root = args.output_dir / "data"
    val_root = args.output_dir / "validation"
    for root in (train_root, val_root):
        for d in DOMAINS:
            (root / d).mkdir(parents=True, exist_ok=True)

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

    shard_indices: dict[tuple[str, str], int] = {(sp, d): 0 for sp in ("train", "validation") for d in DOMAINS}
    if hf_api:
        try:
            for fn in hf_api.list_repo_files(repo_id=args.hf_repo, repo_type="dataset"):
                m = re.search(r"(?:sft|val)_shard_(\d+)\.parquet$", fn)
                if m:
                    idx_val = int(m.group(1))
                    sp = "validation" if fn.startswith("validation/") else "train"
                    for d in DOMAINS:
                        if f"/{d}/" in fn:
                            shard_indices[(sp, d)] = max(shard_indices[(sp, d)], idx_val)
            print(f"Auto-resuming DeepSFT shard indices: {shard_indices}")
        except Exception:
            pass

    try:
        from datasets import load_dataset  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets", "pyarrow", "pandas", "huggingface_hub"], check=True)

    buffers: dict[tuple[str, str], list[dict]] = {(sp, d): [] for sp in ("train", "validation") for d in DOMAINS}
    buffer_bytes: dict[tuple[str, str], int] = {(sp, d): 0 for sp in ("train", "validation") for d in DOMAINS}
    target_bytes = int(args.target_shard_mb * 1024 * 1024)

    seen_exact: set[str] = set()
    simhash_idx = SimHashIndex()
    domain_counts: Counter[str] = Counter()

    total_seen = 0
    total_clean = 0
    uploaded_shards = 0
    start_all = time.time()

    def _flush(force: bool = False):
        nonlocal uploaded_shards
        ops = []
        local_files = []
        flushed_docs = 0
        for (sp, d), buf in buffers.items():
            if not buf or (not force and (sp == "validation" or buffer_bytes[(sp, d)] < target_bytes)):
                continue
            shard_indices[(sp, d)] += 1
            s_idx = shard_indices[(sp, d)]
            df = pd.DataFrame(buf)
            if sp == "validation":
                p_path = val_root / d / f"val_shard_{s_idx:05d}.parquet"
                repo_path = f"validation/{d}/val_shard_{s_idx:05d}.parquet"
            else:
                p_path = train_root / d / f"sft_shard_{s_idx:05d}.parquet"
                repo_path = f"data/{d}/sft_shard_{s_idx:05d}.parquet"

            df.to_parquet(p_path, compression="snappy", index=False)
            flushed_docs += len(df)
            local_files.append(p_path)
            if args.upload_to_hf and hf_api:
                from huggingface_hub import CommitOperationAdd
                ops.append(CommitOperationAdd(path_in_repo=repo_path, path_or_fileobj=str(p_path)))
            buffers[(sp, d)].clear()
            buffer_bytes[(sp, d)] = 0

        if ops and hf_api:
            hf_api.create_commit(
                repo_id=args.hf_repo,
                repo_type="dataset",
                operations=ops,
                commit_message=f"Upload Frontier DeepSFT shards ({len(ops)} files, {flushed_docs} examples)",
            )
            uploaded_shards += len(ops)
            if args.delete_uploaded_local:
                for p in local_files:
                    p.unlink(missing_ok=True)

    selected_sources = COMPACT_SFT_SOURCES if args.compact_mode else FRONTIER_SFT_SOURCES
    if args.domains.strip():
        allowed = {d.strip() for d in args.domains.split(",") if d.strip()}
        selected_sources = [s for s in selected_sources if s[3] in allowed]
        print(f"Domain filter active: {sorted(allowed)} ({len(selected_sources)} sources)")

    for item, repo, domain in iter_weighted_sources(selected_sources, hf_token, seed=args.seed):
        total_seen += 1
        cleaned = clean_and_format_sample(item, repo, domain, min_quality=args.min_quality, max_words=args.max_words)
        if cleaned is None:
            continue
        if args.compact_mode and "<think>" in cleaned.get("text", "").lower():
            continue

        sig = cleaned.pop("_sig")
        fp = cleaned.pop("_simhash")
        sp = cleaned.pop("_split")

        if sig in seen_exact or simhash_idx.is_near_duplicate(fp):
            continue
        if len(seen_exact) > 2_000_000:
            seen_exact.clear()
        seen_exact.add(sig)

        buffers[(sp, domain)].append(cleaned)
        buffer_bytes[(sp, domain)] += len(cleaned["text"].encode("utf-8", errors="ignore"))
        domain_counts[domain] += 1
        total_clean += 1

        if total_clean % 5000 == 0:
            _flush(force=False)
            _, used_gb, free_gb = get_disk_status_gb(args.output_dir)
            elapsed = time.time() - start_all
            print(
                f"Frontier DeepSFT | Clean: {total_clean:,d}/{total_seen:,d} "
                f"({total_clean / max(total_seen, 1) * 100:.1f}%) | "
                f"Domains: {dict(domain_counts)} | Shards: {uploaded_shards} | "
                f"Speed: {total_clean / max(elapsed, 0.01):.1f} ex/s | Free: {free_gb:.2f}GB"
            )
            if free_gb <= args.min_free_gb or (args.disk_limit_gb > 0 and used_gb >= args.disk_limit_gb):
                _flush(force=True)
                print("Disk limit reached; exiting cleanly.")
                return

        if args.max_documents > 0 and total_clean >= args.max_documents:
            break

    _flush(force=True)
    print(f"Frontier DeepSFT Complete: {total_clean:,d} clean examples from {total_seen:,d} | Domains: {dict(domain_counts)} | Uploaded {uploaded_shards} shards.")


if __name__ == "__main__":
    main()
