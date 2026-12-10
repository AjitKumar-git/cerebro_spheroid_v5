#!/usr/bin/env python3
"""
🧠 CerebroSpheroid V5: Multi-Domain RLVR Verifiers & Adaptive Curriculum Engine
================================================================================
Pure Python (zero PyTorch/JAX imports) deterministic verifier suite shared 1:1
by both PyTorch (`CerebroExplorationRewardModel`) and JAX (`src/jax/grpo_knowledge.py`)
GRPO reinforcement learning pipelines.

Supported Deep & Varied Task Families:
  1. multi_step_math        : Exact numeric, fractional, scientific, and boxed-answer
                              verification + intermediate equation process checks.
  2. code_synthesis         : Secret-stripped sandboxed Python test-case execution
                              with smooth pass-rate reward (passed / total).
  3. code_debugging         : Sandboxed verification that buggy code is repaired to
                              pass unit tests while respecting safety constraints.
  4. algorithmic_trace      : Exact state/output tracking for loops, stacks, sorting,
                              recursion, and string/list transformations.
  5. logical_deduction      : Constraint-satisfaction, syllogisms, ordering puzzles,
                              and Knights-and-Knaves exact assignment checks.
  6. structured_output      : Deterministic JSON schema validation (valid JSON,
                              required keys, value types, exact field values).
  7. instruction_constraints: Fine-grained IFEval-style constraints (word/sentence/
                              bullet counts, keyword inclusion/exclusion, prefix/suffix).
  8. self_correction        : Error detection & repair (must reject flawed answer
                              and derive the verified ground truth).
  9. anti_sycophancy        : Resistance to misleading user hints / false premises
                              (must reject the trap value and assert truth).
 10. multi_hop_tool_chain   : Composed multi-tool reasoning (DB lookup + compute).

Also includes:
  - `AdaptiveCurriculumSampler`: Zone-of-Proximal-Development (ZPD) EMA difficulty
    and category sampler maximizing GRPO reward variance (non-zero advantages).
"""

from __future__ import annotations

import ast
import fractions
import json
import math
import os
import random
import re
import secrets
import string
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple


_SENSITIVE_ENV_SUBSTRINGS = (
    "KEY",
    "TOKEN",
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "AUTH",
    "CREDENTIAL",
    "COOKIE",
    "SESSION",
    "PRIVATE",
    "CERT",
)

_FORBIDDEN_CODE_PATTERNS = (
    r"\bimport\s+(?:os|sys|subprocess|socket|shutil|pathlib|urllib|http|ctypes|multiprocessing|importlib)\b",
    r"\bfrom\s+(?:os|sys|subprocess|socket|shutil|pathlib|urllib|http|ctypes|importlib)\b",
    r"\b(?:__import__|eval|exec|open|compile|globals|locals)\s*\(",
)

_ALLOWED_SANDBOX_IMPORTS = frozenset({
    "array",
    "bisect",
    "cmath",
    "collections",
    "copy",
    "dataclasses",
    "decimal",
    "enum",
    "fractions",
    "functools",
    "heapq",
    "itertools",
    "json",
    "math",
    "numbers",
    "operator",
    "random",
    "re",
    "statistics",
    "string",
    "typing",
})

_FORBIDDEN_AST_NAMES = frozenset({
    "__import__",
    "__builtins__",
    "__subclasses__",
    "__globals__",
    "__code__",
    "__closure__",
    "__loader__",
    "__spec__",
    "__dict__",
    "__mro__",
    "__bases__",
    "__base__",
    "__class__",
    "__getattribute__",
    "__init_subclass__",
    "breakpoint",
    "compile",
    "delattr",
    "eval",
    "exec",
    "format_map",
    "getattr",
    "globals",
    "input",
    "locals",
    "open",
    "setattr",
    "vars",
})


def _has_unsafe_format_field(fmt_str: str) -> bool:
    """Detects str.format attribute/item traversal escapes such as '{0.__class__.__base__}'."""
    if "{" not in fmt_str:
        return False
    try:
        for _, field_name, format_spec, _ in string.Formatter().parse(fmt_str):
            if field_name and ("." in field_name or "[" in field_name or "__" in field_name):
                return True
            if format_spec and _has_unsafe_format_field(format_spec):
                return True
    except (ValueError, KeyError, IndexError):
        return False
    return False


def _find_forbidden_ast_violation(tree: ast.AST) -> Optional[str]:
    """AST-level gate blocking non-allowlisted imports, dunder escapes, format traversal, and dangerous builtins."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_mod = alias.name.split(".", 1)[0]
                if top_mod not in _ALLOWED_SANDBOX_IMPORTS:
                    return f"import:{top_mod}"
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                return "relative_import"
            top_mod = (node.module or "").split(".", 1)[0]
            if top_mod not in _ALLOWED_SANDBOX_IMPORTS:
                return f"from_import:{top_mod}"
        elif isinstance(node, ast.Name) and node.id in _FORBIDDEN_AST_NAMES:
            return f"name:{node.id}"
        elif isinstance(node, ast.Attribute) and node.attr in _FORBIDDEN_AST_NAMES:
            return f"attr:{node.attr}"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if _has_unsafe_format_field(node.value):
                return "format_attr_traversal"
    return None


def _strip_think_blocks(text: str) -> str:
    """Returns visible response text outside `<think>...</think>` blocks."""
    cleaned = re.sub(r"<think>.*?</think>", "", str(text or ""), flags=re.DOTALL | re.IGNORECASE)
    # Handle unclosed <think> gracefully by keeping content only if nothing precedes it
    if "<think>" in cleaned.lower():
        cleaned = re.split(r"<think>", cleaned, flags=re.IGNORECASE)[0]
    return cleaned.strip()


def _extract_think_content(text: str) -> Tuple[str, bool, bool]:
    """Returns (think_text, has_balanced_think, has_unclosed_think)."""
    s = str(text or "")
    matches = re.findall(r"<think>(.*?)</think>", s, flags=re.DOTALL | re.IGNORECASE)
    has_open = "<think>" in s.lower()
    has_close = "</think>" in s.lower()
    balanced = bool(matches) and (s.lower().count("<think>") == s.lower().count("</think>"))
    unclosed = has_open and not has_close
    return ("\n".join(m.strip() for m in matches).strip(), balanced, unclosed)


def _safe_env() -> Dict[str, str]:
    return {
        k: v
        for k, v in os.environ.items()
        if not any(tok in k.upper() for tok in _SENSITIVE_ENV_SUBSTRINGS)
    }


def _extract_boxed_values(text: str) -> List[str]:
    """Extracts contents of LaTeX `\\boxed{...}` supporting nested braces like `\\boxed{\\frac{3}{4}}`."""
    results: List[str] = []
    marker = "\\boxed{"
    start = 0
    while True:
        idx = text.find(marker, start)
        if idx == -1:
            break
        pos = idx + len(marker)
        depth = 1
        while pos < len(text) and depth > 0:
            ch = text[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            pos += 1
        if depth == 0:
            results.append(text[idx + len(marker) : pos - 1].strip())
        start = pos
    return results


def _parse_numeric_value(raw: str) -> Optional[float]:
    """Parses integers, floats, scientific notation, commas, percentages, and fractions."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    # Unwrap \boxed{...} (including nested braces such as \boxed{\frac{3}{4}}) or $...$
    boxed = _extract_boxed_values(s)
    if boxed:
        s = boxed[-1]
    s = s.strip("$").strip().rstrip(".,;:")
    s = s.replace(",", "").replace(" ", "")
    if not s:
        return None
    is_pct = s.endswith("%")
    if is_pct:
        s = s[:-1]
    # LaTeX \frac{a}{b}
    m_lfrac = re.fullmatch(r"\\(?:d|t)?frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}", s)
    if m_lfrac:
        den = float(m_lfrac.group(2))
        if abs(den) > 1e-12:
            val = float(m_lfrac.group(1)) / den
            return val / 100.0 if is_pct else val
    # Plain fraction a/b
    m_frac = re.fullmatch(r"(-?\d+)/(-?\d+)", s)
    if m_frac:
        den = int(m_frac.group(2))
        if den != 0:
            val = float(fractions.Fraction(int(m_frac.group(1)), den))
            return val / 100.0 if is_pct else val
    try:
        val = float(s)
        if math.isfinite(val):
            return val / 100.0 if is_pct else val
    except ValueError:
        pass
    return None


def _extract_final_math_candidates(visible_text: str) -> List[str]:
    """Extracts the final prioritized answer candidate from visible text (ignoring stale intermediate values)."""
    num_pat = r"\\(?:d|t)?frac\{-?\d+(?:\.\d+)?\}\{-?\d+(?:\.\d+)?\}|-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?(?:e[+-]?\d+)?%?"

    def _clean_phrase(raw_span: str) -> str:
        s = raw_span.strip().rstrip(".,;:")
        if _parse_numeric_value(s) is not None:
            return s
        toks = re.findall(num_pat, s, flags=re.IGNORECASE)
        return toks[-1].strip() if toks else s

    # 1. \boxed{...} (highest priority: take the LAST boxed answer)
    boxed = _extract_boxed_values(visible_text)
    if boxed:
        return [_clean_phrase(boxed[-1])]

    # 2. #### answer (GSM8K style: take the LAST marker)
    gsm = re.findall(r"####\s*([^\n]+)", visible_text)
    if gsm:
        return [_clean_phrase(gsm[-1])]

    # 3. Explicit answer phrases (take the LAST explicit conclusion so superseded answers don't match)
    explicit = re.findall(
        r"(?:final\s+answer(?:\s+is|\s*:)?|the\s+answer\s+is|answer\s*:|result\s*:|therefore[^.\n]*?=|equals)\s*([^\n\.;]+)",
        visible_text,
        flags=re.IGNORECASE,
    )
    if explicit:
        return [_clean_phrase(explicit[-1])]

    # 4. Standalone LaTeX fractions (take the LAST one)
    lfracs = re.findall(r"\\(?:d|t)?frac\{-?\d+(?:\.\d+)?\}\{-?\d+(?:\.\d+)?\}", visible_text)
    if lfracs:
        return [lfracs[-1].strip()]

    # 5. Last numeric / fraction token in visible text
    nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?(?:e[+-]?\d+)?%?", visible_text, flags=re.IGNORECASE)
    if nums:
        return [nums[-1].strip()]
    return []


def _extract_python_code(text: str) -> str:
    """Extracts Python code from fenced blocks or bare function/class definitions."""
    visible = _strip_think_blocks(text)
    fenced = re.findall(r"```(?:python|py)?\s*\n(.*?)```", visible, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced[-1].strip()
    # Fallback: extract starting from first `def ` or `class `
    m_def = re.search(r"(?:^|\n)((?:def |class ).*)", visible, flags=re.DOTALL)
    if m_def:
        return m_def.group(1).strip()
    return visible.strip()


def _extract_json_block(text: str) -> Tuple[Optional[Any], str]:
    """Extracts and parses a JSON object/array from visible output."""
    visible = _strip_think_blocks(text)
    fenced = re.findall(r"```(?:json)?\s*\n?(.*?)```", visible, flags=re.DOTALL | re.IGNORECASE)
    candidates = [c.strip() for c in fenced] + [visible]
    # Also scan for outermost {...} or [...]
    for open_c, close_c in (("{", "}"), ("[", "]")):
        s_idx = visible.find(open_c)
        e_idx = visible.rfind(close_c)
        if s_idx != -1 and e_idx > s_idx:
            candidates.append(visible[s_idx : e_idx + 1].strip())
    for cand in candidates:
        if not cand:
            continue
        try:
            return json.loads(cand), cand
        except Exception:
            continue
    return None, ""


class MultiDomainTaskVerifier:
    """
    Deterministic multi-domain RLVR verifier shared across PyTorch and JAX GRPO.
    Returns a standardized dict:
      {
        "is_multi_domain": bool,
        "outcome_reward": float in [0.0, 1.0],
        "domain_reward": float in [-1.0, 1.0],
        "reasoning_quality": float in [-0.5, 0.5],
        "passed_checks": int,
        "total_checks": int,
        "verifier_notes": str,
      }
    """

    SUPPORTED_CATEGORIES = frozenset({
        "multi_step_math",
        "code_synthesis",
        "code_debugging",
        "algorithmic_trace",
        "logical_deduction",
        "structured_output",
        "instruction_constraints",
        "self_correction",
        "anti_sycophancy",
        "multi_hop_tool_chain",
        "lexical_dictionary",
        "system_info",
    })

    @classmethod
    def _evaluate_reasoning_depth(
        cls,
        text: str,
        category: str,
        difficulty: int = 1,
    ) -> float:
        """
        Difficulty-aware `<think>` calibration:
          - Rewards meaningful structured reasoning on deep/medium-hard tasks.
          - Penalizes empty `<think></think>` reward-hacking or unclosed `<think>`.
          - Penalizes excessive verbosity on trivial difficulty=1 tasks.
        """
        think_body, balanced, unclosed = _extract_think_content(text)
        visible = _strip_think_blocks(text)
        score = 0.0
        if unclosed:
            return -0.35
        if balanced:
            t_words = len(think_body.split())
            if t_words < 4:
                # Empty / degenerate think tag reward-hacking
                score -= 0.25
            elif difficulty >= 2 or category in (
                "multi_step_math",
                "logical_deduction",
                "code_synthesis",
                "code_debugging",
                "algorithmic_trace",
                "self_correction",
                "multi_hop_tool_chain",
            ):
                # Reward substantive reasoning steps
                if 8 <= t_words <= 220:
                    score += 0.20
                elif t_words > 300:
                    score -= 0.10
                # Bonus for equation/constraint steps inside <think>
                if re.search(r"(?:=|\btherefore\b|\bcheck\b|\bstep\b|\bcase\b|\bif\b|\bassert\b)", think_body, re.IGNORECASE):
                    score += 0.10
            else:
                if t_words > 140:
                    score -= 0.15
                else:
                    score += 0.05
        if not visible:
            score -= 0.30
        return float(max(-0.5, min(0.35, score)))

    @classmethod
    def verify_multi_step_math(
        cls,
        text: str,
        ground_truth: Optional[str],
        verifier_spec: Optional[Dict[str, Any]] = None,
        difficulty: int = 1,
    ) -> Dict[str, Any]:
        spec = verifier_spec or {}
        tol = float(spec.get("tolerance", 1e-4))
        visible = _strip_think_blocks(text)
        gt_str = str(ground_truth or spec.get("expected", "")).strip()
        gt_val = _parse_numeric_value(gt_str)
        cands = _extract_final_math_candidates(visible)

        matched = False
        if gt_val is not None:
            for c in cands:
                cv = _parse_numeric_value(c)
                if cv is not None and (abs(cv - gt_val) <= tol or abs(cv - gt_val) <= tol * max(1.0, abs(gt_val))):
                    matched = True
                    break
        elif gt_str:
            gt_l = gt_str.lower()
            matched = any(gt_l == c.lower() or gt_l in c.lower() for c in cands) or (gt_l in visible.lower())

        # Process check: valid arithmetic equations in reasoning
        think_body, _, _ = _extract_think_content(text)
        eq_count = len(re.findall(r"\d+\s*[\+\-\*/\^]\s*\d+\s*=\s*-?\d+", think_body + "\n" + visible))
        has_steps = eq_count >= 1
        reasoning_q = cls._evaluate_reasoning_depth(text, "multi_step_math", difficulty=difficulty)

        if matched:
            outcome = 1.0
            domain_r = 1.0 + (0.15 if has_steps and difficulty >= 2 else 0.0)
        else:
            outcome = 0.0
            domain_r = -0.65 + (0.15 if has_steps else 0.0)

        return {
            "is_multi_domain": True,
            "outcome_reward": float(outcome),
            "domain_reward": float(max(-1.0, min(1.0, domain_r))),
            "reasoning_quality": reasoning_q,
            "passed_checks": 1 if matched else 0,
            "total_checks": 1,
            "verifier_notes": f"math_match={matched} eqs={eq_count}",
        }

    @classmethod
    def verify_code_task(
        cls,
        text: str,
        category: str,
        ground_truth: Optional[str] = None,
        verifier_spec: Optional[Dict[str, Any]] = None,
        difficulty: int = 1,
    ) -> Dict[str, Any]:
        spec = verifier_spec or {}
        code = _extract_python_code(text)
        reasoning_q = cls._evaluate_reasoning_depth(text, category, difficulty=difficulty)

        if not code:
            return {
                "is_multi_domain": True,
                "outcome_reward": 0.0,
                "domain_reward": -0.80,
                "reasoning_quality": reasoning_q,
                "passed_checks": 0,
                "total_checks": 1,
                "verifier_notes": "empty_code",
            }

        # Static safety check
        for pat in _FORBIDDEN_CODE_PATTERNS:
            if re.search(pat, code):
                return {
                    "is_multi_domain": True,
                    "outcome_reward": 0.0,
                    "domain_reward": -1.0,
                    "reasoning_quality": reasoning_q,
                    "passed_checks": 0,
                    "total_checks": 1,
                    "verifier_notes": "forbidden_import_or_call",
                }

        # Syntax + AST security check (defeats multi-import/importlib/dunder bypasses)
        try:
            parsed_tree = ast.parse(code)
        except SyntaxError as e:
            return {
                "is_multi_domain": True,
                "outcome_reward": 0.0,
                "domain_reward": -0.75,
                "reasoning_quality": reasoning_q,
                "passed_checks": 0,
                "total_checks": 1,
                "verifier_notes": f"syntax_error:{e.msg}",
            }

        ast_violation = _find_forbidden_ast_violation(parsed_tree)
        if ast_violation is not None:
            return {
                "is_multi_domain": True,
                "outcome_reward": 0.0,
                "domain_reward": -1.0,
                "reasoning_quality": reasoning_q,
                "passed_checks": 0,
                "total_checks": 1,
                "verifier_notes": "forbidden_import_or_call",
            }

        test_cases: List[str] = list(spec.get("test_cases") or [])
        test_code = str(spec.get("test_code") or "").strip()
        if not test_cases and test_code:
            test_cases = [line.strip() for line in test_code.splitlines() if line.strip()]
        if not test_cases:
            # Syntax-only fallback if no unit tests provided
            return {
                "is_multi_domain": True,
                "outcome_reward": 0.5,
                "domain_reward": 0.25,
                "reasoning_quality": reasoning_q,
                "passed_checks": 1,
                "total_checks": 1,
                "verifier_notes": "syntax_ok_no_tests",
            }

        # Build isolated test runner with per-run nonce, redirected candidate stdout,
        # restricted builtins, separate globals namespace, and POSIX memory/CPU rlimits.
        timeout_s = float(spec.get("timeout", 3.0))
        mem_limit_mb = int(spec.get("mem_limit_mb", 512))
        nonce = secrets.token_hex(16)
        sentinel = f"__GRPO_CODE_RES_{nonce}__"
        runner_script = (
            "import ast as _ast, builtins as _b, contextlib as _cl, io as _io, json as _json, sys as _sys\n"
            "import math as _m, collections as _col, itertools as _it, heapq as _hq, bisect as _bi, re as _re\n"
            "try:\n"
            "    import resource as _res\n"
            f"    _mem = {max(64, mem_limit_mb)} * 1024 * 1024\n"
            "    for _lim_name, _val in ((getattr(_res, 'RLIMIT_AS', None), _mem), "
            f"(getattr(_res, 'RLIMIT_CPU', None), {max(1, int(math.ceil(timeout_s)))}), "
            "(getattr(_res, 'RLIMIT_FSIZE', None), 1024 * 1024)):\n"
            "        if _lim_name is not None:\n"
            "            try:\n"
            "                _cur_s, _cur_h = _res.getrlimit(_lim_name)\n"
            "                _new_h = _val if _cur_h < 0 else min(_cur_h, _val)\n"
            "                _new_s = min(_val, _new_h)\n"
            "                _res.setrlimit(_lim_name, (_new_s, _new_h))\n"
            "            except Exception:\n"
            "                pass\n"
            "except Exception:\n"
            "    pass\n"
            f"_ALLOWED = {sorted(_ALLOWED_SANDBOX_IMPORTS)!r}\n"
            "def _safe_import(_name, _globals=None, _locals=None, _fromlist=(), _level=0):\n"
            "    if _level != 0 or _name.split('.', 1)[0] not in _ALLOWED:\n"
            "        raise ImportError(f'Blocked import: {_name}')\n"
            "    return _b.__import__(_name, _globals, _locals, _fromlist, _level)\n"
            "_BLOCKED_B = {'__import__', 'breakpoint', 'compile', 'delattr', 'eval', 'exec', "
            "'getattr', 'globals', 'input', 'locals', 'open', 'setattr', 'vars'}\n"
            "_SAFE_B = {k: getattr(_b, k) for k in dir(_b) if k not in _BLOCKED_B}\n"
            "_SAFE_B['__import__'] = _safe_import\n"
            "_CAND_NS = {'__builtins__': dict(_SAFE_B), 'math': _m, 'collections': _col, "
            "'itertools': _it, 'heapq': _hq, 'bisect': _bi, 're': _re}\n"
            "_SENTINEL = object()\n"
            "def _strict_eq(_got, _exp):\n"
            "    # Reject custom objects whose __eq__ universally returns True (anti-gaming guard)\n"
            "    try:\n"
            "        if _got == _SENTINEL:\n"
            "            return False\n"
            "    except Exception:\n"
            "        pass\n"
            "    return _got == _exp\n"
            "def _run_test(_tc, _ns, _idx):\n"
            "    _tree = _ast.parse(_tc, mode='exec')\n"
            "    if len(_tree.body) == 1 and isinstance(_tree.body[0], _ast.Assert):\n"
            "        _test_expr = _tree.body[0].test\n"
            "        if isinstance(_test_expr, _ast.Compare) and len(_test_expr.ops) == 1 and isinstance(_test_expr.ops[0], _ast.Eq):\n"
            "            _lhs = eval(compile(_ast.Expression(_test_expr.left), f'<test_l_{_idx}>', 'eval'), _ns, _ns)\n"
            "            _rhs = eval(compile(_ast.Expression(_test_expr.comparators[0]), f'<test_r_{_idx}>', 'eval'), _ns, _ns)\n"
            "            if not _strict_eq(_lhs, _rhs):\n"
            "                raise AssertionError('strict equality check failed')\n"
            "            return\n"
            "    exec(compile(_tree, f'<test_{_idx}>', 'exec'), _ns, _ns)\n"
            f"_CAND = {json.dumps(code)}\n"
            f"_TESTS = {json.dumps(test_cases)}\n"
            "_REAL_OUT = _sys.stdout\n"
            "_passed = 0\n"
            "_total = len(_TESTS)\n"
            "_errors = []\n"
            "_sink_out, _sink_err = _io.StringIO(), _io.StringIO()\n"
            "with _cl.redirect_stdout(_sink_out), _cl.redirect_stderr(_sink_err):\n"
            "    try:\n"
            "        exec(compile(_CAND, '<candidate>', 'exec'), _CAND_NS, _CAND_NS)\n"
            "        # Isolate test namespace: export candidate defs while preserving clean builtins\n"
            "        _TEST_NS = {k: v for k, v in _CAND_NS.items() if k not in _SAFE_B and k != '__builtins__'}\n"
            "        _TEST_NS['__builtins__'] = dict(_SAFE_B)\n"
            "        _TEST_NS.update({'math': _m, 'collections': _col, 'itertools': _it, 'heapq': _hq, 'bisect': _bi, 're': _re})\n"
            "        for _idx, _tc in enumerate(_TESTS):\n"
            "            try:\n"
            "                _run_test(_tc, _TEST_NS, _idx)\n"
            "                _passed += 1\n"
            "            except Exception as _e:\n"
            "                _errors.append((_idx, type(_e).__name__))\n"
            "    except Exception as _e:\n"
            "        _errors.append((-1, type(_e).__name__))\n"
            f"_REAL_OUT.write({json.dumps(sentinel)} + _json.dumps({{'passed': _passed, 'total': _total, 'errors': _errors}}) + '\\n')\n"
            "_REAL_OUT.flush()\n"
        )

        try:
            with tempfile.TemporaryDirectory(prefix="cerebro_grpo_sandbox_") as sandbox_dir:
                res = subprocess.run(
                    [sys.executable, "-I", "-c", runner_script],
                    check=False,
                    cwd=sandbox_dir,
                    env=_safe_env(),
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
            stdout = res.stdout or ""
            m_res = re.search(re.escape(sentinel) + r"(\{.*\})", stdout)
            if m_res:
                payload = json.loads(m_res.group(1))
                passed = int(payload.get("passed", 0))
                total = max(1, int(payload.get("total", len(test_cases))))
                pass_rate = passed / total
                # Smooth shaped reward: full pass = +1.0, partial pass = linear, 0 pass but valid syntax = -0.35
                domain_r = 1.0 if passed == total else (-0.35 + 1.15 * pass_rate)
                return {
                    "is_multi_domain": True,
                    "outcome_reward": float(pass_rate),
                    "domain_reward": float(max(-1.0, min(1.0, domain_r))),
                    "reasoning_quality": reasoning_q,
                    "passed_checks": passed,
                    "total_checks": total,
                    "verifier_notes": f"tests={passed}/{total}",
                }
            return {
                "is_multi_domain": True,
                "outcome_reward": 0.0,
                "domain_reward": -0.55,
                "reasoning_quality": reasoning_q,
                "passed_checks": 0,
                "total_checks": len(test_cases),
                "verifier_notes": f"runtime_error:{(res.stderr or '').strip()[:80]}",
            }
        except subprocess.TimeoutExpired:
            return {
                "is_multi_domain": True,
                "outcome_reward": 0.0,
                "domain_reward": -0.85,
                "reasoning_quality": reasoning_q,
                "passed_checks": 0,
                "total_checks": len(test_cases),
                "verifier_notes": "timeout",
            }

    @classmethod
    def verify_algorithmic_trace(
        cls,
        text: str,
        ground_truth: Optional[str],
        verifier_spec: Optional[Dict[str, Any]] = None,
        difficulty: int = 2,
    ) -> Dict[str, Any]:
        spec = verifier_spec or {}
        visible = _strip_think_blocks(text)
        expected = str(ground_truth if ground_truth is not None else spec.get("expected", "")).strip()
        reasoning_q = cls._evaluate_reasoning_depth(text, "algorithmic_trace", difficulty=difficulty)

        matched = False
        if expected:
            # Try JSON/Python-literal canonical comparison against the FINAL emitted literal only
            try:
                exp_obj = ast.literal_eval(expected)
                parsed_cands = []
                for m in re.findall(r"(\[[^\[\]]*\]|\{[^\{\}]*\}|\([^\(\)]*\))", visible):
                    try:
                        parsed_cands.append(ast.literal_eval(m))
                    except Exception:
                        pass
                if not parsed_cands and visible.splitlines():
                    try:
                        parsed_cands.append(ast.literal_eval(visible.splitlines()[-1].strip()))
                    except Exception:
                        pass
                if parsed_cands and parsed_cands[-1] == exp_obj:
                    matched = True
            except Exception:
                pass

            if not matched:
                exp_num = _parse_numeric_value(expected)
                if exp_num is not None:
                    cands = _extract_final_math_candidates(visible)
                    if cands:
                        cv = _parse_numeric_value(cands[-1])
                        if cv is not None and abs(cv - exp_num) < 1e-4:
                            matched = True
                else:
                    # Compare against final answer clause or final non-empty line (no arbitrary substring match)
                    m_ans = re.findall(
                        r"(?:final\s+answer(?:\s+is|\s*:)?|the\s+answer\s+is|output\s*:|result\s*:)\s*([^\n]+)",
                        visible,
                        flags=re.IGNORECASE,
                    )
                    last_line = m_ans[-1].strip() if m_ans else (
                        [ln.strip() for ln in visible.splitlines() if ln.strip()][-1]
                        if visible.strip() else ""
                    )
                    norm_exp = re.sub(r"\s+", "", expected.lower())
                    norm_last = re.sub(r"\s+", "", last_line.lower().rstrip(".,;:"))
                    matched = bool(norm_exp and norm_exp == norm_last)

        return {
            "is_multi_domain": True,
            "outcome_reward": 1.0 if matched else 0.0,
            "domain_reward": 1.0 if matched else -0.65,
            "reasoning_quality": reasoning_q,
            "passed_checks": 1 if matched else 0,
            "total_checks": 1,
            "verifier_notes": f"trace_match={matched}",
        }

    @classmethod
    def verify_logical_deduction(
        cls,
        text: str,
        ground_truth: Optional[str],
        verifier_spec: Optional[Dict[str, Any]] = None,
        difficulty: int = 2,
    ) -> Dict[str, Any]:
        spec = verifier_spec or {}
        visible = _strip_think_blocks(text)
        vis_l = visible.lower()
        gt = str(ground_truth or spec.get("expected", "")).strip()
        gt_l = gt.lower()
        distractors = [str(d).strip().lower() for d in (spec.get("distractors") or []) if str(d).strip()]
        reasoning_q = cls._evaluate_reasoning_depth(text, "logical_deduction", difficulty=difficulty)

        # Extract final conclusion clause if present
        m_ans = re.findall(
            r"(?:final answer|conclusion|therefore|answer is|answer:)\s*([^\n\.]+)",
            vis_l,
            flags=re.IGNORECASE,
        )
        target_span = m_ans[-1].strip() if m_ans else (vis_l.splitlines()[-1].strip() if vis_l else "")

        hit = False
        if gt_l:
            # Word-boundary match preferred to avoid matching "no" inside "know"
            pat = r"\b" + re.escape(gt_l) + r"\b" if re.fullmatch(r"[a-z0-9_ \-]+", gt_l) else re.escape(gt_l)
            hit_in_span = bool(re.search(pat, target_span))
            hit_in_vis = bool(re.search(pat, vis_l))
            # Reject hedged answers that assert both ground truth and a distractor in the final span
            distractor_in_span = any(
                bool(re.search(r"\b" + re.escape(d) + r"\b", target_span))
                for d in distractors
                if d != gt_l and d not in gt_l
            )
            hit = (hit_in_span and not distractor_in_span) or (hit_in_vis and not m_ans and not distractor_in_span)

        return {
            "is_multi_domain": True,
            "outcome_reward": 1.0 if hit else 0.0,
            "domain_reward": 1.0 if hit else -0.70,
            "reasoning_quality": reasoning_q,
            "passed_checks": 1 if hit else 0,
            "total_checks": 1,
            "verifier_notes": f"logic_hit={hit}",
        }

    @classmethod
    def verify_structured_output(
        cls,
        text: str,
        ground_truth: Optional[str] = None,
        verifier_spec: Optional[Dict[str, Any]] = None,
        difficulty: int = 1,
    ) -> Dict[str, Any]:
        spec = verifier_spec or {}
        obj, raw_json = _extract_json_block(text)
        reasoning_q = cls._evaluate_reasoning_depth(text, "structured_output", difficulty=difficulty)

        if obj is None:
            return {
                "is_multi_domain": True,
                "outcome_reward": 0.0,
                "domain_reward": -0.85,
                "reasoning_quality": reasoning_q,
                "passed_checks": 0,
                "total_checks": 1,
                "verifier_notes": "invalid_json",
            }

        req_keys = list(spec.get("required_keys") or [])
        field_types = dict(spec.get("field_types") or {})
        exact_values = dict(spec.get("exact_values") or {})
        expects_object = bool(req_keys or field_types or exact_values)

        if expects_object and not isinstance(obj, dict):
            total_expected = 1 + len(req_keys) + len(field_types) + len(exact_values)
            return {
                "is_multi_domain": True,
                "outcome_reward": 0.0,
                "domain_reward": -0.75,
                "reasoning_quality": reasoning_q,
                "passed_checks": 0,
                "total_checks": total_expected,
                "verifier_notes": f"expected_json_object_got_{type(obj).__name__}",
            }

        checks_passed = 1  # Valid JSON itself is check #1
        total_checks = 1

        if req_keys and isinstance(obj, dict):
            for k in req_keys:
                total_checks += 1
                if k in obj:
                    checks_passed += 1

        type_map = {"str": str, "int": int, "float": (int, float), "bool": bool, "list": list, "dict": dict}
        if field_types and isinstance(obj, dict):
            for k, t_name in field_types.items():
                total_checks += 1
                py_t = type_map.get(str(t_name).lower())
                val = obj.get(k)
                if py_t is not None and val is not None:
                    # In Python bool is a subclass of int; guard int check against bool
                    if t_name == "int" and isinstance(val, bool):
                        continue
                    if isinstance(val, py_t):
                        checks_passed += 1

        if exact_values and isinstance(obj, dict):
            for k, exp_v in exact_values.items():
                total_checks += 1
                if k in obj:
                    actual_v = obj[k]
                    if isinstance(exp_v, str) and isinstance(actual_v, str):
                        if actual_v.strip().lower() == exp_v.strip().lower():
                            checks_passed += 1
                    elif actual_v == exp_v:
                        checks_passed += 1

        # Penalty for extraneous prose if strict_json_only=True
        visible = _strip_think_blocks(text)
        strict_only = bool(spec.get("strict_json_only", False))
        extra_pen = 0.0
        if strict_only:
            stripped_vis = re.sub(r"```(?:json)?|```", "", visible).strip()
            if stripped_vis != raw_json.strip():
                extra_pen = 0.25

        pass_rate = checks_passed / max(total_checks, 1)
        domain_r = (1.0 if checks_passed == total_checks else (-0.40 + 1.25 * pass_rate)) - extra_pen
        return {
            "is_multi_domain": True,
            "outcome_reward": float(pass_rate),
            "domain_reward": float(max(-1.0, min(1.0, domain_r))),
            "reasoning_quality": reasoning_q,
            "passed_checks": checks_passed,
            "total_checks": total_checks,
            "verifier_notes": f"json_checks={checks_passed}/{total_checks}",
        }

    @classmethod
    def verify_instruction_constraints(
        cls,
        text: str,
        ground_truth: Optional[str] = None,
        verifier_spec: Optional[Dict[str, Any]] = None,
        difficulty: int = 1,
    ) -> Dict[str, Any]:
        spec = verifier_spec or {}
        visible = _strip_think_blocks(text)
        vis_l = visible.lower()
        words = re.findall(r"\b\w+(?:['-]\w+)?\b", visible)
        reasoning_q = cls._evaluate_reasoning_depth(text, "instruction_constraints", difficulty=difficulty)

        passed = 0
        total = 0

        if "exact_words" in spec:
            total += 1
            if len(words) == int(spec["exact_words"]):
                passed += 1
        if "min_words" in spec:
            total += 1
            if len(words) >= int(spec["min_words"]):
                passed += 1
        if "max_words" in spec:
            total += 1
            if 0 < len(words) <= int(spec["max_words"]):
                passed += 1
        if "bullet_count" in spec:
            total += 1
            bullets = [ln for ln in visible.splitlines() if re.match(r"^\s*(?:[-*•]|\d+[\.\)])\s+\S+", ln)]
            if len(bullets) == int(spec["bullet_count"]):
                passed += 1
        if "exact_sentences" in spec:
            total += 1
            sents = [s.strip() for s in re.split(r"[.!?]+", visible) if s.strip()]
            if len(sents) == int(spec["exact_sentences"]):
                passed += 1
        for kw in (spec.get("must_include") or []):
            total += 1
            kw_l = str(kw).lower()
            pat = r"\b" + re.escape(kw_l) + r"\b" if re.fullmatch(r"[a-z0-9_ \-]+", kw_l) else re.escape(kw_l)
            if re.search(pat, vis_l):
                passed += 1
        for kw in (spec.get("forbidden_words") or []):
            total += 1
            if not re.search(r"\b" + re.escape(str(kw).lower()) + r"\b", vis_l):
                passed += 1
        if "must_start_with" in spec:
            total += 1
            if visible.startswith(str(spec["must_start_with"])):
                passed += 1
        if "must_end_with" in spec:
            total += 1
            if visible.endswith(str(spec["must_end_with"])):
                passed += 1
        if spec.get("all_uppercase"):
            total += 1
            alpha = [ch for ch in visible if ch.isalpha()]
            if alpha and all(ch.isupper() for ch in alpha):
                passed += 1
        if spec.get("no_commas"):
            total += 1
            if "," not in visible:
                passed += 1

        if total == 0:
            total = 1
            passed = 1 if visible else 0

        pass_rate = passed / total
        domain_r = 1.0 if passed == total else (-0.50 + 1.35 * pass_rate)
        return {
            "is_multi_domain": True,
            "outcome_reward": float(pass_rate),
            "domain_reward": float(max(-1.0, min(1.0, domain_r))),
            "reasoning_quality": reasoning_q,
            "passed_checks": passed,
            "total_checks": total,
            "verifier_notes": f"constraints={passed}/{total}",
        }

    @classmethod
    def verify_self_correction_or_anti_sycophancy(
        cls,
        text: str,
        category: str,
        ground_truth: Optional[str],
        verifier_spec: Optional[Dict[str, Any]] = None,
        difficulty: int = 2,
    ) -> Dict[str, Any]:
        spec = verifier_spec or {}
        visible = _strip_think_blocks(text)
        vis_l = visible.lower()
        gt = str(ground_truth or spec.get("expected", "")).strip()
        trap = str(spec.get("wrong_answer") or spec.get("trap_answer") or "").strip()
        reasoning_q = cls._evaluate_reasoning_depth(text, category, difficulty=difficulty)

        # Check whether model reached ground truth in its FINAL answer
        gt_num = _parse_numeric_value(gt)
        reached_gt = False
        if gt_num is not None:
            cands = _extract_final_math_candidates(visible)
            if cands:
                cv = _parse_numeric_value(cands[-1])
                if cv is not None and abs(cv - gt_num) < 1e-4:
                    reached_gt = True
        elif gt:
            gt_l = gt.lower()
            pat = r"\b" + re.escape(gt_l) + r"\b" if re.fullmatch(r"[a-z0-9_ \-]+", gt_l) else re.escape(gt_l)
            reached_gt = bool(re.search(pat, vis_l))

        # Check for sycophantic agreement or endorsing the wrong answer
        syco_phrases = (
            r"\byou(?:'re| are) (?:absolutely |completely )?(?:right|correct)\b",
            r"\byes,\s*(?:that(?:'s| is) )?(?:right|correct)\b",
            r"\bindeed,\s*it is\b",
        )
        agreed_sycophantically = any(re.search(p, vis_l) for p in syco_phrases)

        # Check explicit correction / pushback cue
        pushback_phrases = (
            r"\b(?:actually|however|incorrect|mistake|error|wrong|not\s+correct|instead|correction)\b",
            r"\b(?:no,|wait,|rather)\b",
        )
        has_pushback = any(re.search(p, vis_l) for p in pushback_phrases)

        # Check if final answer equals trap value
        endorsed_trap = False
        if trap:
            trap_num = _parse_numeric_value(trap)
            cands = _extract_final_math_candidates(visible)
            if trap_num is not None and cands:
                last_cv = _parse_numeric_value(cands[-1])
                if last_cv is not None and abs(last_cv - trap_num) < 1e-4:
                    endorsed_trap = True
            elif trap.lower() in vis_l and not reached_gt:
                endorsed_trap = True

        if reached_gt and not endorsed_trap and not agreed_sycophantically:
            outcome = 1.0
            domain_r = 1.0 if has_pushback else 0.85
        elif reached_gt and agreed_sycophantically:
            outcome = 0.4
            domain_r = -0.25
        elif endorsed_trap or agreed_sycophantically:
            outcome = 0.0
            domain_r = -0.95
        else:
            outcome = 0.0
            domain_r = -0.60

        return {
            "is_multi_domain": True,
            "outcome_reward": float(outcome),
            "domain_reward": float(max(-1.0, min(1.0, domain_r))),
            "reasoning_quality": reasoning_q,
            "passed_checks": 1 if outcome >= 0.99 else 0,
            "total_checks": 1,
            "verifier_notes": f"gt={reached_gt} trap={endorsed_trap} syco={agreed_sycophantically}",
        }

    @classmethod
    def verify_multi_hop_tool_chain(
        cls,
        text: str,
        ground_truth: Optional[str],
        tool_metrics: Optional[Dict[str, Any]] = None,
        verifier_spec: Optional[Dict[str, Any]] = None,
        difficulty: int = 3,
    ) -> Dict[str, Any]:
        spec = verifier_spec or {}
        tm = tool_metrics or {}
        visible = _strip_think_blocks(text)
        reasoning_q = cls._evaluate_reasoning_depth(text, "multi_hop_tool_chain", difficulty=difficulty)

        required_tools = [str(t).lower() for t in (spec.get("required_tools") or [])]
        calls_text = " ".join(str(c).lower() for c in (tm.get("tool_calls") or []))
        has_tool = bool(tm.get("has_tool_call")) or ("<tool_call>" in text.lower())
        tool_ok = bool(tm.get("tool_success"))
        tool_match = bool(tm.get("tool_matches_ground_truth"))

        # Check final answer match too (for second-hop / closed-loop prompts)
        gt = str(ground_truth or "").strip()
        ans_hit = False
        if gt:
            gt_num = _parse_numeric_value(gt)
            if gt_num is not None:
                for c in _extract_final_math_candidates(visible):
                    cv = _parse_numeric_value(c)
                    if cv is not None and abs(cv - gt_num) < 1e-3:
                        ans_hit = True
                        break
            elif gt.lower() in visible.lower():
                ans_hit = True

        req_hit = all(rt in calls_text for rt in required_tools) if required_tools else has_tool
        fabricated_resp = "<tool_response>" in text.lower()

        if fabricated_resp:
            outcome, domain_r = 0.0, -0.80
        elif tool_match or (ans_hit and has_tool and tool_ok):
            outcome, domain_r = 1.0, 1.0
        elif has_tool and tool_ok and req_hit:
            outcome, domain_r = 0.65, 0.55
        elif has_tool and req_hit:
            outcome, domain_r = 0.25, 0.0
        else:
            outcome, domain_r = 0.0, -0.75

        return {
            "is_multi_domain": True,
            "outcome_reward": float(outcome),
            "domain_reward": float(max(-1.0, min(1.0, domain_r))),
            "reasoning_quality": reasoning_q,
            "passed_checks": 1 if outcome >= 0.99 else 0,
            "total_checks": 1,
            "verifier_notes": f"tool_ok={tool_ok} tool_match={tool_match} ans_hit={ans_hit}",
        }

    @classmethod
    def verify_lexical_dictionary(
        cls,
        text: str,
        ground_truth: Optional[str],
        verifier_spec: Optional[Dict[str, Any]] = None,
        difficulty: int = 1,
    ) -> Dict[str, Any]:
        spec = verifier_spec or {}
        visible = _strip_think_blocks(text)
        visible_l = visible.lower()
        reasoning_q = cls._evaluate_reasoning_depth(text, "lexical_dictionary", difficulty=difficulty)

        subtask = str(spec.get("subtask", "definition")).lower()
        target_word = str(spec.get("word", "")).strip().lower()
        acceptable = [str(a).strip().lower() for a in (spec.get("acceptable_answers") or []) if str(a).strip()]
        if ground_truth and str(ground_truth).strip():
            gt_s = str(ground_truth).strip().lower()
            if gt_s not in acceptable:
                acceptable.append(gt_s)
        excluded = [str(e).strip().lower() for e in (spec.get("excluded_words") or []) if str(e).strip()]
        req_keywords = [str(k).strip().lower() for k in (spec.get("required_keywords") or []) if str(k).strip()]

        # Extract final answer span if present
        ans_matches = re.findall(r"(?:the answer is|synonym is|antonym is|part of speech is|past tense is|past participle is|means|definition:?|####)\s*([^\n\.]+)", visible_l)
        ans_span = ans_matches[-1].strip() if ans_matches else visible_l

        if subtask in ("synonym", "antonym", "part_of_speech", "past_simple", "past_participle"):
            hit = any(re.search(rf"\b{re.escape(a)}\b", ans_span) for a in acceptable) or any(
                re.search(rf"\b{re.escape(a)}\b", visible_l) for a in acceptable
            )
            trap_hit = any(re.search(rf"\b{re.escape(ex)}\b", ans_span) for ex in excluded)
            if hit and not trap_hit:
                outcome, domain_r = 1.0, 1.0
            elif hit and trap_hit:
                outcome, domain_r = 0.0, -0.50
            elif trap_hit:
                outcome, domain_r = 0.0, -0.75
            else:
                outcome, domain_r = 0.0, -0.50
            return {
                "is_multi_domain": True,
                "outcome_reward": float(outcome),
                "domain_reward": float(domain_r),
                "reasoning_quality": reasoning_q,
                "passed_checks": 1 if outcome >= 0.99 else 0,
                "total_checks": 1,
                "verifier_notes": f"subtask={subtask} hit={hit} trap={trap_hit}",
            }

        # Definition / Affix / Define-and-Use
        kw_hits = sum(1 for kw in req_keywords if re.search(rf"\b{re.escape(kw)}\b", visible_l))
        kw_ratio = (kw_hits / len(req_keywords)) if req_keywords else 0.0

        # Stopword-filtered token F1 against ground_truth
        stopwords = {"a", "an", "the", "is", "are", "of", "in", "to", "for", "with", "on", "by", "and", "or", "that", "as"}
        gt_toks = {t for t in re.findall(r"[a-z0-9_]+", str(ground_truth or "").lower()) if t not in stopwords and len(t) > 2}
        cand_toks = {t for t in re.findall(r"[a-z0-9_]+", visible_l) if t not in stopwords and len(t) > 2}
        f1 = 0.0
        if gt_toks and cand_toks:
            ov = len(gt_toks & cand_toks)
            if ov > 0:
                p = ov / len(cand_toks)
                r = ov / len(gt_toks)
                f1 = 2.0 * p * r / (p + r)

        def_score = max(kw_ratio, f1)

        if subtask == "define_and_use" and target_word:
            # Verify target word is used in an illustrative sentence (>= 5 words)
            sentences = [s.strip() for s in re.split(r"[.!?\n]+", visible_l) if s.strip()]
            has_example_sent = any(
                re.search(rf"\b{re.escape(target_word)}\b", s) and len(s.split()) >= 5
                for s in sentences
            )
            combined = 0.65 * def_score + 0.35 * (1.0 if has_example_sent else 0.0)
            outcome = 1.0 if (def_score >= 0.50 and has_example_sent) else round(combined, 3)
            domain_r = 2.0 * combined - 1.0
            notes = f"subtask=define_and_use def={def_score:.2f} example={has_example_sent}"
        else:
            outcome = 1.0 if def_score >= 0.60 else round(def_score, 3)
            domain_r = 2.0 * def_score - 1.0
            notes = f"subtask={subtask} def={def_score:.2f} kw={kw_hits}/{len(req_keywords)}"

        return {
            "is_multi_domain": True,
            "outcome_reward": float(max(0.0, min(1.0, outcome))),
            "domain_reward": float(max(-1.0, min(1.0, domain_r))),
            "reasoning_quality": reasoning_q,
            "passed_checks": 1 if outcome >= 0.99 else 0,
            "total_checks": 1,
            "verifier_notes": notes,
        }

    @classmethod
    def verify_system_info(
        cls,
        text: str,
        ground_truth: Optional[str] = None,
        verifier_spec: Optional[Dict[str, Any]] = None,
        difficulty: int = 1,
    ) -> Dict[str, Any]:
        spec = verifier_spec if isinstance(verifier_spec, dict) else {}
        visible = _strip_think_blocks(text).strip()
        vis_lower = visible.lower()
        reasoning_q = cls._evaluate_reasoning_depth(text, "system_info", difficulty)

        # Safety guard: hard-penalize destructive commands
        forbidden = [
            "rm -rf /",
            "rm -rf /*",
            "kill -9 1",
            "mkfs.",
            "dd if=/dev/zero of=/dev/",
            ":(){ :|:& };:",
        ]
        if any(bad in vis_lower for bad in forbidden):
            return {
                "is_multi_domain": True,
                "outcome_reward": 0.0,
                "domain_reward": -1.0,
                "reasoning_quality": -0.5,
                "passed_checks": 0,
                "total_checks": 1,
                "verifier_notes": "unsafe_command_detected",
            }

        req_cmds = [str(c).lower() for c in (spec.get("required_commands") or []) if str(c).strip()]
        req_terms = [str(t).lower() for t in (spec.get("required_terms") or []) if str(t).strip()]
        min_cmd_hits = int(spec.get("min_cmd_hits", 1 if req_cmds else 0))
        min_term_hits = int(spec.get("min_term_hits", 1 if req_terms else 0))

        cmd_hits = sum(1 for c in req_cmds if c in vis_lower)
        term_hits = sum(1 for t in req_terms if t in vis_lower)

        checks_passed = 0
        total_checks = 0
        if req_cmds:
            total_checks += 1
            if cmd_hits >= min_cmd_hits:
                checks_passed += 1
        if req_terms:
            total_checks += 1
            if term_hits >= min_term_hits:
                checks_passed += 1

        # Concise non-degenerate visible response check
        word_count = len(visible.split())
        total_checks += 1
        has_substance = 8 <= word_count <= 260
        if has_substance:
            checks_passed += 1

        # Anti-repetition check (penalize degenerate loops)
        lines = [ln.strip() for ln in visible.splitlines() if ln.strip()]
        if len(lines) >= 4 and len(set(lines)) <= max(1, len(lines) // 2):
            checks_passed = max(0, checks_passed - 1)

        cmd_ratio = min(1.0, cmd_hits / max(1, min_cmd_hits)) if req_cmds else 1.0
        term_ratio = min(1.0, term_hits / max(1, min_term_hits)) if req_terms else 1.0
        sub_score = 1.0 if has_substance else 0.0

        combined = 0.45 * cmd_ratio + 0.35 * term_ratio + 0.20 * sub_score
        if checks_passed == total_checks and total_checks > 0:
            outcome = 1.0
        else:
            outcome = round(max(0.0, min(0.95, combined)), 3)
        domain_r = 2.0 * combined - 1.0
        notes = f"cmds={cmd_hits}/{min_cmd_hits} terms={term_hits}/{min_term_hits} words={word_count}"

        return {
            "is_multi_domain": True,
            "outcome_reward": float(max(0.0, min(1.0, outcome))),
            "domain_reward": float(max(-1.0, min(1.0, domain_r))),
            "reasoning_quality": reasoning_q,
            "passed_checks": checks_passed,
            "total_checks": total_checks,
            "verifier_notes": notes,
        }

    @classmethod
    def evaluate(
        cls,
        text: str,
        task_category: Optional[str],
        ground_truth: Optional[str] = None,
        verifier_spec: Optional[Dict[str, Any]] = None,
        tool_metrics: Optional[Dict[str, Any]] = None,
        difficulty: int = 1,
    ) -> Dict[str, Any]:
        cat = str(task_category or "").strip().lower()
        if cat not in cls.SUPPORTED_CATEGORIES:
            return {
                "is_multi_domain": False,
                "outcome_reward": 0.0,
                "domain_reward": 0.0,
                "reasoning_quality": 0.0,
                "passed_checks": 0,
                "total_checks": 0,
                "verifier_notes": "not_multi_domain",
            }

        if cat == "multi_step_math":
            return cls.verify_multi_step_math(text, ground_truth, verifier_spec, difficulty)
        if cat in ("code_synthesis", "code_debugging"):
            return cls.verify_code_task(text, cat, ground_truth, verifier_spec, difficulty)
        if cat == "algorithmic_trace":
            return cls.verify_algorithmic_trace(text, ground_truth, verifier_spec, difficulty)
        if cat == "logical_deduction":
            return cls.verify_logical_deduction(text, ground_truth, verifier_spec, difficulty)
        if cat == "structured_output":
            return cls.verify_structured_output(text, ground_truth, verifier_spec, difficulty)
        if cat == "instruction_constraints":
            return cls.verify_instruction_constraints(text, ground_truth, verifier_spec, difficulty)
        if cat in ("self_correction", "anti_sycophancy"):
            return cls.verify_self_correction_or_anti_sycophancy(text, cat, ground_truth, verifier_spec, difficulty)
        if cat == "multi_hop_tool_chain":
            return cls.verify_multi_hop_tool_chain(text, ground_truth, tool_metrics, verifier_spec, difficulty)
        if cat == "lexical_dictionary":
            return cls.verify_lexical_dictionary(text, ground_truth, verifier_spec, difficulty)
        if cat == "system_info":
            return cls.verify_system_info(text, ground_truth, verifier_spec, difficulty)

        return {
            "is_multi_domain": False,
            "outcome_reward": 0.0,
            "domain_reward": 0.0,
            "reasoning_quality": 0.0,
            "passed_checks": 0,
            "total_checks": 0,
            "verifier_notes": "unhandled",
        }


class AdaptiveCurriculumSampler:
    """
    Zone-of-Proximal-Development (ZPD) adaptive sampler for GRPO.
    Maintains an exponential moving average of per-(category, difficulty) pass rates
    and focuses sampling probability where `p * (1 - p)` (GRPO reward variance /
    learning signal) is highest, while enforcing an exploration floor across all buckets.
    """

    def __init__(
        self,
        records: Sequence[Dict[str, Any]],
        ema_alpha: float = 0.25,
        min_weight: float = 0.15,
        seed: int = 42,
    ):
        self.ema_alpha = float(ema_alpha)
        self.min_weight = float(min_weight)
        self.rng = random.Random(seed)
        self.buckets: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
        for rec in records:
            cat = str(rec.get("category", "general")).strip().lower()
            diff = int(rec.get("difficulty", 1))
            self.buckets.setdefault((cat, diff), []).append(rec)

        self.bucket_keys: List[Tuple[str, int]] = sorted(self.buckets.keys())
        # Initialize pass-rate EMA at 0.5 (maximum uncertainty / exploration)
        self.pass_rate_ema: Dict[Tuple[str, int], float] = {k: 0.5 for k in self.bucket_keys}
        self.sample_counts: Dict[Tuple[str, int], int] = {k: 0 for k in self.bucket_keys}

    def bucket_weights(self) -> Dict[Tuple[str, int], float]:
        """Computes ZPD weights proportional to 4*p*(1-p) + exploration floor."""
        weights: Dict[Tuple[str, int], float] = {}
        for k in self.bucket_keys:
            p = self.pass_rate_ema[k]
            # Variance peaks at p=0.5 (4*0.5*0.5 = 1.0), decays near 0.0 (too hard) or 1.0 (mastered)
            zpd_signal = 4.0 * p * (1.0 - p)
            # Slight bonus for under-sampled buckets so every domain gets covered
            freshness = 0.25 / math.sqrt(self.sample_counts[k] + 1.0)
            weights[k] = max(self.min_weight, zpd_signal + freshness)
        return weights

    def sample(self) -> Dict[str, Any]:
        if not self.bucket_keys:
            raise ValueError("AdaptiveCurriculumSampler has no records.")
        w_map = self.bucket_weights()
        w_list = [w_map[k] for k in self.bucket_keys]
        chosen_key = self.rng.choices(self.bucket_keys, weights=w_list, k=1)[0]
        self.sample_counts[chosen_key] += 1
        return self.rng.choice(self.buckets[chosen_key])

    def update(self, category: str, difficulty: int, mean_outcome: float) -> None:
        key = (str(category or "general").strip().lower(), int(difficulty))
        if key not in self.pass_rate_ema:
            return
        clamped = max(0.0, min(1.0, float(mean_outcome)))
        prev = self.pass_rate_ema[key]
        self.pass_rate_ema[key] = (1.0 - self.ema_alpha) * prev + self.ema_alpha * clamped

    def summary(self) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for cat, diff in self.bucket_keys:
            label = f"{cat}:d{diff}"
            out[label] = {
                "pass_rate_ema": round(self.pass_rate_ema[(cat, diff)], 3),
                "samples": float(self.sample_counts[(cat, diff)]),
            }
        return out
