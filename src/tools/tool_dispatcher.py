"""
Action dispatcher shim for CerebroSpheroid V5 interactive chat and scripts.
Routes prefixed and functional <act> payloads strictly through the hardened
UnifiedToolDispatcher (AST math evaluator, read-only SQLite, secret-scrubbed Python).
"""

from __future__ import annotations

import re
from typing import Optional

from src.tools.unified_tool_dispatcher import UnifiedToolDispatcher

_DEFAULT_DISPATCHER: Optional[UnifiedToolDispatcher] = None


def _get_dispatcher() -> UnifiedToolDispatcher:
    global _DEFAULT_DISPATCHER
    if _DEFAULT_DISPATCHER is None:
        _DEFAULT_DISPATCHER = UnifiedToolDispatcher()
    return _DEFAULT_DISPATCHER


def execute_action(action_str: str, dispatcher: Optional[UnifiedToolDispatcher] = None) -> str:
    """Safely executes an <act> tool payload via UnifiedToolDispatcher."""
    if not isinstance(action_str, str) or not action_str.strip():
        return "[Tool Error: empty action]"

    disp = dispatcher or _get_dispatcher()
    raw = action_str.strip()
    lower = raw.lower()

    # 1. Functional call form: calc(...), factual(...), python(...)
    if re.match(r"^(?:calc(?:ulator)?|factual(?:_db)?|python)\s*\(", raw, re.IGNORECASE):
        return disp.execute_raw_call_string(raw)

    # 2. Prefixed form emitted by chat/SFT models: "calculator: ...", "sql: ...", "python: ..."
    for prefix in ("calculator:", "calc:", "math:"):
        if lower.startswith(prefix):
            return disp.execute_calculator(raw[len(prefix):].strip())

    for prefix in ("sql:", "factual:", "factual_db:", "db:"):
        if lower.startswith(prefix):
            return disp.execute_factual_query(raw[len(prefix):].strip())

    if lower.startswith("select "):
        return disp.execute_factual_query(raw)

    for prefix in ("python:", "py:", "code:"):
        if lower.startswith(prefix):
            return disp.execute_python(raw[len(prefix):].strip())

    for prefix in ("sysmon:", "sysinfo:", "system_info:"):
        if lower.startswith(prefix):
            return disp.execute_sysmon(raw[len(prefix):].strip())

    return f"[Tool Error: unsupported or non-executable action '{raw[:80]}']"


__all__ = ["execute_action"]
