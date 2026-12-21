"""
🧠 CerebroSpheroid V5: Unified Agentic Tool Dispatcher
======================================================
High-speed, thread-safe execution environment combining:
  1. AST-based Safe Calculator (arithmetic, trigonometry, powers)
  2. Subprocess Python REPL Sandbox (isolated execution with timeout)
  3. Relational Factual Knowledge Database (17 SQLite tables from FactualKnowledgeEngine)
  4. Unit Converter (SI and empirical physical conversions)
  5. File I/O Sandbox (read/write within workspace root)
"""

from __future__ import annotations

import ast
import json
import math
import os
import re
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple, Union

WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


class UnifiedToolDispatcher:
    """Thread-safe dispatcher executing agentic tool calls for inference and training."""

    def __init__(
        self,
        workspace_root: Optional[str] = None,
        factual_engine: Optional[Any] = None,
        db_path: Optional[str] = None,
    ):
        self.workspace_root = workspace_root or WORKSPACE_ROOT
        self._fke = factual_engine
        self._db_path = db_path

    @property
    def factual_engine(self):
        """Lazy load FactualKnowledgeEngine."""
        if self._fke is None:
            try:
                from src.factual_knowledge_engine import FactualKnowledgeEngine
                self._fke = FactualKnowledgeEngine(db_path=self._db_path)
            except Exception:
                self._fke = None
        return self._fke

    _MAX_AST_NODES = 128
    _MAX_EXPONENT = 1000
    _MAX_ABS_VALUE = 1e100

    @classmethod
    def _eval_math_ast(cls, node: ast.AST, safe_funcs: Dict[str, Any]) -> Union[int, float]:
        """Pure recursive AST evaluator with strict resource bounds (no eval())."""
        if isinstance(node, ast.Expression):
            return cls._eval_math_ast(node.body, safe_funcs)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                return node.value
            raise ValueError(f"Unsupported constant type: {type(node.value).__name__}")
        if isinstance(node, ast.UnaryOp):
            operand = cls._eval_math_ast(node.operand, safe_funcs)
            if isinstance(node.op, ast.UAdd):
                return +operand
            if isinstance(node.op, ast.USub):
                return -operand
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        if isinstance(node, ast.BinOp):
            left = cls._eval_math_ast(node.left, safe_funcs)
            right = cls._eval_math_ast(node.right, safe_funcs)
            if isinstance(node.op, ast.Add):
                val = left + right
            elif isinstance(node.op, ast.Sub):
                val = left - right
            elif isinstance(node.op, ast.Mult):
                val = left * right
            elif isinstance(node.op, ast.Div):
                val = left / right
            elif isinstance(node.op, ast.FloorDiv):
                val = left // right
            elif isinstance(node.op, ast.Mod):
                val = left % right
            elif isinstance(node.op, ast.Pow):
                if abs(right) > cls._MAX_EXPONENT:
                    raise ValueError(f"Exponent exceeds safe limit ({cls._MAX_EXPONENT})")
                if abs(left) > 1e12 and abs(right) > 10:
                    raise ValueError("Base/exponent combination exceeds safe limit")
                val = left ** right
            else:
                raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")
            if isinstance(val, (int, float)) and abs(val) > cls._MAX_ABS_VALUE:
                raise ValueError("Result exceeds safe numeric magnitude")
            return val
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in safe_funcs:
                raise ValueError("Unauthorized function call")
            if node.keywords:
                raise ValueError("Keyword arguments are not supported in calculator")
            args = [cls._eval_math_ast(a, safe_funcs) for a in node.args]
            fn = safe_funcs[node.func.id]
            if node.func.id == "pow" and len(args) >= 2 and abs(args[1]) > cls._MAX_EXPONENT:
                raise ValueError(f"Exponent exceeds safe limit ({cls._MAX_EXPONENT})")
            val = fn(*args)
            if isinstance(val, (int, float)) and abs(val) > cls._MAX_ABS_VALUE:
                raise ValueError("Result exceeds safe numeric magnitude")
            return val
        raise ValueError(f"Unsafe expression element {type(node).__name__}")

    def execute_calculator(self, expression: str) -> str:
        """Safely evaluates mathematical expressions using a bounded pure-AST interpreter."""
        clean_expr = str(expression).strip().replace("=", "").strip()
        if len(clean_expr) > 512:
            return "[Calculator Error: Expression exceeds maximum length]"
        clean_expr = clean_expr.replace("^", "**")
        clean_expr = re.sub(r"\bmath\.", "", clean_expr)
        clean_expr = re.sub(r"\bpi\b", str(math.pi), clean_expr, flags=re.IGNORECASE)
        clean_expr = re.sub(r"\be\b", str(math.e), clean_expr, flags=re.IGNORECASE)

        try:
            node = ast.parse(clean_expr, mode="eval")
            safe_funcs = {
                "sqrt": math.sqrt,
                "sin": math.sin,
                "cos": math.cos,
                "tan": math.tan,
                "radians": math.radians,
                "degrees": math.degrees,
                "log": math.log,
                "log10": math.log10,
                "exp": math.exp,
                "abs": abs,
                "round": round,
                "min": min,
                "max": max,
                "pow": pow,
            }
            nodes = list(ast.walk(node))
            if len(nodes) > self._MAX_AST_NODES:
                return f"[Calculator Error: Expression complexity exceeds limit ({self._MAX_AST_NODES} nodes)]"

            result = self._eval_math_ast(node, safe_funcs)
            if isinstance(result, float) and result.is_integer():
                result = int(result)
            elif isinstance(result, float):
                result = round(result, 6)
            return str(result)
        except Exception as e:
            return f"[Calculator Error: {e}]"

    _SENSITIVE_ENV_KEYS = (
        "HF_TOKEN",
        "HUGGINGFACE_HUB_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "BIOFLO_SYNC_TOKEN",
        "CEREBRO_SYNC_TOKEN",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
    )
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

    @classmethod
    def _is_sensitive_env(cls, key: str) -> bool:
        upper = key.upper()
        return upper in cls._SENSITIVE_ENV_KEYS or any(sub in upper for sub in cls._SENSITIVE_ENV_SUBSTRINGS)

    def execute_python(self, code: str, timeout: int = 10, mem_limit_mb: int = 512) -> str:
        """Executes Python code in a hardened, AST-gated, secret-stripped isolated subprocess."""
        import tempfile
        from src.grpo_verifiers import (
            _ALLOWED_SANDBOX_IMPORTS,
            _FORBIDDEN_CODE_PATTERNS,
            _find_forbidden_ast_violation,
        )

        clean_code = str(code).strip().strip("`").strip()
        if clean_code.startswith("python"):
            clean_code = clean_code[6:].strip()
        if not clean_code:
            return "[Python Error: Empty code]"

        # 1. Static regex + AST safety check
        for pat in _FORBIDDEN_CODE_PATTERNS:
            if re.search(pat, clean_code):
                return "[Python Error: Blocked unsafe import or builtin]"
        try:
            parsed = ast.parse(clean_code)
        except SyntaxError as e:
            return f"[Traceback / Error]:\nSyntaxError: {e}"

        violation = _find_forbidden_ast_violation(parsed)
        if violation is not None:
            return f"[Python Error: Blocked unsafe operation ({violation})]"

        # 2. Isolated runner with POSIX CPU/memory/file-size limits and restricted builtins
        runner_script = (
            "import builtins as _b, math as _m, collections as _col, itertools as _it, "
            "heapq as _hq, bisect as _bi, re as _re\n"
            "try:\n"
            "    import resource as _res\n"
            f"    _mem = {max(64, int(mem_limit_mb))} * 1024 * 1024\n"
            "    for _lim_name, _val in ((getattr(_res, 'RLIMIT_AS', None), _mem), "
            f"(getattr(_res, 'RLIMIT_CPU', None), {max(1, int(math.ceil(timeout)))}), "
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
            "_NS = {'__builtins__': _SAFE_B, 'math': _m, 'collections': _col, "
            "'itertools': _it, 'heapq': _hq, 'bisect': _bi, 're': _re}\n"
            f"exec(compile({json.dumps(clean_code)}, '<tool_python>', 'exec'), _NS, _NS)\n"
        )

        safe_env = {k: v for k, v in os.environ.items() if not self._is_sensitive_env(k)}
        try:
            with tempfile.TemporaryDirectory(prefix="cerebro_tool_py_") as sandbox_dir:
                res = subprocess.run(
                    [sys.executable, "-I", "-c", runner_script],
                    check=False,
                    cwd=sandbox_dir,
                    env=safe_env,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
            out = res.stdout.strip()
            err = res.stderr.strip()
            if res.returncode == 0:
                return out if out else "[Python completed with zero output]"
            return f"[Traceback / Error]:\n{err}".strip()
        except subprocess.TimeoutExpired:
            return f"[Error: Python execution timed out after {timeout}s]"
        except Exception as e:
            return f"[Python Error: {e}]"

    def execute_kv_lookup(
        self,
        key: Optional[str] = None,
        entity: Optional[str] = None,
        attribute: Optional[str] = None,
        query: Optional[str] = None,
    ) -> str:
        """Performs exact / structured lookup against the normalized kv_facts catalog."""
        if self.factual_engine is None or not hasattr(self.factual_engine, "kv_get"):
            if query:
                return self.execute_factual_query(query)
            return "[Error: Factual KV engine unavailable]"

        rows = self.factual_engine.kv_get(key=key, entity=entity, attribute=attribute, limit=5)
        if not rows and query:
            rows = self.factual_engine.kv_get(key=query, limit=5)
            if not rows:
                # Parse natural phrasing "<attribute> of <entity>"
                m_of = re.match(r"^(?:what is (?:the )?)?(.+?)\s+of\s+(.+?)[\?\.]*$", str(query).strip(), re.IGNORECASE)
                if m_of:
                    rows = self.factual_engine.kv_get(
                        entity=m_of.group(2).strip(),
                        attribute=m_of.group(1).strip(),
                        limit=5,
                    )
        if not rows:
            target = key or (f"{entity}::{attribute}" if entity and attribute else (entity or query or ""))
            return f"[No matching KV fact found for '{target}']"
        if len(rows) == 1:
            return str(rows[0]["value"])
        return json.dumps(
            [{"key": r["key"], "entity": r["entity"], "attribute": r["attribute"], "value": r["value"]} for r in rows],
            default=str,
        )

    def execute_factual_query(self, query: str) -> str:
        """Queries relational factual database tables, normalized kv_facts, or curated knowledge."""
        q = str(query).strip()
        # Explicitly block any mutating / DDL SQL verbs
        if re.match(
            r"^\s*(?:DELETE|DROP|INSERT|UPDATE|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|PRAGMA|VACUUM)\b",
            q,
            re.IGNORECASE,
        ):
            return "[SQL Error: Only read-only SELECT/WITH queries are permitted]"
        # Direct single-statement SELECT execution (read-only enforced)
        if re.match(r"^\s*(?:SELECT|WITH)\b", q, re.IGNORECASE):
            if ";" in q.rstrip(";"):
                return "[SQL Error: Multi-statement queries are not permitted]"
            if self.factual_engine is not None:
                try:
                    if hasattr(self.factual_engine, "query_readonly"):
                        res = self.factual_engine.query_readonly(q)
                    else:
                        res = self.factual_engine.query(q)
                    if res:
                        return json.dumps(res, default=str)
                    return "[No matching records found]"
                except Exception as e:
                    return f"[SQL Error: {e}]"
            return "[Error: Factual database engine unavailable]"

        # Semantic / keyword lookup
        q_lower = q.lower()
        if self.factual_engine is not None:
            # 0. Direct normalized kv_facts exact match (handles instant KV imports & updates first)
            if hasattr(self.factual_engine, "kv_get"):
                kv_rows = self.factual_engine.kv_get(key=q, limit=3)
                if not kv_rows:
                    m_of = re.match(r"^(?:what is (?:the )?)?(.+?)\s+of\s+(.+?)[\?\.]*$", q, re.IGNORECASE)
                    if m_of:
                        kv_rows = self.factual_engine.kv_get(
                            entity=m_of.group(2).strip(),
                            attribute=m_of.group(1).strip(),
                            limit=3,
                        )
                if kv_rows:
                    return str(kv_rows[0]["value"]) if len(kv_rows) == 1 else json.dumps(
                        [{"key": r["key"], "value": r["value"]} for r in kv_rows], default=str
                    )

            # 1. Capital queries: "capital of France"
            m_cap = re.search(r"capital of\s+([a-zA-Z\s]+)", q_lower)
            if m_cap:
                country = m_cap.group(1).strip()
                res = self.factual_engine.query(
                    "SELECT capital FROM countries_and_capitals WHERE LOWER(country_name) LIKE ?",
                    (f"%{country}%",)
                )
                if res and "capital" in res[0]:
                    return res[0]["capital"]

            # 2. Chemical elements: "atomic number of Gold" or "symbol of Gold"
            m_chem = re.search(r"(?:atomic number|symbol|element)\s+(?:of\s+)?([a-zA-Z]+)", q_lower)
            if m_chem:
                elem = m_chem.group(1).strip()
                res = self.factual_engine.query(
                    "SELECT name, symbol, atomic_number, atomic_mass FROM periodic_table WHERE LOWER(name) = ? OR LOWER(symbol) = ?",
                    (elem, elem)
                )
                if res:
                    return json.dumps(res[0])

            # 3. Physical constants: "speed of light", "gas constant", etc.
            clean_const = re.sub(r"^(?:what is the|value of the|value of|lookup for)\s+", "", q_lower).strip()
            clean_const_stripped = clean_const.replace("'", "").replace("s", "")
            res = self.factual_engine.query(
                "SELECT name, symbol, value_str, unit FROM physical_constants WHERE LOWER(name) LIKE ? OR LOWER(symbol) = ?",
                (f"%{clean_const}%", clean_const)
            )
            if not res and clean_const_stripped:
                res = self.factual_engine.query(
                    "SELECT name, symbol, value_str, unit FROM physical_constants WHERE LOWER(name) LIKE ?",
                    (f"%{clean_const_stripped}%",)
                )
            if res:
                return json.dumps(res[0])
            for k in ("speed of light", "planck", "gravitational", "boltzmann", "avogadro", "gas constant", "elementary charge", "electron rest mass", "proton rest mass", "fine-structure"):
                if k in q_lower:
                    res = self.factual_engine.query(
                        "SELECT name, symbol, value_str, unit FROM physical_constants WHERE LOWER(name) LIKE ?",
                        (f"%{k}%",)
                    )
                    if res:
                        return json.dumps(res[0])

        # Common fallback facts
        known_facts = {
            "chemical formula for water": "H2O",
            "chemical formula of water": "H2O",
            "capital of france": "Paris",
            "capital of japan": "Tokyo",
            "capital of germany": "Berlin",
            "capital of india": "New Delhi",
            "capital of italy": "Rome",
        }
        for k, v in known_facts.items():
            if k in q_lower:
                return v

        return f"[Factual lookup for '{q}' retrieved with zero matches]"

    @staticmethod
    def _parse_functional_args(raw_args: str) -> Optional[Dict[str, Any]]:
        """Safely parses Python-style literal positional/keyword call arguments via AST (no eval)."""
        try:
            call_node = ast.parse(f"_fn({raw_args})", mode="eval").body
            if not isinstance(call_node, ast.Call):
                return None
            parsed: Dict[str, Any] = {}
            pos_vals = []
            for arg in call_node.args:
                pos_vals.append(ast.literal_eval(arg))
            for kw in call_node.keywords:
                if kw.arg is not None:
                    parsed[kw.arg] = ast.literal_eval(kw.value)
            if pos_vals:
                if len(pos_vals) == 1 and not parsed:
                    parsed["input"] = pos_vals[0]
                else:
                    parsed["_positional"] = pos_vals
            return parsed if parsed else None
        except Exception:
            return None

    def dispatch_call(self, tool_name: str, arguments: Union[Dict[str, Any], str]) -> str:
        """Routes a named tool call to its handler."""
        name = str(tool_name).lower().strip()

        # Parse arguments if passed as JSON string or key=val string
        args = arguments
        if isinstance(args, str):
            clean_str = args.strip()
            # If wrapped in quotes: strip them
            if (clean_str.startswith('"') and clean_str.endswith('"')) or (clean_str.startswith("'") and clean_str.endswith("'")):
                clean_str = clean_str[1:-1].strip()
            try:
                args = json.loads(clean_str)
            except Exception:
                ast_args = self._parse_functional_args(args.strip())
                if isinstance(ast_args, dict):
                    args = ast_args
                else:
                    # Check keyword argument syntax: code='...', expression='...', query='...'
                    kw_match = re.match(r"^([a-zA-Z_]+)\s*=\s*['\"]?(.*?)['\"]?$", clean_str, re.DOTALL)
                    if kw_match:
                        args = {kw_match.group(1): kw_match.group(2).rstrip("'\"")}
                    else:
                        args = {"input": clean_str}
        if not isinstance(args, dict):
            args = {"input": str(args)}

        # 1. Calculator
        if name in ("calc", "calculator", "math", "evaluate_math"):
            expr = args.get("expression") or args.get("query") or args.get("formula") or args.get("input") or ""
            return self.execute_calculator(str(expr))

        # 2. Python REPL
        if name in ("python", "python_interpreter", "code_interpreter", "run_python", "py"):
            code = args.get("code") or args.get("script") or args.get("command") or args.get("input") or ""
            return self.execute_python(str(code))

        # 3. Direct KV Store Lookup
        if name in ("kv_get", "kv_lookup", "get_fact"):
            pos = args.get("_positional")
            key = args.get("key")
            entity = args.get("entity")
            attribute = args.get("attribute") or args.get("attr")
            query = args.get("query") or args.get("input")
            if isinstance(pos, list):
                if len(pos) >= 2:
                    entity = entity or str(pos[0])
                    attribute = attribute or str(pos[1])
                elif len(pos) == 1:
                    key = key or str(pos[0])
            return self.execute_kv_lookup(key=key, entity=entity, attribute=attribute, query=query)

        # 4. Factual & Knowledge Base (structured KV or SQL)
        if name in ("factual", "factual_db", "search", "facts", "knowledge", "sql_query", "factual_lookup", "web_search"):
            if "key" in args or "entity" in args or "attribute" in args:
                return self.execute_kv_lookup(
                    key=args.get("key"),
                    entity=args.get("entity"),
                    attribute=args.get("attribute") or args.get("attr"),
                    query=args.get("query") or args.get("input"),
                )
            pos = args.get("_positional")
            if isinstance(pos, list) and len(pos) >= 2:
                return self.execute_kv_lookup(entity=str(pos[0]), attribute=str(pos[1]))
            query = args.get("query") or args.get("expression") or args.get("input") or args.get("q") or ""
            return self.execute_factual_query(str(query))

        # 5. Read-only System Monitor Telemetry
        if name in ("sysmon", "system_info", "sysinfo"):
            pos = args.get("_positional")
            metric = args.get("metric") or args.get("input") or (str(pos[0]) if isinstance(pos, list) and pos else "")
            return self.execute_sysmon(str(metric))

        return f"[Unknown Tool: {tool_name}]"

    def execute_sysmon(self, metric: str) -> str:
        """System monitor & safe management actions (telemetry, diagnostics, optimization)."""
        import glob
        import os
        import subprocess

        m = str(metric or "").strip().lower()
        if m in ("cpu_temp", "temp", "thermal", "cpu"):
            zones = []
            for zp in sorted(glob.glob("/sys/class/thermal/thermal_zone*")):
                try:
                    t_raw = open(os.path.join(zp, "temp")).read().strip()
                    z_type = open(os.path.join(zp, "type")).read().strip() if os.path.exists(os.path.join(zp, "type")) else os.path.basename(zp)
                    if t_raw.lstrip("-").isdigit():
                        zones.append(f"{z_type}: {int(t_raw)/1000.0:.1f}C")
                except Exception:
                    continue
            if zones:
                return " | ".join(zones)
            return subprocess.getoutput("sensors | head -n 12")
        if m in ("ram", "mem", "memory"):
            return subprocess.getoutput("free -h")
        if m in ("gpu", "vram", "nvidia"):
            return subprocess.getoutput("nvidia-smi --query-gpu=name,memory.used,memory.total,temperature.gpu,utilization.gpu --format=csv,noheader")
        if m in ("load", "loadavg", "cpu_load"):
            l1, l5, l15 = os.getloadavg()
            return f"loadavg: {l1:.2f}, {l5:.2f}, {l15:.2f} (cores={os.cpu_count()})"
        if m in ("disk", "df", "storage"):
            return subprocess.getoutput("df -h / && echo '--- Inodes ---' && df -i /")
        if m in ("top_mem", "procs", "ps"):
            return subprocess.getoutput("ps aux --sort=-%mem | head -n 8")
        if m in ("top_cpu", "cpu_procs"):
            return subprocess.getoutput("ps aux --sort=-%cpu | head -n 8")
        if m in ("ports", "net", "network"):
            return subprocess.getoutput("ss -tulnp | head -n 20")
        if m in ("io", "iowait", "vmstat"):
            return subprocess.getoutput("vmstat 1 2 | tail -n 3")
        if m in ("oom", "oom_logs"):
            out = subprocess.getoutput("journalctl -k -n 50 --no-pager 2>/dev/null | grep -i -E 'oom|killed process' | tail -n 10")
            return out if out.strip() else "No recent OOM killer events found."
        if m in ("zombies", "zombie"):
            out = subprocess.getoutput("ps aux | awk '$8 ~ /Z/'")
            return out if out.strip() else "No zombie processes found."
        if m in ("services", "failed_services", "systemd"):
            return subprocess.getoutput("systemctl --failed --no-pager | head -n 15")
        if m in ("logs", "errors", "journal"):
            return subprocess.getoutput("journalctl -p err -n 12 --no-pager 2>/dev/null || echo 'journalctl unavailable'")
        if m in ("health_check", "health", "status"):
            l1, l5, l15 = os.getloadavg()
            mem = subprocess.getoutput("free -h | awk 'NR==2{print $3\"/\"$2\" (avail \"$7\")\"}'")
            disk = subprocess.getoutput("df -h / | awk 'NR==2{print $5\" used (\"$4\" free)\"}'")
            gpu = subprocess.getoutput("nvidia-smi --query-gpu=memory.used,memory.total,temperature.gpu --format=csv,noheader 2>/dev/null || echo 'N/A'")
            return f"Load: {l1:.2f}/{l5:.2f}/{l15:.2f} | RAM: {mem} | Disk /: {disk} | GPU: {gpu}"
        if m in ("vacuum_logs", "clean_logs"):
            return subprocess.getoutput("journalctl --user --vacuum-size=100M 2>&1 || echo 'Run with sudo for system journal'")
        if m in ("cleanup_tmp", "clean_tmp"):
            out = subprocess.getoutput("find /tmp -maxdepth 2 -user $(id -u) -type f -mtime +7 -print -delete 2>/dev/null | head -n 20")
            return f"Cleaned stale user /tmp files:\n{out}" if out.strip() else "No stale user /tmp files (>7d) found."
        if m in ("sync_fs", "drop_caches"):
            os.sync()
            return "Synced filesystem buffers (`os.sync()` completed safely)."
        if m in ("renice_top", "throttle_cpu"):
            pid = subprocess.getoutput("ps -u $(id -u) -o pid=,pcpu=,comm= --sort=-pcpu | awk '$1>1 && $3!=\"ps\"{print $1; exit}'").strip()
            if pid.isdigit() and int(pid) > 1:
                res = subprocess.getoutput(f"renice +10 -p {pid}")
                return f"Lowered CPU priority for PID {pid}: {res}"
            return "No eligible user process found to renice."
        if m in ("ionice_top", "throttle_io"):
            pid = subprocess.getoutput("ps -u $(id -u) -o pid=,pcpu=,comm= --sort=-pcpu | awk '$1>1 && $3!=\"ps\"{print $1; exit}'").strip()
            if pid.isdigit() and int(pid) > 1:
                res = subprocess.getoutput(f"ionice -c 3 -p {pid} && echo 'Set idle I/O class'")
                return f"PID {pid}: {res}"
            return "No eligible user process found to ionice."
        return (
            f"[Unknown sysmon action '{m}'. Supported: cpu_temp, ram, gpu, load, disk, "
            "top_mem, top_cpu, ports, io, oom, zombies, services, logs, health_check, "
            "vacuum_logs, cleanup_tmp, sync_fs, renice_top, ionice_top]"
        )

    def execute_raw_call_string(self, raw_str: str) -> str:
        """Parses and executes raw model outputs like calc(15 + 8) or <tool_call>...JSON...</tool_call>."""
        raw = raw_str.strip()

        # Strip delimiters
        for tag in ("<act>", "<tool_call>", "<tool_use>"):
            if raw.startswith(tag):
                raw = raw[len(tag):].strip()
        for tag in ("</act>", "</tool_call>", "</tool_use>"):
            if raw.endswith(tag):
                raw = raw[:-len(tag)].strip()
        raw = raw.strip()

        # Check JSON tool call: {"name": "...", "arguments": {...}}
        if ("{" in raw and "}" in raw) and ("\"name\"" in raw or "'name'" in raw):
            try:
                start_idx = raw.find("{")
                end_idx = raw.rfind("}") + 1
                json_str = raw[start_idx:end_idx]
                obj = json.loads(json_str)
                fn = obj.get("name") or obj.get("function", "")
                arguments = obj.get("arguments") or obj.get("parameters", {})
                return self.dispatch_call(fn, arguments)
            except Exception:
                pass

        # Check functional syntax: calc(...) or python(...)
        fn_match = re.match(r"^([a-zA-Z_][a-zA-Z0-9_]*)\s*\((.*)\)$", raw, re.DOTALL)
        if fn_match:
            fn = fn_match.group(1).lower()
            inner = fn_match.group(2).strip()
            return self.dispatch_call(fn, inner)

        # Fallback to calculator if it looks arithmetic
        if re.match(r"^[\d\s\+\-\*\/\(\)\.\^eE]+$", raw):
            return self.execute_calculator(raw)

        return f"[Cannot parse tool call: '{raw[:80]}']"
