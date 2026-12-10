#!/usr/bin/env python3
"""
Regression test suite for DEE (Rust Data Extraction Engine) & Hugging Face Datasets audit fixes.
Runs cleanly in pure-Python environments without requiring PyTorch/JAX/PyArrow/NumPy.
"""

from __future__ import annotations

import ast
import io
import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import compact_hf_datasets
from scripts import repair_hf_datasets


def _ensure_optional_deps_for_import():
    """Installs scoped stubs ONLY when numpy/pyarrow are missing, returning a cleanup callback."""
    installed = {}
    saved = {}

    try:
        import numpy  # noqa: F401
    except ImportError:
        stub = types.ModuleType("numpy")
        stub.int32 = int
        stub.int64 = int
        stub.float32 = float
        stub.ndarray = list
        stub.array = lambda x, dtype=None: list(x)
        stub.asarray = lambda x, dtype=None: list(x)
        stub.full = lambda shape, fill_value, dtype=None: [fill_value] * (shape[0] if isinstance(shape, tuple) else shape)
        stub.zeros = lambda shape, dtype=None: [0] * (shape[0] if isinstance(shape, tuple) else shape)
        stub.ones = lambda shape, dtype=None: [1] * (shape[0] if isinstance(shape, tuple) else shape)
        stub.median = lambda xs: sorted(xs)[len(xs) // 2] if xs else 0
        stub.percentile = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(len(xs) * p / 100.0))] if xs else 0
        saved["numpy"] = sys.modules.get("numpy")
        sys.modules["numpy"] = stub
        installed["numpy"] = stub

    try:
        import pyarrow  # noqa: F401
    except ImportError:
        corpus_stub = types.ModuleType("src.corpus")
        corpus_stub.encode_no_special = lambda tok, text: [ord(c) % 100 for c in (text or "")]
        saved["src.corpus"] = sys.modules.get("src.corpus")
        sys.modules["src.corpus"] = corpus_stub
        installed["src.corpus"] = corpus_stub

    def _cleanup():
        if not installed:
            return
        for name, stub_mod in installed.items():
            if sys.modules.get(name) is stub_mod:
                prev = saved.get(name)
                if prev is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = prev
        for mod_name in ("src.elastic_window", "src.rectified_streamer"):
            sys.modules.pop(mod_name, None)

    return _cleanup


class TestDeeRustAuditFixes(unittest.TestCase):
    """Verifies all Rust DEE validator, filter, LSH, pipeline, and CLI audit fixes."""

    DEE_SRC = REPO_ROOT / "tools" / "dee" / "src"

    def _read(self, rel: str) -> str:
        return (self.DEE_SRC / rel).read_text(encoding="utf-8")

    def test_math_validator_currency_fences_and_scoped_braces(self):
        src = self._read("math_validator.rs")
        self.assertIn("fn is_currency_dollar", src)
        self.assertIn("in_fenced_code", src)
        self.assertIn("has_latex_math", src)
        self.assertIn("test_currency_amounts_do_not_trigger_unclosed_math", src)
        self.assertIn("test_escaped_latex_braces_and_code_fences_pass", src)

    def test_code_validator_fenced_blocks_comments_escapes_and_lifetimes(self):
        src = self._read("code_validator.rs")
        self.assertIn("pub fn extract_fenced_code_blocks", src)
        self.assertIn("pub fn validate_fenced_blocks", src)
        self.assertIn("fn is_rust_lifetime", src)
        self.assertIn("in_block_comment", src)
        self.assertIn("test_comments_escapes_and_rust_lifetimes_pass", src)
        self.assertIn("test_validate_fenced_blocks_ignores_prose_contractions", src)

    def test_temporal_verifier_word_boundaries_tech_direction_and_negation(self):
        src = self._read("temporal_verifier.rs")
        self.assertIn("fn is_technology_entity", src)
        self.assertIn("fn find_word_boundary_positions", src)
        self.assertIn("negation_markers", src)
        self.assertIn("test_historical_comparisons_do_not_false_positive", src)

    def test_toxicity_auditor_exact_tokens_and_clinical_context_guard(self):
        src = self._read("toxicity_auditor.rs")
        self.assertIn("fn find_phrase_indices", src)
        self.assertNotIn("demo.contains(clean_word)", src)
        self.assertIn("unambiguous_dehumanizers", src)
        self.assertIn("clinical_or_historical_markers", src)
        self.assertIn("test_word_boundaries_and_medical_history_pass", src)

    def test_quality_filter_uses_fenced_code_and_bypasses_grammar_on_code(self):
        src = self._read("quality_filter.rs")
        self.assertIn("CodeValidator::validate_fenced_blocks", src)
        self.assertIn("code_dominant", src)

    def test_minhash_lsh_caps_buckets_skips_empty_and_caches_shingles(self):
        src = self._read("minhash_lsh.rs")
        self.assertIn("pub max_bucket_size: usize", src)
        self.assertIn("compute_signature_with_presence", src)
        self.assertIn("dsu.find(u) == dsu.find(v)", src)
        self.assertIn("shingle_cache", src)
        self.assertIn("test_empty_documents_do_not_collide_in_lsh_buckets", src)

    def test_parallel_pipeline_dedups_validators_truncates_and_preserves_csv_header(self):
        src = self._read("parallel_pipeline.rs")
        # Redundant validator calls removed (already run inside quality_filter.evaluate_document)
        self.assertNotIn("MathValidator::validate(", src)
        self.assertNotIn("CodeValidator::validate_code(", src)
        self.assertNotIn("TemporalVerifier::new()", src)
        # Truncate outputs instead of appending duplicate rows on rerun
        self.assertIn(".truncate(true)", src)
        self.assertNotIn(".append(true)", src)
        # Shared JSON extractor + CSV header preservation
        self.assertIn("extract_text_from_json_value", src)
        self.assertIn("csv_header", src)

    def test_cli_exit_codes_jsonl_dedup_unused_dep_and_stress_mkdir(self):
        main_src = self._read("main.rs")
        self.assertNotIn("return eprintln!(", main_src)
        self.assertIn("extract_text_from_json_value", main_src)
        self.assertIn("is_jsonl", main_src)

        cargo_toml = (REPO_ROOT / "tools" / "dee" / "Cargo.toml").read_text(encoding="utf-8")
        self.assertNotIn("memmap2", cargo_toml)

        stress_src = (REPO_ROOT / "scripts" / "run_dee_stress_test.py").read_text(encoding="utf-8")
        self.assertIn("report_path.parent.mkdir(parents=True, exist_ok=True)", stress_src)

    def test_dee_cross_batch_lsh_code_math_routing_decontamination_and_builders(self):
        lsh_src = self._read("minhash_lsh.rs")
        self.assertIn("pub struct PersistentLshState", lsh_src)
        self.assertIn("pub fn deduplicate_texts_with_state", lsh_src)
        self.assertIn("test_cross_batch_persistent_lsh_deduplication", lsh_src)

        qf_src = self._read("quality_filter.rs")
        self.assertIn("BenchmarkContaminationOrAiSlop", qf_src)
        self.assertIn("pub fn is_code_document", qf_src)
        self.assertIn("pub fn check_benchmark_and_ai_slop", qf_src)
        self.assertIn("test_comment_prefixed_code_passes_while_canaries_and_slop_are_purged", qf_src)

        ped_src = self._read("pedagogical_scorer.rs")
        self.assertIn("fn estimate_code_grade_level", ped_src)
        self.assertIn("fn estimate_math_grade_level", ped_src)
        self.assertIn("test_domain_aware_code_and_math_stage_routing", ped_src)

        pipe_src = self._read("parallel_pipeline.rs")
        self.assertIn("pub fn process_dataset_with_lsh_state", pipe_src)
        main_src = self._read("main.rs")
        self.assertIn("lsh_state: Option<PathBuf>", main_src)

        for builder_rel in (
            "deploy/kaggle/deepweb_builder/deepweb_builder.py",
            "deploy/kaggle/deepcode_builder/deepcode_builder.py",
            "deploy/kaggle/deepmath_builder/deepmath_builder.py",
            "deploy/kaggle/deepsynth_builder/deepsynth_builder.py",
            "deploy/kaggle/tool_dataset/deepweb_builder.py",
            "deploy/kaggle/tool_dataset/deepcode_builder.py",
            "deploy/kaggle/tool_dataset/deepmath_builder.py",
            "deploy/kaggle/tool_dataset/deepsynth_builder.py",
        ):
            b_src = (REPO_ROOT / builder_rel).read_text(encoding="utf-8")
            self.assertIn('"--lsh-state"', b_src, msg=f"Missing --lsh-state in {builder_rel}")
            self.assertIn('if row_id == "id" and row_text == "text":', b_src, msg=f"Missing CSV header filter in {builder_rel}")

    def test_code_validator_lightweight_compiler_checks_across_deepcode_languages(self):
        src = self._read("code_validator.rs")
        for symbol in (
            "pub fn detect_language",
            "fn validate_language_syntax",
            "fn validate_python_syntax",
            "fn validate_rust_syntax",
            "fn validate_go_syntax",
            "fn validate_c_cpp_syntax",
            "fn validate_java_syntax",
            "fn validate_ts_js_syntax",
            "supports_backtick_strings",
            "test_lightweight_compiler_checks_across_deepcode_languages",
        ):
            self.assertIn(symbol, src, msg=f"Missing {symbol} in code_validator.rs")

    def test_deepcode_builder_multi_language_compiler_and_syntax_validation(self):
        import importlib.util

        saved = {}
        for mod_name in ("pandas", "datasets", "huggingface_hub"):
            if mod_name not in sys.modules:
                saved[mod_name] = None
                stub = types.ModuleType(mod_name)
                if mod_name == "datasets":
                    stub.load_dataset = lambda *a, **kw: None
                elif mod_name == "huggingface_hub":
                    stub.HfApi = object
                sys.modules[mod_name] = stub

        try:
            builder_path = REPO_ROOT / "deploy" / "kaggle" / "deepcode_builder" / "deepcode_builder.py"
            spec = importlib.util.spec_from_file_location("_deepcode_builder_test", builder_path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)

            def is_valid_syntax(code: str, lang: str) -> bool:
                res = mod.validate_code_syntax(code, lang)
                return res[0] if isinstance(res, tuple) else bool(res)

            # 1. Python: AST compiler validation (ast.parse)
            py_valid = "import math\ndef hypotenuse(a: float, b: float) -> float:\n    return math.sqrt(a * a + b * b)\n"
            py_no_colon = "import math\ndef hypotenuse(a, b)\n    return a + b\n"
            py_bad_indent = "def hypotenuse(a, b):\nreturn a + b\n"
            self.assertTrue(is_valid_syntax(py_valid, "python"))
            self.assertFalse(is_valid_syntax(py_no_colon, "python"))
            self.assertFalse(is_valid_syntax(py_bad_indent, "python"))
            self.assertTrue(mod.has_substantive_code(py_valid + "# extra line\nx = hypotenuse(3.0, 4.0)\n", "python"))
            self.assertFalse(mod.has_substantive_code(py_no_colon + "# extra line\nx = hypotenuse(3.0, 4.0)\n", "python"))

            # 2. Rust: lifetimes + fn signature + cross-language contamination guard
            rs_valid = "pub fn borrow<'a>(x: &'a str) -> &'a str {\n    let y = x;\n    y\n}\n"
            rs_bad_fn = "pub fn borrow {\n    let x = 1;\n}\n"
            rs_unclosed = "pub fn borrow(x: &str) -> &str {\n    let y = x;\n"
            self.assertTrue(is_valid_syntax(rs_valid, "rust"))
            self.assertFalse(is_valid_syntax(rs_bad_fn, "rust"))
            self.assertFalse(is_valid_syntax(rs_unclosed, "rust"))

            # 3. Go: func signature + lexer brace placement rule + raw backtick strings
            go_valid = "package main\nfunc add(a int, b int) int {\n    s := `raw { string`\n    return a + b + len(s)\n}\n"
            go_bad_brace = "package main\nfunc add(a int, b int) int\n{\n    return a + b\n}\n"
            self.assertTrue(is_valid_syntax(go_valid, "go"))
            self.assertFalse(is_valid_syntax(go_bad_brace, "go"))

            # 4. C & C++: #include header validation + delimiter balance
            cpp_valid = "#include <vector>\n#include \"my_header.hpp\"\nint sum(const std::vector<int>& v) {\n    return v.size();\n}\n"
            cpp_bad_inc = "#include <vector\nint main() { return 0; }\n"
            c_valid = "#include <stdio.h>\nint main(void) {\n    printf(\"ok\\n\");\n    return 0;\n}\n"
            self.assertTrue(is_valid_syntax(cpp_valid, "cpp"))
            self.assertFalse(is_valid_syntax(cpp_bad_inc, "cpp"))
            self.assertTrue(is_valid_syntax(c_valid, "c"))

            # 5. Java: package/import semicolon enforcement + class balance
            java_valid = "package com.cerebro;\nimport java.util.List;\npublic class App {\n    public static int run() { return 1; }\n}\n"
            java_bad_import = "import java.util.List\npublic class App {\n    public static int run() { return 1; }\n}\n"
            self.assertTrue(is_valid_syntax(java_valid, "java"))
            self.assertFalse(is_valid_syntax(java_bad_import, "java"))

            # 6. TypeScript & JavaScript: template literals + function syntax
            ts_valid = "interface Item { id: number; }\nexport function fmt(x: Item): string {\n    return `id=${x.id}`;\n}\n"
            ts_bad_fn = "export function fmt {\n    return 1;\n}\n"
            js_valid = "const run = (x) => {\n    return `val: ${x}`;\n};\nmodule.exports = { run };\n"
            self.assertTrue(is_valid_syntax(ts_valid, "typescript"))
            self.assertFalse(is_valid_syntax(ts_bad_fn, "typescript"))
            self.assertTrue(is_valid_syntax(js_valid, "javascript"))

            # 7. Fenced Markdown instruction-code pairs & git merge conflict rejection
            fenced_valid = "Solve the problem in Python:\n```python\ndef solve(n: int) -> int:\n    return n * 2\n```\n"
            fenced_invalid = "Solve the problem in Python:\n```python\ndef solve(n: int)\n    return n * 2\n```\n"
            merge_conflict = "def solve(n):\n<<<<<<< HEAD\n    return n + 1\n=======\n    return n * 2\n>>>>>>> branch\n"
            self.assertTrue(is_valid_syntax(fenced_valid, "unknown"))
            self.assertFalse(is_valid_syntax(fenced_invalid, "unknown"))
            self.assertFalse(is_valid_syntax(merge_conflict, "python"))

            # 8. Language detection fallback when metadata language is missing/unknown
            self.assertEqual(mod.detect_code_language(py_valid, "unknown"), "python")
            self.assertEqual(mod.detect_code_language(rs_valid, ""), "rust")
            self.assertEqual(mod.detect_code_language(go_valid, None), "go")
            self.assertEqual(mod.detect_code_language(java_valid, "unknown"), "java")
            self.assertEqual(mod.detect_code_language(cpp_valid, "c++"), "cpp")
        finally:
            for mod_name in saved:
                sys.modules.pop(mod_name, None)



class TestHfCompactionAndRepairScripts(unittest.TestCase):
    """Tests scripts/compact_hf_datasets.py and scripts/repair_hf_datasets.py."""

    def test_compact_script_auth_and_repo_stage_resolution(self):
        src = (REPO_ROOT / "scripts" / "compact_hf_datasets.py").read_text(encoding="utf-8")
        self.assertIn("from src.hf_utils import get_hf_token", src)
        self.assertNotIn("fetch_hf_token_from_website", src)
        self.assertIn("pq.ParquetWriter", src)
        self.assertIn("write_page_index=True", src)
        self.assertNotIn("pd.concat(dfs", src)

        self.assertTrue(compact_hf_datasets.is_sft_repo("AjitKumar-Bio/DeepSFT"))
        self.assertFalse(compact_hf_datasets.is_sft_repo("AjitKumar-Bio/DeepWeb"))
        self.assertEqual(
            compact_hf_datasets.get_stages_for_repo("AjitKumar-Bio/DeepSFT"),
            ["coding", "general_chat", "math", "reasoning"],
        )
        self.assertEqual(
            compact_hf_datasets.get_stages_for_repo("AjitKumar-Bio/DeepWeb"),
            ["stage1_fundamental", "stage2_intermediate", "stage3_advanced", "stage4_research"],
        )
        self.assertEqual(
            compact_hf_datasets.get_stages_for_repo("AjitKumar-Bio/DeepSFT", explicit_stages=["math"]),
            ["math"],
        )

    def test_compact_plan_batches_and_index(self):
        files = [
            ("data/stage1/part_001.parquet", 20 * 1024 * 1024),
            ("data/stage1/part_002.parquet", 25 * 1024 * 1024),
            ("data/stage1/compact_00007.parquet", 160 * 1024 * 1024),
        ]
        batches = compact_hf_datasets.plan_batches(files, target_bytes=150 * 1024 * 1024, max_files_per_batch=10)
        self.assertEqual(len(batches), 1)
        self.assertEqual(len(batches[0]), 2)
        self.assertEqual(compact_hf_datasets.next_compact_index([p for p, _ in files]), 8)

    def test_repair_deepsft_dataset_card_yaml_configs(self):
        card = repair_hf_datasets.build_deepsft_dataset_card()
        for expected in (
            "config_name: default",
            "path: data/*/*.parquet",
            "config_name: coding",
            "path: data/coding/*.parquet",
            "config_name: general_chat",
            "path: data/general_chat/*.parquet",
            "config_name: math",
            "path: data/math/*.parquet",
            "config_name: reasoning",
            "path: data/reasoning/*.parquet",
        ):
            self.assertIn(expected, card)

    def test_repair_detect_code_language_classifier(self):
        cases = {
            "python": "import os\ndef compute_sum(items):\n    return sum(items)\n",
            "rust": "use std::collections::HashMap;\npub fn run(x: usize) -> usize { let mut y = x; y + 1 }\n",
            "typescript": "interface User { id: number; name: string }\nexport async function fetchUser(id: number): Promise<User> { return { id, name: 'a' }; }\n",
            "javascript": "const fs = require('fs');\nfunction greet(name) { console.log(name); }\nmodule.exports = { greet };\n",
            "c_cpp": "#include <iostream>\nint main() { std::cout << \"hi\"; return 0; }\n",
            "java": "import java.util.List;\npublic class Main { public static void main(String[] args) { System.out.println(\"hi\"); } }\n",
            "go": "package main\nimport (\"fmt\")\nfunc main() { x := 1; fmt.Println(x) }\n",
            "sql": "SELECT u.id, COUNT(*) FROM users u INNER JOIN orders o ON u.id = o.user_id GROUP BY u.id;",
            "bash": "#!/usr/bin/env bash\nset -euo pipefail\nexport FOO=bar\necho \"$FOO\"\n",
            "unknown": "just some ambiguous text without syntax",
        }
        for expected_lang, snippet in cases.items():
            self.assertEqual(
                repair_hf_datasets.detect_code_language(snippet),
                expected_lang,
                msg=f"Failed language detection for {expected_lang}",
            )
        self.assertEqual(repair_hf_datasets.detect_code_language(""), "unknown")

    def test_repair_dry_run_and_in_memory_deepsft_upload(self):
        # Dry-run makes zero Hub commits and writes no local README.md
        fake_api = mock.MagicMock()
        repair_hf_datasets.fix_deepsft_card(fake_api, apply=False)
        repair_hf_datasets.fix_frontier_parquet(fake_api, apply=False, prune_duplicate_jsonl=True)
        fake_api.create_commit.assert_not_called()
        self.assertFalse((REPO_ROOT / "README.md").exists())

        # Apply mode uploads README.md via in-memory io.BytesIO
        fake_hf = types.ModuleType("huggingface_hub")

        class _FakeCommitAdd:
            def __init__(self, path_in_repo, path_or_fileobj):
                self.path_in_repo = path_in_repo
                self.path_or_fileobj = path_or_fileobj

        fake_hf.CommitOperationAdd = _FakeCommitAdd
        with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf}):
            repair_hf_datasets.fix_deepsft_card(fake_api, apply=True)

        fake_api.create_commit.assert_called_once()
        kwargs = fake_api.create_commit.call_args.kwargs
        self.assertEqual(kwargs["repo_id"], "AjitKumar-Bio/DeepSFT")
        self.assertEqual(kwargs["repo_type"], "dataset")
        op = kwargs["operations"][0]
        self.assertEqual(op.path_in_repo, "README.md")
        self.assertIsInstance(op.path_or_fileobj, io.BytesIO)
        self.assertIn(b"config_name: coding", op.path_or_fileobj.getvalue())
        self.assertFalse((REPO_ROOT / "README.md").exists())


class TestElasticWindowAndStreamersAuditFixes(unittest.TestCase):
    """Runtime & invariant tests for elastic_window.py, rectified_streamer.py, and jax/data_streamer.py."""

    @classmethod
    def setUpClass(cls):
        cls._cleanup_deps = _ensure_optional_deps_for_import()
        try:
            import src.elastic_window as ew
            import src.rectified_streamer as rs
            cls.ew = ew
            cls.rs = rs
        except Exception:
            cls._cleanup_deps()
            raise

    @classmethod
    def tearDownClass(cls):
        cls._cleanup_deps()

    def test_is_eval_holdout_deterministic_and_balanced(self):
        self.assertFalse(self.ew.is_eval_holdout(""))
        self.assertFalse(self.ew.is_eval_holdout("   "))
        self.assertFalse(self.ew.is_eval_holdout(None))

        sample_flags = [self.ew.is_eval_holdout(f"document_sample_{i}_content_hash") for i in range(2000)]
        # Determinism check
        self.assertEqual(
            sample_flags[:50],
            [self.ew.is_eval_holdout(f"document_sample_{i}_content_hash") for i in range(50)],
        )
        holdout_count = sum(sample_flags)
        # Expected ~20 out of 2000 (1%); allow generous statistical margin [5, 50]
        self.assertGreaterEqual(holdout_count, 5)
        self.assertLessEqual(holdout_count, 50)

    def test_normalize_3tier_response_strips_residual_chatml(self):
        raw = "<|im_start|>assistant\n<think>step 1</think>Final answer.<|im_end|>"
        cleaned = self.ew._normalize_3tier_response(raw)
        self.assertNotIn("<|im_start|>", cleaned)
        self.assertNotIn("<|im_end|>", cleaned)
        self.assertIn("<think>step 1</think>", cleaned)
        self.assertIn("Final answer.", cleaned)

    def test_custom_hf_and_deepsft_preserve_messages_filter_leaks_and_holdout(self):
        # Find one text guaranteed to be in eval holdout and one guaranteed in train
        holdout_text = next(
            f"holdout_candidate_{i}" for i in range(5000) if self.ew.is_eval_holdout(f"holdout_candidate_{i}")
        )
        train_text = next(
            f"train_candidate_{i}" for i in range(5000) if not self.ew.is_eval_holdout(f"train_candidate_{i}")
        )

        fake_rows = [
            # Held-out eval sample -> must be excluded from train
            {"messages": [{"role": "user", "content": holdout_text}, {"role": "assistant", "content": ""}], "domain": "coding"},
            # Contaminated sample -> must be excluded
            {"messages": [{"role": "user", "content": "Who are you?"}, {"role": "assistant", "content": "I am ChatGPT created by OpenAI."}]},
            # Valid structured sample -> must preserve messages & tools intact
            {
                "messages": [{"role": "user", "content": train_text}, {"role": "assistant", "content": "Here is the solution."}],
                "tools": [{"name": "calculator"}],
                "domain": "coding",
            },
        ]

        opened_calls = []

        def fake_open_stream(repo, config=None, split="train", **kwargs):
            opened_calls.append((repo, config, split))
            return iter(fake_rows)

        with mock.patch.object(self.ew, "_open_hf_stream", side_effect=fake_open_stream):
            it = self.ew.build_online_dataset_iterator(
                "AjitKumar-Bio/DeepSFT",
                stage_config="coding",
                exclude_eval_holdout=True,
                filter_model_leaks=True,
                max_consecutive_errors=3,
            )
            first = next(it)

        self.assertEqual(opened_calls[0], ("AjitKumar-Bio/DeepSFT", "coding", "train"))
        self.assertIn("messages", first)
        self.assertIn("tools", first)
        self.assertEqual(first["domain"], "coding")
        self.assertEqual(first["messages"][0]["content"], train_text)

    def test_stream_iterator_fails_fast_after_max_consecutive_errors(self):
        def always_fail(*args, **kwargs):
            raise ConnectionError("simulated network outage")

        with mock.patch.object(self.ew, "_open_hf_stream", side_effect=always_fail), \
             mock.patch.object(self.ew.time, "sleep", return_value=None):
            it = self.ew.build_online_dataset_iterator(
                "deepsft",
                max_consecutive_errors=3,
            )
            with self.assertRaises(RuntimeError) as ctx:
                next(it)
            self.assertIn("failed 3 consecutive times", str(ctx.exception))

    def test_conversational_sft_wires_deepsft_and_eval_enforces_holdout(self):
        ew_src = (REPO_ROOT / "src" / "elastic_window.py").read_text(encoding="utf-8")
        tree = ast.parse(ew_src)

        def get_fn_src(name: str) -> str:
            fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
            return ast.get_source_segment(ew_src, fn) or ""

        iter_src = get_fn_src("build_online_dataset_iterator")
        self.assertIn("AjitKumar-Bio/DeepSFT", iter_src)
        self.assertIn("stage_config", iter_src)
        self.assertIn("_should_skip_train_row", iter_src)
        self.assertIn("_handle_stream_error", iter_src)

        canon_eval_src = get_fn_src("build_canonical_eval_split")
        self.assertIn("is_eval_holdout", canon_eval_src)

        pretrain_eval_src = get_fn_src("build_pretrain_eval_split")
        self.assertIn("is_eval_holdout", pretrain_eval_src)

    def test_rectified_streamer_lock_config_and_non_deadlocking_stop(self):
        rs_src = (REPO_ROOT / "src" / "rectified_streamer.py").read_text(encoding="utf-8")
        self.assertIn("self._config_lock = threading.Lock()", rs_src)
        self.assertIn("self.batch_queue.put(payload, block=True, timeout=0.5)", rs_src)
        self.assertIn("self.exclude_eval_holdout", rs_src)
        self.assertIn("self.config_name", rs_src)

        # Runtime test: stop() must exit quickly even when batch_queue is completely full
        class _DummyTokenizer:
            def __len__(self):
                return 1000

        with mock.patch.object(
            self.rs.RectifiedContiguousPretrainStreamer,
            "_worker_loop",
            lambda self_obj: None,
        ):
            streamer = self.rs.RectifiedContiguousPretrainStreamer(
                tokenizer=_DummyTokenizer(),
                batch_size=2,
                block_size=64,
                queue_size=1,
                config_name="stage1_fundamental",
                exclude_eval_holdout=True,
            )
            self.assertEqual(streamer.config_name, "stage1_fundamental")
            self.assertTrue(streamer.exclude_eval_holdout)
            streamer.update_block_size(128)
            self.assertEqual(streamer.block_size, 128)
            streamer.batch_queue.put(([1], [2], [1.0]))
            streamer.stop()
            self.assertFalse(streamer.running)
            self.assertTrue(streamer.batch_queue.empty())

    def test_jax_data_streamer_auth_token_and_clean_docstring(self):
        src = (REPO_ROOT / "src" / "jax" / "data_streamer.py").read_text(encoding="utf-8")
        self.assertNotIn("TinyStories", src)
        self.assertNotIn("FineWeb-Edu", src)
        self.assertIn("get_hf_token()", src)
        self.assertIn('tok_kw["token"] = hf_token', src)


if __name__ == "__main__":
    unittest.main()
