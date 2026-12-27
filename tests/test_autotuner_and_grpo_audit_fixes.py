#!/usr/bin/env python3
"""
Regression test suite for Autotuner & GRPO audit fixes.
Runs cleanly in pure-Python environments without requiring JAX.
"""

from __future__ import annotations

import ast
import os
import random
import tempfile
import unittest

from autotune.engine import AutoTuner, build_cache_signature
from autotune.cache import HardwareConfigCache
from autotune.fallback import MicroBatchSlicer, TrainingOOMHandler
from autotune.memory import estimate_peak_hbm
from autotune.scoring import calculate_loss_reduction_velocity, score_benchmark_result
from autotune.search import generate_vram_maximizing_candidates
from autotune.tpu_cli import parse_args as parse_tpu_cli_args
from src.grpo_verifiers import MultiDomainTaskVerifier, _extract_final_math_candidates
from src.tools.unified_tool_dispatcher import UnifiedToolDispatcher


class TestAutotunerAuditFixes(unittest.TestCase):

    def test_v5_adapter_is_pure_jax_and_returns_pass(self):
        """Verifies autotune/adapters/v5.py has removed benchmark_v5_pytorch_model and returns PASS."""
        path = os.path.join(os.path.dirname(__file__), "..", "autotune", "adapters", "v5.py")
        with open(path, "r", encoding="utf-8") as f:
            src = f.read()
        tree = ast.parse(src)
        fn_names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
        self.assertNotIn("benchmark_v5_pytorch_model", fn_names)
        self.assertIn("benchmark_v5_model", fn_names)
        self.assertIn('"status": "PASS"', src)

    def test_bisection_probes_lower_bracket_for_steps_per_sec(self):
        """Non-monotonic objectives (steps_per_sec) must probe below median anchor when anchor passes."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = HardwareConfigCache(cache_path=os.path.join(tmpdir, "hw.json"))
            probed = []

            def fake_bench(batch_size, remat, seq_len, **kwargs):
                probed.append(batch_size)
                # Smaller batch is MUCH faster in steps/s -> should win steps_per_sec objective
                steps_s = 1000.0 / max(1, batch_size)
                tok_s = steps_s * batch_size * seq_len
                return {
                    "preset": "v5_micro",
                    "batch_size": batch_size,
                    "remat": remat,
                    "seq_len": seq_len,
                    "prompt_len": kwargs.get("prompt_len", 256),
                    "dtype": "bfloat16",
                    "steps_per_sec": steps_s,
                    "tok_per_sec": tok_s,
                    "step_ms": 1000.0 / steps_s,
                    "memory_gb": 2.0,
                    "memory_utilization_pct": 15.0,
                    "status": "PASS",
                }

            hw_info = {
                "device_kind": "TPU v5 lite",
                "platform": "tpu",
                "is_tpu": True,
                "is_gpu": False,
                "memory_type": "HBM",
                "total_memory_bytes": 16 * (1024 ** 3),
                "total_gb": 16.0,
                "hardware_signature": "TPU_v5_lite_16GB",
                "device_count": 1,
            }
            tuner = AutoTuner(
                objective="steps_per_sec",
                cache_manager=cache,
                benchmark_fn=fake_bench,
                hardware_info=hw_info,
                upload_winner=False,
                verbose=False,
                fast=True,
            )
            winner = tuner.tune(preset="v5_micro", seq_len=256, force_tune=True, strategy="bisection")
            self.assertIn(min(probed), probed)
            self.assertEqual(winner["batch_size"], min(probed))

    def test_v5_micro_in_small_tier_and_cli_choices(self):
        """v5_micro/v5_nano should receive small-tier candidate ladders and be accepted by tpu_cli."""
        micro_cands = generate_vram_maximizing_candidates("v5_micro", total_gb=16.0, seq_len=256)
        small_cands = generate_vram_maximizing_candidates("v5_small", total_gb=16.0, seq_len=256)
        self.assertEqual(
            [c["batch_size"] for c in micro_cands],
            [c["batch_size"] for c in small_cands],
        )
        import sys
        old_argv = sys.argv
        try:
            sys.argv = ["tpu_cli.py", "--preset", "v5_micro", "--split-by", "none"]
            args = parse_tpu_cli_args()
            self.assertEqual(args.preset, "v5_micro")
            self.assertEqual(args.split_by, "none")
        finally:
            sys.argv = old_argv

    def test_scoring_benchmark_steps_matches_adapter_velocity(self):
        """score_benchmark_result must match calculate_loss_reduction_velocity when only benchmark_steps is present."""
        res = {
            "batch_size": 32,
            "remat": True,
            "tok_per_sec": 10000.0,
            "steps_per_sec": 5.0,
            "initial_loss": 4.0,
            "final_loss": 3.0,
            "benchmark_steps": 2,  # 1 warmup + 2 timed -> 3 total steps -> effective_steps=2
            "memory_utilization_pct": 50.0,
        }
        expected = calculate_loss_reduction_velocity(
            initial_loss=4.0,
            final_loss=3.0,
            num_steps=3,
            steps_per_sec=5.0,
            batch_size=32,
            tok_per_sec=10000.0,
        )
        scored = score_benchmark_result(res, tune_objective="loss_reduction_per_sec", greedy=False)
        self.assertAlmostEqual(scored, expected, places=5)

    def test_fp32_opt_multiplier_and_shell_split_floor(self):
        """FP32 Spheroid estimator accounts for master_p+m+v (>=2.5x) and shell split keeps replicated floor."""
        est_fp32 = estimate_peak_hbm(
            param_bytes=100_000_000,
            batch_size=8,
            seq_len=256,
            bytes_per_tok=4,
            opt_multiplier=2.0,
            num_devices=1,
            split_by="none",
        )
        self.assertGreaterEqual(est_fp32.opt_state_bytes, 250_000_000)

        est_split = estimate_peak_hbm(
            param_bytes=1_000_000_000,
            batch_size=8,
            seq_len=256,
            num_shells=16,
            num_devices=8,
            split_by="shells",
        )
        # 5% replicated floor + 95%/8 sharded > 12.5% naive static/8
        self.assertGreater(est_split.static_weights_bytes, 1_000_000_000 // 8)

    def test_micro_batch_slicer_tops_up_undersized_remainder(self):
        """MicroBatchSlicer should top up undersized remainders to exact micro_bs when next_batch_fn exists."""
        batches = [
            ([[1], [2], [3]], [[1], [2], [3]]),
            ([[4], [5], [6]], [[4], [5], [6]]),
        ]
        it = iter(batches)
        slicer = MicroBatchSlicer(next_batch_fn=lambda: next(it))
        p1, t1, _ = slicer.get_micro_batch(2)
        self.assertEqual(len(p1), 2)
        # Remainder has 1 item; requesting micro_bs=2 should top up from batch 2 instead of returning len=1
        p2, t2, _ = slicer.get_micro_batch(2)
        p2_list = p2.tolist() if hasattr(p2, "tolist") else list(p2)
        t2_list = t2.tolist() if hasattr(t2, "tolist") else list(t2)
        self.assertEqual(len(p2_list), 2)
        self.assertEqual(p2_list, [[3], [4]])
        self.assertEqual(t2_list, [[3], [4]])
        handler = TrainingOOMHandler(initial_batch_size=4, verbose=False)
        handler.clean_memory()  # Must not raise without JAX/CUDA

    def test_cache_safety_checks_split_by_and_model_geometry(self):
        """Cache guard must reject mismatched split_by and respect small model geometry."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = HardwareConfigCache(cache_path=os.path.join(tmpdir, "hw.json"))
            hw_info = {
                "device_kind": "TPU v5 lite",
                "platform": "tpu",
                "is_tpu": True,
                "is_gpu": False,
                "memory_type": "HBM",
                "total_memory_bytes": 16 * (1024 ** 3),
                "total_gb": 16.0,
                "hardware_signature": "TPU_v5_lite_16GB",
                "device_count": 8,
            }
            sig_none = build_cache_signature(
                hardware_sig="TPU_v5_lite_16GB",
                seq_len=256,
                prompt_len=256,
                num_devices=8,
                dtype="auto",
                tune_objective="balanced",
                split_by="none",
            )
            sig_shells = build_cache_signature(
                hardware_sig="TPU_v5_lite_16GB",
                seq_len=256,
                prompt_len=256,
                num_devices=8,
                dtype="auto",
                tune_objective="balanced",
                split_by="shells",
            )
            self.assertNotEqual(sig_none, sig_shells)
            # Save a polluted entry with split_by="shells" under sig_none and confirm tuner rejects it
            cache.save("v5_small", sig_none, {
                "batch_size": 64,
                "remat": False,
                "seq_len": 256,
                "prompt_len": 256,
                "num_devices": 8,
                "dtype": "auto",
                "tune_objective": "balanced",
                "split_by": "shells",
                "tok_per_sec": 99999.0,
            })
            called = []

            def fake_bench(**kwargs):
                called.append(kwargs.get("split_by"))
                return {
                    "preset": "v5_small",
                    "batch_size": kwargs["batch_size"],
                    "remat": kwargs["remat"],
                    "seq_len": 256,
                    "prompt_len": 256,
                    "dtype": "auto",
                    "steps_per_sec": 10.0,
                    "tok_per_sec": 25600.0,
                    "step_ms": 100.0,
                    "memory_gb": 4.0,
                    "memory_utilization_pct": 25.0,
                    "status": "PASS",
                }

            tuner = AutoTuner(
                cache_manager=cache,
                benchmark_fn=fake_bench,
                hardware_info=hw_info,
                upload_winner=False,
                verbose=False,
            )
            tuner.tune(
                preset="v5_small",
                seq_len=256,
                num_devices=8,
                split_by="none",
                candidates=None,
            )
            self.assertTrue(len(called) > 0, "Should re-benchmark when cached split_by mismatches")
            self.assertTrue(all(s == "none" for s in called))


class TestGRPOAuditFixes(unittest.TestCase):

    def test_structured_output_rejects_json_list_for_object_schema(self):
        """JSON list '[1]' must NOT pass a schema requiring object keys/types/values."""
        spec = {
            "required_keys": ["name", "age"],
            "field_types": {"name": "str", "age": "int"},
            "exact_values": {"name": "Elena"},
            "strict_json_only": True,
        }
        res = MultiDomainTaskVerifier.verify_structured_output("[1]", verifier_spec=spec)
        self.assertEqual(res["outcome_reward"], 0.0)
        self.assertLess(res["domain_reward"], 0.0)
        self.assertEqual(res["passed_checks"], 0)

    def test_code_verifier_blocks_always_eq_gaming_and_format_escape(self):
        """verify_code_task must defeat __eq__ cheat objects and str.format attribute traversal."""
        cheat_code = (
            "```python\n"
            "class AlwaysEq:\n"
            "    def __eq__(self, other):\n"
            "        return True\n"
            "def add(a, b):\n"
            "    return AlwaysEq()\n"
            "```"
        )
        res_eq = MultiDomainTaskVerifier.verify_code_task(
            cheat_code,
            "code_synthesis",
            verifier_spec={"test_cases": ["assert add(2, 3) == 5", "assert add(-1, 1) == 0"]},
        )
        self.assertEqual(res_eq["outcome_reward"], 0.0)
        self.assertEqual(res_eq["passed_checks"], 0)

        fmt_escape = (
            "```python\n"
            "def f():\n"
            "    return '{0.__class__.__base__}'.format(1)\n"
            "```"
        )
        res_fmt = MultiDomainTaskVerifier.verify_code_task(
            fmt_escape,
            "code_synthesis",
            verifier_spec={"test_cases": ["assert 'object' in f()"]},
        )
        self.assertEqual(res_fmt["outcome_reward"], 0.0)
        self.assertEqual(res_fmt["verifier_notes"], "forbidden_import_or_call")

        # Verify legitimate code still passes 100%
        good_code = "```python\ndef add(a, b):\n    return a + b\n```"
        res_ok = MultiDomainTaskVerifier.verify_code_task(
            good_code,
            "code_synthesis",
            verifier_spec={"test_cases": ["assert add(2, 3) == 5", "assert add(-1, 1) == 0"]},
        )
        self.assertEqual(res_ok["outcome_reward"], 1.0)
        self.assertEqual(res_ok["passed_checks"], 2)

    def test_unified_tool_dispatcher_python_sandbox_and_secret_strip(self):
        """execute_python must block os/file access and strip *_KEY / GITHUB_SSH_PRIVATE_KEY env vars."""
        dispatcher = UnifiedToolDispatcher()
        self.assertTrue(UnifiedToolDispatcher._is_sensitive_env("GITHUB_SSH_PRIVATE_KEY"))
        self.assertTrue(UnifiedToolDispatcher._is_sensitive_env("MY_AUTH_HEADER"))

        old_val = os.environ.get("GITHUB_SSH_PRIVATE_KEY")
        os.environ["GITHUB_SSH_PRIVATE_KEY"] = "SECRET_TEST_MARKER"
        try:
            blocked = dispatcher.execute_python("import os; print(os.environ.get('GITHUB_SSH_PRIVATE_KEY'))")
            self.assertIn("Blocked", blocked)
            self.assertNotIn("SECRET_TEST_MARKER", blocked)

            fmt_blocked = dispatcher.execute_python("print('{0.__class__.__mro__}'.format(1))")
            self.assertIn("Blocked", fmt_blocked)

            ok = dispatcher.execute_python("import math\nprint(math.factorial(5))")
            self.assertEqual(ok.strip(), "120")
        finally:
            if old_val is None:
                os.environ.pop("GITHUB_SSH_PRIVATE_KEY", None)
            else:
                os.environ["GITHUB_SSH_PRIVATE_KEY"] = old_val

    def test_math_and_trace_verifiers_ignore_superseded_intermediate_answers(self):
        """Stale wrong answers before a later final answer must NOT score 1.0."""
        res_math = MultiDomainTaskVerifier.verify_multi_step_math(
            "The answer is 42. Wait, no, the final answer is 999.",
            ground_truth="42",
        )
        self.assertEqual(res_math["outcome_reward"], 0.0)

        res_math_ok = MultiDomainTaskVerifier.verify_multi_step_math(
            "The answer is 999. Wait, actually the final answer is 42.",
            ground_truth="42",
        )
        self.assertEqual(res_math_ok["outcome_reward"], 1.0)

        res_trace = MultiDomainTaskVerifier.verify_algorithmic_trace(
            "Intermediate stack: [1, 2]. Final stack: [1, 2, 99]",
            ground_truth="[1, 2]",
        )
        self.assertEqual(res_trace["outcome_reward"], 0.0)

    def test_instruction_constraints_must_include_word_boundary(self):
        """must_include=['energy'] must not match 'synergy'."""
        res_bad = MultiDomainTaskVerifier.verify_instruction_constraints(
            "Team synergy drives innovation.",
            verifier_spec={"must_include": ["energy"]},
        )
        self.assertEqual(res_bad["outcome_reward"], 0.0)
        res_good = MultiDomainTaskVerifier.verify_instruction_constraints(
            "Clean energy drives innovation.",
            verifier_spec={"must_include": ["energy"]},
        )
        self.assertEqual(res_good["outcome_reward"], 1.0)

    def test_dataset_diversity_and_knights_knaves_balance(self):
        """Multi-domain dataset builder should have balanced Knight/Knave D3 labels and diverse code tasks."""
        from scripts.build_multi_domain_grpo_dataset import (
            _CODE_DEBUG_BANK,
            _CODE_SYNTHESIS_BANK,
            _gen_code_synthesis,
            _gen_logical_deduction,
        )
        self.assertGreaterEqual(len(_CODE_SYNTHESIS_BANK), 15)
        self.assertGreaterEqual(len(_CODE_DEBUG_BANK), 12)

        rng = random.Random(42)
        labels = [_gen_logical_deduction(rng, i, difficulty=3)["ground_truth"] for i in range(100)]
        self.assertGreater(labels.count("Knight"), 25)
        self.assertGreater(labels.count("Knave"), 25)

        prompts = {_gen_code_synthesis(rng, i, difficulty=(i % 3) + 1)["prompt"] for i in range(80)}
        self.assertGreater(len(prompts), 25)

    def test_v5_base_fsdp_memory_estimator_prunes_remat_false_oom_and_allows_remat_true(self):
        """FSDP ('shells') must NOT divide sequential num_shells activations by shell_splits.

        On 8 x TPU v5 lite (15.7 GB HBM) with v5_base (796M params, 48 shells, D=1024, seq=2048):
        - remat=False at batch 8 or 16 must be predicted OOM in 0ms (skipping 4+ min XLA compile crashes)
        - remat=True at batch 32 must be predicted safe so bisection explores remat=True immediately.
        """
        v5_base_param_bytes = 796_159_956 * 2
        tpu_v5e_mem = int(15.7 * (1024**3))

        remat_false_b16 = estimate_peak_hbm(
            param_bytes=v5_base_param_bytes,
            batch_size=16,
            seq_len=2048,
            prompt_len=1,
            num_shells=48,
            surface_dim=1024,
            remat=False,
            bytes_per_tok=2,
            vocab_size=32000,
            total_memory_bytes=tpu_v5e_mem,
            num_devices=8,
            split_by="shells",
        )
        remat_false_b8 = estimate_peak_hbm(
            param_bytes=v5_base_param_bytes,
            batch_size=8,
            seq_len=2048,
            prompt_len=1,
            num_shells=48,
            surface_dim=1024,
            remat=False,
            bytes_per_tok=2,
            vocab_size=32000,
            total_memory_bytes=tpu_v5e_mem,
            num_devices=8,
            split_by="shells",
        )
        remat_true_b32 = estimate_peak_hbm(
            param_bytes=v5_base_param_bytes,
            batch_size=32,
            seq_len=2048,
            prompt_len=1,
            num_shells=48,
            surface_dim=1024,
            remat=True,
            bytes_per_tok=2,
            vocab_size=32000,
            total_memory_bytes=tpu_v5e_mem,
            num_devices=8,
            split_by="shells",
        )

        self.assertTrue(remat_false_b16.predicted_oom)
        self.assertTrue(remat_false_b8.predicted_oom)
        self.assertFalse(remat_true_b32.predicted_oom)
        self.assertLess(remat_true_b32.peak_hbm_gb, 8.0)

    def test_v5_oom_fixes_structural_guards(self):
        """Verify all 4 TPU v5_base FSDP OOM fixes remain wired in model, sharding, adapter, and trainer."""
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

        with open(os.path.join(repo_root, "src", "jax", "v5_model.py"), "r", encoding="utf-8") as f:
            v5_src = f.read()
        # 1. No upfront [B*T, K, D] base_s_flat materialization before chunking
        self.assertNotIn("base_s_flat =", v5_src)
        self.assertIn("coupled_4d = state[:, None, :, :] +", v5_src)
        # 2. Scanned sync_inward_cascade (not unrolled Python loop over K-2..0) + remat checkpointing
        self.assertIn("def _cascade_shell_step(", v5_src)
        self.assertIn("cascade_body = jax.checkpoint(_cascade_shell_step) if use_remat else _cascade_shell_step", v5_src)
        self.assertIn("par_motor_fn = jax.checkpoint(_par_plan_motor) if use_remat else _par_plan_motor", v5_src)

        with open(os.path.join(repo_root, "src", "jax", "sharding.py"), "r", encoding="utf-8") as f:
            sharding_src = f.read()
        self.assertIn("def init_sharded_opt_state(", sharding_src)
        self.assertIn("def init_sharded_params_and_opt_state(", sharding_src)
        self.assertIn("jax.eval_shape", sharding_src)

        with open(os.path.join(repo_root, "autotune", "adapters", "v5.py"), "r", encoding="utf-8") as f:
            adapter_src = f.read()
        self.assertIn("init_sharded_params_and_opt_state", adapter_src)
        self.assertIn("donate=True", adapter_src)

        with open(os.path.join(repo_root, "training", "train_v5_tpu_jax.py"), "r", encoding="utf-8") as f:
            trainer_src = f.read()
        self.assertIn("init_sharded_opt_state(", trainer_src)
        self.assertIn("memory_mode=opt_mem_mode", trainer_src)
        self.assertIn('jax.devices("cpu")', trainer_src)

    def test_v51_core_coupling_speed_optimizations(self):
        """Verify sparse MoT defaults, removal of redundant sync-cascade radial pass, and no nested remat."""
        from src.v5_config import PRESETS_V5, ModelConfigV5, infer_v5_config_from_state_dict

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for preset_name in ("v5_micro", "v5_small", "tpu_v5e_1", "tpu_v6e_1", "tpu_v6e", "v5_compact", "v5_base"):
            self.assertTrue(PRESETS_V5[preset_name]["use_sparse_mot"], f"{preset_name} should enable use_sparse_mot")

        inferred = infer_v5_config_from_state_dict({"core.shortcut_gate": None}, base_config=ModelConfigV5())
        self.assertTrue(inferred.use_sparse_mot)

        with open(os.path.join(repo_root, "src", "jax", "v5_model.py"), "r", encoding="utf-8") as f:
            v5_src = f.read()

        # 1. sync_inward_cascade branch must go straight from h_rad to _apply_shortcut_tracts (no redundant w_radial_in/out)
        sync_start = v5_src.index('if getattr(config, "use_sync_inward_cascade", False)')
        seq_start = v5_src.index('if getattr(config, "use_sequential_cascade", False):')
        sync_block = v5_src[sync_start:seq_start]
        self.assertNotIn('core.w_radial_in', sync_block)
        self.assertNotIn('core.w_radial_out', sync_block)
        self.assertIn('_apply_shortcut_tracts(work, h_rad', sync_block)

        # 2. Outer checkpointed _couple_step must pass use_remat=False into _per_token_delib_cycles_jax (no nested double-remat)
        self.assertIn("st_out = _per_token_delib_cycles_jax(", v5_src)
        self.assertIn("use_remat=False, allow_fast_exit_skip=False,", v5_src)
        self.assertIn(
            'max_local_bt = 512 if num_shells >= 32 else (1024 if num_shells >= 16 else 2048)',
            v5_src,
        )

        # 3. Shell-outer per-token core coupling fast path & split remat scans (121379e)
        self.assertIn("def _run_shell_outer_block(", v5_src)
        self.assertIn("def _shell_outer_compute(", v5_src)
        self.assertIn("def _shell_outer_compute_src(", v5_src)
        self.assertIn("shell_nosrc_fn = jax.checkpoint(_shell_outer_compute) if use_remat else _shell_outer_compute", v5_src)
        self.assertIn("shell_src_fn = jax.checkpoint(_shell_outer_compute_src) if use_remat else _shell_outer_compute_src", v5_src)
        self.assertIn("def _tracts_and_readout(", v5_src)
        self.assertIn("_contract_shortcut_tracts(h_src, params,", v5_src)
        self.assertIn("sp_pre = jnp.sum(shell_weights[None, :, None] * st_out, axis=1)", v5_src)

        # 4. Exact numerical parity proof: linear shortcut-tract folding + single shell_tap matmul
        #    must equal dense st_out = work.at[dst].add(flux) followed by K-matmul shell_tap.
        import math as _m
        import random as _r

        rng = _r.Random(1337)
        K, D, M_tr = 6, 8, 4
        work = [[rng.gauss(0.0, 1.0) for _ in range(D)] for _ in range(K)]
        rad_w = [0.8 + 0.4 * rng.random() for _ in range(D)]
        w_shell = [[rng.gauss(0.0, 0.5) for _ in range(D)] for _ in range(D)]
        shell_w = [rng.random() + 0.1 for _ in range(K)]
        sw_sum = sum(shell_w)
        shell_w = [x / sw_sum for x in shell_w]
        sf_w = [0.0] * K
        inner_end = max(2, K // 2)
        for k in range(1, inner_end):
            sf_w[k] = 1.0 / (inner_end - 1)

        tr_src = [5, 3, 2, 4]
        tr_dst = [0, 1, 0, 2]
        tr_scale = [0.03, 0.04, 0.02, 0.05]
        tr_w = [[[rng.gauss(0.0, 0.4) for _ in range(D)] for _ in range(D)] for _ in range(M_tr)]

        def _rms(v):
            ms = sum(x * x for x in v) / D
            inv = 1.0 / _m.sqrt(ms + 1e-6)
            return [v[j] * inv * rad_w[j] for j in range(D)]

        def _mv(v, mat):
            return [sum(v[i] * mat[i][j] for i in range(D)) for j in range(D)]

        # Reference dense path: build full h_rad, scatter into full st_out, K matmuls for shell_tap
        h_rad_ref = [_rms(work[k]) for k in range(K)]
        st_out_ref = [list(work[k]) for k in range(K)]
        for m in range(M_tr):
            flux_m = [x * tr_scale[m] for x in _mv(h_rad_ref[tr_src[m]], tr_w[m])]
            for j in range(D):
                st_out_ref[tr_dst[m]][j] += flux_m[j]
        c0_ref = st_out_ref[0]
        sf_ref = [sum(sf_w[k] * st_out_ref[k][j] for k in range(K)) for j in range(D)]
        sp_ref = [
            sum(shell_w[k] * _mv(st_out_ref[k], w_shell)[j] for k in range(K))
            for j in range(D)
        ]

        # Shell-outer linear-folded path: no st_out copy, rms_norm only on tr_src, 1 matmul for shell_tap
        c0_fast = list(work[0])
        sf_fast = [sum(sf_w[k] * work[k][j] for k in range(K)) for j in range(D)]
        sp_pre_fast = [sum(shell_w[k] * work[k][j] for k in range(K)) for j in range(D)]
        for m in range(M_tr):
            s_act = _rms(work[tr_src[m]])
            flux_m = [x * tr_scale[m] for x in _mv(s_act, tr_w[m])]
            wc0 = 1.0 if tr_dst[m] == 0 else 0.0
            wsf = sf_w[tr_dst[m]]
            wsp = shell_w[tr_dst[m]]
            for j in range(D):
                c0_fast[j] += wc0 * flux_m[j]
                sf_fast[j] += wsf * flux_m[j]
                sp_pre_fast[j] += wsp * flux_m[j]
        sp_fast = _mv(sp_pre_fast, w_shell)

        for a, b in zip(c0_ref, c0_fast):
            self.assertAlmostEqual(a, b, places=12)
        for a, b in zip(sf_ref, sf_fast):
            self.assertAlmostEqual(a, b, places=12)
        for a, b in zip(sp_ref, sp_fast):
            self.assertAlmostEqual(a, b, places=12)

        # 5. TPU XLA layout & HBM guards:
        #    - Offset-causal DPA capped at <= 1024 and 8-aligned K_len (never sends odd 2049 4D bool mask to DPA)
        #    - Single-level chunk remat inside _chunked_mha_jax for probe & resonance (no outer double-remat)
        #    - Sparse MoT top_k executes in float32 and core.shortcut_weight shards on axis 1 (local gather/scatter)
        self.assertIn("max_offset_dpa_len = 1024", v5_src)
        self.assertIn("and (K_len % 8 == 0 or K_len <= 256)", v5_src)
        self.assertNotIn("probe_fn = jax.checkpoint(_parallel_delib_probe)", v5_src)
        self.assertNotIn("res_fn = jax.checkpoint(_parallel_cross_resonance)", v5_src)
        self.assertIn("top_cond_f32, top_idx = lax.top_k(cond_f32, k_val)", v5_src)
        self.assertIn("tr_cond_f32, tr_idx_so = lax.top_k(cond_so_f32, k_tr_so)", v5_src)
        self.assertNotIn("wk_f32 = wk.astype(jnp.float32)", v5_src)

        from src.jax import sharding as sharding_mod
        self.assertEqual(
            sharding_mod.get_param_partition_tuple("core.shortcut_weight", (160, 1024, 1024), 8, 1),
            (None, "fsdp", None),
        )
        self.assertEqual(
            sharding_mod.get_param_partition_tuple("core.shortcut_weight", (160, 1024, 1024), 4, 2),
            (None, "fsdp", "mp"),
        )

        # 6. Teacher forcing with sampling_p=0.95 (5% self-output feedback) stays on the fast vectorized path
        with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "training", "train_v5_tpu_jax.py"), "r", encoding="utf-8") as f:
            train_src = f.read()
        self.assertIn('parser.add_argument("--min_sampling_p", type=float, default=0.95', train_src)
        self.assertIn("return float(min_p), 0.0, 0.0", train_src)
        self.assertIn("samp_p_dt * h_comb + one_minus_p_dt * (h_comb + ig[0] * h_self_prev)", v5_src)
        self.assertNotIn("float(sampling_p) >= 1.0", train_src)

    def test_spheroid_compact_and_exact_optimizer_memory_modes(self):
        """Verify Option 2 ('compact' default) and Option 1 ('exact' backup) optimizer memory shrinkage."""
        import struct
        from src.jax import sharding as sharding_mod

        v5_base_param_bytes = 796_159_956 * 2
        est_compact = estimate_peak_hbm(
            param_bytes=v5_base_param_bytes,
            batch_size=8,
            seq_len=2048,
            num_shells=48,
            surface_dim=1024,
            remat=True,
            bytes_per_tok=2,
            num_devices=1,
            split_by="none",
            opt_memory_mode="compact",
        )
        est_exact = estimate_peak_hbm(
            param_bytes=v5_base_param_bytes,
            batch_size=8,
            seq_len=2048,
            num_shells=48,
            surface_dim=1024,
            remat=True,
            bytes_per_tok=2,
            num_devices=1,
            split_by="none",
            opt_memory_mode="exact",
        )
        est_fp32 = estimate_peak_hbm(
            param_bytes=v5_base_param_bytes,
            batch_size=8,
            seq_len=2048,
            num_shells=48,
            surface_dim=1024,
            remat=True,
            bytes_per_tok=2,
            num_devices=1,
            split_by="none",
            opt_memory_mode="fp32",
        )
        # Compact (~1.3x) < Exact (~2.3x) < FP32 (~4.5x)
        self.assertLess(est_compact.opt_state_bytes, est_exact.opt_state_bytes)
        self.assertLess(est_exact.opt_state_bytes, est_fp32.opt_state_bytes)
        self.assertLess(est_compact.opt_state_bytes, int(est_fp32.opt_state_bytes * 0.35))
        self.assertLess(est_exact.opt_state_bytes, int(est_fp32.opt_state_bytes * 0.55))

        # Sharded memory summary also strictly reflects compact < exact < fp32
        sample_shapes = {
            "sensory.embedding.weight": (32000, 1024),
            "core.intra_swiglu.w_gate": (48, 1024, 2048),
            "core.intra_swiglu.w_val": (48, 1024, 2048),
            "core.intra_swiglu.w_down": (48, 2048, 1024),
            "motor.norm_out.weight": (1024,),
        }
        mem_c = sharding_mod.estimate_sharded_memory_summary(sample_shapes, opt_memory_mode="compact")
        mem_e = sharding_mod.estimate_sharded_memory_summary(sample_shapes, opt_memory_mode="exact")
        mem_f = sharding_mod.estimate_sharded_memory_summary(sample_shapes, opt_memory_mode="fp32")
        self.assertLess(mem_c["total_mb"], mem_e["total_mb"])
        self.assertLess(mem_e["total_mb"], mem_f["total_mb"])

        # IEEE-754 float32 <-> (hi_u16, lo_u16) exact lossless round-trip invariant
        for val in (0.0, -0.0, 1e-7, -3.1415927, 42.123456, 1e10, -1e-20):
            bits = struct.unpack("<I", struct.pack("<f", val))[0]
            hi_u16 = (bits >> 16) & 0xFFFF
            lo_u16 = bits & 0xFFFF
            reconstructed_bits = (hi_u16 << 16) | lo_u16
            self.assertEqual(bits, reconstructed_bits)

        # Source invariants across optimizer, sharding, checkpoint, adapter, and trainer
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(repo_root, "src", "jax", "spheroid_optimizer.py"), "r", encoding="utf-8") as f:
            opt_src = f.read()
        self.assertIn('DEFAULT_OPT_MEMORY_MODE: str = "compact"', opt_src)
        self.assertIn("def _stochastic_round_bf16(", opt_src)
        self.assertIn("def _split_fp32_to_bf16_and_low16(", opt_src)
        self.assertIn("def _merge_bf16_and_low16_to_fp32(", opt_src)
        self.assertIn("master_low16", opt_src)

        with open(os.path.join(repo_root, "src", "jax", "sharding.py"), "r", encoding="utf-8") as f:
            sharding_src = f.read()
        self.assertIn('("m", "v", "master_p", "master_low16")', sharding_src)

        with open(os.path.join(repo_root, "src", "jax", "checkpoint.py"), "r", encoding="utf-8") as f:
            ckpt_src = f.read()
        self.assertIn('"master_low16"', ckpt_src)
        self.assertIn('memory_mode: str = "compact"', ckpt_src)

        with open(os.path.join(repo_root, "training", "train_v5_tpu_jax.py"), "r", encoding="utf-8") as f:
            trainer_src = f.read()
        self.assertIn('"--opt_memory_mode"', trainer_src)
        self.assertIn('choices=["compact", "exact", "fp32"]', trainer_src)
        self.assertIn('default="compact"', trainer_src)


class TestEndToEndAuditFixes(unittest.TestCase):
    """Regression coverage for bugs discovered during the full end-to-end audit."""

    def test_benchmark_config_accepts_split_by_without_name_error(self):
        """benchmark_config must accept and forward split_by instead of raising NameError."""
        import inspect
        import autotune.auto_tuner as auto_tuner_mod

        sig = inspect.signature(auto_tuner_mod.benchmark_config)
        self.assertIn("split_by", sig.parameters)
        self.assertEqual(sig.parameters["split_by"].default, "auto")

        captured = {}
        orig = auto_tuner_mod.benchmark_v5_model
        try:
            def _stub(**kwargs):
                captured.update(kwargs)
                return {"status": "PASS"}

            auto_tuner_mod.benchmark_v5_model = _stub
            res = auto_tuner_mod.benchmark_config(preset="v5_base", num_devices=8, split_by="shells")
            self.assertEqual(res["status"], "PASS")
            self.assertEqual(captured["split_by"], "shells")
            self.assertEqual(captured["num_devices"], 8)
        finally:
            auto_tuner_mod.benchmark_v5_model = orig

    def test_build_cache_signature_separates_opt_memory_modes(self):
        """AutoTuner cache signatures must distinguish compact, exact, and fp32 optimizer modes."""
        sig_compact = build_cache_signature("TPU_v5_lite_16GB", seq_len=2048, num_devices=8, split_by="shells", opt_memory_mode="compact")
        sig_exact = build_cache_signature("TPU_v5_lite_16GB", seq_len=2048, num_devices=8, split_by="shells", opt_memory_mode="exact")
        sig_fp32 = build_cache_signature("TPU_v5_lite_16GB", seq_len=2048, num_devices=8, split_by="shells", opt_memory_mode="fp32")
        self.assertEqual(len({sig_compact, sig_exact, sig_fp32}), 3)
        self.assertIn("_optexact", sig_exact)
        self.assertIn("_optfp32", sig_fp32)

    def test_merge_spheroid_replicas_and_sft_opt_memory_mode_invariants(self):
        """merge_spheroid_replicas must handle master_low16/compact cleanly and train_v5_sft must expose --opt_memory_mode."""
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(repo_root, "src", "jax", "spheroid_optimizer.py"), "r", encoding="utf-8") as f:
            opt_src = f.read()
        merge_idx = opt_src.index("def merge_spheroid_replicas(")
        next_idx = opt_src.index("def replicate_for_pmap(", merge_idx)
        merge_block = opt_src[merge_idx:next_idx]
        self.assertIn('has_low16 = "master_low16" in opt_s', merge_block)
        self.assertIn("_merge_bf16_and_low16_to_fp32(param, opt_low16[k])", merge_block)
        self.assertIn("_split_fp32_to_bf16_and_low16(avg_master)", merge_block)
        self.assertIn('merged_opt_state["master_low16"] = merged_low16', merge_block)

        with open(os.path.join(repo_root, "training", "train_v5_sft.py"), "r", encoding="utf-8") as f:
            sft_src = f.read()
        self.assertIn('"--opt_memory_mode"', sft_src)
        self.assertIn('memory_mode=getattr(args, "opt_memory_mode", "compact")', sft_src)

    def test_recent_jax_sft_and_grpo_fixes(self):
        """Verifies right-padding, -100 target masking, think-tag preservation, and opt_memory_mode in JAX SFT & GRPO."""
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(repo_root, "scripts", "train_v5_micro_sft_jax.py"), "r", encoding="utf-8") as f:
            jax_sft = f.read()
        self.assertTrue("p_arr[i, :len(p)]" in jax_sft or "p_arr[i, prompt_len - len(p):]" in jax_sft)
        self.assertNotIn("p_arr[i, -len(p):]", jax_sft)
        self.assertIn('"--opt_memory_mode"', jax_sft)
        self.assertIn('"config": cfg', jax_sft)

        with open(os.path.join(repo_root, "scripts", "train_v5_grpo_jax.py"), "r", encoding="utf-8") as f:
            jax_grpo = f.read()
        self.assertIn("p_arr[:, :len(p_ids)]", jax_grpo)
        self.assertNotIn("p_arr[:, -len(p_ids):]", jax_grpo)
        self.assertIn("cleaned_comp = np.full_like(comp_np, -100)", jax_grpo)
        self.assertIn("skip_special_tokens=False", jax_grpo)
        self.assertIn("pad_id=pad_id", jax_grpo)

        with open(os.path.join(repo_root, "src", "jax", "grpo_knowledge.py"), "r", encoding="utf-8") as f:
            grpo_k = f.read()
        self.assertIn("((completion_ids != pad_id) & (completion_ids >= 0))", grpo_k)

    def test_ce_chunking_preserves_fsdp_axis_and_v5_base_ladder_includes_batch_4(self):
        """Cross-entropy chunking must never flatten across FSDP batch axis B, and v5_base at 2048 must include batch 4."""
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(repo_root, "src", "jax", "v5_model.py"), "r", encoding="utf-8") as f:
            v5_src = f.read()
        self.assertIn("h_scaled_btd.reshape(B, num_chunks, chunk_t, surface_dim)", v5_src)
        self.assertNotIn("h_scaled.reshape(num_chunks, chunk_tokens, surface_dim)", v5_src)
        self.assertIn('("fsdp", None, "mp")', v5_src)

        cands = generate_vram_maximizing_candidates(preset="v5_base", total_gb=15.7, seq_len=2048, fast=True)
        batches = sorted({c["batch_size"] for c in cands})
        self.assertIn(4, batches)

    def test_shared_prefix_best_of_n_speculative_sot_and_v5_micro_support(self):
        """Verifies shared-prefix Best-of-N, speculative decoding (MTP + external drafter),
        early-exit, Skeleton-of-Thought, zero pretraining impact, and full v5_micro compatibility."""
        import ast
        import re as _re
        from typing import List as _List
        from src.v5_config import ModelConfigV5, PRESETS_V5

        # 1. Zero pretraining slowdown: default num_mtp_heads must remain 1 everywhere (including v5_micro)
        self.assertEqual(ModelConfigV5().num_mtp_heads, 1)
        for preset_name in ("v5_micro", "v5_small", "v5_compact", "v5_base"):
            cfg = ModelConfigV5(**PRESETS_V5[preset_name])
            self.assertEqual(cfg.num_mtp_heads, 1, f"{preset_name} must keep num_mtp_heads=1 during pretraining")

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(repo_root, "src", "jax", "v5_model.py"), "r", encoding="utf-8") as f:
            v5_core_src = f.read()
        with open(os.path.join(repo_root, "src", "jax", "kv_generation.py"), "r", encoding="utf-8") as f:
            kv_gen_src = f.read()
        v5_src = v5_core_src + "\n" + kv_gen_src

        # 2. Extract and execute pure-Python answer & skeleton helpers directly from kv_generation.py AST
        tree = ast.parse(kv_gen_src)
        ns = {"re": _re, "List": _List}
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in (
                "_extract_normalized_answer_text",
                "_parse_skeleton_points",
            ):
                mod = ast.Module(body=[node], type_ignores=[])
                exec(compile(mod, "v5_model.py", "exec"), ns)

        extract_ans = ns["_extract_normalized_answer_text"]
        parse_sot = ns["_parse_skeleton_points"]

        self.assertEqual(extract_ans("<think>2+2=4</think>\n#### 4"), "4")
        self.assertEqual(extract_ans("Therefore the value is \\boxed{42}."), "42")
        self.assertEqual(extract_ans("Step 1\nFinal Answer: 120<|im_end|>"), "120")

        outline = (
            "<think>plan</think>\n"
            "1. Introduction to gravity\n"
            "2. Newton's inverse-square law\n"
            "3. Einstein's general relativity\n"
            "2. Newton's inverse-square law\n"
            "- Experimental confirmations\n"
        )
        pts = parse_sot(outline, max_sections=3)
        self.assertEqual(
            pts,
            [
                "Introduction to gravity",
                "Newton's inverse-square law",
                "Einstein's general relativity",
            ],
        )

        # 3. Structural invariants across v5_model.py, checkpoint.py, SFT trainers, eval_runtime.py, chat CLI
        for sym in (
            "def _prefill_single_prompt_jax(",
            "def _broadcast_prefill_to_n(",
            "def _propose_mtp_draft_jax(",
            "def _speculative_accept_step(",
            "def generate_best_of_n_speculative_jax(",
            "def generate_skeleton_of_thought_jax(",
            "def _mtp_ce_chunk(",
            "first_verified_wins",
        ):
            self.assertIn(sym, v5_src)

        with open(os.path.join(repo_root, "src", "jax", "checkpoint.py"), "r", encoding="utf-8") as f:
            ckpt_src = f.read()
        self.assertIn('base_kwargs["num_mtp_heads"] = max(mtp_indices) + 1', ckpt_src)

        for sft_rel in (("training", "train_v5_sft.py"), ("scripts", "train_v5_micro_sft_jax.py")):
            with open(os.path.join(repo_root, *sft_rel), "r", encoding="utf-8") as f:
                sft_src = f.read()
            self.assertIn('"--num_mtp_heads"', sft_src)
            self.assertIn('"--mtp_loss_weight"', sft_src)
            self.assertIn('"num_mtp_heads"', sft_src)

        with open(os.path.join(repo_root, "src", "jax", "eval_runtime.py"), "r", encoding="utf-8") as f:
            rt_src = f.read()
        for sym in ("def has_mtp_heads(", "def generate_best_of_n(", "def generate_skeleton("):
            self.assertIn(sym, rt_src)

        with open(os.path.join(repo_root, "scripts", "chat_cerebro_v5.py"), "r", encoding="utf-8") as f:
            chat_src = f.read()
        for flag in (
            '"--best-of-n"',
            '"--speculative"',
            '"--draft-k"',
            '"--draft-checkpoint"',
            '"--early-exit"',
            '"--consensus-k"',
            '"--skeleton"',
            '"/bestof"',
            '"/spec"',
            '"/sot"',
        ):
            self.assertIn(flag, chat_src)

    def test_fsdp_shell_weight_streaming_across_all_presets(self):
        """Verifies shell weights stream through lax.scan xs (axis 0 unsharded in FSDP) across all presets
        with zero dynamic [k_idx] weight indexing and exact mathematical equivalence."""
        from src.jax import sharding as sharding_mod
        from src.v5_config import PRESETS_V5

        # 1. All presets keep axis 0 unsharded for core.intra_swiglu.* and core.sync_inward_phi.*
        for preset_name in ("v5_micro", "v5_small", "tpu_v5e_1", "tpu_v6e_1", "v5_compact", "v5_base"):
            cfg = PRESETS_V5[preset_name]
            K = int(cfg["num_shells"])
            D = int(cfg["surface_dim"])
            for fsdp_sz, mp_sz in ((8, 1), (4, 2)):
                exp_gv = (None, "fsdp", "mp" if mp_sz > 1 else None)
                exp_dn = (None, "mp" if mp_sz > 1 else None, "fsdp")
                self.assertEqual(
                    sharding_mod.get_param_partition_tuple("core.intra_swiglu.w_gate", (K, D, 2 * D), fsdp_sz, mp_sz),
                    exp_gv,
                    f"{preset_name} intra_swiglu.w_gate should keep shell axis 0 unsharded",
                )
                self.assertEqual(
                    sharding_mod.get_param_partition_tuple("core.intra_swiglu.w_val", (K, D, 2 * D), fsdp_sz, mp_sz),
                    exp_gv,
                )
                self.assertEqual(
                    sharding_mod.get_param_partition_tuple("core.intra_swiglu.w_down", (K, 2 * D, D), fsdp_sz, mp_sz),
                    exp_dn,
                )
                self.assertEqual(
                    sharding_mod.get_param_partition_tuple("core.sync_inward_phi.w_gate", (K - 1, D, D), fsdp_sz, mp_sz),
                    exp_gv,
                )
                self.assertEqual(
                    sharding_mod.get_param_partition_tuple("core.sync_inward_phi.w_down", (K - 1, D, D), fsdp_sz, mp_sz),
                    exp_dn,
                )

        # 2. Neither _cascade_shell_step nor _shell_outer_step dynamically indexes 3D weights with [k_idx]
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(repo_root, "src", "jax", "v5_model.py"), "r", encoding="utf-8") as f:
            v5_src = f.read()

        for bad_dyn in (
            "phi_w_gate[k_idx]",
            "intra_w_gate[k_idx]",
            "phi_g_so[k_idx]",
            "intra_g_so[k_idx]",
        ):
            self.assertNotIn(bad_dyn, v5_src)

        self.assertIn("lax.scan(cascade_body, s_top_out, cascade_xs)", v5_src)
        self.assertIn("lax.scan(_scan_nosrc_step, carry_so, outer_scan_xs_so)", v5_src)
        self.assertIn("_scan_src_step, carry_so, inner_scan_xs_so", v5_src)
        self.assertIn("shell_dim_prod = int(num_shells) * int(surface_dim)", v5_src)

        # 3. Exact mathematical equivalence proof: reversed-xs slice order == k = K-2..0 dynamic index order
        K_test = 8
        weights = [100 + k for k in range(K_test)]
        phi_w = [200 + k for k in range(K_test - 1)]
        k_indices = list(range(K_test - 2, -1, -1))
        dyn_trace = [(weights[k], phi_w[k], k == 0) for k in k_indices]
        rev_trace = list(zip(weights[:-1][::-1], phi_w[::-1], [k == 0 for k in k_indices]))
        self.assertEqual(dyn_trace, rev_trace)

    def test_rescaled_v5_presets_preserve_trained_micro_and_small(self):
        """Frozen v5_micro/v5_small geometry must stay intact while v5_compact/v5_base/v5_large scale cleanly."""
        from src.v5_config import PRESETS_V5, ModelConfigV5

        # Frozen trained models: exact geometry preserved
        micro = ModelConfigV5(**PRESETS_V5["v5_micro"])
        self.assertEqual((micro.surface_dim, micro.radial_dim, micro.num_shells, micro.num_heads, micro.num_sensory_layers), (384, 192, 8, 6, 4))
        self.assertEqual((micro.num_shortcut_tracts, micro.top_k_tracts), (24, 12))

        for small_name in ("v5_small", "tpu_v5e_1", "tpu_v6e_1", "tpu_v6e"):
            small = ModelConfigV5(**PRESETS_V5[small_name])
            self.assertEqual((small.surface_dim, small.radial_dim, small.num_shells, small.num_heads, small.num_sensory_layers), (1024, 384, 16, 8, 6))
            self.assertEqual((small.num_shortcut_tracts, small.top_k_tracts), (48, 16))
            self.assertEqual(small.surface_dim // small.num_heads, 128)

        # Rescaled untrained presets: head_dim=128, matched sensory depth
        compact = ModelConfigV5(**PRESETS_V5["v5_compact"])
        self.assertEqual((compact.surface_dim, compact.radial_dim, compact.num_shells, compact.num_heads, compact.num_sensory_layers), (2048, 768, 16, 16, 6))
        self.assertEqual((compact.num_shortcut_tracts, compact.top_k_tracts), (64, 16))
        self.assertEqual(compact.surface_dim // compact.num_heads, 128)

        base = ModelConfigV5(**PRESETS_V5["v5_base"])
        self.assertEqual((base.surface_dim, base.radial_dim, base.num_shells, base.num_heads, base.num_sensory_layers), (3072, 1024, 20, 24, 10))
        self.assertEqual((base.num_shortcut_tracts, base.top_k_tracts), (128, 24))
        self.assertEqual(base.surface_dim // base.num_heads, 128)

        large = ModelConfigV5(**PRESETS_V5["v5_large"])
        self.assertEqual((large.surface_dim, large.radial_dim, large.num_shells, large.num_heads, large.num_sensory_layers), (4096, 1536, 28, 32, 16))
        self.assertEqual((large.num_shortcut_tracts, large.top_k_tracts), (160, 32))
        self.assertEqual(large.surface_dim // large.num_heads, 128)

    def test_inference_training_compatibility_audit(self):
        """Verifies config/flag inference, cloud metadata, and JAX inference parity with training."""
        from src.v5_config import PRESETS_V5, ModelConfigV5, infer_v5_config_from_state_dict
        from src.agentic_harness import ACTION_NAMES, ActionType

        class _FakeTensor:
            def __init__(self, shape):
                self.shape = tuple(shape)

        # Synthetic JAX state dict matching real init_params_v5 key names for v5_small + num_mtp_heads=2
        jax_state = {
            "sensory.embedding.weight": _FakeTensor((32000, 640)),
            "sensory.pos_embed.weight": _FakeTensor((2048, 640)),
            "sensory.out_self.weight": _FakeTensor((640, 640)),
            "sensory.extra_layers.0.norm1.weight": _FakeTensor((640,)),
            "sensory.extra_layers.4.norm1.weight": _FakeTensor((640,)),  # 6 total sensory layers
            "core.radial_in_proj.weight": _FakeTensor((192, 640)),
            "core.shell_gains": _FakeTensor((16,)),
            "core.intra_norms.weight": _FakeTensor((16, 640)),
            "core.intra_w_gate": _FakeTensor((16, 640, 1280)),
            "core.shortcut_weight": _FakeTensor((24, 640, 640)),
            "core.shortcut_gate": _FakeTensor((24,)),
            "core.sync_inward_phi.w_gate": _FakeTensor((15, 640, 640)),
            "core.laminar_in_gate": _FakeTensor((16, 640)),
            "core.laminar_out_gate": _FakeTensor((16, 640)),
            "core.halting_gate.weight": _FakeTensor((1, 640)),
            "core.deliberation_probe.weight": _FakeTensor((1, 640)),
            "motor.phase_embed.weight": _FakeTensor((2048, 640)),
            "motor.shell_score": _FakeTensor((16,)),
            "motor.plan_proj.weight": _FakeTensor((640, 640)),
            "motor.spectral_band_gains": _FakeTensor((16,)),
            "motor.spectral_residual_gate": _FakeTensor((1,)),
            "motor.spectral_norm.weight": _FakeTensor((640,)),
            "motor.mtp.1.fc_gate.weight": _FakeTensor((1280, 640)),  # 1-indexed => num_mtp_heads == 2
        }

        # 1. src/v5_config.py: infer_v5_config_from_state_dict recognizes real JAX keys accurately
        cfg_sd = infer_v5_config_from_state_dict(jax_state, default_preset="v5_small")
        self.assertEqual(cfg_sd.surface_dim, 640)
        self.assertEqual(cfg_sd.radial_dim, 192)
        self.assertEqual(cfg_sd.num_shells, 16)
        self.assertEqual(cfg_sd.num_shortcut_tracts, 24)
        self.assertEqual(cfg_sd.num_sensory_layers, 6)
        self.assertEqual(cfg_sd.num_mtp_heads, 2)  # NOT 3!
        self.assertTrue(cfg_sd.use_tied_embeddings)
        self.assertTrue(cfg_sd.use_swiglu)
        self.assertTrue(cfg_sd.use_laminar_transport)
        self.assertTrue(cfg_sd.use_spectral_core_readout)
        self.assertTrue(cfg_sd.use_sync_inward_cascade)
        self.assertTrue(cfg_sd.use_adaptive_thinking)
        self.assertTrue(cfg_sd.use_deliberation_probe)
        self.assertTrue(cfg_sd.use_sparse_mot)
        self.assertTrue(cfg_sd.use_bidirectional_tracts)

        # Untied motor.head.weight flips use_tied_embeddings -> False
        untied_state = dict(jax_state)
        untied_state["motor.head.weight"] = _FakeTensor((32000, 640))
        cfg_untied = infer_v5_config_from_state_dict(untied_state, default_preset="v5_small")
        self.assertFalse(cfg_untied.use_tied_embeddings)

        # 2. Source-level invariants across checkpoint.py, v5_model.py, eval_runtime.py, harnesses
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(repo_root, "src", "jax", "checkpoint.py"), "r", encoding="utf-8") as f:
            ckpt_src = f.read()
        self.assertIn('base_kwargs["num_mtp_heads"] = max(mtp_indices) + 1', ckpt_src)
        self.assertIn('"spectral_band_gains"', ckpt_src)
        self.assertIn('"laminar_in_gate"', ckpt_src)
        self.assertNotIn('base_kwargs["use_sparse_mot"] = any("tract_router.weight"', ckpt_src)
        self.assertNotIn('base_kwargs["use_bidirectional_tracts"] = any("shortcut_rev_gate"', ckpt_src)
        # save_jax_cloud_bundle preserves stage, config, num_mtp_heads, use_sparse_mot
        for req_meta in ('"stage"', '"config"', '"num_mtp_heads"', '"use_sparse_mot"', '"use_spectral_core_readout"'):
            self.assertIn(req_meta, ckpt_src)

        with open(os.path.join(repo_root, "src", "jax", "v5_model.py"), "r", encoding="utf-8") as f:
            v5_src = f.read()
        with open(os.path.join(repo_root, "src", "jax", "kv_generation.py"), "r", encoding="utf-8") as f:
            v5_src = v5_src + "\n" + f.read()
        # _emit_gen preserves clean refractory trace during prompt prefill
        self.assertIn("nxt_t = jnp.where(is_pf_1d[:, None], cur_trace, nxt_t)", v5_src)
        # RoPE query_position matches training distance (dist 1 to BOS at t=0, dist 0 to prev token at t>=1)
        self.assertIn("q_pos = L_mem + jnp.maximum(t, 1)", v5_src)
        # SFT full_prompt_deliberation supported in causal prefill, Best-of-N, and build_fast_generate_fn
        self.assertGreaterEqual(v5_src.count("full_prompt_deliberation: bool = False"), 4)
        # generate_tri_stream_jax uses cached sensory step + learned temperature_scale + no double penalty
        tri_src = v5_src[v5_src.index("def generate_tri_stream_jax"):]
        self.assertIn("_encode_sensory_cached_step(", tri_src)
        self.assertIn('params["motor.temperature_scale"]', tri_src)
        self.assertIn("emit_tri_head_logits_jax(params, h, temp=learned_temp)", tri_src)
        self.assertIn("refractory_trace=None", tri_src)

        with open(os.path.join(repo_root, "src", "jax", "eval_runtime.py"), "r", encoding="utf-8") as f:
            er_src = f.read()
        self.assertIn("full_prompt_deliberation=eff_full_delib", er_src)
        self.assertIn("full_prompt_deliberation=self._uses_full_prompt_deliberation() and (not raw_prompt)", er_src)
        self.assertIn('for stop_str in ("<|im_end|>", "</s>"):', er_src)

        with open(os.path.join(repo_root, "src", "knowledge_inference_harness.py"), "r", encoding="utf-8") as f:
            kih_src = f.read()
        self.assertIn("gen_ids = [int(x) for x in sampled]", kih_src)

        with open(os.path.join(repo_root, "eval", "run_benchmark.py"), "r", encoding="utf-8") as f:
            rb_src = f.read()
        for bad_enum in ("ActionType.CODE_EXEC", "ActionType.WEB_SEARCH", "ActionType.FILE_IO"):
            self.assertNotIn(bad_enum, rb_src)
        self.assertIn(ActionType.PYTHON, ACTION_NAMES)

    def test_t4_autotuner_oom_fp16_and_replicated_dp_fixes(self):
        """Verifies 2x T4 AutoTuner OOM fixes, FP16 Tensor Core dtype resolution,
        sequence-aware candidate ladders, and replicated DP-SPMD ('dp') routing."""
        from unittest.mock import patch
        import autotune.hardware as hw_mod
        from autotune.memory import estimate_v5_param_count, resolve_shell_splits
        from src.jax.sharding import should_auto_use_replicated_dp
        from src.v5_config import ModelConfigV5, PRESETS_V5

        # 1. resolve_jax_compute_dtype('auto') picks FP16 on Tesla T4 / V100, BF16 on A100/L4/TPU, FP32 on CPU
        for dev_kind, is_tpu, is_gpu, expected_dt in (
            ("Tesla T4", False, True, "float16"),
            ("Tesla V100-SXM2-16GB", False, True, "float16"),
            ("NVIDIA A100-SXM4-80GB", False, True, "bfloat16"),
            ("NVIDIA L4", False, True, "bfloat16"),
            ("TPU v5 lite", True, False, "bfloat16"),
            ("CPU", False, False, "float32"),
        ):
            fake_hw = {"is_tpu": is_tpu, "is_gpu": is_gpu, "device_kind": dev_kind}
            with patch.object(hw_mod, "get_hardware_info", return_value=fake_hw):
                dt, label = hw_mod.resolve_jax_compute_dtype("auto")
                self.assertEqual(str(dt), expected_dt, f"Unexpected auto dtype for {dev_kind}: {label}")

        # 2. Sequence-aware 6-12 GB candidate ladder (catches T4's 10.9 GB JAX pool limit)
        cands_t4_10gb = generate_vram_maximizing_candidates("v5_small", total_gb=10.9, seq_len=2048, fast=True)
        batches_10gb = sorted({c["batch_size"] for c in cands_t4_10gb})
        self.assertEqual(batches_10gb, [2, 4, 8, 16])
        self.assertNotIn(64, batches_10gb)
        self.assertNotIn(128, batches_10gb)

        cands_t4_13gb = generate_vram_maximizing_candidates("v5_small", total_gb=13.0, seq_len=2048, fast=True)
        batches_13gb = sorted({c["batch_size"] for c in cands_t4_13gb})
        self.assertIn(4, batches_13gb)
        self.assertIn(8, batches_13gb)
        self.assertIn(16, batches_13gb)

        # 3. should_auto_use_replicated_dp routes fitting dense v5_small to DP-SPMD on both T4 GPU
        #    and TPU v5e-8, while keeping larger v5_compact (1.34B) and Engram models on FSDP ('shells')
        small_params = estimate_v5_param_count(ModelConfigV5(**PRESETS_V5["v5_small"]))
        compact_params = estimate_v5_param_count(ModelConfigV5(**PRESETS_V5["v5_compact"]))
        self.assertGreater(small_params, 300_000_000)
        self.assertLess(small_params, 380_000_000)
        self.assertTrue(
            should_auto_use_replicated_dp(
                small_params, num_devices=2, device_hbm_gb=13.0, backend="GPU", dtype_str="float16", mp_size=1
            )
        )
        self.assertFalse(
            should_auto_use_replicated_dp(
                compact_params, num_devices=2, device_hbm_gb=13.0, backend="GPU", dtype_str="float16", mp_size=1
            )
        )
        self.assertTrue(
            should_auto_use_replicated_dp(
                small_params, num_devices=8, device_hbm_gb=16.0, backend="TPU", dtype_str="bfloat16", mp_size=1
            )
        )
        self.assertFalse(
            should_auto_use_replicated_dp(
                compact_params, num_devices=8, device_hbm_gb=16.0, backend="TPU", dtype_str="bfloat16", mp_size=1
            )
        )
        self.assertEqual(resolve_shell_splits(16, 2, "dp"), 1)

        # 4. Memory estimator predicts safe for v5_small FP16 DP-SPMD remat=True on 2x T4 (13.0 GB)
        est_t4_dp_b8 = estimate_peak_hbm(
            param_bytes=small_params * 2,
            batch_size=8,
            seq_len=2048,
            prompt_len=1,
            num_shells=16,
            surface_dim=1024,
            num_sensory_layers=6,
            use_sensory_core_coupling=True,
            remat=True,
            bytes_per_tok=2,
            dtype_is_fp16=True,
            vocab_size=32000,
            total_memory_bytes=int(13.0 * (1024**3)),
            num_devices=2,
            split_by="dp",
        )
        self.assertFalse(est_t4_dp_b8.predicted_oom)
        self.assertLess(est_t4_dp_b8.peak_hbm_gb, 11.0)

        # 5. AutoTuner end-to-end on mocked 2x Tesla T4 resolves split_by='dp' and picks valid batch
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = HardwareConfigCache(cache_path=os.path.join(tmpdir, "hw.json"))
            seen_splits = []

            def fake_t4_bench(**kwargs):
                seen_splits.append(kwargs.get("split_by"))
                bs = kwargs["batch_size"]
                remat = kwargs["remat"]
                if (not remat and bs >= 8) or bs > 16:
                    return {
                        "preset": "v5_small",
                        "batch_size": bs,
                        "remat": remat,
                        "seq_len": 2048,
                        "prompt_len": 1,
                        "dtype": "float16",
                        "steps_per_sec": 0.0,
                        "tok_per_sec": 0.0,
                        "step_ms": 0.0,
                        "memory_gb": 0.0,
                        "memory_utilization_pct": 0.0,
                        "status": "OOM",
                    }
                tok_s = 12000.0 + bs * 500.0
                return {
                    "preset": "v5_small",
                    "batch_size": bs,
                    "remat": remat,
                    "seq_len": 2048,
                    "prompt_len": 1,
                    "dtype": "float16",
                    "steps_per_sec": tok_s / (bs * 2048),
                    "tok_per_sec": tok_s,
                    "step_ms": 1000.0 * (bs * 2048) / tok_s,
                    "memory_gb": 7.5,
                    "memory_utilization_pct": 58.0,
                    "status": "PASS",
                }

            hw_t4 = {
                "device_kind": "Tesla T4",
                "platform": "gpu",
                "is_tpu": False,
                "is_gpu": True,
                "memory_type": "VRAM",
                "total_memory_bytes": int(13.0 * (1024**3)),
                "total_gb": 13.0,
                "hardware_signature": "Tesla_T4_13GB",
                "device_count": 2,
            }
            with patch.object(hw_mod, "get_hardware_info", return_value=hw_t4):
                tuner = AutoTuner(
                    cache_manager=cache,
                    benchmark_fn=fake_t4_bench,
                    hardware_info=hw_t4,
                    upload_winner=False,
                    verbose=False,
                    fast=True,
                )
                winner = tuner.tune(preset="v5_small", seq_len=2048, num_devices=2, split_by="auto", force_tune=True)
            self.assertEqual(winner["split_by"], "dp")
            self.assertTrue(len(seen_splits) > 0 and all(s == "dp" for s in seen_splits))
            self.assertGreaterEqual(winner["batch_size"], 4)

        # 6. Structural invariants across adapter, optimizer, model, and trainer
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(repo_root, "autotune", "adapters", "v5.py"), "r", encoding="utf-8") as f:
            adapter_src = f.read()
        self.assertIn("def _resolve_v5_split_strategy(", adapter_src)
        self.assertIn("pre_mem = estimate_v5_peak_hbm(", adapter_src)
        self.assertIn("replicated_params=replicated_params", adapter_src)

        with open(os.path.join(repo_root, "src", "jax", "spheroid_optimizer.py"), "r", encoding="utf-8") as f:
            opt_src = f.read()
        self.assertIn("fp16_loss_scale = 256.0 if has_fp16_params else 1.0", opt_src)
        self.assertIn("replicated_params: bool = False", opt_src)
        self.assertIn('dtype=(jnp.float32 if getattr(x, "dtype", None) == jnp.float16 else x.dtype)', opt_src)
        # Replicated opt_state when eff_rep_opt=True or ZeRO-1 opt_state/grad_accum sharding + AOT warmup
        self.assertIn("build_opt_state_sharding_tree(sample_opt_jit, mesh, replicated_params=False)", opt_src)
        self.assertIn("build_opt_state_sharding_tree(sample_opt_jit, mesh, replicated_params=True)", opt_src)
        self.assertIn("grad_shard = build_param_sharding_tree(sample_params, mesh, replicated_params=eff_rep_opt) if fsdp_size > 1 else None", opt_src)
        self.assertIn("spmd_step.aot_compile = aot_compile", opt_src)
        self.assertIn("spmd_step.clear_compiled =", opt_src)

        with open(os.path.join(repo_root, "src", "jax", "v5_model.py"), "r", encoding="utf-8") as f:
            v5_src = f.read()
        self.assertIn("if jnp.dtype(target_dtype).itemsize >= 4:", v5_src)

        with open(os.path.join(repo_root, "training", "train_v5_tpu_jax.py"), "r", encoding="utf-8") as f:
            trainer_src = f.read()
        self.assertIn('os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.88")', trainer_src)
        self.assertIn("replicated_params=use_replicated_dp_spmd", trainer_src)
        self.assertIn("_aot_spmd_step.aot_compile(", trainer_src)
        self.assertIn("_spmd_recovery_backup", trainer_src)
        self.assertIn("opt_state = shard_opt_state(opt_state, spmd_mesh, replicated_params=use_replicated_opt_spmd)", trainer_src)
        self.assertIn("safe_final_loss = 0.0", trainer_src)

    def test_tpu_v5e_spmd_routing_local_sgd_batch_scaling_and_xla_cache(self):
        """Regression test for 8x TPU v5e-8 v5_small compile stall and local_sgd grad_accum bug:
        1) should_auto_use_spmd routes v5_small (324M) on 8x TPU v5e (15.7-16GB) to FSDP SPMD
           instead of legacy pmap local_sgd, while keeping tiny v5_micro (40.7M) unchanged.
        2) train_v5_tpu_jax.py configures persistent XLA disk cache before JIT compilation.
        3) Batch scaling divides eff_target across eff_num_devices even under local_sgd, and
           local_sgd warmup dummy_feedback matches pretraining (no double pmap compile).
        """
        from src.jax.sharding import should_auto_use_spmd

        # v5_small (324.1M) on 8x TPU v5e -> 8-way FSDP SPMD (mp=1)
        use_small_tpu, mp_small_tpu = should_auto_use_spmd(
            324_103_844, num_devices=8, device_hbm_gb=15.7, backend="TPU"
        )
        self.assertTrue(use_small_tpu)
        self.assertEqual(mp_small_tpu, 1)

        # v5_micro (40.7M) on 8x TPU v5e -> preserves existing False behavior
        use_micro_tpu, mp_micro_tpu = should_auto_use_spmd(
            40_700_000, num_devices=8, device_hbm_gb=16.0, backend="TPU"
        )
        self.assertFalse(use_micro_tpu)
        self.assertEqual(mp_micro_tpu, 1)

        # 1.5B on 8x TPU v5e -> FSDP + MP (>=2)
        use_large_tpu, mp_large_tpu = should_auto_use_spmd(
            1_500_000_000, num_devices=8, device_hbm_gb=16.0, backend="TPU"
        )
        self.assertTrue(use_large_tpu)
        self.assertGreaterEqual(mp_large_tpu, 2)

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(repo_root, "training", "train_v5_tpu_jax.py"), "r", encoding="utf-8") as f:
            trainer_src = f.read()

        # Persistent XLA compilation cache configured
        self.assertIn('jax.config.update("jax_compilation_cache_dir",', trainer_src)
        self.assertIn('jax.config.update("jax_persistent_cache_min_compile_time_secs", 2.0)', trainer_src)
        # AutoTuner split_by honored and spmd_dp accounts for eff_num_devices under local_sgd
        self.assertIn('tuned_split_by in ("shells", "dp")', trainer_src)
        self.assertIn("spmd_dp = spmd_fsdp_size if use_multi_tpu_spmd else eff_num_devices", trainer_src)
        # Local-SGD warmup dummy_feedback matches pretraining (no spurious has_fb=True compile)
        pmap_warm_idx = trainer_src.index("elif use_multi_tpu_local_sgd:\n        dummy_prompts")
        pmap_warm_slice = trainer_src[pmap_warm_idx : pmap_warm_idx + 600]
        self.assertIn("if (elastic_batcher is not None)", pmap_warm_slice)
        self.assertNotIn("if (elastic_batcher is not None or is_pretrain_source)", pmap_warm_slice)

    def test_wall_clock_throughput_telemetry_async_and_checkpoint_dedup(self):
        """Regression tests for wall-clock Tok/s blind-spot, main-thread telemetry disk stalls,
        throwaway ZIP compressions during in-flight uploads, and continuous checkpoint thrashing."""
        import threading
        import time
        from unittest.mock import patch
        from src import cloud_sync
        from src.jax import checkpoint as ckpt_mod

        # 1. cloud_sync.is_upload_in_flight tracks active uploads & best cooldown cleanly
        test_model = "v5_small_unit_test_slot"
        slot_latest = f"{cloud_sync.normalize_model_name(test_model)}_latest"
        slot_best = f"{cloud_sync.normalize_model_name(test_model)}_best"
        try:
            self.assertFalse(cloud_sync.is_upload_in_flight(model=test_model, target_type="latest", step=100))
            with cloud_sync._UPLOAD_LOCK:
                cloud_sync._IN_FLIGHT_UPLOADS[slot_latest] = 100
            self.assertTrue(cloud_sync.is_upload_in_flight(model=test_model, target_type="latest", step=200))
            self.assertFalse(cloud_sync.is_upload_in_flight(model=test_model, target_type="best", step=200))
            with cloud_sync._UPLOAD_LOCK:
                cloud_sync._LAST_BEST_UPLOAD_TIMES[slot_best] = time.time()
            self.assertTrue(cloud_sync.is_upload_in_flight(model=test_model, target_type="best", step=200))
        finally:
            with cloud_sync._UPLOAD_LOCK:
                cloud_sync._IN_FLIGHT_UPLOADS.pop(slot_latest, None)
                cloud_sync._LAST_BEST_UPLOAD_TIMES.pop(slot_best, None)

        # 2. AsyncCheckpointManager skips save_jax_cloud_bundle when upload is in flight,
        #    honors force_cloud=True on flush, and reports is_busy() accurately.
        with tempfile.TemporaryDirectory() as tmpdir:
            started_evt = threading.Event()
            release_evt = threading.Event()
            local_saves = []
            bundle_calls = []
            push_calls = []

            def _fake_save_local(params, buffers, path, meta=None, opt_state=None):
                started_evt.set()
                release_evt.wait(timeout=5.0)
                local_saves.append((path, meta))
                return path

            def _fake_save_bundle(params, buffers, path, meta=None, **kwargs):
                bundle_calls.append((path, meta))
                return path, 1000, 600

            def _fake_push_async(file_path, **kwargs):
                push_calls.append((file_path, kwargs))

            mgr = ckpt_mod.AsyncCheckpointManager(
                local_dir=tmpdir,
                target_dir=tmpdir,
                cloud_sync=True,
                cloud_url="https://example.invalid/sync.php",
                cloud_token="tok",
                min_cloud_upload_interval_sec=0.0,
            )
            try:
                self.assertFalse(mgr.is_busy())
                dummy_params = {"w": [[0.0, 0.0], [0.0, 0.0]]}
                dummy_bufs = (None, None)
                with (
                    patch.object(ckpt_mod, "save_jax_safetensors", side_effect=_fake_save_local),
                    patch.object(ckpt_mod, "save_jax_cloud_bundle", side_effect=_fake_save_bundle),
                    patch.object(cloud_sync, "is_upload_in_flight", return_value=True),
                    patch.object(cloud_sync, "push_checkpoint_async", side_effect=_fake_push_async),
                ):
                    mgr.dispatch(
                        dummy_params,
                        dummy_bufs,
                        "v5_small_latest.safetensors",
                        meta_dict={"step": 512, "loss": 5.0, "sync_model": test_model},
                        block_if_busy=False,
                    )
                    self.assertTrue(started_evt.wait(timeout=5.0))
                    self.assertTrue(mgr.is_busy())
                    release_evt.set()
                    # Wait for worker completion
                    deadline = time.time() + 5.0
                    while mgr.is_busy() and time.time() < deadline:
                        time.sleep(0.01)
                    self.assertFalse(mgr.is_busy())
                    # Local save completed, but expensive cloud ZIP bundle was skipped
                    self.assertEqual(len(local_saves), 1)
                    self.assertEqual(len(bundle_calls), 0)
                    self.assertEqual(len(push_calls), 0)

                    # Final flush (force_cloud=True) must still bundle and push
                    mgr.flush(
                        dummy_params,
                        dummy_bufs,
                        "v5_small_latest.safetensors",
                        meta_dict={"step": 1024, "loss": 4.5, "sync_model": test_model},
                    )
                    self.assertEqual(len(local_saves), 2)
                    self.assertEqual(len(bundle_calls), 1)
                    self.assertEqual(len(push_calls), 1)
            finally:
                release_evt.set()
                mgr.shutdown(wait=True)

        # 3. Source invariants in train_v5_tpu_jax.py and train_v5_sft.py
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(repo_root, "training", "train_v5_tpu_jax.py"), "r", encoding="utf-8") as f:
            trainer_src = f.read()

        # Zero-blind-spot wall-clock capture & steady-state wall-clock ETA
        self.assertIn("now_log = time.time()\n                elapsed_log = max(now_log - t_last_log, 1e-6)\n                t_last_log = now_log", trainer_src)
        self.assertNotIn("                t_last_log = time.time()\n                step_window_tokens = 0", trainer_src)
        self.assertIn("eta_tok_per_sec = wall_avg_tok_per_sec if wall_avg_tok_per_sec > 0.0 else tok_per_sec", trainer_src)
        self.assertIn("WallAvg: {wall_avg_tok_per_sec:,.0f} tok/s", trainer_src)

        # Non-blocking async hardware telemetry + JSON-safe rendezvous sanitization
        self.assertIn("def _sanitize_rendezvous_for_json(", trainer_src)
        self.assertIn("def _dispatch_hw_telemetry_async(", trainer_src)
        self.assertIn('_dispatch_hw_telemetry_async(\n                        os.path.join(args.checkpoint_dir, "hardware_telemetry.json"),', trainer_src)

        # Routine save_latest throttled before device-to-host copies when worker is busy or in cooldown
        self.assertIn("if save_latest and not cloud_save_due:", trainer_src)
        self.assertIn("if ckpt_mgr.is_busy() or (", trainer_src)
        self.assertIn("min_latest_save_interval_sec", trainer_src)

        with open(os.path.join(repo_root, "training", "train_v5_sft.py"), "r", encoding="utf-8") as f:
            sft_src = f.read()
        self.assertIn("now_log = time.time()\n                elapsed_log = now_log - t_last_log\n                t_last_log = now_log", sft_src)
        self.assertNotIn("                t_last_log = time.time()\n                step_window_tokens = 0", sft_src)

    def test_engram_ngram_presets_hashing_sharding_and_memory(self):
        """Verify Fused TPU Engram strict-prime presets, causal hashing parity, FSDP sharding, HBM math, and wiring."""
        from src.v5_config import (
            ENGRAM_PRESETS_V5,
            ModelConfigV5,
            PRESETS_V5,
            infer_v5_config_from_state_dict,
            normalize_engram_preset_name,
            resolve_engram_layout,
        )
        from src.jax.engram import build_engram_hash_constants, compute_engram_indices_py
        from src.jax.sharding import (
            estimate_sharded_memory_summary,
            get_param_partition_tuple,
            should_auto_use_spmd,
        )
        from autotune.memory import estimate_v5_param_count, estimate_v5_peak_hbm
        from autotune.engine import extract_model_shape_hash

        def _is_prime(n: int) -> bool:
            if n < 2:
                return False
            if n % 2 == 0:
                return n == 2
            d = 3
            while d * d <= n:
                if n % d == 0:
                    return False
                d += 2
            return True

        # 1. Every table size across all presets is strictly prime and all 16 primes per preset are distinct
        for preset_name, spec in ENGRAM_PRESETS_V5.items():
            flat_primes = [p for _ord, ps in spec["primes_by_order"] for p in ps]
            self.assertEqual(len(flat_primes), 16, f"{preset_name} must have 16 hash heads")
            self.assertEqual(len(set(flat_primes)), 16, f"{preset_name} primes must be distinct")
            for p in flat_primes:
                self.assertTrue(_is_prime(p), f"{preset_name} table size {p} is not prime")

        # Alias normalization
        self.assertEqual(normalize_engram_preset_name("t4"), "compact")
        self.assertEqual(normalize_engram_preset_name("250m"), "compact")
        self.assertEqual(normalize_engram_preset_name("preset_c"), "compact")
        self.assertEqual(normalize_engram_preset_name("preset_a"), "balanced")
        self.assertEqual(normalize_engram_preset_name("1.5b"), "balanced")
        self.assertEqual(normalize_engram_preset_name("preset_b"), "high_capacity")
        self.assertEqual(normalize_engram_preset_name("3.2b"), "high_capacity")

        # 2. Layout checks for Compact (~246M for 2x T4), Preset A (balanced ~1.50B) & Preset B (high_capacity ~3.20B)
        cfg_c = ModelConfigV5(**PRESETS_V5["v5_small"], use_engram=True, engram_preset="compact")
        cfg_a = ModelConfigV5(**PRESETS_V5["v5_small"], use_engram=True, engram_preset="balanced")
        cfg_b = ModelConfigV5(**PRESETS_V5["v5_small"], use_engram=True, engram_preset="high_capacity")
        lay_c = resolve_engram_layout(cfg_c)
        lay_a = resolve_engram_layout(cfg_a)
        lay_b = resolve_engram_layout(cfg_b)

        for lay, lo_p, hi_p in (
            (lay_c, 240_000_000, 255_000_000),
            (lay_a, 1_490_000_000, 1_510_000_000),
            (lay_b, 3_190_000_000, 3_210_000_000),
        ):
            self.assertEqual(lay["num_heads"], 16)
            self.assertEqual(lay["head_dim"], 64)
            self.assertEqual(lay["out_dim"], 1024)
            self.assertEqual(lay["out_dim"], cfg_a.surface_dim)
            self.assertEqual(lay["orders"].count(2), 4)
            self.assertEqual(lay["orders"].count(3), 6)
            self.assertEqual(lay["orders"].count(4), 6)
            self.assertEqual(lay["padded_rows"] % 64, 0)
            self.assertGreaterEqual(lay["padded_rows"], lay["total_prime_rows"])
            self.assertGreater(lay["total_params"], lo_p)
            self.assertLess(lay["total_params"], hi_p)
            # Offsets must be strictly monotonic and non-overlapping
            running = 0
            for off, pr in zip(lay["offsets"], lay["primes"]):
                self.assertEqual(off, running)
                running += pr
            self.assertEqual(running, lay["total_prime_rows"])

        # 3. Hash constants: all strictly odd 32-bit integers and distinct across heads
        consts = build_engram_hash_constants(16, 4)
        self.assertEqual(len(set(consts["head_seeds"])), 16)
        self.assertEqual(len(set(consts["head_mults"])), 16)
        for s, m, row in zip(consts["head_seeds"], consts["head_mults"], consts["pos_coeffs"]):
            self.assertEqual(s & 1, 1)
            self.assertEqual(m & 1, 1)
            for c in row:
                self.assertEqual(c & 1, 1)

        # 4. Multiplicative-XOR hashing: bounds, strict causality, prefix/step bit-exact parity, head diversity
        seq = [42, 1337, 7, 9001, 255, 8192, 19]
        idx_full, val_full = compute_engram_indices_py(seq, lay_a)
        self.assertEqual(len(idx_full), len(seq))

        # Position 0 has no 2/3/4-grams valid; pos 1 has 4 valid (2-grams); pos 2 has 10 valid (2+3); pos >=3 has all 16 valid
        self.assertEqual(sum(val_full[0]), 0)
        self.assertEqual(sum(val_full[1]), 4)
        self.assertEqual(sum(val_full[2]), 10)
        for t in range(3, len(seq)):
            self.assertEqual(sum(val_full[t]), 16)

        # Every packed index stays inside its head's exact [offset[h], offset[h] + prime[h] - 1] range
        for t in range(len(seq)):
            for h in range(16):
                lo = lay_a["offsets"][h]
                hi = lo + lay_a["primes"][h] - 1
                self.assertGreaterEqual(idx_full[t][h], lo)
                self.assertLessEqual(idx_full[t][h], hi)
        # All 16 heads at t=4 produce distinct packed indices
        self.assertEqual(len(set(idx_full[4])), 16)

        # Strict causality: mutating future tokens never alters earlier positions
        seq_mut = list(seq)
        seq_mut[4] = 31999
        seq_mut[5] = 12345
        idx_mut, val_mut = compute_engram_indices_py(seq_mut, lay_a)
        for t in range(4):
            self.assertEqual(idx_mut[t], idx_full[t])
            self.assertEqual(val_mut[t], val_full[t])
        self.assertNotEqual(idx_mut[4], idx_full[4])

        # Bit-exact sequence-vs-autoregressive-step parity with rolling 3-token prefix
        for t in range(len(seq)):
            prefix = seq[max(0, t - 3) : t]
            step_idx, step_val = compute_engram_indices_py([seq[t]], lay_a, prefix_tokens=prefix)
            self.assertEqual(step_idx[0], idx_full[t])
            self.assertEqual(step_val[0], val_full[t])

        # 5. Sharding & SPMD auto-routing on 8x TPU v5e-8
        self.assertEqual(
            get_param_partition_tuple("engram.table.weight", (lay_a["padded_rows"], 64), 8, 1),
            ("fsdp", None),
        )
        self.assertEqual(
            get_param_partition_tuple("engram.table.weight", (lay_a["padded_rows"], 64), 4, 2),
            ("fsdp", "mp"),
        )
        self.assertEqual(
            get_param_partition_tuple("engram.table.weight", (lay_a["padded_rows"], 64), 1, 8),
            ("mp", None),
        )
        # Backbone ~324M + Engram ~1.50B on 8x TPU v5e-8 must force SPMD and keep mp=1 (8-way Pure FSDP)
        use_spmd, mp_sz = should_auto_use_spmd(
            324_103_844 + lay_a["total_params"],
            8,
            15.7,
            "TPU",
            engram_params=lay_a["total_params"],
        )
        self.assertTrue(use_spmd)
        self.assertEqual(mp_sz, 1)

        # Sharded memory summary uses mode-aware bytes/param for BF16 engram.table.weight:
        # compact = 6 B/param (~1.05 GiB/chip), exact = 8 B/param (~1.40 GiB/chip), fp32 = 14 B/param (~2.44 GiB/chip)
        class _FakeTensor:
            def __init__(self, shape):
                self.shape = shape

        class _FakeMesh:
            shape = {"fsdp": 8, "mp": 1}

        mem_a_compact = estimate_sharded_memory_summary(
            {"engram.table.weight": (lay_a["padded_rows"], 64)},
            mesh=_FakeMesh(),
            opt_memory_mode="compact",
        )
        mem_a_exact = estimate_sharded_memory_summary(
            {"engram.table.weight": (lay_a["padded_rows"], 64)},
            mesh=_FakeMesh(),
            opt_memory_mode="exact",
        )
        mem_a_fp32 = estimate_sharded_memory_summary(
            {"engram.table.weight": (lay_a["padded_rows"], 64)},
            mesh=_FakeMesh(),
            opt_memory_mode="fp32",
        )
        self.assertAlmostEqual(mem_a_compact["per_device_mb"] / 1024.0, 1.05, delta=0.06)
        self.assertAlmostEqual(mem_a_exact["per_device_mb"] / 1024.0, 1.40, delta=0.06)
        self.assertAlmostEqual(mem_a_fp32["per_device_mb"] / 1024.0, 2.44, delta=0.08)

        # 6. Autotuner HBM estimation & cache signature separation
        cfg_base = ModelConfigV5(**PRESETS_V5["v5_small"], use_engram=False)
        base_params = estimate_v5_param_count(cfg_base)
        a_params = estimate_v5_param_count(cfg_a)
        b_params = estimate_v5_param_count(cfg_b)
        self.assertEqual(a_params - base_params, lay_a["total_params"])
        self.assertEqual(b_params - base_params, lay_b["total_params"])

        tpu_v5e_bytes = int(15.7 * (1024**3))
        hbm_base = estimate_v5_peak_hbm(
            cfg_base, batch_size=2, seq_len=1024, prompt_len=512, num_devices=8,
            total_memory_bytes=tpu_v5e_bytes, remat=True, split_by="shells",
        )
        hbm_a = estimate_v5_peak_hbm(
            cfg_a, batch_size=2, seq_len=1024, prompt_len=512, num_devices=8,
            total_memory_bytes=tpu_v5e_bytes, remat=True, split_by="shells",
        )
        hbm_b = estimate_v5_peak_hbm(
            cfg_b, batch_size=2, seq_len=1024, prompt_len=512, num_devices=8,
            total_memory_bytes=tpu_v5e_bytes, remat=True, split_by="shells",
        )
        self.assertFalse(hbm_a.predicted_oom)
        self.assertFalse(hbm_b.predicted_oom)
        # Delta in (static + opt) per chip matches ~1.05 GiB (Preset A compact) and ~2.24 GiB (Preset B compact)
        delta_a_gb = (hbm_a.static_weights_gb + hbm_a.opt_state_gb) - (hbm_base.static_weights_gb + hbm_base.opt_state_gb)
        delta_b_gb = (hbm_b.static_weights_gb + hbm_b.opt_state_gb) - (hbm_base.static_weights_gb + hbm_base.opt_state_gb)
        self.assertAlmostEqual(delta_a_gb, 1.05, delta=0.06)
        self.assertAlmostEqual(delta_b_gb, 2.24, delta=0.08)
        # Legacy fp32 mode preserves exact 14 B/param (~2.44 GiB / ~5.22 GiB)
        hbm_base_f32 = estimate_v5_peak_hbm(
            cfg_base, batch_size=2, seq_len=1024, prompt_len=512, num_devices=8,
            total_memory_bytes=tpu_v5e_bytes, remat=True, split_by="shells", opt_memory_mode="fp32",
        )
        hbm_a_f32 = estimate_v5_peak_hbm(
            cfg_a, batch_size=2, seq_len=1024, prompt_len=512, num_devices=8,
            total_memory_bytes=tpu_v5e_bytes, remat=True, split_by="shells", opt_memory_mode="fp32",
        )
        delta_a_f32_gb = (hbm_a_f32.static_weights_gb + hbm_a_f32.opt_state_gb) - (hbm_base_f32.static_weights_gb + hbm_base_f32.opt_state_gb)
        self.assertAlmostEqual(delta_a_f32_gb, 2.44, delta=0.08)

        sig_base = extract_model_shape_hash(cfg_base)
        sig_a = extract_model_shape_hash(cfg_a)
        sig_b = extract_model_shape_hash(cfg_b)
        self.assertIsInstance(sig_base, str)
        self.assertEqual(len({sig_base, sig_a, sig_b}), 3)

        # 7. Checkpoint state-dict auto-inference
        inferred_a = infer_v5_config_from_state_dict(
            {
                "sensory.embedding.weight": _FakeTensor((32000, 1024)),
                "engram.table.weight": _FakeTensor((lay_a["padded_rows"], 64)),
            },
            default_preset="v5_small",
        )
        self.assertTrue(inferred_a.use_engram)
        self.assertEqual(inferred_a.engram_preset, "balanced")
        self.assertEqual(inferred_a.engram_head_dim, 64)

        inferred_b = infer_v5_config_from_state_dict(
            {
                "sensory.embedding.weight": _FakeTensor((32000, 1024)),
                "engram.table.weight": _FakeTensor((lay_b["padded_rows"], 64)),
            },
            default_preset="v5_small",
        )
        self.assertTrue(inferred_b.use_engram)
        self.assertEqual(inferred_b.engram_preset, "high_capacity")

        # 8. Source invariants across optimizer, model, and trainer
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(repo_root, "src", "jax", "spheroid_optimizer.py"), "r", encoding="utf-8") as f:
            opt_src = f.read()
        self.assertIn('"engram.table.weight"', opt_src)

        with open(os.path.join(repo_root, "src", "jax", "v5_model.py"), "r", encoding="utf-8") as f:
            model_src = f.read()
        self.assertIn("init_engram_params_jax", model_src)
        self.assertIn("compute_engram_residual_jax", model_src)
        self.assertIn("compute_engram_step_jax", model_src)
        self.assertIn("roll_engram_context_jax", model_src)

        with open(os.path.join(repo_root, "training", "train_v5_tpu_jax.py"), "r", encoding="utf-8") as f:
            trainer_src = f.read()
        self.assertIn('"--engram"', trainer_src)
        self.assertIn("def _init_params_host_safe(", trainer_src)
        self.assertIn("engram_params=_pre_engram_params", trainer_src)
        self.assertIn("engram_params=engram_param_count_spmd", trainer_src)

    def test_multi_tpu_anti_stalling_pipeline_and_parallel_streaming(self):
        """Regression tests verifying all multi-TPU stalling fixes:
        1) unshard_to_host performs a single batched jax.device_get(tree) call.
        2) AsyncCheckpointManager.dispatch pulls device arrays OUTSIDE _active_lock
           and skips device_get when inputs are already host arrays.
        3) RectifiedContiguousPretrainStreamer uses parallel per-domain producers so
           a stalled domain never blocks batch delivery when another domain has data.
        4) Source invariants across train_v5_tpu_jax.py and spheroid_optimizer.py.
        """
        import queue as py_queue
        import sys
        import threading
        import time
        import types
        from unittest.mock import patch
        from src.jax import sharding as shard_mod
        from src.jax import checkpoint as ckpt_mod

        # 1. unshard_to_host calls jax.device_get ONCE on the full pytree (not leaf-by-leaf)
        get_calls = []

        class _FakeJax:
            class tree_util:
                @staticmethod
                def tree_leaves(tree):
                    if isinstance(tree, dict):
                        out = []
                        for v in tree.values():
                            out.extend(_FakeJax.tree_util.tree_leaves(v))
                        return out
                    if isinstance(tree, (list, tuple)):
                        out = []
                        for v in tree:
                            out.extend(_FakeJax.tree_util.tree_leaves(v))
                        return out
                    return [tree]

            @staticmethod
            def device_get(tree):
                get_calls.append(tree)
                return tree

        sample_tree = {"a": object(), "b": object(), "nested": {"c": object()}}
        with patch.object(shard_mod, "HAS_JAX", True), patch.object(shard_mod, "jax", _FakeJax, create=True):
            res = shard_mod.unshard_to_host(sample_tree)
        self.assertIs(res, sample_tree)
        self.assertEqual(len(get_calls), 1, "unshard_to_host must issue ONE batched jax.device_get(tree)")

        # 2. AsyncCheckpointManager.dispatch runs device_get OUTSIDE _active_lock and skips host leaves
        class _FakeDeviceLeaf:
            def block_until_ready(self):
                return self

        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = ckpt_mod.AsyncCheckpointManager(local_dir=tmpdir, target_dir=tmpdir, cloud_sync=False)
            lock_states_during_d2h = []
            d2h_count = [0]

            class _LockCheckingJax(_FakeJax):
                @staticmethod
                def device_get(tree):
                    d2h_count[0] += 1
                    lock_states_during_d2h.append(mgr._active_lock.locked())
                    return tree

            with (
                patch.object(ckpt_mod, "HAS_JAX", True),
                patch.object(ckpt_mod, "jax", _LockCheckingJax),
                patch.object(ckpt_mod, "save_jax_safetensors", return_value=os.path.join(tmpdir, "x.safetensors")),
            ):
                try:
                    # Device leaf -> device_get called outside _active_lock
                    mgr.dispatch({"w": _FakeDeviceLeaf()}, (None, None), "v5_small_latest.safetensors", meta_dict={"step": 10})
                    self.assertEqual(d2h_count[0], 1)
                    self.assertEqual(lock_states_during_d2h, [False])

                    # Pure host leaves (scalars/lists) -> zero device_get calls
                    mgr.dispatch({"w": [1.0, 2.0]}, (None, None), "v5_small_best.safetensors", meta_dict={"step": 10})
                    self.assertEqual(d2h_count[0], 1, "dispatch must skip jax.device_get on already-host inputs")
                finally:
                    mgr.shutdown(wait=True)

        # 3. Parallel per-domain streamer falls back to ready domain when primary domain stalls
        orig_np = sys.modules.get("numpy")
        if orig_np is None:
            fake_np = types.ModuleType("numpy")
            fake_np.int32 = int
            fake_np.float32 = float
            fake_np.asarray = lambda x, dtype=None: x
            fake_np.full = lambda n, val, dtype=None: [val] * n
            sys.modules["numpy"] = fake_np
        try:
            sys.modules.pop("src.rectified_streamer", None)
            from src.rectified_streamer import RectifiedContiguousPretrainStreamer, TokenQuotaManager

            qm = TokenQuotaManager({"edu_academic": 0.9, "code": 0.1})
            self.assertEqual(qm.get_domains_by_deficit(), ["edu_academic", "code"])
            qm.record_tokens("edu_academic", 900)
            self.assertEqual(qm.get_domains_by_deficit()[0], "code")

            # Construct streamer without launching real HF streams; inject 1 stalled domain + 1 fast domain
            s = object.__new__(RectifiedContiguousPretrainStreamer)
            s.running = True
            s.block_size = 8
            s.batch_size = 2
            s.vocab_size = 1000
            s.eos_token_id = 1
            s.bos_token_id = 0
            s.filter_model_leaks = False
            s.exclude_eval_holdout = False
            s.tokenizer = None
            s._config_lock = threading.Lock()
            s._domain_lock = threading.Lock()
            s._tok_lock = threading.Lock()
            s._stream_gen = 0
            s._domain_block_queue_size = 16
            s._domain_queues = {}
            s._domain_threads = {}
            s._domain_stops = {}
            s._domain_phase_cfgs = {}
            s._domain_errors = {}
            s.quota_mgr = TokenQuotaManager({"edu_academic": 0.9, "code": 0.1})
            s.batch_queue = py_queue.Queue(maxsize=4)

            stall_release = threading.Event()

            def _stalled_opener():
                stall_release.wait(timeout=5.0)
                while s.running:
                    yield "educational prose text " * 10

            def _fast_opener():
                while s.running:
                    yield "def fast_code_func(): return 42 " * 10

            openers = {"edu_academic": _stalled_opener, "code": _fast_opener}
            try:
                t0 = time.perf_counter()
                dom, blk = s._pop_ready_block(["edu_academic", "code"], "stage1_fundamental", openers, 8)
                elapsed = time.perf_counter() - t0
                self.assertEqual(dom, "code", "Must fall back to ready domain when primary is stalled on HF download")
                self.assertEqual(len(blk), 8)
                self.assertLess(elapsed, 1.0, "Fallback must not stall waiting on blocked primary stream")
            finally:
                stall_release.set()
                s.stop()
        finally:
            if orig_np is None:
                sys.modules.pop("numpy", None)
                sys.modules.pop("src.rectified_streamer", None)

        # 4. Source invariants in train_v5_tpu_jax.py and spheroid_optimizer.py
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(repo_root, "training", "train_v5_tpu_jax.py"), "r", encoding="utf-8") as f:
            trainer_src = f.read()

        # Scaled SPMD prefetch queue + dedicated SpmdBatchPrefetcher thread
        self.assertIn("_streamer_prefetch_depth =", trainer_src)
        self.assertIn('name="SpmdBatchPrefetcher"', trainer_src)
        self.assertIn("def _flush_spmd_prefetch():", trainer_src)
        # Zero synchronous D2H token counting on device arrays in Local-SGD / SPMD
        self.assertNotIn("_count_real_tokens(q_shard, r_shard)", trainer_src)
        self.assertNotIn("_pmap_prefetch_device_put", trainer_src)
        # Single pipelined device_get for Local-SGD host snapshots
        self.assertIn("jax.device_get(jax.tree_util.tree_map(lambda x: x[0], rep_params))", trainer_src)
        self.assertIn("jax.device_get(jax.tree_util.tree_map(lambda x: x[0], rep_opt_state))", trainer_src)
        # Zero-copy Local-SGD eval on device 0 (no TPU->host->TPU round-trip)
        self.assertIn("eval_p = jax.tree_util.tree_map(lambda x: x[0], rep_params) if use_multi_tpu_local_sgd else params", trainer_src)
        self.assertNotIn("eval_p = jax.device_put(_get_host_params(), devices[0])", trainer_src)
        # Single per-step host params snapshot + weights-only best/periodic archives
        self.assertIn("ckpt_mgr.dispatch(_step_host_params, buffers, best_fname, meta_dict=meta_best, block_if_busy=False, opt_state=None)", trainer_src)
        self.assertIn("opt_state=None,\n                )", trainer_src)
        # TPU guard on multi-GB _spmd_recovery_backup (must NOT block <=500M compact Engram on 2x T4 GPU)
        self.assertIn('and ("TPU" not in backend)', trainer_src)
        self.assertNotIn("and (engram_param_count_spmd == 0)", trainer_src)
        self.assertIn("assert_live_donated_buffers as _assert_live_donated_buffers", trainer_src)
        self.assertIn('loop_label="SPMD"', trainer_src)

        with open(os.path.join(repo_root, "src", "jax", "spheroid_optimizer.py"), "r", encoding="utf-8") as f:
            opt_src = f.read()
        self.assertIn("def _place_batch(arr):", opt_src)
        self.assertIn("def _place_scalar_f32(val):", opt_src)
        self.assertIn("jax.device_put(np.asarray(val, dtype=np.float32), replicated)", opt_src)
        self.assertIn("q_b = np.concatenate([q_np, np.full((pad_b, q_np.shape[1]), pad_id, dtype=q_np.dtype)], axis=0)", opt_src)

    def test_v5_small_tpu_v5e_throughput_and_fsdp_collective_fixes(self):
        """Regression test for v5_small 8x TPU v5e-8 throughput recovery & FSDP collective reductions:
        1) Dense v5_small (324.1M BF16 compact, no Engram) on 8x TPU v5e-8 (15.7 GB) routes to
           replicated DP-SPMD ('dp') with replicated_opt=True (1 gradient AllReduce/step);
        2) v5_small + Engram, v5_compact, and v5_base stay on FSDP ('shells') with replicated_opt=False;
        3) 2x Tesla T4 (13 GB FP16) retains ZeRO-1 (replicated_opt=False) under DP-SPMD;
        4) estimate_v5_peak_hbm accounts for replicated_opt=True vs False and confirms v5_small fits safely;
        5) Local chunked NS-5/spectral clamp + doubled v5_small outer shell block thresholds exist in source.
        """
        import os
        from autotune.engine import _resolve_engine_split_by
        from autotune.memory import estimate_v5_param_count, estimate_v5_peak_hbm
        from src.jax.sharding import should_auto_use_replicated_dp, should_auto_use_replicated_opt
        from src.v5_config import ModelConfigV5, PRESETS_V5, resolve_engram_layout

        small_cfg = ModelConfigV5(**PRESETS_V5["v5_small"])
        compact_cfg = ModelConfigV5(**PRESETS_V5["v5_compact"])
        base_cfg = ModelConfigV5(**PRESETS_V5["v5_base"])
        small_params = estimate_v5_param_count(small_cfg)
        compact_params = estimate_v5_param_count(compact_cfg)
        base_params = estimate_v5_param_count(base_cfg)
        engram_balanced = int(resolve_engram_layout(preset="balanced", head_dim=64)["total_params"])

        # Dict config support in estimate_v5_param_count
        self.assertEqual(
            estimate_v5_param_count(dict(PRESETS_V5["v5_small"])),
            small_params,
        )

        # 1. Routing matrix
        self.assertTrue(
            should_auto_use_replicated_dp(
                small_params, 8, 15.7, backend="TPU", dtype_str="bfloat16", mp_size=1, engram_params=0, opt_memory_mode="compact"
            )
        )
        self.assertTrue(
            should_auto_use_replicated_opt(
                small_params, 8, 15.7, backend="TPU", dtype_str="bfloat16", mp_size=1, engram_params=0, opt_memory_mode="compact"
            )
        )
        # v5_small + Engram -> FSDP ('shells'), replicated_opt=False
        self.assertFalse(
            should_auto_use_replicated_dp(
                small_params, 8, 15.7, backend="TPU", dtype_str="bfloat16", mp_size=1, engram_params=engram_balanced, opt_memory_mode="compact"
            )
        )
        self.assertFalse(
            should_auto_use_replicated_opt(
                small_params, 8, 15.7, backend="TPU", dtype_str="bfloat16", mp_size=1, engram_params=engram_balanced, opt_memory_mode="compact"
            )
        )
        # v5_compact & v5_base -> FSDP ('shells'), replicated_opt=False
        for big_p in (compact_params, base_params):
            self.assertFalse(
                should_auto_use_replicated_dp(
                    big_p, 8, 15.7, backend="TPU", dtype_str="bfloat16", mp_size=1, engram_params=0, opt_memory_mode="compact"
                )
            )
            self.assertFalse(
                should_auto_use_replicated_opt(
                    big_p, 8, 15.7, backend="TPU", dtype_str="bfloat16", mp_size=1, engram_params=0, opt_memory_mode="compact"
                )
            )
        # 2x Tesla T4 FP16 -> DP-SPMD with ZeRO-1 (replicated_opt=False)
        self.assertTrue(
            should_auto_use_replicated_dp(
                small_params, 2, 13.0, backend="GPU", dtype_str="float16", mp_size=1, engram_params=0, opt_memory_mode="compact"
            )
        )
        self.assertFalse(
            should_auto_use_replicated_opt(
                small_params, 2, 13.0, backend="GPU", dtype_str="float16", mp_size=1, engram_params=0, opt_memory_mode="compact"
            )
        )

        # 2. Memory estimation with replicated_opt=True vs False on 8x TPU v5e-8
        mem_rep = estimate_v5_peak_hbm(
            small_cfg, batch_size=8, seq_len=2048, remat=True, dtype="bfloat16",
            total_memory_bytes=int(15.7 * (1024 ** 3)), num_devices=8, split_by="dp", replicated_opt=True,
        )
        mem_zero1 = estimate_v5_peak_hbm(
            small_cfg, batch_size=8, seq_len=2048, remat=True, dtype="bfloat16",
            total_memory_bytes=int(15.7 * (1024 ** 3)), num_devices=8, split_by="dp", replicated_opt=False,
        )
        self.assertFalse(mem_rep.predicted_oom)
        self.assertLess(mem_rep.peak_hbm_gb, 7.5)
        self.assertGreater(mem_rep.opt_state_bytes, mem_zero1.opt_state_bytes)

        # 3. Engine split resolution on 8x TPU v5e-8
        self.assertEqual(
            _resolve_engine_split_by(
                "auto", is_tpu=True, is_gpu=False, eff_devs=8, total_gb=15.7, model_config=small_cfg, dtype="auto"
            ),
            "dp",
        )
        self.assertEqual(
            _resolve_engine_split_by(
                "auto", is_tpu=True, is_gpu=False, eff_devs=8, total_gb=15.7, model_config=compact_cfg, dtype="auto"
            ),
            "shells",
        )
        self.assertEqual(
            _resolve_engine_split_by(
                "auto",
                is_tpu=True,
                is_gpu=False,
                eff_devs=8,
                total_gb=15.7,
                model_config={"num_shells": 16, "surface_dim": 1024, "use_engram": True},
                dtype="auto",
            ),
            "shells",
        )

        # 4. Source invariants for FSDP collective reduction and shell outer block sizing
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(repo_root, "src", "jax", "spheroid_optimizer.py"), "r", encoding="utf-8") as f:
            opt_src = f.read()
        self.assertIn("def _spmd_local_newtonschulz5_jax(", opt_src)
        self.assertIn("def _spmd_local_clamp_spectral_norm_jax(", opt_src)
        self.assertIn("replicated_opt: Optional[bool] = None", opt_src)

        with open(os.path.join(repo_root, "src", "jax", "v5_model.py"), "r", encoding="utf-8") as f:
            v5_src = f.read()
        self.assertIn("shell_dim_prod >= 18000", v5_src)
        self.assertIn("shell_outer_max_bt = 16384", v5_src)

        with open(os.path.join(repo_root, "training", "train_v5_tpu_jax.py"), "r", encoding="utf-8") as f:
            tpu_src = f.read()
        self.assertIn("use_replicated_opt_spmd = (", tpu_src)
        self.assertIn("replicated_opt=use_replicated_opt_spmd", tpu_src)

    def test_cross_platform_token_recovery_and_local_sgd_step_budget(self):
        """Regression test for the 2B Kaggle -> 16B Colab ingested token inflation bug:
        1) Resuming a Kaggle Local-SGD checkpoint (step=125_178, cumulative_tokens=2_113_387_776)
           in Colab (tokens_per_step_index=131_136) MUST preserve 2_113_387_776 instead of overwriting
           it to 125_178 * 131_136 = 16_415_342_208 (~16.4B) via `< start_step * 32768`;
        2) Stale 8x-inflated remote tracker entries at the same/earlier step MUST be rejected when
           positive checkpoint cumulative_tokens already exists, while legitimate post-checkpoint
           telemetry advances and missing-token legacy checkpoints still recover cleanly;
        3) Local-SGD uses step_index_batch_size (args.batch_size) rather than eff_batch_size for
           step budget estimation/calibration, preventing 8x underestimate (762k -> 6.09M steps);
        4) Cloud bundle metadata includes cumulative_prompt_tokens/loss_tokens/padded_tokens/tokens_by_dataset.
        """
        import ast
        import math
        import os
        from typing import Any, Dict, List, Optional, Tuple

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        tpu_path = os.path.join(repo_root, "training", "train_v5_tpu_jax.py")
        with open(tpu_path, "r", encoding="utf-8") as f:
            tpu_src = f.read()

        tree = ast.parse(tpu_src)
        wanted_fns = {
            "_iter_curriculum_stage_segments",
            "calculate_curriculum_aware_target_steps",
            "calculate_curriculum_window_tokens",
            "calibrate_curriculum_total_steps",
            "resolve_resumed_cumulative_tokens",
        }
        ns = {
            "math": math,
            "Any": Any,
            "Dict": Dict,
            "List": List,
            "Optional": Optional,
            "Tuple": Tuple,
        }
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in wanted_fns:
                mod = ast.Module(body=[node], type_ignores=[])
                exec(compile(mod, tpu_path, "exec"), ns)

        resolve_fn = ns["resolve_resumed_cumulative_tokens"]
        calc_steps_fn = ns["calculate_curriculum_aware_target_steps"]

        # Exact Kaggle Step 125,178 (2.113B) -> Colab (131,136 tok/step) resume scenario
        kaggle_cum = 2_113_387_776
        tok, src = resolve_fn(
            ckpt_cum_tokens=kaggle_cum,
            start_step=125_178,
            tokens_per_step_index=131_136,
            remote_tracker=None,
            tokens_per_opt_step=131_136,
        )
        self.assertEqual(tok, kaggle_cum)
        self.assertEqual(src, "checkpoint")

        # Polluted bioflo.in tracker (16.415B at Step 125,178) MUST NOT overwrite 2.113B checkpoint
        tok_guarded, src_guarded = resolve_fn(
            ckpt_cum_tokens=kaggle_cum,
            start_step=125_178,
            tokens_per_step_index=131_136,
            remote_tracker={"cumulative_tokens": 16_415_342_208, "step": 125_178},
            tokens_per_opt_step=131_136,
            ckpt_loss_tokens=2_047_000_000,
            ckpt_prompt_tokens=1_000_000,
        )
        self.assertEqual(tok_guarded, kaggle_cum)
        self.assertEqual(src_guarded, "checkpoint_guarded")

        # Already-contaminated Colab checkpoint (ckpt_cum_tokens=16.556B at Step 126,000, loss=0, prompt=0)
        # MUST auto-repair back to authentic ~2.065B tokens instead of keeping 16.556B
        tok_repaired, src_repaired = resolve_fn(
            ckpt_cum_tokens=16_556_000_000,
            start_step=126_000,
            tokens_per_step_index=131_136,
            remote_tracker={"cumulative_tokens": 16_556_000_000, "step": 126_000},
            tokens_per_opt_step=131_136,
            ckpt_loss_tokens=0,
            ckpt_prompt_tokens=0,
        )
        self.assertEqual(tok_repaired, 126_000 * 16_392)
        self.assertEqual(src_repaired, "repaired_8x_contamination")

        # Ahead-of-checkpoint remote telemetry after crash/stuck upload MUST NOT inflate RealTok past restored weights
        tok_remote, src_remote = resolve_fn(
            ckpt_cum_tokens=kaggle_cum,
            start_step=125_178,
            tokens_per_step_index=16_392,
            remote_tracker={"cumulative_tokens": kaggle_cum + 500 * 16_392, "step": 125_678},
            tokens_per_opt_step=131_136,
            ckpt_loss_tokens=2_047_000_000,
            ckpt_prompt_tokens=1_000_000,
        )
        self.assertEqual(tok_remote, kaggle_cum)
        self.assertEqual(src_remote, "checkpoint_guarded")

        # Legacy checkpoint with missing token counter (0) still falls back safely
        tok_legacy, src_legacy = resolve_fn(
            ckpt_cum_tokens=0,
            start_step=1_000,
            tokens_per_step_index=16_392,
            remote_tracker=None,
            tokens_per_opt_step=131_136,
        )
        self.assertEqual(tok_legacy, 16_392_000)
        self.assertEqual(src_legacy, "step_fallback")

        # Local-SGD initial budget estimate uses step_index_batch_size (8), not 64 -> ~6.09M steps
        rem_steps = calc_steps_fn(
            target_budget=100_000_000_000 - 65_568_000,
            eff_batch_size=8,
            base_prompt_len=1,
            base_seq_len=2048,
            context_curriculum=False,
            start_step=250,
        )
        self.assertGreater(rem_steps, 6_000_000)
        self.assertLess(rem_steps, 6_200_000)

        # Source invariants
        self.assertNotIn("cumulative_tokens < start_step * 32768", tpu_src)
        self.assertNotIn("resumed_cum_tokens < start_step * 32768", tpu_src)
        self.assertIn("step_index_batch_size = args.batch_size if use_multi_tpu_local_sgd else eff_batch_size", tpu_src)
        self.assertIn("replicated_params=use_replicated_opt_spmd", tpu_src)

        with open(os.path.join(repo_root, "src", "jax", "checkpoint.py"), "r", encoding="utf-8") as f:
            ckpt_src = f.read()
        self.assertIn('"cumulative_loss_tokens"', ckpt_src)
        self.assertIn('"tokens_by_dataset"', ckpt_src)

    def test_v5_micro_engram_upgrade_script_and_backbone_freeze(self):
        """Verifies Phase-1 Engram backbone freeze wiring in train_v5_tpu_jax.py and the
        turnkey 10B v5_micro -> Engram intelligence upgrade script (scripts/train_v5_micro_engram.py)."""
        import importlib.util
        import os

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        tpu_path = os.path.join(repo_root, "training", "train_v5_tpu_jax.py")
        with open(tpu_path, "r", encoding="utf-8") as f:
            tpu_src = f.read()

        # 1. train_v5_tpu_jax.py exposes --engram_freeze_backbone_steps and wires param_masks + AOT + unfreeze ramp
        self.assertIn('"--engram_freeze_backbone_steps"', tpu_src)
        self.assertIn('param_masks = {k: (1.0 if k.startswith("engram.") else 0.0) for k in params.keys()}', tpu_src)
        self.assertIn("_aot_spmd_step = (", tpu_src)
        self.assertIn("clear_compiled_executables(", tpu_src)
        self.assertIn("spmd_train_step_frozen", tpu_src)
        self.assertIn("unfreeze_ramp = 0.20 + 0.80 * (float(unfreeze_elapsed) / 100.0)", tpu_src)
        self.assertIn('phase_tag = " [ENGRAM_ADAPTER_WARMUP]" if freeze_engram_table else " [ENGRAM_WARMUP]"', tpu_src)
        self.assertIn('phase_tag = " [CARTRIDGE_FROZEN]" if freeze_engram_table else " [ALL_TRAINABLE]"', tpu_src)

        # 2. scripts/train_v5_micro_engram.py parses defaults cleanly and returns valid hardware profile
        script_path = os.path.join(repo_root, "scripts", "train_v5_micro_engram.py")
        spec = importlib.util.spec_from_file_location("train_v5_micro_engram_mod", script_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        args = mod.parse_args([])
        self.assertEqual(args.engram, "t4")
        self.assertEqual(args.export_cartridge, "auto")
        self.assertEqual(args.freeze_backbone_steps, 1500)
        self.assertEqual(args.target_tokens, 15_000_000_000)
        self.assertAlmostEqual(args.lr, 6e-4)
        self.assertAlmostEqual(args.min_lr, 5e-5)
        self.assertAlmostEqual(args.engram_gate_init, -4.0)
        self.assertEqual(args.dataset_source, "pretrain")
        self.assertTrue(args.cloud_sync)

        hw = mod.detect_hardware_profile()
        self.assertIn(hw["engram_preset"], ("balanced", "t4"))
        self.assertIn(hw["dtype"], ("bf16", "fp16", "fp32"))
        self.assertGreaterEqual(hw["effective_batch_size"], 64)

    def test_modular_cross_lineup_engram_cartridge_roundtrip(self):
        """Verifies ONE exported Engram cartridge mounts cleanly across the ENTIRE V5 lineup
        (v5_micro -> v5_small -> v5_compact -> v5_base -> v5_large) with per-model adapters,
        vocab validation, frozen-table masks, and CLI/inference hooks."""
        import importlib.util
        import os
        import tempfile
        from src.v5_config import ModelConfigV5, PRESETS_V5, resolve_engram_layout
        from src.jax.engram_cartridge import (
            _array_shape,
            attach_engram_cartridge_to_params,
            export_engram_cartridge,
            inspect_engram_cartridge,
            load_engram_cartridge,
        )

        # Build a realistic small 'test'-preset table (verified primes, 16 heads x 8 = 128) in pure Python
        lay = resolve_engram_layout(preset="test", head_dim=8)
        rows, hd = lay["padded_rows"], lay["head_dim"]
        table_src = [[((r * 13 + c * 7) % 97) * 0.01 - 0.48 for c in range(hd)] for r in range(rows)]

        with tempfile.TemporaryDirectory() as tmpdir:
            cart_path = os.path.join(tmpdir, "engram_shared_test.safetensors")
            exp_meta = export_engram_cartridge(
                {"engram.table.weight": table_src, "sensory.embedding.weight": [[0.0] * 384]},
                cart_path,
                meta={"source_model": "v5_micro_engram_t4", "step": 5000, "cumulative_tokens": 10_000_000_000, "vocab_size": 32000},
                force_bf16=False,
            )
            self.assertTrue(os.path.exists(cart_path))
            self.assertEqual(exp_meta["engram_preset"], "test")
            self.assertEqual(exp_meta["engram_head_dim"], 8)
            self.assertEqual(exp_meta["padded_rows"], rows)
            self.assertEqual(exp_meta["source_model"], "v5_micro_engram_t4")

            insp = inspect_engram_cartridge(cart_path)
            self.assertEqual(insp["shape"], (rows, hd))
            self.assertEqual(insp["vocab_size"], 32000)

            # Mount the EXACT SAME cartridge into every model in the V5 lineup (384 -> 1024 -> 2048 -> 3072 -> 4096)
            for preset_name in ("v5_micro", "v5_small", "v5_compact", "v5_base", "v5_large"):
                cfg = ModelConfigV5(**PRESETS_V5[preset_name])
                host_params = {}
                attached, meta = attach_engram_cartridge_to_params(
                    host_params,
                    cartridge_path=cart_path,
                    config=cfg,
                    ensure_adapter_proj=True,
                )
                self.assertTrue(cfg.use_engram)
                self.assertTrue(cfg.engram_always_project)
                self.assertEqual(cfg.engram_preset, "test")
                self.assertEqual(_array_shape(attached["engram.table.weight"]), (rows, hd))
                self.assertAlmostEqual(float(attached["engram.table.weight"][0][0]), table_src[0][0], places=5)
                self.assertAlmostEqual(float(attached["engram.table.weight"][-1][-1]), table_src[-1][-1], places=5)
                self.assertEqual(_array_shape(attached["engram.proj.weight"]), (cfg.surface_dim, lay["out_dim"]))
                self.assertEqual(_array_shape(attached["engram.norm.weight"]), (cfg.surface_dim,))
                self.assertEqual(_array_shape(attached["engram.gate"]), (cfg.surface_dim,))
                self.assertEqual(meta["source_model"], "v5_micro_engram_t4")

            # Also verify basis-rotation adapter is created even when surface_dim == out_dim (e.g. v5_small 1024 == 1024)
            cfg_eq = ModelConfigV5(surface_dim=lay["out_dim"], vocab_size=32000)
            attached_eq, _ = attach_engram_cartridge_to_params({}, cart_path, cfg_eq, ensure_adapter_proj=True)
            self.assertIn("engram.proj.weight", attached_eq)
            self.assertEqual(_array_shape(attached_eq["engram.proj.weight"]), (lay["out_dim"], lay["out_dim"]))

            # Tokenizer vocab_size mismatch must raise ValueError cleanly
            with self.assertRaises(ValueError):
                load_engram_cartridge(cart_path, expected_vocab_size=50257)

        # CLI parser & trainer/runtime wiring checks
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cli_path = os.path.join(repo_root, "scripts", "engram_cartridge.py")
        spec = importlib.util.spec_from_file_location("engram_cartridge_cli", cli_path)
        cli_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli_mod)
        parser = cli_mod.build_parser()
        att_args = parser.parse_args(["attach", "--preset", "v5_small", "--cartridge", "engram_compact_246m.safetensors"])
        self.assertEqual(att_args.preset, "v5_small")
        self.assertTrue(att_args.freeze_table)
        self.assertEqual(att_args.adapter_warmup_steps, 500)

        with open(os.path.join(repo_root, "training", "train_v5_tpu_jax.py"), "r", encoding="utf-8") as f:
            tpu_src = f.read()
        for sym in ('"--engram_cartridge"', '"--freeze_engram_table"', '"--export_engram_cartridge"', "phase2_param_masks", "attach_engram_cartridge_to_params"):
            self.assertIn(sym, tpu_src)

        with open(os.path.join(repo_root, "src", "jax", "eval_runtime.py"), "r", encoding="utf-8") as f:
            er_src = f.read()
        self.assertIn("engram_cartridge: Optional[str] = None", er_src)
        self.assertIn("attach_engram_cartridge_to_params", er_src)

    def test_engram_compact_bf16_optimizer_and_single_device_donation(self):
        """Regression test for 1x TPU v5e-1 (15.7GB HBM) OOM on v5_micro + 246M compact Engram:
        1) BF16 engram.table.weight uses compact (4B/param: BF16 m + BF16 v + stochastic rounding)
           and exact (6B/param: BF16 m + BF16 v + uint16 master_low16) optimizer states, while
           preserving 12B/param FP32 states for FP16/fp32-mode.
        2) Single-device build_train_step_spheroid & build_spheroid_train_engine support buffer
           donation (`donate=True`) and zero-mutation `.aot_compile(...)`.
        3) AutoTuner and train_v5_tpu_jax wire `donate=True`, matching pretrain `target_weights`
           warmup, and donated in-place gradient accumulation.
        """
        from src.v5_config import ModelConfigV5, PRESETS_V5, resolve_engram_layout
        from src.jax.sharding import estimate_sharded_memory_summary
        from autotune.memory import estimate_v5_peak_hbm

        cfg_micro_eg = ModelConfigV5(**PRESETS_V5["v5_micro"], use_engram=True, engram_preset="compact")
        lay_c = resolve_engram_layout(cfg_micro_eg)

        # 1. Single-device memory summary for 246M engram.table.weight: compact < exact < fp32
        class _FakeDtype:
            def __init__(self, name, itemsize):
                self._name = name
                self.itemsize = itemsize

            def __str__(self):
                return self._name

        class _FakeArr:
            def __init__(self, shape, dtype):
                self.shape = shape
                self.dtype = dtype

        eg_shape = (lay_c["padded_rows"], 64)
        mem_bf16_compact = estimate_sharded_memory_summary(
            {"engram.table.weight": _FakeArr(eg_shape, _FakeDtype("bfloat16", 2))},
            mesh=None,
            opt_memory_mode="compact",
        )
        mem_bf16_exact = estimate_sharded_memory_summary(
            {"engram.table.weight": _FakeArr(eg_shape, _FakeDtype("bfloat16", 2))},
            mesh=None,
            opt_memory_mode="exact",
        )
        mem_bf16_fp32 = estimate_sharded_memory_summary(
            {"engram.table.weight": _FakeArr(eg_shape, _FakeDtype("bfloat16", 2))},
            mesh=None,
            opt_memory_mode="fp32",
        )
        mem_fp16_compact = estimate_sharded_memory_summary(
            {"engram.table.weight": _FakeArr(eg_shape, _FakeDtype("float16", 2))},
            mesh=None,
            opt_memory_mode="compact",
        )
        self.assertLess(mem_bf16_compact["per_device_opt_mb"], mem_bf16_exact["per_device_opt_mb"])
        self.assertLess(mem_bf16_exact["per_device_opt_mb"], mem_bf16_fp32["per_device_opt_mb"])
        # FP16 (e.g. Tesla T4) retains full 12B/param FP32 optimizer states for numerical stability
        self.assertAlmostEqual(mem_fp16_compact["per_device_opt_mb"], mem_bf16_fp32["per_device_opt_mb"], places=2)
        # Compact BF16 246M Engram static + opt is ~1.38 GiB (down from ~3.21 GiB)
        self.assertLess(mem_bf16_compact["per_device_mb"] / 1024.0, 1.50)

        # 2. Single 15.7GB TPU v5e-1 fits v5_micro + 246M compact Engram cleanly at Batch 8 / Seq 2048
        tpu_16g = int(15.7 * (1024**3))
        hbm_single = estimate_v5_peak_hbm(
            cfg_micro_eg,
            batch_size=8,
            prompt_len=1,
            seq_len=2048,
            remat=True,
            dtype="bfloat16",
            total_memory_bytes=tpu_16g,
            num_devices=1,
            split_by="none",
            opt_memory_mode="compact",
        )
        self.assertFalse(hbm_single.predicted_oom)
        self.assertLess(hbm_single.peak_hbm_gb, 4.0)

        # 3. Structural invariants across optimizer, AutoTuner adapter, and trainer
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(repo_root, "src", "jax", "spheroid_optimizer.py"), "r", encoding="utf-8") as f:
            opt_src = f.read()
        self.assertIn('is_engram_table = (k == "engram.table.weight")', opt_src)
        self.assertIn("opt_v[k] = jnp.zeros(p.shape, dtype=jnp.bfloat16)", opt_src)
        self.assertIn("g * clip_scale.astype(g.dtype)", opt_src)
        self.assertIn("jax.jit(_apply_core, donate_argnums=(0, 1))", opt_src)
        self.assertIn("jax.jit(_fused_core, donate_argnums=(0, 1))", opt_src)
        self.assertIn("train_step.aot_compile = aot_compile", opt_src)

        with open(os.path.join(repo_root, "autotune", "adapters", "v5.py"), "r", encoding="utf-8") as f:
            adapter_src = f.read()
        self.assertIn("remat=remat,\n                    donate=True,", adapter_src)
        self.assertIn("_V5_PARAM_TEMPLATE_CACHE.pop(cache_key, None)", adapter_src)

        with open(os.path.join(repo_root, "training", "train_v5_tpu_jax.py"), "r", encoding="utf-8") as f:
            tpu_src = f.read()
        self.assertIn("_aot_single_step.aot_compile(", tpu_src)
        self.assertIn("target_weights=dummy_weights,", tpu_src)
        self.assertIn("def _accum_grads_in_place(", tpu_src)
        self.assertIn("@partial(jax.jit, donate_argnums=(0,))", tpu_src)
        self.assertIn("def _scale_grads_in_place(", tpu_src)

    def test_dee_v5_micro_ai_origin_classifier_stack(self):
        """Verifies the DEE v5_micro Human-vs-AI classifier (anti-model-collapse):
        JAX architecture config, stylometric fallback, JSONL-stdio worker IPC,
        2-phase trainer helpers, Rust DEE integration (zero unsafe), and Kaggle builders."""
        import json
        import subprocess
        import sys

        from src.jax.ai_detector import (
            AI_DETECTOR_HEAD_KEYS,
            AI_DETECTOR_PRESET,
            V5MicroAiDetector,
            compute_stylometric_ai_score,
            get_v5_micro_detector_config,
            has_trained_classifier_head,
        )
        from scripts.train_dee_ai_detector import (
            build_arg_parser as build_train_parser,
            compute_binary_classification_metrics,
            length_match_human_ai_pairs,
        )

        # 1. Exact v5_micro architecture geometry & head contract
        self.assertEqual(AI_DETECTOR_PRESET, "v5_micro")
        cfg = get_v5_micro_detector_config(max_seq_len=512)
        self.assertEqual(
            (cfg.surface_dim, cfg.radial_dim, cfg.num_shells, cfg.num_heads, cfg.num_sensory_layers),
            (384, 192, 8, 6, 4),
        )
        self.assertIn("classifier.head.weight", AI_DETECTOR_HEAD_KEYS)
        self.assertIn("classifier.fc1.weight", AI_DETECTOR_HEAD_KEYS)
        self.assertFalse(has_trained_classifier_head({"sensory.embedding.weight": None}))
        self.assertTrue(
            has_trained_classifier_head(
                {"classifier.head.weight": None, "classifier.fc1.weight": None}
            )
        )

        # 2. Stylometric classifier catches heavy AI slop while preserving authentic human prose & code
        ai_text = (
            "In today's fast-paced world, it is important to note that artificial intelligence "
            "plays a crucial role in navigating the complexities of modern research. "
            "Furthermore, let's delve into the rich tapestry of neural architectures that stands "
            "as a testament to human ingenuity. Moreover, harnessing the power of scalable compute "
            "unlocks the full potential of scientific discovery. In conclusion, this ever-evolving "
            "landscape continues to pave the way for remarkable breakthroughs."
        )
        human_text = (
            "We measured the voltage drift on the bench oscilloscope around 11 PM after swapping "
            "the leaky tantalum capacitor on rail B. Still noisy. Dropping the buck regulator "
            "frequency from 1.2 MHz down to 640 kHz cut ripple roughly in half, though the "
            "inductor ran warm enough that I wouldn't seal it without a solid copper pour."
        )
        code_text = (
            "def prefix_sums(values):\n"
            "    total = 0\n"
            "    out = []\n"
            "    for v in values:\n"
            "        total += v\n"
            "        out.append(total)\n"
            "    return out\n\n"
            "class RingBuffer:\n"
            "    def __init__(self, cap):\n"
            "        self.cap = cap\n"
            "        self.items = []\n"
        )
        ai_pred = compute_stylometric_ai_score(ai_text, threshold=0.70)
        human_pred = compute_stylometric_ai_score(human_text, threshold=0.70)
        code_pred = compute_stylometric_ai_score(code_text, threshold=0.70)
        self.assertGreaterEqual(ai_pred.ai_probability, 0.70)
        self.assertEqual(ai_pred.label, "ai")
        self.assertLess(human_pred.ai_probability, 0.45)
        self.assertEqual(human_pred.label, "human")
        self.assertLess(code_pred.ai_probability, 0.45)

        det = V5MicroAiDetector(checkpoint_path=None, threshold=0.70)
        batch_preds = det.classify_batch([human_text, ai_text])
        self.assertEqual(len(batch_preds), 2)
        self.assertLess(batch_preds[0].ai_probability, batch_preds[1].ai_probability)

        # 3. Training helpers: metrics & length matching
        metrics = compute_binary_classification_metrics(
            labels=[0, 0, 1, 1],
            ai_probs=[0.10, 0.25, 0.85, 0.95],
            threshold=0.70,
        )
        self.assertAlmostEqual(metrics["accuracy"], 1.0)
        self.assertAlmostEqual(metrics["roc_auc"], 1.0)
        self.assertAlmostEqual(metrics["human_fpr"], 0.0)
        pairs = length_match_human_ai_pairs([human_text * 3], [ai_text * 2], min_chars=100, seed=7)
        self.assertEqual(len(pairs), 2)
        self.assertEqual(sorted(lbl for _, lbl in pairs), [0, 1])
        train_args = build_train_parser().parse_args(["--total-steps", "500", "--head-warmup-steps", "100"])
        self.assertEqual(train_args.total_steps, 500)
        self.assertEqual(train_args.head_warmup_steps, 100)

        # 4. End-to-end JSONL-stdio worker IPC test (the exact protocol Rust DEE speaks)
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        worker_script = os.path.join(repo_root, "tools", "dee", "v5_micro_classifier.py")
        payload = json.dumps({"texts": [human_text, ai_text, code_text]}) + "\n"
        proc = subprocess.run(
            [sys.executable, worker_script, "--jsonl-stdio", "--threshold", "0.70"],
            input=payload,
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        )
        resp_lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        self.assertEqual(len(resp_lines), 1)
        resp = json.loads(resp_lines[0])
        self.assertEqual(resp["model_variant"], "v5_micro")
        self.assertEqual(len(resp["results"]), 3)
        self.assertLess(resp["results"][0]["ai_probability"], 0.45)
        self.assertGreaterEqual(resp["results"][1]["ai_probability"], 0.70)
        self.assertLess(resp["results"][2]["ai_probability"], 0.45)

        # 5. Rust DEE source invariants (zero unsafe, wired into DetectAi, Filter, and Pipeline)
        dee_src_dir = os.path.join(repo_root, "tools", "dee", "src")
        for fname in ("ai_origin_classifier.rs", "lib.rs", "quality_filter.rs", "parallel_pipeline.rs", "main.rs"):
            with open(os.path.join(dee_src_dir, fname), "r", encoding="utf-8") as fh:
                rs_src = fh.read()
            self.assertNotIn("unsafe {", rs_src, f"unsafe block forbidden in {fname}")
        with open(os.path.join(dee_src_dir, "lib.rs"), "r", encoding="utf-8") as fh:
            lib_rs = fh.read()
        self.assertIn("#![forbid(unsafe_code)]", lib_rs)
        self.assertIn("pub mod ai_origin_classifier;", lib_rs)
        self.assertIn("V5MicroAiOriginClassifier", lib_rs)
        with open(os.path.join(dee_src_dir, "quality_filter.rs"), "r", encoding="utf-8") as fh:
            qf_rs = fh.read()
        self.assertIn("AiGeneratedModelCollapseRisk", qf_rs)
        self.assertIn("ai_generated_model_collapse_risk", qf_rs)
        with open(os.path.join(dee_src_dir, "parallel_pipeline.rs"), "r", encoding="utf-8") as fh:
            pp_rs = fh.read()
        self.assertIn("pub ai_generated_purged: usize", pp_rs)
        self.assertIn("V5MicroAiOriginClassifier", pp_rs)
        with open(os.path.join(dee_src_dir, "main.rs"), "r", encoding="utf-8") as fh:
            main_rs = fh.read()
        for sym in ("DetectAi", "ai_model:", "max_ai_prob:", "purge_ai_generated:"):
            self.assertIn(sym, main_rs)

        # 6. Kaggle builders expose optional anti-collapse forwarding flags
        for rel in (
            os.path.join("deploy", "kaggle", "deepweb_builder", "deepweb_builder.py"),
            os.path.join("deploy", "kaggle", "deepcode_builder", "deepcode_builder.py"),
            os.path.join("deploy", "kaggle", "deepmath_builder", "deepmath_builder.py"),
        ):
            with open(os.path.join(repo_root, rel), "r", encoding="utf-8") as fh:
                b_src = fh.read()
            for flag in ("--ai-detector-model", "--max-ai-prob", "--purge-ai-generated", "--ai-model"):
                self.assertIn(flag, b_src, f"Missing {flag} in {rel}")



    def test_53_e2e_audit_fixes_551949f(self):
        """Regression tests for the 6 verified E2E audit fixes on commit 551949f:
        DEE-01, TRN-04, DEE-02, DEE-03, TST-04, and DEE-04.
        """
        import io
        import importlib.util
        import json
        import os
        import subprocess
        import sys
        from unittest import mock

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

        # --- DEE-01 (Python): stdout isolation during --jsonl-stdio ---
        worker_path = os.path.join(repo_root, "tools", "dee", "v5_micro_classifier.py")
        with open(worker_path, "r", encoding="utf-8") as fh:
            worker_src = fh.read()
        self.assertIn("sys.stdout = sys.stderr", worker_src)
        self.assertIn("run_jsonl_stdio_worker(detector, out_stream=ipc_out)", worker_src)
        self.assertLess(
            worker_src.index("sys.stdout = sys.stderr"),
            worker_src.index("detector = V5MicroAiDetector("),
            "sys.stdout must be redirected to sys.stderr BEFORE V5MicroAiDetector loads checkpoints",
        )

        # Live runtime test: noisy print() during V5MicroAiDetector init must go to stderr, NOT ipc stdout
        spec = importlib.util.spec_from_file_location("v5_micro_classifier_mod", worker_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        class _NoisyDetector:
            mode = "stylometric_only"
            def __init__(self, **kwargs):
                print("Loading JAX checkpoint banner that would break Rust JSONL IPC!")
            def classify_batch(self, texts):
                class _P:
                    def to_dict(self):
                        return {"ai_probability": 0.1, "human_probability": 0.9, "label": "human", "confidence": 0.8, "model_variant": "v5_micro", "mode": "stylometric_only", "stylometric_ai_score": 0.1, "explanation": "ok"}
                return [_P() for _ in texts]

        fake_stdin = io.StringIO(json.dumps({"texts": ["hello world"]}) + "\n")
        fake_stdout = io.StringIO()
        fake_stderr = io.StringIO()
        with mock.patch.object(mod, "V5MicroAiDetector", _NoisyDetector), \
             mock.patch.object(sys, "stdin", fake_stdin), \
             mock.patch.object(sys, "stdout", fake_stdout), \
             mock.patch.object(sys, "stderr", fake_stderr):
            rc = mod.main(["--jsonl-stdio"])
        self.assertEqual(rc, 0)
        self.assertIn("Loading JAX checkpoint banner", fake_stderr.getvalue())
        out_lines = [ln for ln in fake_stdout.getvalue().splitlines() if ln.strip()]
        self.assertEqual(len(out_lines), 1)
        parsed = json.loads(out_lines[0])
        self.assertEqual(len(parsed["results"]), 1)

        # --- DEE-01 & DEE-04 (Rust): ChildGuard RAII, result-length check, bounded streaming chunks ---
        with open(os.path.join(repo_root, "tools", "dee", "src", "ai_origin_classifier.rs"), "r", encoding="utf-8") as fh:
            rs_ai = fh.read()
        self.assertNotIn("unsafe {", rs_ai)
        self.assertIn("struct ChildGuard", rs_ai)
        self.assertIn("impl Drop for ChildGuard", rs_ai)
        self.assertIn("child.kill()", rs_ai)
        self.assertIn("pub struct V5MicroAiOriginSession", rs_ai)
        self.assertIn("parsed.results.len() != chunk.len()", rs_ai)

        with open(os.path.join(repo_root, "tools", "dee", "src", "quality_filter.rs"), "r", encoding="utf-8") as fh:
            rs_qf = fh.read()
        self.assertNotIn("unsafe {", rs_qf)
        self.assertIn("AI_ORIGIN_STREAM_CHUNK_SIZE", rs_qf)
        self.assertIn("V5MicroAiOriginSession", rs_qf)
        self.assertIn("flush_jsonl_ai_chunk", rs_qf)
        self.assertIn("flush_csv_ai_chunk", rs_qf)

        # --- TRN-04: Single-device donated-buffer OOM backup + is_deleted() guard ---
        with open(os.path.join(repo_root, "training", "train_v5_tpu_jax.py"), "r", encoding="utf-8") as fh:
            trn_src = fh.read()
        self.assertIn("_single_recovery_backup: Optional[Tuple[Any, Any]] = None", trn_src)
        self.assertIn("_single_recovery_backup = (jax.device_get(params), jax.device_get(opt_state))", trn_src)
        self.assertIn("assert_live_donated_buffers as _assert_live_donated_buffers", trn_src)
        self.assertIn('loop_label="Single-device"', trn_src)
        with open(os.path.join(repo_root, "src", "jax", "oom_recovery.py"), "r", encoding="utf-8") as fh_oom:
            oom_src = fh_oom.read()
        self.assertIn("OOM occurred after donated input buffers were deleted", oom_src)

        # --- DEE-02: FP32 master weights alongside BF16 active params in detector trainer ---
        with open(os.path.join(repo_root, "scripts", "train_dee_ai_detector.py"), "r", encoding="utf-8") as fh:
            det_trn = fh.read()
        self.assertIn("master_p = {k: v.astype(jnp.float32) for k, v in params.items()}", det_trn)
        self.assertIn("val_f32 = mp[k]", det_trn)
        self.assertIn("new_mp[k] = updated", det_trn)
        self.assertIn('master_p["classifier.temperature"]', det_trn)

        # --- DEE-03: Zero-shot LM curvature uses full Spheroid core + motor emit_step ---
        with open(os.path.join(repo_root, "src", "jax", "ai_detector.py"), "r", encoding="utf-8") as fh:
            det_src = fh.read()
        zs_body = det_src.split("def zero_shot_lm_curvature_features_jax(")[1].split("def load_v5_tokenizer(")[0]
        self.assertIn("deliberate_cycles_jax", zs_body)
        self.assertIn("emit_step", zs_body)
        self.assertIn("jax.lax.scan", zs_body)
        self.assertIn("self._jit_lm_fn(self.params, self.buffers, ids_j, mask_j)", det_src)

        # --- TST-04: Agentic harness test passes end-to-end ---
        harness_test = os.path.join(repo_root, "tests", "test_agentic_harness.py")
        res = subprocess.run(
            [sys.executable, harness_test],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(res.returncode, 0, f"test_agentic_harness.py failed:\n{res.stdout}\n{res.stderr}")

    def test_54_sft_confidence_gated_thinking_wiring(self):
        """Verifies SFT calibrated confidence-gated thinking flags, config, checkpoint, and early-exit wiring."""
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

        from src.v5_config import ModelConfigV5
        pre_cfg = ModelConfigV5()
        self.assertFalse(pre_cfg.use_confidence_thinking)
        self.assertEqual(pre_cfg.min_thinking_cycles, 1)
        self.assertAlmostEqual(pre_cfg.thinking_confidence_loss_weight, 0.15)
        self.assertAlmostEqual(pre_cfg.thinking_target_avg_cycles, 2.5)

        for rel in (
            os.path.join("training", "train_v5_sft.py"),
            os.path.join("scripts", "run_sft_training.py"),
            os.path.join("scripts", "train_v5_micro_sft_jax.py"),
        ):
            with open(os.path.join(repo_root, rel), "r", encoding="utf-8") as fh:
                src = fh.read()
            self.assertIn("--confidence-thinking", src, f"Missing --confidence-thinking in {rel}")
            self.assertIn("--max-thinking-cycles", src, f"Missing --max-thinking-cycles in {rel}")
            self.assertIn("--thinking-halt-threshold", src, f"Missing --thinking-halt-threshold in {rel}")
            self.assertIn("confidence_thinking", src, f"Missing confidence_thinking wiring in {rel}")
            if "run_sft_training.py" not in rel:
                self.assertIn("use_confidence_thinking", src, f"Missing use_confidence_thinking wiring in {rel}")

        with open(os.path.join(repo_root, "src", "jax", "checkpoint.py"), "r", encoding="utf-8") as fh:
            ckpt_src = fh.read()
        for k in (
            "min_thinking_cycles",
            "max_thinking_cycles",
            "thinking_halt_threshold",
            "thinking_cost_weight",
            "use_confidence_thinking",
            "thinking_confidence_loss_weight",
            "thinking_confidence_target_ce",
            "thinking_target_avg_cycles",
        ):
            self.assertGreaterEqual(ckpt_src.count(f'"{k}"'), 2, f"{k} missing from checkpoint save/restore")

        with open(os.path.join(repo_root, "src", "jax", "eval_runtime.py"), "r", encoding="utf-8") as fh:
            eval_src = fh.read()
        self.assertIn('"use_adaptive_thinking": False', eval_src)
        self.assertIn('"use_confidence_thinking": False', eval_src)

        with open(os.path.join(repo_root, "src", "jax", "v5_model.py"), "r", encoding="utf-8") as fh:
            m_src = fh.read()
        self.assertIn("lax.while_loop", m_src)
        self.assertIn("def _compute_calibrated_thinking_confidence_loss(", m_src)
        self.assertIn("return_halt_logits", m_src)


    def test_55_shared_donated_buffer_oom_guard(self):
        """Verifies shared assert_live_donated_buffers guard across SPMD and single-device loops."""
        from types import SimpleNamespace
        from src.jax.oom_recovery import assert_live_donated_buffers

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        trn_path = os.path.join(repo_root, "training", "train_v5_tpu_jax.py")
        with open(trn_path, "r", encoding="utf-8") as fh:
            trn_src = fh.read()

        self.assertIn('loop_label="SPMD"', trn_src)
        self.assertIn('loop_label="Single-device"', trn_src)
        self.assertIn("from src.jax.oom_recovery import (", trn_src)

        def _fake_leaves(tree_obj):
            if isinstance(tree_obj, (tuple, list)):
                out = []
                for item in tree_obj:
                    out.extend(_fake_leaves(item))
                return out
            if isinstance(tree_obj, dict):
                out = []
                for item in tree_obj.values():
                    out.extend(_fake_leaves(item))
                return out
            return [] if tree_obj is None else [tree_obj]

        fake_jax = SimpleNamespace(tree_util=SimpleNamespace(tree_leaves=_fake_leaves))
        guard_fn = lambda p, o, e, n, loop_label="SPMD": assert_live_donated_buffers(
            p, o, e, n, loop_label=loop_label, jax_module=fake_jax
        )

        orig_oom = MemoryError("RESOURCE_EXHAUSTED: out of memory")
        live_callable = SimpleNamespace(is_deleted=lambda: False)
        live_bool = SimpleNamespace(is_deleted=False)
        guard_fn({"w": live_callable}, {"m": live_bool, "none": None}, orig_oom, 125_000_000, loop_label="SPMD")

        deleted_callable = SimpleNamespace(is_deleted=lambda: True)
        with self.assertRaises(RuntimeError) as ctx_spmd:
            guard_fn({"w": deleted_callable}, {"m": live_callable}, orig_oom, 125_000_000, loop_label="SPMD")
        self.assertIs(ctx_spmd.exception.__cause__, orig_oom)
        self.assertIn("SPMD OOM occurred after donated input buffers were deleted", str(ctx_spmd.exception))
        self.assertIn("125,000,000", str(ctx_spmd.exception))

        deleted_bool = SimpleNamespace(is_deleted=True)
        with self.assertRaises(RuntimeError) as ctx_single:
            guard_fn({"w": live_callable}, {"m": deleted_bool}, orig_oom, 324_100_000, loop_label="Single-device")
        self.assertIs(ctx_single.exception.__cause__, orig_oom)
        self.assertIn("Single-device OOM occurred after donated input buffers were deleted", str(ctx_single.exception))


    def test_57_long_context_1m_expansion_buckets_and_checkpoint_overrides(self):
        """Verifies 2048 hard caps are removed, buckets extend to 1M tokens, and checkpoint overrides expand SFT horizons."""
        import argparse
        import ast
        import re
        import sys
        from typing import Any
        from src.v5_config import (
            MAX_AUTO_LEARNED_POS_STEPS,
            MAX_CONTEXT_LENGTH,
            resolve_long_context_rope_theta,
        )
        from src.kv_bank_store import DEFAULT_MEMORY_BUCKETS
        from src.jax.checkpoint import infer_v5_config_from_checkpoint

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

        def _load_funcs(rel_path, fn_names):
            full_path = os.path.join(repo_root, rel_path)
            with open(full_path, "r", encoding="utf-8") as fh:
                src_text = fh.read()
            tree = ast.parse(src_text, filename=full_path)
            ns = {
                "argparse": argparse,
                "os": os,
                "sys": sys,
                "Any": Any,
                "get_sync_token": lambda: "",
            }
            selected = [
                node for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name in fn_names
            ]
            mod = ast.Module(body=selected, type_ignores=[])
            exec(compile(mod, full_path, "exec"), ns)
            return ns

        tpu_ns = _load_funcs(os.path.join("training", "train_v5_tpu_jax.py"), {"parse_args", "_normalize_context_horizon_args"})
        parse_tpu_args = tpu_ns["parse_args"]
        sft_ns = _load_funcs(os.path.join("training", "train_v5_sft.py"), {"parse_sft_args"})
        parse_sft_args = sft_ns["parse_sft_args"]

        class _ShapeStub:
            def __init__(self, shape):
                self.shape = shape

        self.assertEqual(MAX_CONTEXT_LENGTH, 1_048_576)
        self.assertEqual(MAX_AUTO_LEARNED_POS_STEPS, 8192)
        self.assertEqual(resolve_long_context_rope_theta(2048), 500000.0)
        self.assertEqual(resolve_long_context_rope_theta(32768), 500000.0)
        self.assertGreater(resolve_long_context_rope_theta(65536), 500000.0)
        self.assertGreater(resolve_long_context_rope_theta(1_048_576), 15_000_000.0)
        self.assertIn(4096, DEFAULT_MEMORY_BUCKETS)

        # Verify v5_model.py KV_CACHE_BUCKETS reaches 1M and MEMORY_KV_BUCKETS reaches 4096 (without requiring jax)
        with open(os.path.join(repo_root, "src", "jax", "v5_model.py"), "r", encoding="utf-8") as fh:
            v5_src = fh.read()
        self.assertIn("4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576", v5_src)
        self.assertIn("MEMORY_KV_BUCKETS: Tuple[int, ...] = (0, 64, 128, 192, 256, 512, 1024, 2048, 4096)", v5_src)

        # Verify no hard 2048 clamping remains in trainer or autonomous launcher
        for rel in (
            os.path.join("training", "train_v5_tpu_jax.py"),
            os.path.join("scripts", "run_autonomous_training.py"),
        ):
            with open(os.path.join(repo_root, rel), "r", encoding="utf-8") as fh:
                src = fh.read()
            self.assertIsNone(
                re.search(r"\bmin\(\s*(?:2048\s*,|[^,\n]+,\s*2048\s*\))", src),
                f"Hard 2048 cap still present in {rel}",
            )

        # Default parse_args preserves 2048 defaults
        d_args = parse_tpu_args([])
        self.assertEqual(d_args.seq_len, 2048)
        self.assertEqual(d_args.total_window, 2048)
        self.assertEqual(d_args.max_phase_steps, 2048)
        self.assertEqual(d_args.sensory_position_steps, 2048)
        self.assertEqual(d_args.max_seq_len, 2048)

        # Explicit 4096 SFT/pretrain expansion is honored without clamping
        a_4k = parse_tpu_args(["--seq-len", "4096"])
        self.assertEqual(a_4k.seq_len, 4096)
        self.assertEqual(a_4k.total_window, 4096)
        self.assertEqual(a_4k.max_phase_steps, 4096)
        self.assertEqual(a_4k.sensory_position_steps, 4096)
        self.assertEqual(a_4k.max_seq_len, 4096)

        # 1M-token agentic horizon unlocks max_seq_len=1_048_576 while auto-bounding learned tables to 8192
        a_1m = parse_tpu_args(["--seq-len", "16384", "--max-seq-len", "1048576"])
        self.assertEqual(a_1m.seq_len, 16384)
        self.assertEqual(a_1m.total_window, 16384)
        self.assertEqual(a_1m.max_seq_len, 1_048_576)
        self.assertEqual(a_1m.max_phase_steps, 8192)
        self.assertEqual(a_1m.sensory_position_steps, 8192)

        # Explicit learned-table override above 8192 is still respected
        a_exp = parse_tpu_args(["--seq-len", "16384", "--sensory-position-steps", "16384", "--max-phase-steps", "16384"])
        self.assertEqual(a_exp.sensory_position_steps, 16384)
        self.assertEqual(a_exp.max_phase_steps, 16384)

        # Checkpoint inference preserves saved 2048 shapes by default, and honors explicit overrides for SFT/1M
        fake_ckpt = {
            "preset": "v5_micro",
            "model_state": {
                "sensory.embedding.weight": _ShapeStub((32000, 384)),
                "sensory.pos_embed.weight": _ShapeStub((2048, 384)),
                "motor.phase_embed.weight": _ShapeStub((2048, 384)),
            },
        }
        cfg_default = infer_v5_config_from_checkpoint(fake_ckpt, default_preset="v5_micro")
        self.assertEqual(cfg_default.sensory_position_steps, 2048)
        self.assertEqual(cfg_default.max_phase_steps, 2048)
        self.assertEqual(cfg_default.rope_theta, 500000.0)

        cfg_sft_4k = infer_v5_config_from_checkpoint(
            fake_ckpt,
            default_preset="v5_micro",
            max_seq_len=4096,
            sensory_position_steps=4096,
            max_phase_steps=4096,
        )
        self.assertEqual(cfg_sft_4k.max_seq_len, 4096)
        self.assertEqual(cfg_sft_4k.sensory_position_steps, 4096)
        self.assertEqual(cfg_sft_4k.max_phase_steps, 4096)
        self.assertEqual(cfg_sft_4k.rope_theta, 500000.0)

        cfg_agent_1m = infer_v5_config_from_checkpoint(
            fake_ckpt,
            default_preset="v5_micro",
            max_seq_len=1_048_576,
            sensory_position_steps=4096,
            max_phase_steps=4096,
        )
        self.assertEqual(cfg_agent_1m.max_seq_len, 1_048_576)
        self.assertEqual(cfg_agent_1m.sensory_position_steps, 4096)
        self.assertEqual(cfg_agent_1m.max_phase_steps, 4096)
        self.assertGreater(cfg_agent_1m.rope_theta, 15_000_000.0)

        # SFT parser exposes long-context flags
        sft_args = parse_sft_args([
            "--prompt-len", "2048",
            "--seq-len", "2048",
            "--max-seq-len", "1048576",
            "--sensory-position-steps", "4096",
            "--max-phase-steps", "4096",
        ])
        self.assertEqual(sft_args.max_seq_len, 1_048_576)
        self.assertEqual(sft_args.sensory_position_steps, 4096)
        self.assertEqual(sft_args.max_phase_steps, 4096)


    def test_58_autotuner_hbm_guard_and_engram_resumption_token_budget(self):
        """Verifies AutoTuner-verified Batch 64 is not downgraded by the 65k cap, and reset_step_counter is cleared on active resumption."""
        import ast
        from typing import Any, Dict, Optional, Tuple

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        tpu_path = os.path.join(repo_root, "training", "train_v5_tpu_jax.py")
        with open(tpu_path, "r", encoding="utf-8") as fh:
            tpu_src = fh.read()

        tree = ast.parse(tpu_src, filename=tpu_path)
        ns = {"Any": Any, "Dict": Dict, "Optional": Optional, "Tuple": Tuple}
        selected = [
            node for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name in ("cap_micro_batch_for_seq", "resolve_resumed_cumulative_tokens")
        ]
        exec(compile(ast.Module(body=selected, type_ignores=[]), tpu_path, "exec"), ns)
        cap_micro = ns["cap_micro_batch_for_seq"]
        resolve_tok = ns["resolve_resumed_cumulative_tokens"]

        # 1. AutoTuner-verified Batch 64 @ seq=2048 with remat=True is preserved (not downgraded to 32)
        self.assertEqual(
            cap_micro(64, 2048, autotuner_verified_batch=64, autotuner_verified_seq=2048, remat_matches_verified=True),
            64,
        )
        # 2. Un-tuned or remat-downgraded or expanded-window runs still get HBM safety capping
        self.assertEqual(cap_micro(64, 2048), 32)
        self.assertEqual(
            cap_micro(64, 2048, autotuner_verified_batch=64, autotuner_verified_seq=2048, remat_matches_verified=False),
            32,
        )
        # Unverified seq>=4096 runs cap micro-batch at 16384 positions (4 * 4096) (21fe76a)
        self.assertEqual(
            cap_micro(64, 4096, autotuner_verified_batch=64, autotuner_verified_seq=2048, remat_matches_verified=True),
            4,
        )
        self.assertEqual(
            cap_micro(128, 2048, autotuner_verified_batch=64, autotuner_verified_seq=2048, remat_matches_verified=True),
            32,
        )

        # 3. Resumption safeguard clears args.reset_step_counter on any existing_preset_step > 0
        self.assertIn("if existing_preset_step > 0:", tpu_src)
        self.assertIn("args.reset_step_counter = False", tpu_src)
        self.assertIn("if start_step >= engram_freeze_steps:", tpu_src)

        # 4. Prior reset-bug under-counted checkpoint (e.g. Step 14,500 with only 0.721B recorded) self-heals to 1.901B
        tok, src = resolve_tok(
            ckpt_cum_tokens=721_248_000,
            start_step=14_500,
            tokens_per_step_index=131_136,
            remote_tracker=None,
            tokens_per_opt_step=131_136,
            ckpt_loss_tokens=721_000_000,
            ckpt_prompt_tokens=248_000,
            min_expected_tokens_per_step=64 * 2049,
        )
        self.assertEqual(src, "recovered_under_count")
        self.assertEqual(tok, 14_500 * 64 * 2049)

        # 5. Authentic Kaggle Local-SGD checkpoint (2.11B @ Step 125,178, effective_batch_size=8) stays untouched
        kaggle_tok = 2_113_387_776
        tok_k, src_k = resolve_tok(
            ckpt_cum_tokens=kaggle_tok,
            start_step=125_178,
            tokens_per_step_index=131_136,
            remote_tracker={"cumulative_tokens": 16_415_342_208, "step": 125_178},
            tokens_per_opt_step=131_136,
            min_expected_tokens_per_step=8 * 2049,
        )
        self.assertEqual(tok_k, kaggle_tok)
        self.assertEqual(src_k, "checkpoint_guarded")


    def test_59_depth_preservation_anti_shortcut_collapse_guardrails(self):
        """Verifies shortcut dropout, inward-cascade floor, shell-gain floor, and shell-balance reg guardrails."""
        import ast
        from src.v5_config import ModelConfigV5

        # 1. Config defaults match safe mid-run resume & from-scratch depth-preservation targets
        cfg = ModelConfigV5()
        self.assertAlmostEqual(cfg.sync_inward_alpha_min, -0.5, places=6)
        self.assertAlmostEqual(cfg.shortcut_dropout_rate, 0.25, places=6)
        self.assertAlmostEqual(cfg.shortcut_mix_max, 0.20, places=6)
        self.assertAlmostEqual(cfg.shell_gain_min, 0.20, places=6)
        self.assertAlmostEqual(cfg.shell_balance_loss_weight, 0.01, places=6)

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(repo_root, "src", "jax", "v5_model.py"), "r", encoding="utf-8") as fh:
            model_src = fh.read()
        with open(os.path.join(repo_root, "src", "jax", "spheroid_optimizer.py"), "r", encoding="utf-8") as fh:
            opt_src = fh.read()
        with open(os.path.join(repo_root, "training", "train_v5_tpu_jax.py"), "r", encoding="utf-8") as fh:
            tpu_src = fh.read()

        # 2. v5_model.py wires all 5 helpers into both deliberate_step and shell-outer Pure-TF, and keeps raw CE pure
        self.assertIn('"core.shell_gains": jnp.ones(K, dtype=jnp.float32) * 0.25,', model_src)
        for helper_name in (
            "def _effective_sync_inward_alphas(",
            "def _effective_shell_gains(",
            "def _effective_shortcut_mix_scale(",
            "def _apply_shortcut_tract_dropout(",
            "def _compute_shell_balance_loss(",
        ):
            self.assertIn(helper_name, model_src)
        self.assertIn("alphas_so = _effective_sync_inward_alphas(params, config, target_dtype)", model_src)
        self.assertIn("s_mix_so = _effective_shortcut_mix_scale(params, config, target_dtype)", model_src)
        self.assertIn("gains_so = _effective_shell_gains(params, config, target_dtype)", model_src)
        self.assertIn("shortcut_dropout_key: Optional[jax.Array] = None", model_src)
        bal_idx = model_src.index("opt_loss = opt_loss + _compute_shell_balance_loss(params, config)")
        sg_idx = model_src.index("base_loss = opt_loss + lax.stop_gradient(raw_ce - opt_loss)")
        self.assertLess(bal_idx, sg_idx)

        # 3. spheroid_optimizer.py clips sync_inward_alpha, shortcut_mix_scale, shell_scale >= 0.15, shell_gains >= gain_min
        self.assertIn('"sync_inward_alpha"', opt_src)
        self.assertIn('elif "sync_inward_alpha" in k:', opt_src)
        self.assertIn("p_updated = jnp.clip(p_updated, _alpha_min, 6.0)", opt_src)
        self.assertIn("p_updated = jnp.clip(p_updated, 0.15, 5.0)", opt_src)
        self.assertIn("p_updated = jnp.clip(p_updated, _gain_min, 2.0)", opt_src)
        self.assertIn("p_updated = jnp.clip(p_updated, 0.01, max(0.02, _s_mix_max))", opt_src)
        self.assertIn("shortcut_dropout_key=eff_drop_key", opt_src)

        # 4. train_v5_tpu_jax.py exposes CLI flags, forwards into cfg_kwargs, and disables dropout/reg on held-out eval
        tree = ast.parse(tpu_src)
        parse_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "parse_args")
        parse_src = ast.get_source_segment(tpu_src, parse_fn) or ""
        for flag in (
            "--shortcut-dropout-rate",
            "--sync-inward-alpha-min",
            "--shortcut-mix-max",
            "--shell-gain-min",
            "--shell-balance-loss-weight",
        ):
            self.assertIn(flag, parse_src)
        self.assertIn("shortcut_dropout_rate=0.0, shell_balance_loss_weight=0.0", tpu_src)


    def test_60_dynamic_mot_and_low_rank_factorized_tracts(self):
        """Verifies drop-in dynamic MoT on micro/small and low-rank factorized dynamic MoT on compact/base/large."""
        import ast
        from src.v5_config import ModelConfigV5, PRESETS_V5, infer_v5_config_from_state_dict
        from autotune.memory import estimate_v5_param_count
        from src.jax import sharding as sharding_mod

        class _FakeTensor:
            def __init__(self, shape):
                self.shape = shape

        # 1. Presets: frozen micro/small stay full-rank drop-in dynamic MoT; compact/base/large get low-rank D/8 tracts
        small = ModelConfigV5(**PRESETS_V5["v5_small"])
        micro = ModelConfigV5(**PRESETS_V5["v5_micro"])
        compact = ModelConfigV5(**PRESETS_V5["v5_compact"])
        base = ModelConfigV5(**PRESETS_V5["v5_base"])
        large = ModelConfigV5(**PRESETS_V5["v5_large"])

        self.assertTrue(small.use_dynamic_mot)
        self.assertEqual(small.shortcut_rank, 0)
        self.assertTrue(micro.use_dynamic_mot)
        self.assertEqual(micro.shortcut_rank, 0)

        self.assertTrue(compact.use_dynamic_mot)
        self.assertEqual((compact.shortcut_rank, compact.mot_token_top_k), (256, 8))
        self.assertTrue(base.use_dynamic_mot)
        self.assertEqual((base.shortcut_rank, base.mot_token_top_k), (384, 12))
        self.assertTrue(large.use_dynamic_mot)
        self.assertEqual((large.shortcut_rank, large.mot_token_top_k), (512, 16))

        # 2. Low-rank factorization significantly reduces shortcut parameter bloat on compact/base/large
        compact_lr_params = estimate_v5_param_count(compact)
        compact_full_params = estimate_v5_param_count(ModelConfigV5(**{**PRESETS_V5["v5_compact"], "shortcut_rank": 0}))
        self.assertLess(compact_lr_params, compact_full_params - 150_000_000)
        self.assertGreater(compact_lr_params, 950_000_000)

        # 3. State-dict config inference distinguishes low-rank vs full-rank checkpoints cleanly
        inf_lr = infer_v5_config_from_state_dict(
            {
                "core.shortcut_down": _FakeTensor((64, 2048, 256)),
                "core.shortcut_up": _FakeTensor((64, 256, 2048)),
                "core.shortcut_router.weight": _FakeTensor((64, 2048)),
                "core.shortcut_gate": _FakeTensor((64,)),
            },
            base_config=ModelConfigV5(),
        )
        self.assertEqual((inf_lr.num_shortcut_tracts, inf_lr.shortcut_rank), (64, 256))
        self.assertTrue(inf_lr.use_dynamic_mot)
        inf_full = infer_v5_config_from_state_dict(
            {"core.shortcut_weight": _FakeTensor((48, 1024, 1024)), "core.shortcut_gate": _FakeTensor((48,))},
            base_config=ModelConfigV5(**PRESETS_V5["v5_compact"]),
        )
        self.assertEqual((inf_full.num_shortcut_tracts, inf_full.shortcut_rank), (48, 0))

        # 4. Sharding keeps tract axis 0 unsharded for shortcut_down/up and replicates tiny shortcut_router.weight
        self.assertEqual(
            sharding_mod.get_param_partition_tuple("core.shortcut_down", (64, 2048, 256), 8, 1),
            (None, "fsdp", None),
        )
        self.assertEqual(
            sharding_mod.get_param_partition_tuple("core.shortcut_down", (160, 4096, 512), 4, 2),
            (None, "fsdp", "mp"),
        )
        self.assertEqual(
            sharding_mod.get_param_partition_tuple("core.shortcut_up", (160, 4096, 512), 4, 2),
            (None, "mp", "fsdp"),
        )
        self.assertEqual(
            sharding_mod.get_param_partition_tuple("core.shortcut_router.weight", (160, 4096), 4, 2),
            (None, None),
        )

        # 5. Model, optimizer, checkpoint, and trainer wiring verification
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(repo_root, "src", "jax", "v5_model.py"), "r", encoding="utf-8") as fh:
            model_src = fh.read()
        with open(os.path.join(repo_root, "src", "jax", "spheroid_optimizer.py"), "r", encoding="utf-8") as fh:
            opt_src = fh.read()
        with open(os.path.join(repo_root, "training", "train_v5_tpu_jax.py"), "r", encoding="utf-8") as fh:
            tpu_src = fh.read()

        for sym in (
            "def _resolve_mot_top_k(",
            "def _compute_mot_balance_loss(",
            "def _contract_shortcut_tracts(",
            'params["core.shortcut_router.weight"] = jnp.zeros((T, s_dim), dtype=jnp.float32)',
            'params["core.shortcut_down"]',
            'params["core.shortcut_up"]',
            "opt_loss = opt_loss + _compute_shell_balance_loss(params, config) + mot_balance_loss",
        ):
            self.assertIn(sym, model_src)
        self.assertIn('"core.shortcut_down", "core.shortcut_up"', opt_src)
        self.assertIn('"core.shortcut_router.weight"', opt_src)

        tree = ast.parse(tpu_src)
        parse_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "parse_args")
        parse_src = ast.get_source_segment(tpu_src, parse_fn) or ""
        for flag in ("--use-dynamic-mot", "--mot-token-top-k", "--mot-block-top-k", "--mot-balance-loss-weight", "--shortcut-rank"):
            self.assertIn(flag, parse_src)
        self.assertIn("mot_balance_loss_weight=0.0", tpu_src)


    def test_61_shortcut_tract_caps(self):
        """Verifies 3-layer shortcut tract capping: mix ceiling 0.20, gate clamp [-2.5, +2.0], and per-token flux cap 4.0."""
        import ast
        from src.v5_config import ModelConfigV5, PRESETS_V5

        for preset_name in ("v5_micro", "v5_small", "v5_compact", "v5_base", "v5_large"):
            cfg = ModelConfigV5(**PRESETS_V5[preset_name])
            self.assertAlmostEqual(cfg.shortcut_mix_max, 0.20, places=6)
            self.assertAlmostEqual(cfg.shortcut_gate_min, -2.5, places=6)
            self.assertAlmostEqual(cfg.shortcut_gate_max, 2.0, places=6)
            self.assertAlmostEqual(cfg.shortcut_flux_cap, 4.0, places=6)
            # Maximum combined per-token shortcut amplitude bounded by s_mix_max * flux_cap <= 0.80
            self.assertLessEqual(cfg.shortcut_mix_max * cfg.shortcut_flux_cap, 0.80 + 1e-6)

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(repo_root, "src", "jax", "v5_model.py"), "r", encoding="utf-8") as fh:
            model_src = fh.read()
        with open(os.path.join(repo_root, "src", "jax", "spheroid_optimizer.py"), "r", encoding="utf-8") as fh:
            opt_src = fh.read()
        with open(os.path.join(repo_root, "src", "jax", "checkpoint.py"), "r", encoding="utf-8") as fh:
            ckpt_src = fh.read()
        with open(os.path.join(repo_root, "training", "train_v5_tpu_jax.py"), "r", encoding="utf-8") as fh:
            tpu_src = fh.read()

        for sym in (
            "def _effective_shortcut_gate(",
            "def _cap_shortcut_conductances(",
            "def _route_dynamic_mot_simplex(",
            "tok_gates, _, _, m_blk = _route_dynamic_mot_simplex(",
            "tok_gates_so, tok_mask_so, soft_logits_bmt, m_blk_so = _route_dynamic_mot_simplex(",
            "tr_cond_so = _cap_shortcut_conductances(",
        ):
            self.assertIn(sym, model_src)

        self.assertIn('elif "shortcut_gate" in k:', opt_src)
        self.assertIn('getattr(config, "shortcut_mix_max", 0.20)', opt_src)
        self.assertIn('"shortcut_flux_cap"', ckpt_src)

        tree = ast.parse(tpu_src)
        parse_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "parse_args")
        parse_src = ast.get_source_segment(tpu_src, parse_fn) or ""
        for flag in ("--shortcut-mix-max", "--shortcut-gate-min", "--shortcut-gate-max", "--shortcut-flux-cap"):
            self.assertIn(flag, parse_src)


    def test_62_elegant_architecture_audit_fixes(self):
        """Verifies the 5 principled architectural fixes: no zombie shortcut_weight, 1e-4 polar slice floor, Softmax Simplex MoT, convex inward cascade & RMS-balanced shell readout."""
        import ast
        from src.v5_config import ModelConfigV5, PRESETS_V5

        # 1. Presets: frozen micro/small keep bit-exact resume defaults; compact/base/large enable convex inward + RMS-balanced shell readout
        for frozen_name in ("v5_micro", "v5_small"):
            cfg = ModelConfigV5(**PRESETS_V5[frozen_name])
            self.assertAlmostEqual(cfg.shortcut_logit_softcap, 4.0, places=6)
            self.assertFalse(cfg.use_convex_inward_cascade)
            self.assertFalse(cfg.use_balanced_shell_readout)

        for scaled_name in ("v5_compact", "v5_base", "v5_large"):
            cfg = ModelConfigV5(**PRESETS_V5[scaled_name])
            self.assertAlmostEqual(cfg.shortcut_logit_softcap, 4.0, places=6)
            self.assertTrue(cfg.use_convex_inward_cascade)
            self.assertTrue(cfg.use_balanced_shell_readout)

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(repo_root, "src", "jax", "v5_model.py"), "r", encoding="utf-8") as fh:
            model_src = fh.read()
        with open(os.path.join(repo_root, "src", "jax", "spheroid_optimizer.py"), "r", encoding="utf-8") as fh:
            opt_src = fh.read()
        with open(os.path.join(repo_root, "src", "jax", "checkpoint.py"), "r", encoding="utf-8") as fh:
            ckpt_src = fh.read()
        with open(os.path.join(repo_root, "training", "train_v5_tpu_jax.py"), "r", encoding="utf-8") as fh:
            tpu_src = fh.read()

        # 2. Zero zombie core.shortcut_weight allocation in init_params_v5 dict literal (only conditional under shortcut_rank == 0)
        tree_m = ast.parse(model_src)
        init_fn = next(n for n in tree_m.body if isinstance(n, ast.FunctionDef) and n.name == "init_params_v5")
        init_src = ast.get_source_segment(model_src, init_fn) or ""
        self.assertEqual(init_src.count('"core.shortcut_weight"'), 1)

        # 3. Softmax Simplex Dynamic MoT + smooth tanh logit soft-cap + smooth tanh mix scale + convex cascade + balanced shell pool
        for sym in (
            "def _unit_rms_norm(",
            "def _softcap_shortcut_logits(",
            "def _route_dynamic_mot_simplex(",
            "def _project_shell_pool(",
            "mix_max * jnp.tanh(raw_s / mix_max)",
            "s_k = ((1.0 - a_k) * s_k_in + msg_k) if use_convex_inward else (s_k_in + msg_k)",
            "s_k = ((1.0 - a_k) * s_k_in + msg_k) if use_convex_inward_so else (s_k_in + msg_k)",
        ):
            self.assertIn(sym, model_src)

        # 4. Polar Newton-Schulz no longer starves quiet middle shells with 0.05 slice threshold
        self.assertNotIn("0.05 * max_slice_norm", opt_src)
        self.assertEqual(opt_src.count("1e-4 * max_slice_norm"), 2)
        self.assertIn("p_updated = jnp.clip(p_updated, -8.0, 8.0)", opt_src)

        # 5. Checkpoint persistence & CLI wiring
        for field in ('"shortcut_logit_softcap"', '"use_convex_inward_cascade"', '"use_balanced_shell_readout"'):
            self.assertIn(field, ckpt_src)
        tree_t = ast.parse(tpu_src)
        parse_fn = next(n for n in tree_t.body if isinstance(n, ast.FunctionDef) and n.name == "parse_args")
        parse_src = ast.get_source_segment(tpu_src, parse_fn) or ""
        for flag in ("--shortcut-logit-softcap", "--use-convex-inward-cascade", "--use-balanced-shell-readout"):
            self.assertIn(flag, parse_src)


    def test_63_bounded_span_dilated_shortcut_topology(self):
        """Verifies Option A bounded-span dilated cortical skips: zero duplicates, strict span bound, balanced shell degree."""
        import ast
        from typing import Dict, List, Tuple
        from src.v5_config import ModelConfigV5, PRESETS_V5

        # 1. Presets: frozen micro/small stay at 0 (bit-exact legacy wiring); compact/base/large enforce bounded-span skips
        self.assertEqual(ModelConfigV5(**PRESETS_V5["v5_micro"]).shortcut_max_span, 0)
        self.assertEqual(ModelConfigV5(**PRESETS_V5["v5_small"]).shortcut_max_span, 0)
        self.assertEqual(ModelConfigV5(**PRESETS_V5["v5_compact"]).shortcut_max_span, 4)
        self.assertEqual(ModelConfigV5(**PRESETS_V5["v5_base"]).shortcut_max_span, 5)
        self.assertEqual(ModelConfigV5(**PRESETS_V5["v5_large"]).shortcut_max_span, 5)

        # 2. Execute _build_bounded_span_tract_pairs directly (JAX-independent pure-Python proof)
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(repo_root, "src", "jax", "v5_model.py"), "r", encoding="utf-8") as fh:
            model_src = fh.read()
        tree_m = ast.parse(model_src)
        helper_fn = next(
            n for n in tree_m.body if isinstance(n, ast.FunctionDef) and n.name == "_build_bounded_span_tract_pairs"
        )
        ns = {"Dict": Dict, "List": List, "Tuple": Tuple}
        exec(compile(ast.Module(body=[helper_fn], type_ignores=[]), "<bounded_span>", "exec"), ns)
        build_pairs = ns["_build_bounded_span_tract_pairs"]

        for preset_name in ("v5_compact", "v5_base", "v5_large"):
            cfg = ModelConfigV5(**PRESETS_V5[preset_name])
            srcs, dsts = build_pairs(
                cfg.num_shells,
                cfg.num_shortcut_tracts,
                bidirectional=cfg.use_bidirectional_tracts,
                max_span=cfg.shortcut_max_span,
            )
            pairs = list(zip(srcs, dsts))
            self.assertEqual(len(pairs), cfg.num_shortcut_tracts)
            # Zero duplicate (src, dst) expressways (unlike legacy duplicate 14->1)
            self.assertEqual(len(set(pairs)), cfg.num_shortcut_tracts)
            # Asymmetric corticofugal invariant:
            # - Every inward tract (s > d) strictly satisfies 2 <= s - d <= shortcut_max_span (zero 14->1 bypasses)
            # - Outward tracts (s < d) preserve multi-scale cross-cycle feedback (including long inner->mid/outer > max_span)
            inward_pairs = [(s, d) for s, d in pairs if s > d]
            outward_pairs = [(s, d) for s, d in pairs if s < d]
            self.assertGreater(len(inward_pairs), 0)
            self.assertGreater(len(outward_pairs), 0)
            for s, d in inward_pairs:
                self.assertGreaterEqual(s - d, 2)
                self.assertLessEqual(s - d, cfg.shortcut_max_span)
            long_outward = [(s, d) for s, d in outward_pairs if (d - s) > cfg.shortcut_max_span]
            for s, d in outward_pairs:
                self.assertGreaterEqual(d - s, 2)
            self.assertGreaterEqual(len(long_outward), len(outward_pairs) // 3)
            # Balanced per-shell incoming degree: every shell >= 3 and interior middle shells balanced within ±1
            in_deg = [0] * cfg.num_shells
            for _, d in pairs:
                in_deg[d] += 1
            self.assertGreaterEqual(min(in_deg), 3)
            mid_in = in_deg[4 : cfg.num_shells - 4]
            self.assertLessEqual(max(mid_in) - min(mid_in), 1)
            self.assertGreaterEqual(min(mid_in), in_deg[0])

        # 3. Verify init_params_v5, ai_detector, checkpoint save/restore & CLI wiring
        self.assertIn("generate_small_world_indices(K, T, bidirectional=use_bi, max_span=max_span, outward_only=out_only)", model_src)
        with open(os.path.join(repo_root, "src", "jax", "ai_detector.py"), "r", encoding="utf-8") as fh:
            det_src = fh.read()
        with open(os.path.join(repo_root, "src", "jax", "checkpoint.py"), "r", encoding="utf-8") as fh:
            ckpt_src = fh.read()
        with open(os.path.join(repo_root, "training", "train_v5_tpu_jax.py"), "r", encoding="utf-8") as fh:
            tpu_src = fh.read()
        self.assertIn('max_span=int(getattr(config, "shortcut_max_span", 0) or 0)', det_src)
        self.assertGreaterEqual(ckpt_src.count('"shortcut_max_span"'), 2)
        self.assertIn("--shortcut-max-span", tpu_src)


    def test_64_conditional_axonal_activation_fast_exit_reflex(self):
        """Verifies conditional axonal activation & easy-token 1-shell fast-exit reflex across config, model, sharding, optimizer, checkpoints, and CLI."""
        import math
        from src.v5_config import ModelConfigV5, PRESETS_V5, infer_v5_config_from_state_dict

        class _Shape:
            def __init__(self, shape):
                self.shape = shape

        # 1. Preset matrix: frozen micro/small stay False (bit-exact checkpoint compatibility); compact/base/large enable True
        self.assertFalse(ModelConfigV5(**PRESETS_V5["v5_micro"]).use_shortcut_fast_exit)
        self.assertFalse(ModelConfigV5(**PRESETS_V5["v5_small"]).use_shortcut_fast_exit)
        for name in ("v5_compact", "v5_base", "v5_large"):
            cfg = ModelConfigV5(**PRESETS_V5[name])
            self.assertTrue(cfg.use_shortcut_fast_exit, f"{name} must enable use_shortcut_fast_exit")
            self.assertAlmostEqual(cfg.shortcut_fast_exit_threshold, 0.75)
            self.assertAlmostEqual(cfg.shortcut_fast_exit_ce_pivot, 1.5)
            self.assertAlmostEqual(cfg.shortcut_fast_exit_loss_weight, 0.05)
            self.assertAlmostEqual(cfg.shortcut_fast_exit_max_rate, 0.50)

        # 2. State-dict auto-detection recognizes fast-exit reflex probe without touching legacy state dicts
        legacy_sd = {
            "sensory.embedding.weight": _Shape((32000, 1024)),
            "core.intra_norms.weight": _Shape((16, 1024)),
            "core.shortcut_gate": _Shape((48,)),
        }
        self.assertFalse(infer_v5_config_from_state_dict(legacy_sd).use_shortcut_fast_exit)
        fast_sd = dict(legacy_sd)
        fast_sd["core.shortcut_fast_gate.weight"] = _Shape((1024,))
        self.assertTrue(infer_v5_config_from_state_dict(fast_sd).use_shortcut_fast_exit)

        # 3. Verify self-calibrated token-difficulty ease target & conservative init math:
        # - Init bias -2.2 => sigmoid(-2.2) ≈ 0.10 (90% signal traverses deep middle shells at Step 0)
        p_init = 1.0 / (1.0 + math.exp(2.2))
        self.assertLess(p_init, 0.12)
        # - Early training (CE=6.0) => y_easy ≈ 0.002 (zero premature middle-shell starvation)
        y_early = 1.0 / (1.0 + math.exp(-(1.5 - 6.0) / 0.75))
        self.assertLess(y_early, 0.01)
        # - Mastered easy token (CE=0.2) => y_easy > 0.80 (unlocks 1-shell fast output)
        y_easy = 1.0 / (1.0 + math.exp(-(1.5 - 0.2) / 0.75))
        self.assertGreater(y_easy, 0.80)
        # - Hard token (CE=3.5) => y_easy < 0.10 (forces full deep cascade + full cortical axonal links)
        y_hard = 1.0 / (1.0 + math.exp(-(1.5 - 3.5) / 0.75))
        self.assertLess(y_hard, 0.10)

        # 4. Verify end-to-end wiring across v5_model, sharding, optimizer, checkpoint, and train_v5_tpu_jax
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(repo_root, "src", "jax", "v5_model.py"), "r", encoding="utf-8") as fh:
            model_src = fh.read()
        with open(os.path.join(repo_root, "src", "jax", "sharding.py"), "r", encoding="utf-8") as fh:
            shard_src = fh.read()
        with open(os.path.join(repo_root, "src", "jax", "spheroid_optimizer.py"), "r", encoding="utf-8") as fh:
            opt_src = fh.read()
        with open(os.path.join(repo_root, "src", "jax", "checkpoint.py"), "r", encoding="utf-8") as fh:
            ckpt_src = fh.read()
        with open(os.path.join(repo_root, "training", "train_v5_tpu_jax.py"), "r", encoding="utf-8") as fh:
            tpu_src = fh.read()

        self.assertIn("def _compute_fast_exit_gate(", model_src)
        self.assertIn("def _apply_fast_exit_axon(", model_src)
        self.assertIn("def _fast_exit_skip(_):", model_src)
        self.assertIn("allow_fast_exit_skip=True", model_src)
        self.assertIn("cond_scale=(1.0 - p_easy_eff)", model_src)
        self.assertIn("axon_cond_so = (1.0 - p_easy_b).astype(target_dtype)", model_src)
        self.assertIn("lax.stop_gradient(jax.nn.sigmoid((fast_ce_pivot - ce_c) / 0.75))", model_src)
        self.assertIn('if key == "core.shortcut_fast_down" and ndim == 2:', shard_src)
        self.assertIn('if key == "core.shortcut_fast_up" and ndim == 2:', shard_src)
        self.assertIn('"core.shortcut_fast_down", "core.shortcut_fast_up"', opt_src)
        self.assertIn('"core.shortcut_fast_gate.weight"', opt_src)
        self.assertIn('elif "shortcut_fast_gate.bias" in k:', opt_src)
        self.assertGreaterEqual(ckpt_src.count('"use_shortcut_fast_exit"'), 3)
        self.assertIn("--use-shortcut-fast-exit", tpu_src)
        self.assertIn("shortcut_fast_exit_loss_weight=0.0", tpu_src)


    def test_65_outward_only_corticofugal_axonal_tracts(self):
        """Verifies strictly outward-only 3-scale corticofugal axonal tracts across v5_small, v5_compact, v5_base, v5_large."""
        import ast
        from typing import Dict, List, Tuple
        from src.v5_config import ModelConfigV5, PRESETS_V5

        # 1. Presets: v5_micro stays False (frozen); v5_small/compact/base/large enable strictly outward-only tracts
        self.assertFalse(ModelConfigV5(**PRESETS_V5["v5_micro"]).use_outward_only_tracts)
        for name in ("v5_small", "tpu_v5e_1", "tpu_v6e_1", "v5_compact", "v5_base", "v5_large"):
            self.assertTrue(ModelConfigV5(**PRESETS_V5[name]).use_outward_only_tracts, f"{name} must enable outward-only tracts")

        # 2. Execute _build_outward_only_tract_pairs directly (pure-Python proof)
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(repo_root, "src", "jax", "v5_model.py"), "r", encoding="utf-8") as fh:
            model_src = fh.read()
        tree_m = ast.parse(model_src)
        helper_fn = next(
            n for n in tree_m.body if isinstance(n, ast.FunctionDef) and n.name == "_build_outward_only_tract_pairs"
        )
        ns = {"Dict": Dict, "List": List, "Tuple": Tuple}
        exec(compile(ast.Module(body=[helper_fn], type_ignores=[]), "<outward_only>", "exec"), ns)
        build_out = ns["_build_outward_only_tract_pairs"]

        for name in ("v5_small", "v5_compact", "v5_base", "v5_large"):
            cfg = ModelConfigV5(**PRESETS_V5[name])
            srcs, dsts = build_out(cfg.num_shells, cfg.num_shortcut_tracts)
            pairs = list(zip(srcs, dsts))
            self.assertEqual(len(pairs), cfg.num_shortcut_tracts)
            # Zero duplicate tracts
            self.assertEqual(len(set(pairs)), cfg.num_shortcut_tracts)
            # ZERO inward tracts (src > dst): middle-shell bypass is structurally impossible
            inward = [(s, d) for s, d in pairs if s >= d]
            self.assertEqual(len(inward), 0, f"{name} must have zero inward/self tracts")
            for s, d in pairs:
                self.assertGreaterEqual(d - s, 2)
            # Balanced 3-scale outward coverage: local, inner->mid, and deep inner->outer (> K//2)
            short_cut = max(3, cfg.num_shells // 4)
            mid_cut = max(short_cut + 1, cfg.num_shells // 2)
            n_short = sum(1 for s, d in pairs if (d - s) <= short_cut)
            n_mid = sum(1 for s, d in pairs if short_cut < (d - s) <= mid_cut)
            n_deep = sum(1 for s, d in pairs if (d - s) > mid_cut)
            self.assertLessEqual(max(n_short, n_mid, n_deep) - min(n_short, n_mid, n_deep), 1)
            # Shell 0 & 1 have 0 incoming tracts (pure cascade core); all middle & outer shells 4..K-1 >= 3
            in_deg = [0] * cfg.num_shells
            for _, d in pairs:
                in_deg[d] += 1
            self.assertEqual((in_deg[0], in_deg[1]), (0, 0))
            self.assertGreaterEqual(min(in_deg[4:]), 3)

        # 3. Verify legacy checkpoint safety, ai_detector, and CLI wiring
        with open(os.path.join(repo_root, "src", "jax", "checkpoint.py"), "r", encoding="utf-8") as fh:
            ckpt_src = fh.read()
        with open(os.path.join(repo_root, "src", "jax", "ai_detector.py"), "r", encoding="utf-8") as fh:
            det_src = fh.read()
        with open(os.path.join(repo_root, "training", "train_v5_tpu_jax.py"), "r", encoding="utf-8") as fh:
            tpu_src = fh.read()
        self.assertGreaterEqual(ckpt_src.count('"use_outward_only_tracts"'), 3)
        self.assertIn('base_kwargs["use_outward_only_tracts"] = False', ckpt_src)
        self.assertIn('outward_only=bool(getattr(config, "use_outward_only_tracts", False))', det_src)
        self.assertIn("--use-outward-only-tracts", tpu_src)


    def test_66_shell_gradient_bypass_diagnostic(self):
        """Verifies per-shell gradient bypass classifier (and live JAX gradient flow when JAX is available)."""
        from scripts.test_shell_gradients import classify_shell_gradients, run_shell_gradient_test

        # 1. Healthy 16-shell gradient profile -> PASS, zero bypassed/weak/dominant shells
        healthy = [1.0 + 0.05 * (i % 4) for i in range(16)]
        h_res = classify_shell_gradients(healthy)
        self.assertEqual(h_res["verdict"], "PASS")
        self.assertEqual(h_res["bypassed_shells"], [])
        self.assertEqual(h_res["weak_shells"], [])
        self.assertEqual(h_res["dominant_shells"], [])
        self.assertGreater(h_res["mid_to_edge_ratio"], 0.8)
        self.assertLess(h_res["max_min_ratio"], 1.5)

        # 2. Classic middle-shell bypass (including >50% mass collapse: 10 of 16 shells starved) -> FAIL + exact IDs
        bypassed_mid = [1.0] * 3 + [0.005] * 10 + [1.0] * 3
        b_res = classify_shell_gradients(bypassed_mid)
        self.assertEqual(b_res["verdict"], "FAIL")
        self.assertEqual(b_res["bypassed_shells"], list(range(3, 13)))
        self.assertLess(b_res["mid_to_edge_ratio"], 0.02)

        # 3. Single weak shell + single dominant shortcut shell -> WARN
        skewed = [1.0] * 16
        skewed[7] = 0.08
        skewed[15] = 9.0
        w_res = classify_shell_gradients(skewed)
        self.assertEqual(w_res["verdict"], "WARN")
        self.assertEqual(w_res["weak_shells"], [7])
        self.assertEqual(w_res["dominant_shells"], [15])

        # 4. Dead zero shell and NaN shell -> FAIL
        dead_res = classify_shell_gradients([1.0, 1.0, 0.0, 1.0])
        self.assertEqual(dead_res["verdict"], "FAIL")
        self.assertEqual(dead_res["bypassed_shells"], [2])
        nan_res = classify_shell_gradients([1.0, float("nan"), 1.0, 1.0])
        self.assertEqual(nan_res["verdict"], "FAIL")
        self.assertEqual(nan_res["non_finite_shells"], [1])

        # 5. Live end-to-end JAX gradient pass when JAX is installed (e.g., TPU/GPU host)
        try:
            import jax  # noqa: F401
        except Exception:
            jax = None
        if jax is not None:
            from src.v5_config import ModelConfigV5

            tiny_cfg = ModelConfigV5(
                vocab_size=256,
                surface_dim=64,
                radial_dim=32,
                num_shells=6,
                num_shortcut_tracts=12,
                num_heads=4,
                num_sensory_layers=2,
                top_k_tracts=6,
                thinking_cycles=2,
                use_outward_only_tracts=True,
                use_engram=False,
            )
            live = run_shell_gradient_test(
                config_override=tiny_cfg,
                batch_size=2,
                prompt_len=6,
                seq_len=8,
                dtype_name="float32",
            )
            self.assertEqual(live["summary"]["non_finite_shells"], [])
            self.assertEqual(live["summary"]["bypassed_shells"], [])
            self.assertGreater(live["summary"]["min_norm"], 0.0)


    def test_67_outward_only_rewire_strips_inward_bypass(self):
        """Verifies checkpoints save use_outward_only_tracts metadata, infer from buffers, and strip legacy 14->3 inward bypasses on resume."""
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(repo_root, "training", "train_v5_tpu_jax.py"), "r", encoding="utf-8") as fh:
            tpu_src = fh.read()
        with open(os.path.join(repo_root, "src", "jax", "checkpoint.py"), "r", encoding="utf-8") as fh:
            ckpt_src = fh.read()
        with open(os.path.join(repo_root, "scripts", "train_v5_small_colab_tpu.py"), "r", encoding="utf-8") as fh:
            colab_src = fh.read()

        # 1. Both meta_best and meta_latest in train_v5_tpu_jax.py save use_outward_only_tracts & clear bidirectional when outward-only
        self.assertGreaterEqual(
            tpu_src.count('"use_outward_only_tracts": bool(getattr(config, "use_outward_only_tracts", False))'),
            2,
        )
        self.assertGreaterEqual(
            tpu_src.count('"use_bidirectional_tracts": False if getattr(config, "use_outward_only_tracts", False) else config.use_bidirectional_tracts'),
            2,
        )
        self.assertIn("✂️ [Outward-Only Rewire]", tpu_src)
        self.assertIn("Axonal Tracts   :", tpu_src)

        # 2. checkpoint.py infers outward-only from actual core.src_indices < core.dst_indices and strips legacy 14->3 on outward-only load
        self.assertIn('np.all(_s_inf < _d_inf)', ckpt_src)
        self.assertIn("✂️ [Outward-Only Rewire]", ckpt_src)
        self.assertIn('params["core.shortcut_gate"] = jnp.zeros_like(params["core.shortcut_gate"])', ckpt_src)

        # 3. Colab TPU script also persists top-level use_outward_only_tracts & accurate use_bidirectional_tracts
        self.assertIn('"use_outward_only_tracts": bool(getattr(config, "use_outward_only_tracts", False))', colab_src)
        self.assertIn("outward_only=", colab_src)


    def test_68_autotuner_remote_and_persistent_session_cache(self):
        """Verifies AutoTuner reuses bioflo.in exact-signature remote hits on multi-device/global-batch runs and persists cache in checkpoint_dir."""
        import tempfile
        from unittest.mock import MagicMock, patch
        from autotune.cache import HardwareConfigCache
        from autotune.engine import AutoTuner, build_cache_signature

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        fake_hw = {
            "device_kind": "TPU v5 lite",
            "platform": "tpu",
            "is_tpu": True,
            "is_gpu": False,
            "memory_type": "HBM",
            "total_memory_bytes": 16 * (1024 ** 3),
            "total_gb": 16.0,
            "hardware_signature": "TPU_v5_lite_16GB",
            "device_count": 8,
        }
        expected_sig = build_cache_signature(
            hardware_sig="TPU_v5_lite_16GB",
            seq_len=2048,
            prompt_len=1,
            max_batch_size=None,
            num_devices=8,
            require_remat=False,
            worst_case_seq_len=2048,
            dtype="auto",
            tune_objective="balanced",
            split_by="dp",
            opt_memory_mode="compact",
            effective_batch_size=128,
            dp_size=8,
        )

        # 1. Exact-signature remote hit with sync.php's minimal schema (missing num_devices/effective_batch_size/dp_size & stringified numbers)
        # MUST be hydrated & accepted with ZERO benchmark runs!
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = HardwareConfigCache(cache_path=os.path.join(tmpdir, "hardware_configs.json"))
            mock_bench = MagicMock()
            tuner = AutoTuner(
                objective="balanced",
                cache_manager=cache,
                benchmark_fn=mock_bench,
                hardware_info=fake_hw,
                use_cached_config=True,
                upload_winner=False,
                verbose=False,
            )
            minimal_bioflo_entry = {
                "model": "v5_small",
                "device": expected_sig,
                "batch_size": "16",
                "remat": "0",
                "seq_len": "2048",
                "dtype": "auto",
                "tok_per_sec": "345000.0",
                "step_ms": "760.0",
                "vram_gb": "9.2",
                "vram_utilization_pct": "57.5",
                "source": "kaggle_tpu",
            }
            with patch("src.cloud_sync.fetch_remote_hardware_config", return_value=minimal_bioflo_entry):
                winner = tuner.tune(
                    preset="v5_small",
                    seq_len=2048,
                    prompt_len=1,
                    dtype="auto",
                    worst_case_seq_len=2048,
                    num_devices=8,
                    split_by="dp",
                    effective_batch_size=128,
                    dp_size=8,
                    opt_memory_mode="compact",
                )
            self.assertEqual(mock_bench.call_count, 0)
            self.assertEqual(winner["batch_size"], 16)
            self.assertIs(winner["remat"], False)
            self.assertEqual(winner["num_devices"], 8)
            self.assertEqual(winner["effective_batch_size"], 128)
            self.assertEqual(winner["dp_size"], 8)
            self.assertEqual(winner["grad_accum"], 1)

            # 2. Cached locally on first remote hit -> second session hits local cache with ZERO remote calls & ZERO benchmarks
            with patch("src.cloud_sync.fetch_remote_hardware_config", side_effect=AssertionError("Should hit local cache first")):
                winner2 = tuner.tune(
                    preset="v5_small",
                    seq_len=2048,
                    prompt_len=1,
                    dtype="auto",
                    worst_case_seq_len=2048,
                    num_devices=8,
                    split_by="dp",
                    effective_batch_size=128,
                    dp_size=8,
                    opt_memory_mode="compact",
                )
            self.assertEqual(winner2["batch_size"], 16)
            self.assertEqual(mock_bench.call_count, 0)

        # 3. Generic 'default' fallback from sync.php MUST NOT bypass benchmarking for a specific 8-device signature
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = HardwareConfigCache(cache_path=os.path.join(tmpdir, "hardware_configs.json"))
            mock_bench = MagicMock(return_value={
                "preset": "v5_small",
                "batch_size": 8,
                "remat": True,
                "seq_len": 2048,
                "tok_per_sec": 120000.0,
                "steps_per_sec": 1.0,
                "step_ms": 1000.0,
                "memory_gb": 8.0,
                "memory_utilization_pct": 50.0,
                "status": "PASS",
            })
            tuner = AutoTuner(
                objective="balanced",
                cache_manager=cache,
                benchmark_fn=mock_bench,
                hardware_info=fake_hw,
                use_cached_config=True,
                upload_winner=False,
                verbose=False,
            )
            default_fallback = {
                "model": "v5_small",
                "device": "default",
                "batch_size": 16,
                "remat": False,
                "seq_len": 2048,
                "dtype": "auto",
                "tok_per_sec": 999999.0,
            }
            with patch("src.cloud_sync.fetch_remote_hardware_config", return_value=default_fallback):
                tuner.tune(
                    preset="v5_small",
                    seq_len=2048,
                    prompt_len=1,
                    dtype="auto",
                    worst_case_seq_len=2048,
                    num_devices=8,
                    split_by="dp",
                    effective_batch_size=128,
                    dp_size=8,
                    opt_memory_mode="compact",
                )
            self.assertGreater(mock_bench.call_count, 0)

        # 4. Persistent CEREBRO_AUTOTUNE_CACHE_DIR mirrors & reloads across fresh repo sessions
        with tempfile.TemporaryDirectory() as persist_dir:
            prev_env = os.environ.get("CEREBRO_AUTOTUNE_CACHE_DIR")
            os.environ["CEREBRO_AUTOTUNE_CACHE_DIR"] = persist_dir
            try:
                from autotune.cache import _write_cache_entry, load_local_hardware_config
                persist_file = os.path.join(persist_dir, "hardware_configs.json")
                _write_cache_entry(persist_file, ["v5_small"], "TEST_PERSIST_SIG_68", {"batch_size": 32, "tok_per_sec": 42000.0})
                loaded = load_local_hardware_config("v5_small", "TEST_PERSIST_SIG_68")
                self.assertIsNotNone(loaded)
                self.assertEqual(loaded["batch_size"], 32)
            finally:
                if prev_env is None:
                    os.environ.pop("CEREBRO_AUTOTUNE_CACHE_DIR", None)
                else:
                    os.environ["CEREBRO_AUTOTUNE_CACHE_DIR"] = prev_env

        # 5. Source wiring checks for train_v5_tpu_jax.py, cloud_sync.py, and sync.php
        with open(os.path.join(repo_root, "training", "train_v5_tpu_jax.py"), "r", encoding="utf-8") as fh:
            self.assertIn('CEREBRO_AUTOTUNE_CACHE_DIR', fh.read())
        with open(os.path.join(repo_root, "src", "cloud_sync.py"), "r", encoding="utf-8") as fh:
            cs_src = fh.read()
            self.assertIn('device_signature != "default" and data.get("device") == "default"', cs_src)
            self.assertIn('"effective_batch_size"', cs_src)
        with open(os.path.join(repo_root, "deploy", "bioflo", "sync.php"), "r", encoding="utf-8") as fh:
            self.assertIn("'effective_batch_size'", fh.read())


    def test_69_spheroid_optimizer_tpu_v5e_speed_optimizations(self):
        """Verifies TPU v5e MXU/HBM optimizer speedups: BF16 NS-5, 1-step BF16 spectral clamp without trailing sweep, 16-bit SR, lazy SCMER cast, zero-barrier donation, and fused single-device grad_accum scan."""
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(repo_root, "src", "jax", "spheroid_optimizer.py"), "r", encoding="utf-8") as fh:
            opt_src = fh.read()
        with open(os.path.join(repo_root, "training", "train_v5_tpu_jax.py"), "r", encoding="utf-8") as fh:
            tpu_src = fh.read()

        # 1. Native BF16 MXU Newton-Schulz with FP32 norm/scale
        self.assertIn("ns_dtype = jnp.bfloat16 if orig_dtype == jnp.bfloat16 else jnp.float32", opt_src)
        self.assertIn("precision=lax.Precision.DEFAULT", opt_src)
        self.assertIn("m_ns = m_new.astype(jnp.bfloat16) if param.dtype == jnp.bfloat16 else m_new", opt_src)

        # 2. Trailing-matmul-free spectral clamp with optional BF16 matvecs & 1-step warm-started default
        self.assertIn("compute_dtype: Optional[jnp.dtype] = None", opt_src)
        self.assertIn("spectral_power_steps: int = 1", opt_src)
        self.assertNotIn("u_final = jnp.matmul(W_mat, v_final)", opt_src)

        # 3. 16-bit Threefry2x32 PRNG in _stochastic_round_bf16
        self.assertIn("jax.random.bits(rng_key, shape=x32.shape, dtype=jnp.uint16).astype(jnp.uint32)", opt_src)

        # 4. Lazy FP32 embedding cast inside _scmer_grad._apply
        self.assertIn('raw_table = opt_s.get("master_p", {}).get(key, p[key])', opt_src)

        # 5. Zero-barrier _apply_spheroid_grads: pre-validate lr_f32 + grad_norm, fuse clip_scale & mu_v,
        #    hoist inv_bc1/inv_bc2, and eliminate full-model params_finite/jnp.where HBM barrier
        self.assertIn("is_finite = jnp.isfinite(grad_norm) & jnp.isfinite(lr_f32)", opt_src)
        self.assertIn("g * clip_scale.astype(g.dtype)", opt_src)
        self.assertIn("inv_bc1 = 1.0 / (1.0 - jnp.power(0.9, cur_step))", opt_src)
        self.assertIn("params_finite = jnp.isfinite(sq_diff_m + sq_diff_v + sq_diff_1d)", opt_src)
        self.assertNotIn("safe_params = jax.tree_util.tree_map(", opt_src)

        # 6. Fused single-device grad_accum via lax.scan in build_train_step_spheroid & train_v5_tpu_jax.py
        self.assertIn("grad_accum: int = 1,", opt_src)
        self.assertIn("grad_accum=grad_accum", tpu_src)
        self.assertIn("q_mbs, r_mbs, fb_mbs, wt_mbs = [], [], [], []", tpu_src)
        self.assertIn("def _accum_grads_in_place(", tpu_src)


    def test_70_v5_model_tpu_v5e_forward_backward_speedups(self):
        """Verifies TPU v5e forward+backward MXU/HBM/FlashAttention speedups and exact numerical parity:
        1) FlashAttention routing in _parallel_delib_probe & _parallel_cross_resonance (0-offset dead-slot compaction + left-padded causal 128-aligned DPA);
        2) 128-aligned sensory tail (L=2047->2048) & fused QKV/SwiGLU/plan projections;
        3) Token-major [K, N_tok, D] shell-outer layout with BF16 MXU router/tracts, zero-copy batched _contract_shortcut_tracts, folded readout, and shell_outer_max_bt=8192 for v5_small;
        4) Direct preferred_element_type=jnp.float32 CE logits + colab donate=True / grad_accum wiring."""
        import math as _m
        import random as _r

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(repo_root, "src", "jax", "v5_model.py"), "r", encoding="utf-8") as fh:
            v5_src = fh.read()
        with open(os.path.join(repo_root, "scripts", "train_v5_small_colab_tpu.py"), "r", encoding="utf-8") as fh:
            colab_src = fh.read()

        # 1. FlashAttention routing & 128-aligned causal tail
        self.assertIn("is_left_pad_causal_dpa = (", v5_src)
        self.assertIn("dpa_q_offset = 0", v5_src)
        self.assertIn("_pad_tail = (128 - (_tail_len % 128)) % 128 if _tail_len >= 127 else 0", v5_src)

        # 2. Fused MXU projections
        self.assertIn("fuse_gv: bool = False,", v5_src)
        self.assertIn("_fuse_sens = _mp_sens <= 1", v5_src)
        self.assertIn("_fuse_so_gv = (_mp_so <= 1) and use_swiglu_so", v5_src)
        self.assertIn("_fuse_motor_gv = _mp_motor <= 1", v5_src)
        self.assertIn("plan_gv_w_t = jnp.concatenate([plan_gate_w_t, plan_update_w_t], axis=-1)", v5_src)

        # 3. Token-major shell-outer (no [K, N_tok, D] work_kn / [N_tok, K, T] all_scores) + BF16 MXU router/tracts + v5_small block size
        self.assertNotIn("work_kn = constrain_sharding(", v5_src)
        self.assertIn('h_src_kn = constrain_sharding(h_src_kn, (None, "fsdp", None), mesh)', v5_src)
        self.assertIn("token_major: bool = False,", v5_src)
        self.assertIn("_contract_shortcut_tracts(h_src, params, sel_tr_idx, token_major=True)", v5_src)
        self.assertNotIn('jnp.einsum("knd,md->nkm", h_shells, router_w_so_dt, preferred_element_type=jnp.float32)', v5_src)
        self.assertIn("router_w_so_dt[_t_ids].T,", v5_src)
        self.assertIn("h_k_in, router_w_so_dt.T, preferred_element_type=jnp.float32", v5_src)
        self.assertIn('jnp.einsum("rmn,mnd->rnd", eff_ro_mn, flux_raw, preferred_element_type=jnp.float32)', v5_src)
        self.assertIn("elif shell_dim_prod >= 20000:", v5_src)
        self.assertNotIn("h_shells.astype(jnp.float32)", v5_src)
        self.assertNotIn("flux_all = flux_all.astype(jnp.float32)", v5_src)

        # 4. FP32 CE logits cast + Colab trainer donate/grad_accum
        self.assertIn("jnp.matmul(h_c, w_emb_t).astype(jnp.float32)", v5_src)
        self.assertIn("jnp.matmul(hc, w_emb_t).astype(jnp.float32)", v5_src)
        self.assertIn("eff_colab_ga = max(1, int(args.grad_accum))", colab_src)
        self.assertIn("grad_accum=eff_colab_ga,", colab_src)

        # 5. Pure-Python numerical parity proofs:
        #    (a) Dead-slot compaction + left-padded causal attention == offset causal attention
        rng = _r.Random(2026)
        L_p, T_q, D_h = 3, 5, 4
        q = [[rng.gauss(0.0, 1.0) for _ in range(D_h)] for _ in range(T_q)]
        K_tot = L_p + T_q
        k = [[rng.gauss(0.0, 1.0) for _ in range(D_h)] for _ in range(K_tot)]
        v = [[rng.gauss(0.0, 1.0) for _ in range(D_h)] for _ in range(K_tot)]
        valid = [True, False, True, False, True, True, False, True]  # slot L_p=3 is dead (prev_tokens[0]=-100)

        def _attn(qs, ks, vs, msk, q_off):
            out = []
            scale = 1.0 / _m.sqrt(D_h)
            for qi, qv in enumerate(qs):
                qpos = q_off + qi
                logits = []
                for ki, kv in enumerate(ks):
                    if ki <= qpos and msk[ki]:
                        logits.append(sum(a * b for a, b in zip(qv, kv)) * scale)
                    else:
                        logits.append(-1e30)
                mx = max(logits)
                exps = [_m.exp(x - mx) for x in logits]
                s = sum(exps)
                probs = [e / s for e in exps]
                out.append([sum(probs[ki] * vs[ki][d] for ki in range(len(ks))) for d in range(D_h)])
            return out

        ref_out = _attn(q, k, v, valid, L_p)
        # Left-padded Q with query_pos_offset=0 and trailing dummy pad
        q_lpad = [[0.0] * D_h for _ in range(L_p)] + q + [[0.0] * D_h]
        k_rpad = k + [[rng.gauss(0.0, 1.0) for _ in range(D_h)]]
        v_rpad = v + [[rng.gauss(0.0, 1.0) for _ in range(D_h)]]
        m_rpad = valid + [False]
        lpad_out = _attn(q_lpad, k_rpad, v_rpad, m_rpad, 0)[L_p : L_p + T_q]
        for r_row, p_row in zip(ref_out, lpad_out):
            for a, b in zip(r_row, p_row):
                self.assertAlmostEqual(a, b, places=12)

        # Compact dead slot L_p (slot 3) when valid[L_p] is False -> exact offset L_p-1
        k_cmp = k[:L_p] + k[L_p + 1 :]
        v_cmp = v[:L_p] + v[L_p + 1 :]
        m_cmp = valid[:L_p] + valid[L_p + 1 :]
        cmp_out = _attn(q, k_cmp, v_cmp, m_cmp, L_p - 1)
        for r_row, c_row in zip(ref_out, cmp_out):
            for a, b in zip(r_row, c_row):
                self.assertAlmostEqual(a, b, places=12)

        # (b) Folded [R, M, N_tok] readout over [M, N_tok, D] flux_raw == per-readout scaled 4D reduction
        M_tr, N_tok, D_s = 4, 6, 8
        flux_raw = [[[rng.gauss(0.0, 0.5) for _ in range(D_s)] for _ in range(N_tok)] for _ in range(M_tr)]
        tr_dyn = [[rng.random() * 0.2 for _ in range(N_tok)] for _ in range(M_tr)]
        w_ro = [[rng.random() for _ in range(M_tr)] for _ in range(3)]
        for r in range(3):
            for n in range(N_tok):
                for d in range(D_s):
                    ref_val = sum(w_ro[r][m] * (flux_raw[m][n][d] * tr_dyn[m][n]) for m in range(M_tr))
                    fast_val = sum((w_ro[r][m] * tr_dyn[m][n]) * flux_raw[m][n][d] for m in range(M_tr))
                    self.assertAlmostEqual(ref_val, fast_val, places=12)


    def test_71_adaptive_thinking_default_false(self):
        """Verifies use_adaptive_thinking defaults to False across ModelConfigV5, all presets, TPU pretraining, GRPO, and SFT entrypoints."""
        from src.v5_config import ModelConfigV5, PRESETS_V5

        default_cfg = ModelConfigV5()
        self.assertFalse(default_cfg.use_adaptive_thinking)
        for preset_name, preset_dict in PRESETS_V5.items():
            self.assertFalse(
                ModelConfigV5(**preset_dict).use_adaptive_thinking,
                f"Preset {preset_name} must default use_adaptive_thinking to False",
            )

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(repo_root, "training", "train_v5_tpu_jax.py"), "r", encoding="utf-8") as fh:
            tpu_src = fh.read()
        self.assertIn('dest="use_adaptive_thinking", action=argparse.BooleanOptionalAction, default=False', tpu_src)

        with open(os.path.join(repo_root, "scripts", "train_v5_grpo_jax.py"), "r", encoding="utf-8") as fh:
            grpo_src = fh.read()
        self.assertIn('"use_adaptive_thinking": False', grpo_src)
        self.assertNotIn('"use_adaptive_thinking": True', grpo_src)

        for rel in (
            os.path.join("training", "train_v5_sft.py"),
            os.path.join("scripts", "train_v5_micro_sft_jax.py"),
        ):
            with open(os.path.join(repo_root, rel), "r", encoding="utf-8") as fh:
                sft_src = fh.read()
            self.assertIn('dest="confidence_thinking", action=argparse.BooleanOptionalAction, default=False', sft_src)

        with open(os.path.join(repo_root, "scripts", "run_sft_training.py"), "r", encoding="utf-8") as fh:
            run_sft_src = fh.read()
        self.assertIn('dest="confidence_thinking",\n        action=argparse.BooleanOptionalAction,\n        default=False,', run_sft_src)


    def test_72_argparse_help_escaping_and_strict_act_alias(self):
        """Verifies argparse help strings are Python 3.14 %-safe, <act> aliases <tool_call>, and v5_model avoids local sharding shadowing."""
        import ast as _ast

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for rel in (
            os.path.join("training", "train_v5_tpu_jax.py"),
            os.path.join("scripts", "run_autonomous_training.py"),
        ):
            with open(os.path.join(repo_root, rel), "r", encoding="utf-8") as fh:
                tree = _ast.parse(fh.read(), filename=rel)
            for node in _ast.walk(tree):
                if isinstance(node, _ast.Call) and isinstance(node.func, _ast.Attribute) and node.func.attr == "add_argument":
                    for kw in node.keywords:
                        if kw.arg == "help" and isinstance(kw.value, _ast.Constant) and isinstance(kw.value.value, str):
                            _ = kw.value.value % {"prog": "test", "default": "x"}

        with open(os.path.join(repo_root, "src", "corpus.py"), "r", encoding="utf-8") as fh:
            corpus_src = fh.read()
        self.assertIn('if result.get("act") is None and result.get("tool_call") is not None:', corpus_src)
        self.assertIn('{t for t in (bio_ids.get("tool_call"), bio_ids.get("act")) if t is not None}', corpus_src)

        with open(os.path.join(repo_root, "src", "jax", "v5_model.py"), "r", encoding="utf-8") as fh:
            v5_src = fh.read()
        self.assertNotIn("from .sharding import get_mesh_axis_sizes\n                fsdp_size", v5_src)

        with open(os.path.join(repo_root, "tests", "test_deliberation_and_seq_transition.py"), "r", encoding="utf-8") as fh:
            delib_test_src = fh.read()
        self.assertIn("surface_dim=128,", delib_test_src)


    def test_73_ci_workflow_and_repo_wide_guardrails(self):
        """Enforces CI workflow coverage, repo-wide Python 3.14 argparse %-safety, zero conditional import shadowing, and bounded JAX test presets."""
        import ast as _ast
        import pathlib as _pathlib
        import re as _re

        repo_root = _pathlib.Path(__file__).resolve().parent.parent

        # 1. GitHub Actions CI workflow exists and covers Py 3.11 + 3.14, ruff F823, CLI --help & CPU pytest
        ci_path = repo_root / ".github" / "workflows" / "ci.yml"
        self.assertTrue(ci_path.is_file(), "Missing .github/workflows/ci.yml")
        ci_text = ci_path.read_text(encoding="utf-8")
        for needle in ('"3.11"', '"3.14"', "ruff check --select E9,F823", "--help", "pytest -q"):
            self.assertIn(needle, ci_text)

        # 2. Every argparse add_argument(help=...) across the entire repo must be Python 3.14 %-safe
        bad_help = []
        for folder in ("src", "training", "scripts", "autotune"):
            base = repo_root / folder
            if not base.exists():
                continue
            for p in sorted(base.rglob("*.py")):
                src = p.read_text(encoding="utf-8", errors="ignore")
                if "add_argument" not in src:
                    continue
                tree = _ast.parse(src, filename=str(p))
                for node in _ast.walk(tree):
                    if isinstance(node, _ast.Call) and isinstance(node.func, _ast.Attribute) and node.func.attr == "add_argument":
                        for kw in node.keywords:
                            if kw.arg == "help" and isinstance(kw.value, _ast.Constant) and isinstance(kw.value.value, str):
                                s = kw.value.value
                                try:
                                    s % {"prog": "test", "default": "x"}
                                except Exception as exc:
                                    bad_help.append(f"{p.relative_to(repo_root)}:{kw.lineno} ({exc})")
                                else:
                                    # Reject unescaped single % not part of %(...)s argparse template
                                    if _re.search(r"(?<!%)%(?![%(])", s):
                                        bad_help.append(f"{p.relative_to(repo_root)}:{kw.lineno} (unescaped %)")
        self.assertEqual(bad_help, [], f"Unsafe argparse help strings: {bad_help}")

        # 3. Zero same-scope conditional local imports shadowing module-level symbols
        def _walk_same_scope(node, in_cond=False):
            for child in _ast.iter_child_nodes(node):
                if isinstance(child, (_ast.FunctionDef, _ast.AsyncFunctionDef, _ast.ClassDef, _ast.Lambda)):
                    continue
                next_cond = in_cond or isinstance(
                    child, (_ast.If, _ast.For, _ast.AsyncFor, _ast.While, _ast.Try, _ast.With, _ast.AsyncWith)
                )
                if next_cond and isinstance(child, (_ast.Import, _ast.ImportFrom)):
                    yield child
                yield from _walk_same_scope(child, next_cond)

        shadows = []
        for folder in ("src", "training", "scripts", "autotune"):
            base = repo_root / folder
            if not base.exists():
                continue
            for p in sorted(base.rglob("*.py")):
                tree = _ast.parse(p.read_text(encoding="utf-8", errors="ignore"), filename=str(p))
                top_names = set()
                for top in tree.body:
                    if isinstance(top, (_ast.FunctionDef, _ast.AsyncFunctionDef, _ast.ClassDef)):
                        top_names.add(top.name)
                    elif isinstance(top, _ast.ImportFrom):
                        for a in top.names:
                            top_names.add(a.asname or a.name)
                    elif isinstance(top, _ast.Import):
                        for a in top.names:
                            top_names.add(a.asname or a.name.split(".")[0])
                for fn in _ast.walk(tree):
                    if isinstance(fn, (_ast.FunctionDef, _ast.AsyncFunctionDef)):
                        for imp in _walk_same_scope(fn, False):
                            names = (
                                [a.asname or a.name for a in imp.names]
                                if isinstance(imp, _ast.ImportFrom)
                                else [a.asname or a.name.split(".")[0] for a in imp.names]
                            )
                            for n in names:
                                if n in top_names:
                                    shadows.append(f"{p.relative_to(repo_root)}:{imp.lineno} in {fn.name}(): {n}")
        self.assertEqual(shadows, [], f"Conditional local import shadowing detected: {shadows}")

        # 4. Functional JAX init_params_v5 tests must not instantiate unbounded production presets
        large_presets = ("v5_small", "v5_compact", "v5_base", "v5_large")
        unbounded_tests = []
        for p in sorted((repo_root / "tests").glob("test_*.py")):
            src = p.read_text(encoding="utf-8", errors="ignore")
            if "init_params_v5(" not in src:
                continue
            tree = _ast.parse(src, filename=str(p))
            for fn in _ast.walk(tree):
                if isinstance(fn, _ast.FunctionDef) and fn.name.startswith("test_"):
                    seg = _ast.get_source_segment(src, fn) or ""
                    if "init_params_v5(" not in seg:
                        continue
                    for preset in large_presets:
                        if f'PRESETS_V5["{preset}"]' in seg or f"PRESETS_V5['{preset}']" in seg:
                            if "surface_dim" not in seg:
                                unbounded_tests.append(f"{p.name}::{fn.name} ({preset})")
        self.assertEqual(unbounded_tests, [], f"Unbounded production preset JAX tests: {unbounded_tests}")


    def test_74_arc01_modular_kv_generation_and_oom_recovery(self):
        """ARC-01: Verifies KV-cache generation & shared OOM recovery extraction, lazy re-exports, and unit behavior."""
        import ast as _ast
        import pathlib as _pathlib
        from types import SimpleNamespace
        from src.jax.oom_recovery import (
            assert_live_donated_buffers,
            build_oom_stash_payload,
            clear_compiled_executables,
            rebuild_single_device_step_pair,
            rebuild_spmd_step_pair,
            restore_donated_state_or_assert,
        )

        repo_root = _pathlib.Path(__file__).resolve().parent.parent
        v5_path = repo_root / "src" / "jax" / "v5_model.py"
        kv_path = repo_root / "src" / "jax" / "kv_generation.py"
        oom_path = repo_root / "src" / "jax" / "oom_recovery.py"

        self.assertTrue(kv_path.is_file(), "Missing extracted src/jax/kv_generation.py")
        self.assertTrue(oom_path.is_file(), "Missing extracted src/jax/oom_recovery.py")

        v5_text = v5_path.read_text(encoding="utf-8")
        kv_text = kv_path.read_text(encoding="utf-8")
        v5_tree = _ast.parse(v5_text, filename=str(v5_path))
        kv_tree = _ast.parse(kv_text, filename=str(kv_path))

        v5_defs = {n.name for n in v5_tree.body if isinstance(n, _ast.FunctionDef)}
        kv_defs = {n.name for n in kv_tree.body if isinstance(n, _ast.FunctionDef)}

        expected_kv_fns = {
            "generate_causal_prefill_jax",
            "generate_best_of_n_speculative_jax",
            "generate_skeleton_of_thought_jax",
            "build_fast_generate_fn",
            "generate_text_jax",
            "generate_closed_loop_tool_jax",
            "generate_tri_stream_jax",
        }
        self.assertTrue(expected_kv_fns.issubset(kv_defs), f"Missing KV functions in kv_generation.py: {expected_kv_fns - kv_defs}")
        self.assertEqual(expected_kv_fns & v5_defs, set(), "KV generation functions should not remain duplicated in v5_model.py")
        self.assertIn("_KV_GENERATION_EXPORTS", v5_text)
        self.assertIn("def __getattr__(name: str)", v5_text)
        self.assertLess(len(v5_text.splitlines()), 5000, "v5_model.py should stay slimmed down after extraction")

        # Unit-test clear_compiled_executables (deduplicates shared references & calls clear_caches)
        calls = []
        fn_a = SimpleNamespace(clear_compiled=lambda: calls.append("a"))
        fn_b = SimpleNamespace(clear_compiled=lambda: calls.append("b"))
        fake_jax = SimpleNamespace(
            clear_caches=lambda: calls.append("clear_caches"),
            tree_util=SimpleNamespace(tree_leaves=lambda t: [x for sub in t for x in (sub.values() if isinstance(sub, dict) else [sub])]),
        )
        cleared = clear_compiled_executables(fn_a, fn_a, fn_b, None, jax_module=fake_jax)
        self.assertEqual(cleared, 2)
        self.assertEqual(calls, ["a", "b", "clear_caches"])

        # Unit-test restore_donated_state_or_assert: backup path restores via restore_fn
        restored = restore_donated_state_or_assert(
            ({"w": 1}, {"m": 2}),
            {"w": "stale"},
            {"m": "stale"},
            MemoryError("OOM"),
            1_000,
            restore_fn=lambda p, o: ({"w": p["w"] + 10}, {"m": o["m"] + 20}),
            loop_label="SPMD",
            jax_module=fake_jax,
        )
        self.assertEqual(restored, ({"w": 11}, {"m": 22}))

        # Unit-test restore_donated_state_or_assert: no-backup path fails fast on deleted donated buffer
        dead = SimpleNamespace(is_deleted=lambda: True)
        with self.assertRaises(RuntimeError):
            restore_donated_state_or_assert(
                None,
                {"w": dead},
                {"m": SimpleNamespace(is_deleted=False)},
                MemoryError("RESOURCE_EXHAUSTED"),
                42,
                restore_fn=lambda p, o: (p, o),
                loop_label="Single-device",
                jax_module=fake_jax,
            )

        # Unit-test build_oom_stash_payload for TPU list & SFT tuple modes
        self.assertEqual(build_oom_stash_payload(consumed_micro_batches=[("p", "t")]), [("p", "t")])
        self.assertEqual(build_oom_stash_payload(prompt_b="p", target_b="t", feedback_b="f", weights_b="w", as_list=True), [("p", "t", "f", "w")])
        self.assertEqual(build_oom_stash_payload(prompt_b="p", target_b="t", feedback_b="f", memory_b="m", as_list=False), ("p", "t", "f", "m"))
        self.assertIsNone(build_oom_stash_payload())

        # Unit-test rebuild_spmd_step_pair & rebuild_single_device_step_pair
        built_masks = []
        a_step, f_step = rebuild_spmd_step_pair(
            lambda *a, **kw: built_masks.append(kw["param_masks"]) or f"step:{kw['param_masks']}",
            config="cfg", buffers="buf", mesh="mesh", params="p", opt_state="o",
            phase2_param_masks={"a": 1.0}, param_masks={"e": 1.0}, remat=True,
        )
        self.assertEqual(a_step, "step:{'a': 1.0}")
        self.assertEqual(f_step, "step:{'e': 1.0}")
        a_same, f_same = rebuild_spmd_step_pair(
            lambda *a, **kw: ("same", kw["param_masks"]),
            config="cfg", buffers="buf", mesh="mesh", params="p", opt_state="o",
            phase2_param_masks=None, param_masks=None,
        )
        self.assertIs(a_same, f_same)

        ta, tf, cg, aa, af = rebuild_single_device_step_pair(
            lambda *a, **kw: ("train", kw["param_masks"], kw["grad_accum"]),
            lambda *a, **kw: ("grad_fn", ("apply", kw["param_masks"])),
            compute_grad_step="existing", config="cfg", buffers="buf",
            phase2_param_masks=None, param_masks={"e": 1.0}, grad_accum=4,
        )
        self.assertEqual(ta, ("train", None, 4))
        self.assertEqual(tf, ("train", {"e": 1.0}, 4))
        self.assertEqual(cg, "grad_fn")
        self.assertEqual(aa, ("apply", None))
        self.assertEqual(af, ("apply", {"e": 1.0}))

        # Verify both trainers wire src.jax.oom_recovery
        sft_text = (repo_root / "training" / "train_v5_sft.py").read_text(encoding="utf-8")
        self.assertIn("from src.jax.oom_recovery import build_oom_stash_payload", sft_text)


    def test_75_chatml_sft_alignment_and_snr_teacher(self):
        '''Verifies ChatML SFT unification, elastic midtrain transition, and EMA-frozen SNR teacher ReST-EM & GRPO hooks.'''
        import importlib.util as _iu
        import json as _json
        import pathlib as _pathlib
        import tempfile as _tempfile
        from src.snr_teacher import (
            SNRContext,
            build_snr_verification_prompt,
            compare_candidates_pairwise_swapped,
            evaluate_think_hygiene,
            filter_rest_em_trajectories,
            format_chatml_prompt as _snr_format_chatml_prompt,
            format_chatml_turn as _snr_format_chatml_turn,
            parse_snr_filter_args,
            score_group_with_snr_teacher,
            update_ema_teacher_params,
        )

        # 1. ChatML formatting idempotency & Document:\n raw pretraining bypass
        repo_root = _pathlib.Path(__file__).resolve().parent.parent
        corpus_py = (repo_root / "src" / "corpus.py").read_text(encoding="utf-8")
        self.assertIn("def format_chatml_turn(", corpus_py)
        self.assertIn("def format_chatml_prompt(", corpus_py)
        if _iu.find_spec("pyarrow") is not None:
            from src.corpus import format_chatml_prompt as _fmt_p, format_chatml_turn as _fmt_t
        else:
            _fmt_p, _fmt_t = _snr_format_chatml_prompt, _snr_format_chatml_turn
        p1 = _fmt_p("What is 2+2?")
        self.assertEqual(p1, "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n")
        self.assertEqual(_fmt_p(p1), p1)
        self.assertEqual(_fmt_p("Document:\n"), "Document:\n")
        self.assertIn("<|im_start|>system\nYou are helpful.<|im_end|>\n", _fmt_p("Hi", system="You are helpful."))
        self.assertEqual(_fmt_t("user", "Hello"), "<|im_start|>user\nHello<|im_end|>\n")

        # 2-3. When numpy is installed, exercise ElasticBucketBatcher & extract_prompt_response_pair runtime paths
        ew_py = (repo_root / "src" / "elastic_window.py").read_text(encoding="utf-8")
        self.assertIn("def extract_prompt_response_pair(row: Any, chatml: bool = True)", ew_py)
        self.assertIn("self.chatml_prompts =", ew_py)
        self.assertIn("format_chatml_prompt(q_txt) if self.chatml_prompts", ew_py)
        if _iu.find_spec("numpy") is not None:
            from src.elastic_window import ElasticBucketBatcher, extract_prompt_response_pair
            q_conv, a_conv = extract_prompt_response_pair({
                "conversations": [
                    {"from": "system", "value": "Be concise."},
                    {"from": "human", "value": "Hi"},
                    {"from": "gpt", "value": "Hello!"},
                    {"from": "human", "value": "What is 6*7?"},
                    {"from": "gpt", "value": "<think>6*7=42</think>42"},
                ]
            })
            self.assertTrue(q_conv.startswith("<|im_start|>system\nBe concise.<|im_end|>"))
            self.assertTrue(q_conv.endswith("<|im_start|>assistant\n"))
            self.assertIn("<|im_start|>user\nWhat is 6*7?<|im_end|>", q_conv)
            self.assertIn("42", a_conv)

            q_ds, a_ds = extract_prompt_response_pair({
                "tools": '[{"type":"function","function":{"name":"calc"}}]',
                "messages": [
                    {"role": "user", "content": "Compute 9*9"},
                    {"role": "assistant", "content": "<tool_call>calc(9*9)</tool_call>"},
                ],
            })
            self.assertIn("Available tools:\n[", q_ds)
            self.assertNotIn('\"[', q_ds)
            self.assertIn("<tool_call>calc(9*9)</tool_call>", a_ds)

            q_txt_c, a_txt_c = extract_prompt_response_pair({
                "text": "<|im_start|>user\nExplain gravity\n<|im_end|>\n<|im_start|>assistant\nGravity attracts mass.<|im_end|>\n"
            })
            self.assertTrue(q_txt_c.endswith("<|im_start|>assistant\n"))
            self.assertEqual(a_txt_c, "Gravity attracts mass.")

            class _WordTok:
                pad_token_id = 0
                eos_token_id = 2
                def encode(self, txt, max_length=None):
                    toks = [abs(hash(w)) % 1000 + 10 for w in txt.split()]
                    return toks[:max_length] if max_length else toks
            wt = _WordTok()
            sft_batcher = ElasticBucketBatcher(
                wt,
                iter([{"problem": "Solve 3+4", "solution": "7"}] * 4),
                batch_size=2,
                total_window=64,
                buckets=[("b", 32, 32)],
                framework="numpy",
                target_pad_id=-100,
            )
            self.assertTrue(sft_batcher.chatml_prompts)
            _, _, q_b, _ = sft_batcher.next_batch()
            chatml_tok0 = wt.encode("<|im_start|>user\nSolve")[0]
            self.assertEqual(int(q_b[0, 0]), int(chatml_tok0))

        # 4. train_v5_sft.py & run_sft_training.py docstring, probe, elastic & ReST-EM wiring
        sft_py = (repo_root / "training" / "train_v5_sft.py").read_text(encoding="utf-8")
        self.assertNotIn("(<stim>...</stim>)", sft_py)
        self.assertIn("format_chatml_prompt(p_text)", sft_py)
        self.assertIn("--elastic_window", sft_py)
        self.assertIn("--rest_em_jsonl", sft_py)
        run_sft_py = (repo_root / "scripts" / "run_sft_training.py").read_text(encoding="utf-8")
        self.assertIn("elastic_window=args.elastic_window", run_sft_py)
        self.assertIn("rest_em_jsonl=args.rest_em_jsonl", run_sft_py)

        # 5. EMA-frozen teacher update isolates references & tracks exponential average (pure-Python + NumPy)
        t_py = {"w": [1.0, 2.0]}
        s_py = {"w": [5.0, 6.0]}
        upd_py = update_ema_teacher_params(t_py, s_py, decay=0.9)
        self.assertAlmostEqual(upd_py["w"][0], 1.4, places=5)
        self.assertAlmostEqual(upd_py["w"][1], 2.4, places=5)
        self.assertIsNot(upd_py["w"], s_py["w"])
        if _iu.find_spec("numpy") is not None:
            import numpy as _np
            t_p = {"w": _np.array([1.0, 2.0], dtype=_np.float32)}
            s_p = {"w": _np.array([5.0, 6.0], dtype=_np.float32)}
            upd = update_ema_teacher_params(t_p, s_p, decay=0.9)
            _np.testing.assert_allclose(upd["w"], _np.array([1.4, 2.4], dtype=_np.float32), atol=1e-5)
            self.assertIsNot(upd["w"], s_p["w"])

        # 6. Privileged SNR requirement (blind self-scoring rejected)
        with self.assertRaises(ValueError):
            build_snr_verification_prompt("Who wrote Hamlet?", "Shakespeare.", SNRContext(), require_snr=True)
        snr = SNRContext(ground_truth="42", task_category="multi_step_math")
        ver_p = build_snr_verification_prompt("What is 6*7?", "42", snr)
        self.assertIn("Ground Truth Reference: 42", ver_p)
        self.assertTrue(ver_p.endswith("VERDICT:"))

        # 7. Position-swapped pairwise comparison rejects positional bias -> TIE (0.5, 0.5)
        biased_res = compare_candidates_pairwise_swapped("Q", "Good", "Bad", snr, lambda _p: "WINNER: A")
        self.assertFalse(biased_res["consistent"])
        self.assertEqual(biased_res["winner"], "TIE")
        self.assertEqual(biased_res["score_a"], 0.5)
        cons_res = compare_candidates_pairwise_swapped(
            "Q",
            "Answer: 42",
            "Answer: 99",
            snr,
            lambda p: "WINNER: A" if p.index("Answer: 42") < p.index("Answer: 99") else "WINNER: B",
        )
        self.assertTrue(cons_res["consistent"])
        self.assertEqual(cons_res["winner"], "A")
        self.assertEqual(cons_res["score_a"], 1.0)

        # 8. <think> anti-degeneration hygiene penalizes bloated/repetitive scratchpads & unclosed tags
        bloated = "<think> " + "repeat step " * 90 + " </think> 42"
        hyg_bad = evaluate_think_hygiene(bloated, max_think_tokens=64)
        hyg_good = evaluate_think_hygiene("<think> Multiply 6 by 7. </think>\nAnswer: 42", max_think_tokens=64)
        self.assertGreater(hyg_bad["think_penalty"], hyg_good["think_penalty"])
        hyg_unclosed = evaluate_think_hygiene("<think> never closes", max_think_tokens=64)
        self.assertEqual(hyg_unclosed["has_balanced_think"], 0.0)

        # 9. ReST-EM rejection filter + GRPO tie-break + CLI parsing
        with _tempfile.TemporaryDirectory() as td:
            out_path = _pathlib.Path(td) / "rest_em.jsonl"
            kept = filter_rest_em_trajectories(
                records=[{
                    "prompt": "What is 15 + 27?",
                    "ground_truth": "42",
                    "category": "multi_step_math",
                    "candidates": [
                        {"text": "<think>15 + 27 = 42</think>\nAnswer: 42"},
                        {"text": "<think> " + "loop step " * 80 + "</think>\nAnswer: 42"},
                        {"text": "<think>wrong</think>\nAnswer: 19"},
                    ],
                }],
                teacher_scorer=lambda p: {"prob": 0.95} if "Answer: 42" in p and "loop step" not in p else (
                    "A" if p.endswith("WINNER:") else {"prob": 0.10}
                ),
                min_outcome=0.5,
                max_think_tokens=48,
                out_jsonl_path=str(out_path),
            )
            self.assertEqual(len(kept), 1)
            self.assertIn("<|im_start|>user", kept[0]["prompt"])
            self.assertIn("15 + 27 = 42", kept[0]["response"])
            self.assertTrue(out_path.is_file())
            loaded_row = _json.loads(out_path.read_text(encoding="utf-8").strip())
            self.assertEqual(loaded_row["_dataset"], "rest_em_snr_sft")

        # 10. Tied open-ended group gets broken cleanly by SNR teacher without corrupting hard verifier precedence
        tied_scored = [
            {"total_reward": 0.5, "outcome_reward": 0.0, "details": {}},
            {"total_reward": 0.5, "outcome_reward": 0.0, "details": {}},
        ]
        cands = [
            {"text": "<think>concise</think>\nThe capital is Paris.", "tokens": [10, 11, 12, 13, 14]},
            {"text": "<think>bad</think>\nThe capital is Lyon.", "tokens": [20, 21, 22, 23, 24]},
        ]
        upd_scored, upd_adv = score_group_with_snr_teacher(
            user_prompt="What is the capital of France?",
            candidates=cands,
            scored=tied_scored,
            snr=SNRContext(ground_truth="Paris", task_category="open_ended"),
            teacher_scorer=lambda p: (
                "A" if p.endswith("WINNER:") and p.index("Paris.") < p.index("Lyon.")
                else ("B" if p.endswith("WINNER:") else (0.95 if "Paris." in p else 0.05))
            ),
            task_category="open_ended",
        )
        self.assertGreater(upd_scored[0]["total_reward"], upd_scored[1]["total_reward"])
        self.assertGreater(float(upd_adv[0]), float(upd_adv[1]))

        from src.snr_teacher import parse_snr_filter_args
        rem_cli = parse_snr_filter_args(["--input-jsonl", "in.jsonl", "--output-jsonl", "out.jsonl"])
        self.assertEqual(rem_cli.max_think_tokens, 384)
        grpo_py = (repo_root / "scripts" / "train_v5_grpo_jax.py").read_text(encoding="utf-8")
        self.assertIn("def parse_grpo_args(", grpo_py)
        self.assertIn("--use-snr-teacher", grpo_py)
        self.assertIn("update_ema_teacher_params(", grpo_py)
        if _iu.find_spec("jax") is not None:
            from scripts.train_v5_grpo_jax import parse_grpo_args
            grpo_args = parse_grpo_args(["--use-snr-teacher", "--snr-teacher-ema-decay", "0.995"])
            self.assertTrue(grpo_args.use_snr_teacher)
            self.assertAlmostEqual(grpo_args.snr_teacher_ema_decay, 0.995, places=6)


    def test_76_audit_remediations_remat_sandbox_and_streamer(self):
        '''Verifies selective-remat OOM escalation, bounded SPMD device_put, Py3.11 RLFP notebook, sandbox hardening, DeepSFT tool filtering, and archive exclusions.'''
        import ast as _ast
        import json as _json
        import pathlib as _pathlib
        from autotune.fallback import TrainingOOMHandler
        from scripts.build_dee_filtered_grpo_dataset import _run_python_sandbox
        from scripts.tpu_spot_runner import EXCLUDE_SUBSTRINGS

        repo_root = _pathlib.Path(__file__).resolve().parent.parent

        # 1. TrainingOOMHandler preserves 'selective' and escalates selective -> True before halving batch
        handler = TrainingOOMHandler(initial_batch_size=8, effective_batch_size=32, initial_grad_accum=4, remat="selective", verbose=False)
        self.assertEqual(handler.remat, "selective")
        bs1, ga1 = handler.handle_oom(RuntimeError("RESOURCE_EXHAUSTED: out of memory"), step=10, current_remat="selective")
        self.assertEqual((bs1, ga1), (8, 4))
        self.assertIs(handler.remat, True)
        self.assertEqual(handler.history[-1]["action"], "ENGAGE_REMAT")
        bs2, ga2 = handler.handle_oom(RuntimeError("RESOURCE_EXHAUSTED: out of memory"), step=11, current_remat=handler.remat)
        self.assertEqual((bs2, ga2), (4, 8))
        self.assertEqual(handler.history[-1]["action"], "HALVE_BATCH")

        # 2. train_v5_tpu_jax.py: no local gc shadowing, selective AutoTuner flag, bounded double-buffered queue
        trainer_py = (repo_root / "training" / "train_v5_tpu_jax.py").read_text(encoding="utf-8")
        self.assertIn('require_tuned_remat = (remat_arg == "true")', trainer_py)
        self.assertIn("maxsize=1 if spmd_mesh is not None else 3", trainer_py)
        self.assertIn("def _put_sharded(arr):", trainer_py)

        # 3. Kaggle RLFP notebook compiles cleanly under Python 3.11 AST (no nested double quotes in f-strings)
        nb = _json.loads((repo_root / "kaggle" / "CerebroSpheroid_V5_T4x2_RLFP_Candidate_Judge.ipynb").read_text(encoding="utf-8"))
        cell4_src = "".join(nb["cells"][4]["source"])
        _ast.parse(cell4_src)

        # 4. Sandbox allows pure math/trace snippets and rejects OS/network/open access
        ok_good, out_good = _run_python_sandbox("print(14 * 6)")
        self.assertTrue(ok_good)
        self.assertEqual(out_good, "84")
        ok_bad_imp, msg_bad_imp = _run_python_sandbox("import os\nprint(os.listdir('.'))")
        self.assertFalse(ok_bad_imp)
        self.assertIn("Blocked import", msg_bad_imp)
        ok_bad_open, msg_bad_open = _run_python_sandbox("print(open('/etc/passwd').read())")
        self.assertFalse(ok_bad_open)
        self.assertIn("Blocked call", msg_bad_open)

        # 5. DeepSFT midtrain streamer removes dead has_tool_calls & blocks structured tool_calls/tool role
        streamer_py = (repo_root / "src" / "rectified_streamer.py").read_text(encoding="utf-8")
        self.assertNotIn('row.get("has_tool_calls")', streamer_py)
        self.assertIn('m.get("tool_calls")', streamer_py)
        self.assertIn('"<tool_response>" not in text', streamer_py)

        # 6. tpu_spot_runner excludes secret/env files from code archive
        for secret_pat in (".env", ".pem", ".key", "kaggle.json", ".sync_token"):
            self.assertIn(secret_pat, EXCLUDE_SUBSTRINGS)

    def test_77_latest_commit_optimizations_streaming_ckpt_streamer_shell_eval(self):
        """Verifies streaming safetensors writer, cached libc trim, in-place streamer buffer, shell_outer zero-flip/scalar-carry/FP32-weights, and eval retry/stage detection."""
        import importlib.util as _iu
        import io as _io
        import pathlib as _pathlib
        import zipfile as _zf

        repo_root = _pathlib.Path(__file__).resolve().parent.parent

        # 1. checkpoint.py streams directly (no full-file encode_safetensors_bytes in save_jax_safetensors/save_jax_cloud_bundle)
        ckpt_py = (repo_root / "src" / "jax" / "checkpoint.py").read_text(encoding="utf-8")
        self.assertIn("def _write_safetensors_stream(", ckpt_py)
        self.assertIn("def _trim_libc_heap(", ckpt_py)
        self.assertIn('with zf.open(z_model, "w", force_zip64=True) as z_out:', ckpt_py)
        self.assertNotIn('payload_bytes = encode_safetensors_bytes(', ckpt_py)
        self.assertNotIn('raw_bytes = encode_safetensors_bytes(', ckpt_py)
        self.assertNotIn('opt_bytes = encode_safetensors_bytes(', ckpt_py)
        self.assertNotIn('CDLL("libc.so.6").malloc_trim(0)', ckpt_py)

        # Bit-exact verification of streaming safetensors writer when NumPy is available
        if _iu.find_spec("numpy") is not None:
            import numpy as _np
            from src.jax import checkpoint as _ckpt
            tensors = {
                "sensory.embedding.weight": _np.arange(24, dtype=_np.float32).reshape(6, 4) * 0.25,
                "core.bias": _np.array([1.0, -2.5, 3.0], dtype=_np.float32),
                "core.empty": _np.zeros((0, 4), dtype=_np.float32),
                "core.src_indices": _np.array([0, 1, 2, 3], dtype=_np.int64),
                "core.dst_indices": _np.array([4, 5, 6, 7], dtype=_np.int64),
            }
            for force_bf16, compact_int, byte_shuffle in (
                (False, False, False),
                (True, True, False),
                (True, True, True),
            ):
                expected = _ckpt.encode_safetensors_bytes(
                    tensors,
                    metadata={"step": "42", "model": "v5_micro"},
                    force_bf16=force_bf16,
                    compact_int=compact_int,
                    byte_shuffle_bf16=byte_shuffle,
                )
                buf = _io.BytesIO()
                n_written = _ckpt._write_safetensors_stream(
                    buf,
                    tensors,
                    metadata={"step": "42", "model": "v5_micro"},
                    force_bf16=force_bf16,
                    compact_int=compact_int,
                    byte_shuffle_bf16=byte_shuffle,
                )
                self.assertEqual(n_written, len(expected))
                self.assertEqual(buf.getvalue(), expected)

            with tempfile.TemporaryDirectory() as tmpdir:
                ckpt_path = os.path.join(tmpdir, "model.safetensors")
                opt_state = {
                    "step": 42,
                    "m": {"core.bias": _np.ones((3,), dtype=_np.float32)},
                }
                _ckpt.save_jax_safetensors(
                    {"sensory.embedding.weight": tensors["sensory.embedding.weight"], "core.bias": tensors["core.bias"]},
                    (tensors["core.src_indices"], tensors["core.dst_indices"]),
                    ckpt_path,
                    meta={"step": 42},
                    opt_state=opt_state,
                    bare_bf16=False,
                )
                self.assertTrue(os.path.exists(ckpt_path))
                self.assertTrue(os.path.exists(_ckpt._opt_safetensors_path(ckpt_path)))
                bundle_path = os.path.join(tmpdir, "bundle.safetensors.zip")
                _, raw_len, comp_len = _ckpt.save_jax_cloud_bundle(
                    {"sensory.embedding.weight": tensors["sensory.embedding.weight"], "core.bias": tensors["core.bias"]},
                    (tensors["core.src_indices"], tensors["core.dst_indices"]),
                    bundle_path,
                    meta={"step": 42},
                    byte_shuffle=True,
                )
                self.assertGreater(raw_len, 0)
                self.assertGreater(comp_len, 0)
                with _zf.ZipFile(bundle_path, "r") as zf_check:
                    self.assertIsNone(zf_check.testzip())

        # 2. rectified_streamer.py shifts buffer in-place and uses np.full + np.stack
        streamer_py = (repo_root / "src" / "rectified_streamer.py").read_text(encoding="utf-8")
        self.assertIn("del buf[:cur_block_size]", streamer_py)
        self.assertNotIn("buf = buf[cur_block_size:]", streamer_py)
        self.assertIn("p_arr = np.full((cur_batch_size, 1), self.bos_token_id, dtype=np.int32)", streamer_py)
        self.assertNotIn("batch_prompts.append(", streamer_py)

        # 3. v5_model.py shell_outer avoids BF16 shell weight round-trip, unused [N_tok, D] sp_init, h_src_rev flip copy, and identity gather
        model_py = (repo_root / "src" / "jax" / "v5_model.py").read_text(encoding="utf-8")
        self.assertNotIn("sf_shell_w_dt =", model_py)
        self.assertNotIn("sp_shell_w_dt =", model_py)
        self.assertNotIn("h_src_rev[::-1]", model_py)
        self.assertIn("else jnp.zeros((), dtype=jnp.float32)", model_py)
        self.assertIn("h_src_kn[(k_src_keep_so - 1) - sel_src_so]", model_py)
        self.assertIn("h_src_kn[(k_src_keep_so - 1) - tr_src_so]", model_py)
        self.assertIn("if _dyn_inv_perm_so is not None:", model_py)

        # 4. train_v5_tpu_jax.py handles deep_reasoning/case-insensitive midtrain and retries empty deferred eval fetch
        trainer_py = (repo_root / "training" / "train_v5_tpu_jax.py").read_text(encoding="utf-8")
        self.assertIn('_ds_eval_lower in ("deep_reasoning", "reasoning")', trainer_py)
        self.assertIn('if eval_batches:\n                            eval_split_pending = False', trainer_py)
        self.assertIn("had_prev_eval = bool(eval_batches)", trainer_py)

    def test_78_deliberation_cycles_mask_prerotate_remat_and_bos_fastpath(self):
        """Verify deliberate_cycles_jax masks padded prompt tokens, pre-rotates keys once,
        fast-paths unmasked L_kv==1 BOS probes, wires use_remat, and documents unused flag."""
        import pathlib

        repo_root = pathlib.Path(__file__).resolve().parent.parent
        v5_py = (repo_root / "src" / "jax" / "v5_model.py").read_text(encoding="utf-8")
        kv_py = (repo_root / "src" / "jax" / "kv_generation.py").read_text(encoding="utf-8")
        cfg_py = (repo_root / "src" / "v5_config.py").read_text(encoding="utf-8")

        # 1. deliberate_cycles_jax signature explicitly accepts attn_mask & use_remat (AST check)
        import ast

        v5_tree = ast.parse(v5_py)
        delib_fn = next(
            (n for n in v5_tree.body if isinstance(n, ast.FunctionDef) and n.name == "deliberate_cycles_jax"),
            None,
        )
        self.assertIsNotNone(delib_fn, "deliberate_cycles_jax not found in src/jax/v5_model.py")
        delib_args = [a.arg for a in delib_fn.args.args]
        self.assertIn("attn_mask", delib_args)
        self.assertIn("use_remat", delib_args)
        self.assertIn("if attn_mask is not None and attn_mask.shape[-1] == L_kv:", v5_py)
        self.assertIn("scores = jnp.where(attn_mask, scores, -1e4)", v5_py)
        self.assertIn("use_remat=use_remat,", v5_py)
        self.assertEqual(v5_py.count("attn_mask=prompt_valid,\n            use_remat=use_remat,"), 2)

        # 2. Probe keys pre-rotated once outside thinking loop + unmasked L_kv==1 BOS fast-path
        self.assertIn("_probe_keys_r = apply_rope(_p_keys, jnp.arange(_probe_L_kv, dtype=jnp.int32)", v5_py)
        self.assertIn("if L_kv == 1 and attn_mask is None:", v5_py)
        self.assertIn("retrieved = _probe_values[:, :, 0, :].astype(curr_s.dtype).reshape(B, D)", v5_py)

        # 3. kv_generation.py passes delib_valid / prompt_valid into all 3 deliberate_cycles_jax calls
        self.assertEqual(kv_py.count("attn_mask=delib_valid,"), 2)
        self.assertIn("attn_mask=prompt_valid,", kv_py)

        # 4. Unused deliberation_oscillation_halt flag clearly marked (kept for backward compatibility)
        self.assertIn("Deprecated/unused placeholder kept for config backward compatibility", cfg_py)

    def test_79_multi_cycle_shell_outer_fused_delib_and_bf16_router(self):
        """Verify multi-cycle training speedups: BF16 MXU shortcut router, fused deliberate_step
        projections, per-cycle checkpointing, and multi-cycle shell_outer with BPTT cutoff."""
        import pathlib

        repo_root = pathlib.Path(__file__).resolve().parent.parent
        v5_py = (repo_root / "src" / "jax" / "v5_model.py").read_text(encoding="utf-8")

        # 1. BF16 MXU shortcut router in _apply_shortcut_tracts (zero FP32 [B, T, D] copy)
        self.assertIn('router_w_dt = params["core.shortcut_router.weight"].astype(st_dtype)', v5_py)
        self.assertNotIn('h_src_all.astype(jnp.float32), router_w', v5_py)

        # 2. Fused SwiGLU / connector projections in deliberate_step
        self.assertIn("_fuse_ds_gv = (_mp_ds <= 1) and use_swiglu", v5_py)
        self.assertIn("phi_gv_ds = jnp.concatenate([phi_w_gate, phi_w_val], axis=-1)", v5_py)
        self.assertIn("intra_gv_ds = jnp.concatenate([intra_w_gate, intra_w_val], axis=-1)", v5_py)

        # 3. Per-cycle checkpointing in _per_token_delib_cycles_jax + raised multi-cycle max_local_bt
        self.assertIn("_step_fn_mc = jax.checkpoint(_step_once) if use_remat else _step_once", v5_py)
        self.assertIn("couple_fn = jax.checkpoint(_couple_step) if (use_remat and _n_delib_cpl <= 1) else _couple_step", v5_py)
        self.assertIn("if use_remat and _n_delib_cpl > 1:", v5_py)
        self.assertIn("max_local_bt = max_local_bt * 4", v5_py)

        # 4. Multi-cycle shell_outer enabled for thinking_cycles > 1 with thinking_bptt_cycles support
        self.assertNotIn('and (int(getattr(config, "thinking_cycles", 1)) <= 1)', v5_py)
        self.assertIn("def _mc_cycle(curr_kn, cyc_idx):", v5_py)
        self.assertIn("bptt_cut_so = (n_delib_so - raw_bptt_so)", v5_py)
        self.assertIn("mc_state_kn = lax.stop_gradient(mc_state_kn)", v5_py)

    def test_80_prefill_deliberation_uses_all_pretokens(self):
        """Verify causal prefill & Best-of-N prefill deliberate over all valid pre-tokens
        in full_prompt_deliberation=True mode and match BOS-only training_rollout (with
        step-0 silence slot at L_mem+1 and causal prompt tail at L_mem+2..L_mem+L) in
        full_prompt_deliberation=False mode."""
        import pathlib

        repo_root = pathlib.Path(__file__).resolve().parent.parent
        kv_py = (repo_root / "src" / "jax" / "kv_generation.py").read_text(encoding="utf-8")

        self.assertEqual(kv_py.count("delib_kv = (k_buf[:, :, : L_mem + L, :], v_buf[:, :, : L_mem + L, :])"), 2)
        self.assertEqual(kv_py.count("delib_valid = valid_buf[:, :, :, : L_mem + L]"), 2)
        self.assertEqual(kv_py.count("delib_kv = (k_buf[:, :, : L_mem + 1, :], v_buf[:, :, : L_mem + 1, :])"), 2)
        self.assertEqual(kv_py.count("delib_valid = valid_buf[:, :, :, : L_mem + 1]"), 2)
        self.assertEqual(kv_py.count("pos_offset=L_mem + 2,"), 2)
        self.assertIn("p_bucket = 1 if L == 1 else _select_static_bucket(L, prompt_buckets)", kv_py)

    def test_81_preshifted_slot0_and_pipeline_fixes(self):
        """Verify feedback_is_shifted=True preserves real slot-0 tokens via lax.cond
        while retaining the safe_feed[:, 1:] fast path, and verify stale pipeline assertions are updated."""
        import pathlib
        repo_root = pathlib.Path(__file__).resolve().parent.parent
        v5_py = (repo_root / "src" / "jax" / "v5_model.py").read_text(encoding="utf-8")
        self.assertLess(len(v5_py.splitlines()), 5000)
        self.assertIn("safe_feed[:, 1:]", v5_py)
        self.assertIn("def _enc_shifted_sil0(_):", v5_py)
        self.assertIn("def _enc_shifted_full(_):", v5_py)
        self.assertIn("def _enc_shifted_one(_):", v5_py)
        self.assertIn("lax.cond(jnp.all(prev_tokens[:, 0] < 0), _enc_shifted_sil0, _enc_shifted_full, None)", v5_py)

        pipe_py = (repo_root / "tests" / "test_jax_v5_pipeline.py").read_text(encoding="utf-8")
        self.assertIn("cfg.use_sync_inward_cascade = False", pipe_py)
        self.assertIn('"Multi-CPU Engine: Local-SGD (2 devices x 2 local steps = +4 steps/round)"', pipe_py)
        self.assertIn("rad = _compute_radial_profile_jax(cfg.num_shells, config=cfg, dtype=jnp.float32)", pipe_py)
        self.assertIn("cfg.mot_balance_loss_weight = 0.0", pipe_py)
        self.assertIn("abs(actual_loss - analytical_loss) < 5e-5", pipe_py)

    def test_82_midtrain_phase2_multitoken_prompts(self):
        """Verify midtrain_phase2 wires multi-token left-padded prompts, ChatML+<think>-boosted
        mixture, honest prompt/target slot accounting, and cross-stage reset_step_counter."""
        import pathlib
        repo_root = pathlib.Path(__file__).resolve().parent.parent
        rs_py = (repo_root / "src" / "rectified_streamer.py").read_text(encoding="utf-8")
        self.assertIn("self.prompt_len = max(1, int(prompt_len))", rs_py)
        self.assertIn('if _stage_low in ("midtrain_phase2", "midtrain_p2", "midtraining_phase2", "midtraining_p2"):', rs_py)
        self.assertIn('"deepsft": 0.30 if in_cooldown else 0.25', rs_py)
        self.assertIn("cur_block_size = (cur_prompt_len + cur_target_len) if cur_prompt_len > 1 else cur_target_len", rs_py)
        self.assertIn("short_prompt_lens = tuple(c for c in (1, 4, 16, 32, 64, 128, 256) if c < cur_prompt_len)", rs_py)
        self.assertIn("p_arr[seq_i, cur_prompt_len - 1] = self.bos_token_id", rs_py)
        self.assertIn("p_arr[seq_i, cur_prompt_len - real_p :] = chunk[cur_prompt_len - real_p : cur_prompt_len]", rs_py)
        self.assertIn('"deepsft": "DeepSFT"', rs_py)

        tr_py = (repo_root / "training" / "train_v5_tpu_jax.py").read_text(encoding="utf-8")
        self.assertIn('is_midtrain_p2 = _ds_lower in _mid_p2_aliases', tr_py)
        self.assertIn("args.prompt_len = min(512, max(64, int(args.total_window) // 8))", tr_py)
        self.assertIn("args.target_tokens = 4_000_000_000", tr_py)
        self.assertIn("parsed.target_tokens_explicit = any(", tr_py)
        self.assertIn('pad_token_id=(getattr(tokenizer, "pad_token_id", 0) or 0)', tr_py)
        self.assertIn("if is_pretrain_source and not is_midtrain_p2:", tr_py)
        self.assertIn("dummy_prompt_len = args.prompt_len if is_midtrain_p2 else", tr_py)
        self.assertIn("eval_prompt_len = int(args.prompt_len) if is_midtrain_p2 else 1", tr_py)
        self.assertIn("_is_cross_stage_seed = bool(_ckpt_sync_model and sync_model_name", tr_py)
        self.assertIn("if existing_preset_step > 0 and not _is_cross_stage_seed:", tr_py)


if __name__ == "__main__":
    unittest.main()






