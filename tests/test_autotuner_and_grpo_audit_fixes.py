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

        # 2. Outer checkpointed _couple_step must pass use_remat=False into deliberate_step (no nested double-remat)
        self.assertIn(
            'st_out = deliberate_step(params, coupled, buffers, config=config, mesh=mesh, use_remat=False)',
            v5_src,
        )
        self.assertIn(
            'max_local_bt = 512 if num_shells >= 32 else (1024 if num_shells >= 16 else 2048)',
            v5_src,
        )

        # 3. Shell-outer per-token core coupling fast path & linear shell_tap folding
        self.assertIn("def _run_shell_outer_block(", v5_src)
        self.assertIn("def _shell_outer_step(", v5_src)
        self.assertIn("shell_body = jax.checkpoint(_shell_outer_step) if use_remat else _shell_outer_step", v5_src)
        self.assertIn("def _tracts_and_readout(", v5_src)
        self.assertIn('jnp.einsum("bmtd,mde->bmte", h_src, tr_w_so)', v5_src)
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
        with open("cerebro_spheroid_v5/training/train_v5_tpu_jax.py" if os.path.exists("cerebro_spheroid_v5/training/train_v5_tpu_jax.py") else "training/train_v5_tpu_jax.py", "r", encoding="utf-8") as f:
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
            v5_src = f.read()

        # 2. Extract and execute pure-Python answer & skeleton helpers directly from v5_model.py AST
        tree = ast.parse(v5_src)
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
        self.assertIn("lax.scan(shell_body, s_top_out, shell_scan_xs_so)", v5_src)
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
        self.assertIn("full_prompt_deliberation=is_sft and (not raw_prompt)", er_src)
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

        # 3. should_auto_use_replicated_dp routes v5_small (338M) FP16 on 2x T4 to DP-SPMD,
        #    while keeping TPU and larger v5_compact (1.34B) on FSDP ('shells')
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
        self.assertFalse(
            should_auto_use_replicated_dp(
                small_params, num_devices=8, device_hbm_gb=16.0, backend="TPU", dtype_str="bfloat16", mp_size=1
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
        # ZeRO-1 opt_state + ZeRO-2 grad_accum sharding + AOT warmup compilation
        self.assertIn("opt_shard = build_opt_state_sharding_tree(sample_opt_jit, mesh, replicated_params=False)", opt_src)
        self.assertIn("grad_shard = build_param_sharding_tree(sample_params, mesh, replicated_params=False)", opt_src)
        self.assertIn("spmd_step.aot_compile = aot_compile", opt_src)
        self.assertIn("spmd_step.clear_compiled =", opt_src)

        with open(os.path.join(repo_root, "src", "jax", "v5_model.py"), "r", encoding="utf-8") as f:
            v5_src = f.read()
        self.assertIn("if jnp.dtype(target_dtype).itemsize >= 4:", v5_src)

        with open(os.path.join(repo_root, "training", "train_v5_tpu_jax.py"), "r", encoding="utf-8") as f:
            trainer_src = f.read()
        self.assertIn('os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.88")', trainer_src)
        self.assertIn("replicated_params=use_replicated_dp_spmd", trainer_src)
        self.assertIn("spmd_train_step_anneal.aot_compile(", trainer_src)
        self.assertIn("_spmd_recovery_backup", trainer_src)
        self.assertIn("opt_state = shard_opt_state(opt_state, spmd_mesh, replicated_params=False)", trainer_src)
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


if __name__ == "__main__":
    unittest.main()



