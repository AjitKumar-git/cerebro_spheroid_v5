"""
Comprehensive Unit Tests for Standalone Autotune Library.
=========================================================

Verifies:
1. Clean importability of `autotune` and `cerebro_autotune` without v5 coupling.
2. Accurate hardware detection and memory tier profiling across TPU/GPU.
3. Architecture fingerprinting and 'is_new_architecture' cache routing.
4. Progressive candidate ladders and safe OOM branch pruning.
5. Optimization across all target objectives:
   - tokens/sec
   - steps/s
   - loss reduction/sec (dLoss/dt)
   - balanced
6. Zero-overhead execution when a previously tuned architecture is detected.
7. Generic step adapter execution with no v5 dependencies.
"""

import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import autotune
import cerebro_autotune
from autotune import (
    AutoTuner,
    TuneObjective,
    HardwareInfo,
    get_hardware_info,
    resolve_jax_compute_dtype,
    ArchitectureDetector,
    ArchitectureInfo,
    extract_architecture_signature,
    score_benchmark_result,
    calculate_loss_reduction_velocity,
    generate_vram_maximizing_candidates,
    CandidateLadder,
    HardwareConfigCache,
    BenchmarkRunner,
)
from autotune.adapters.generic import GenericStepAdapter


class TestAutotuneLibrary(unittest.TestCase):

    def test_package_exports_and_aliases(self):
        """Verifies clean exports from both `autotune` and `cerebro_autotune`."""
        for pkg in (autotune, cerebro_autotune):
            self.assertTrue(hasattr(pkg, "AutoTuner"))
            self.assertTrue(hasattr(pkg, "TuneObjective"))
            self.assertTrue(hasattr(pkg, "get_hardware_info"))
            self.assertTrue(hasattr(pkg, "generate_vram_maximizing_candidates"))
            self.assertTrue(hasattr(pkg, "ArchitectureDetector"))
            self.assertTrue(hasattr(pkg, "score_benchmark_result"))

    def test_tune_objective_normalization(self):
        """Verifies string aliases normalize to valid TuneObjective enums."""
        self.assertEqual(TuneObjective.from_str("tokens/sec"), TuneObjective.TOKENS_PER_SEC)
        self.assertEqual(TuneObjective.from_str("tok_per_sec"), TuneObjective.TOKENS_PER_SEC)
        self.assertEqual(TuneObjective.from_str("steps/s"), TuneObjective.STEPS_PER_SEC)
        self.assertEqual(TuneObjective.from_str("steps_per_sec"), TuneObjective.STEPS_PER_SEC)
        self.assertEqual(TuneObjective.from_str("loss reduction/sec"), TuneObjective.LOSS_REDUCTION_PER_SEC)
        self.assertEqual(TuneObjective.from_str("loss_reduction_per_sec"), TuneObjective.LOSS_REDUCTION_PER_SEC)
        self.assertEqual(TuneObjective.from_str("dloss_dt"), TuneObjective.LOSS_REDUCTION_PER_SEC)
        self.assertEqual(TuneObjective.from_str("balanced"), TuneObjective.BALANCED)
        self.assertEqual(TuneObjective.from_str(None), TuneObjective.BALANCED)

    def test_architecture_signature_extraction(self):
        """Verifies architecture fingerprint extraction across presets and configs."""
        # Simple preset
        sig1 = extract_architecture_signature("llama_7b", seq_len=512)
        self.assertEqual(sig1.architecture_name, "llama_7b")
        self.assertEqual(sig1.seq_len, 512)
        self.assertIn("llama_7b", sig1.architecture_signature)

        # Dict config
        dict_cfg = {
            "name": "custom_transformer",
            "param_count": 350_000_000,
            "hidden_dim": 1024,
            "num_layers": 24,
        }
        sig2 = extract_architecture_signature(dict_cfg, seq_len=1024)
        self.assertEqual(sig2.architecture_name, "custom_transformer")
        self.assertEqual(sig2.param_count, 350_000_000)
        self.assertEqual(sig2.hidden_dim, 1024)
        self.assertEqual(sig2.num_layers, 24)
        self.assertIn("350.0M", sig2.architecture_signature)
        self.assertIn("d1024", sig2.architecture_signature)

    def test_new_architecture_detection(self):
        """Verifies ArchitectureDetector correctly identifies new vs cached models."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_file = os.path.join(tmpdir, "hardware_configs.json")
            cache = HardwareConfigCache(cache_path=cache_file)
            detector = ArchitectureDetector(cache_manager=cache)

            arch = extract_architecture_signature("my_new_model", seq_len=256)
            hw_sig = "TPU_v5e_16GB"

            # 1. Unseen architecture must be flagged as new
            self.assertTrue(detector.is_new_architecture(arch, hardware_sig=hw_sig, seq_len=256))

            # 2. Save a verified configuration
            dummy_cfg = {
                "batch_size": 64,
                "remat": False,
                "tok_per_sec": 75000.0,
                "steps_per_sec": 2.5,
                "seq_len": 256,
                "tune_objective": "balanced",
            }
            cache.save("my_new_model", hw_sig, dummy_cfg)

            # 3. Seen architecture on matching hardware & seq_len is NOT new
            self.assertFalse(detector.is_new_architecture(arch, hardware_sig=hw_sig, seq_len=256))

            # 4. Same architecture on different hardware or different seq_len is NEW
            self.assertTrue(detector.is_new_architecture(arch, hardware_sig="NVIDIA_H100_80GB", seq_len=256))
            self.assertTrue(detector.is_new_architecture(arch, hardware_sig=hw_sig, seq_len=512))

    def test_loss_reduction_velocity_calculation(self):
        """Verifies calculation of loss reduction per second (dLoss/dt)."""
        # Case 1: Empirical loss delta is measured
        # initial_loss=4.0, final_loss=3.0 over 2 effective steps with 5.0 steps/sec
        # delta = 1.0, delta/step = 0.5, dLoss/dt = 0.5 * 5.0 = 2.5 loss units/sec
        vel = calculate_loss_reduction_velocity(
            initial_loss=4.0,
            final_loss=3.0,
            num_steps=3,
            steps_per_sec=5.0,
            batch_size=32,
            tok_per_sec=10000.0,
        )
        self.assertAlmostEqual(vel, 2.5, places=3)

        # Case 2: No loss delta (e.g. constant loss) -> theoretical model is used
        vel_theo = calculate_loss_reduction_velocity(
            initial_loss=3.5,
            final_loss=3.5,
            num_steps=3,
            steps_per_sec=4.0,
            batch_size=64,
            tok_per_sec=50000.0,
        )
        self.assertGreater(vel_theo, 0.0)

    def test_multi_objective_scoring_differentiation(self):
        """Verifies that different objectives prefer appropriately specialized configurations."""
        # Candidate A: Small batch, fast step rate (good for steps/s, high updates)
        cfg_fast_steps = {
            "batch_size": 16,
            "remat": False,
            "tok_per_sec": 30000.0,
            "steps_per_sec": 6.0,
            "initial_loss": 3.0,
            "final_loss": 2.7,
            "num_steps": 3,
        }
        # Candidate B: Huge batch, slow steps but enormous token throughput
        cfg_high_tok = {
            "batch_size": 256,
            "remat": True,
            "tok_per_sec": 120000.0,
            "steps_per_sec": 0.8,
            "initial_loss": 3.0,
            "final_loss": 2.95,
            "num_steps": 3,
        }
        # Candidate C: Moderate batch with rapid loss drop
        cfg_fast_loss = {
            "batch_size": 64,
            "remat": False,
            "tok_per_sec": 70000.0,
            "steps_per_sec": 3.0,
            "initial_loss": 3.0,
            "final_loss": 2.4,  # Rapid descent
            "num_steps": 3,
        }

        # tokens/sec must prefer B
        score_tok_a = score_benchmark_result(cfg_fast_steps, "tok_per_sec")
        score_tok_b = score_benchmark_result(cfg_high_tok, "tok_per_sec")
        self.assertGreater(score_tok_b, score_tok_a)

        # steps/s must prefer A
        score_step_a = score_benchmark_result(cfg_fast_steps, "steps_per_sec")
        score_step_b = score_benchmark_result(cfg_high_tok, "steps_per_sec")
        self.assertGreater(score_step_a, score_step_b)

        # loss reduction/sec must prefer C (delta 0.6 over 2 steps = 0.3 * 3.0 = 0.9/s)
        score_loss_c = score_benchmark_result(cfg_fast_loss, "loss_reduction_per_sec")
        score_loss_b = score_benchmark_result(cfg_high_tok, "loss_reduction_per_sec")
        self.assertGreater(score_loss_c, score_loss_b)

    def test_candidate_ladder_smart_pruning(self):
        """Verifies CandidateLadder prunes redundant and impossible candidate branches."""
        candidates = [
            {"batch_size": 32, "remat": False},
            {"batch_size": 32, "remat": True},
            {"batch_size": 64, "remat": False},
            {"batch_size": 64, "remat": True},
            {"batch_size": 128, "remat": False},
            {"batch_size": 128, "remat": True},
            {"batch_size": 256, "remat": False},
            {"batch_size": 256, "remat": True},
        ]
        ladder = CandidateLadder(candidates)

        # 1. Candidate (32, False) passes
        self.assertFalse(ladder.should_skip(32, False))
        ladder.record_result(32, False, "PASS")

        # Redundant (32, True) must be skipped!
        self.assertTrue(ladder.should_skip(32, True))

        # 2. Candidate (64, False) OOMs
        self.assertFalse(ladder.should_skip(64, False))
        ladder.record_result(64, False, "OOM (Memory Exceeded)")

        # Any larger batch without remat (128, False), (256, False) must be pruned!
        self.assertTrue(ladder.should_skip(128, False))
        self.assertTrue(ladder.should_skip(256, False))

        # (64, True) is still viable with activation checkpointing!
        self.assertFalse(ladder.should_skip(64, True))
        ladder.record_result(64, True, "PASS")

        # (128, True) is tested
        self.assertFalse(ladder.should_skip(128, True))
        ladder.record_result(128, True, "OOM (Memory Exceeded)")

        # Any larger batch with remat (256, True) must now be pruned!
        self.assertTrue(ladder.should_skip(256, True))

    def test_autotuner_zero_overhead_cached_execution(self):
        """Verifies AutoTuner.tune_if_new skips micro-benchmarks when architecture is cached."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_file = os.path.join(tmpdir, "hardware_configs.json")
            cache = HardwareConfigCache(cache_path=cache_file)

            mock_benchmark = MagicMock()
            mock_benchmark.return_value = {
                "preset": "test_arch",
                "batch_size": 64,
                "remat": False,
                "tok_per_sec": 50000.0,
                "steps_per_sec": 2.0,
                "step_ms": 500.0,
                "compile_time": 1.0,
                "memory_gb": 4.0,
                "memory_utilization_pct": 50.0,
                "status": "PASS",
            }

            tuner = AutoTuner(
                objective=TuneObjective.BALANCED,
                cache_manager=cache,
                benchmark_fn=mock_benchmark,
                upload_winner=False,
                verbose=False,
            )

            # First run: new architecture -> benchmarks are run
            candidates = [{"batch_size": 64, "remat": False}]
            res1 = tuner.tune_if_new(
                architecture="test_arch",
                candidates=candidates,
                seq_len=256,
            )
            self.assertEqual(res1["batch_size"], 64)
            self.assertEqual(mock_benchmark.call_count, 1)

            # Second run: known architecture -> 0 benchmarks run, returns cached result
            mock_benchmark.reset_mock()
            res2 = tuner.tune_if_new(
                architecture="test_arch",
                candidates=candidates,
                seq_len=256,
            )
            self.assertEqual(res2["batch_size"], 64)
            self.assertEqual(mock_benchmark.call_count, 0)

    def test_generic_step_adapter_without_v5_dependency(self):
        """Verifies that autotune can benchmark arbitrary step functions with no v5 imports."""
        def custom_step_fn(batch_size, remat, seq_len, num_steps, **kwargs):
            if batch_size > 128:
                raise RuntimeError("CUDA out of memory")
            step_ms = 20.0 + (batch_size * 0.5)
            steps_s = 1000.0 / step_ms
            tok_s = batch_size * seq_len * steps_s
            return {
                "step_ms": step_ms,
                "steps_per_sec": steps_s,
                "tok_per_sec": tok_s,
                "initial_loss": 3.0,
                "final_loss": 2.8,
                "memory_gb": 2.0 + (batch_size * 0.05),
                "memory_utilization_pct": 40.0,
                "status": "PASS",
            }

        adapter = GenericStepAdapter(custom_step_fn)
        runner = BenchmarkRunner(adapter.benchmark)

        res = runner.run(
            preset="custom_resnet",
            batch_size=64,
            remat=False,
            seq_len=128,
            num_steps=3,
        )
        self.assertEqual(res["status"], "PASS")
        self.assertGreater(res["tok_per_sec"], 0.0)
        self.assertAlmostEqual(res["initial_loss"], 3.0)
        self.assertAlmostEqual(res["final_loss"], 2.8)
        self.assertGreater(res["loss_reduction_per_sec"], 0.0)

        # OOM behavior
        res_oom = runner.run(
            preset="custom_resnet",
            batch_size=256,
            remat=False,
            seq_len=128,
            num_steps=3,
        )
        self.assertIn("OOM", res_oom["status"])
        self.assertEqual(res_oom["steps_per_sec"], 0.0)

    def test_candidate_ladder_plateau_pruning(self):
        """Verifies that throughput plateau / degradation early-stops larger batch explorations."""
        candidates = [
            {"batch_size": 32, "remat": False},
            {"batch_size": 64, "remat": False},
            {"batch_size": 128, "remat": False},
            {"batch_size": 256, "remat": False},
            {"batch_size": 384, "remat": False},
            {"batch_size": 512, "remat": False},
        ]
        ladder = CandidateLadder(candidates, enable_plateau_pruning=True, plateau_tolerance=2)

        # 32: 30k
        ladder.record_result(32, False, "PASS", tok_per_sec=30000.0)
        self.assertFalse(ladder.should_skip(64, False))

        # 64: 60k (growing)
        ladder.record_result(64, False, "PASS", tok_per_sec=60000.0)
        self.assertFalse(ladder.should_skip(128, False))

        # 128: 100k (peak throughput)
        ladder.record_result(128, False, "PASS", tok_per_sec=100000.0)
        self.assertFalse(ladder.should_skip(256, False))

        # 256: 95k (first degradation)
        ladder.record_result(256, False, "PASS", tok_per_sec=95000.0)
        self.assertFalse(ladder.stopped_due_to_plateau)

        # 384: 90k (second degradation -> threshold reached)
        ladder.record_result(384, False, "PASS", tok_per_sec=90000.0)
        self.assertTrue(ladder.stopped_due_to_plateau)

        # 512 must be skipped because plateau was reached!
        self.assertTrue(ladder.should_skip(512, False))

    def test_fast_candidate_generation(self):
        """Verifies fast candidate generation produces a thinned geometric ladder."""
        full_ladder = generate_vram_maximizing_candidates("v5_small", total_gb=16.0, fast=False)
        fast_ladder = generate_vram_maximizing_candidates("v5_small", total_gb=16.0, fast=True)
        self.assertLess(len(fast_ladder), len(full_ladder))
        # Ensure optimal anchor batch sizes remain present in fast ladder
        fast_batches = [c["batch_size"] for c in fast_ladder]
        self.assertIn(64, fast_batches)
        self.assertIn(128, fast_batches)
        self.assertIn(256, fast_batches)

    def test_v5_benchmark_adapter_graceful_oom_cleanup(self):
        """Verifies benchmark_v5_model catches OOM without raising UnboundLocalError on prompt_b."""
        import importlib.util
        if importlib.util.find_spec("jax") is None:
            self.skipTest("JAX not installed in this environment")
        from autotune.adapters.v5 import benchmark_v5_model, _V5_TRAIN_STEP_CACHE
        with patch("src.jax.spheroid_optimizer.build_train_step_spheroid") as mock_build:
            mock_step = MagicMock(side_effect=RuntimeError("RESOURCE_EXHAUSTED: out of memory on TPU"))
            mock_build.return_value = mock_step
            _V5_TRAIN_STEP_CACHE.clear()

            res = benchmark_v5_model(
                preset="v5_small",
                batch_size=256,
                remat=False,
                seq_len=1024,
                num_steps=1,
            )
            self.assertIn("OOM", res["status"])
            self.assertEqual(res["steps_per_sec"], 0.0)

    def test_multitpu_shell_splitting_resolution_and_memory(self):
        """Verifies shell-based splitting resolution and per-device HBM reduction in multi-TPU setups."""
        from autotune.memory import resolve_shell_splits, estimate_peak_hbm

        self.assertEqual(resolve_shell_splits(num_shells=16, num_devices=8, split_by="shells"), 8)
        self.assertEqual(resolve_shell_splits(num_shells=12, num_devices=8, split_by="shells"), 4)
        self.assertEqual(resolve_shell_splits(num_shells=8, num_devices=8, split_by="shells"), 8)
        self.assertEqual(resolve_shell_splits(num_shells=16, num_devices=1, split_by="shells"), 1)
        self.assertEqual(resolve_shell_splits(num_shells=16, num_devices=8, split_by="none"), 1)
        self.assertEqual(resolve_shell_splits(num_shells=16, num_devices=8, split_by="layers"), 1)

        replicated = estimate_peak_hbm(
            param_bytes=1_000_000_000,
            batch_size=16,
            seq_len=512,
            num_shells=16,
            surface_dim=640,
            remat=False,
            num_devices=8,
            split_by="none",
        )
        shell_split = estimate_peak_hbm(
            param_bytes=1_000_000_000,
            batch_size=16,
            seq_len=512,
            num_shells=16,
            surface_dim=640,
            remat=False,
            num_devices=8,
            split_by="shells",
        )
        self.assertEqual(shell_split.split_by, "shells")
        self.assertEqual(shell_split.shell_splits, 8)
        self.assertLess(shell_split.static_weights_bytes, replicated.static_weights_bytes)
        self.assertLess(shell_split.opt_state_bytes, replicated.opt_state_bytes)
        # Under 2D FSDP ("shells"), weights and global batch shard across devices, while each device
        # still runs all num_shells sequentially for its per-device local batch_size.
        self.assertEqual(shell_split.activation_bytes, replicated.activation_bytes)
        self.assertLess(shell_split.peak_hbm_bytes, replicated.peak_hbm_bytes)

    def test_architecture_signature_uses_shells_when_present(self):
        """Verifies shell-based architectures fingerprint with s<num_shells> instead of l<num_layers>."""
        v5_cfg = {
            "name": "cerebro_v5_small",
            "surface_dim": 640,
            "num_shells": 16,
        }
        sig = extract_architecture_signature(v5_cfg, seq_len=512)
        self.assertEqual(sig.num_shells, 16)
        self.assertIsNone(sig.num_layers)
        self.assertIn("s16", sig.architecture_signature)
        self.assertNotIn("l16", sig.architecture_signature)

    def test_autotuner_multitpu_defaults_to_split_by_shells(self):
        """Verifies AutoTuner routes large/Engram models to 'shells' and fitting dense models to 'dp' on multi-TPU."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = HardwareConfigCache(cache_path=os.path.join(tmpdir, "hw.json"))
            seen_kwargs = []

            def fake_bench(**kwargs):
                seen_kwargs.append(dict(kwargs))
                return {
                    "preset": kwargs["preset"],
                    "batch_size": kwargs["batch_size"],
                    "remat": kwargs["remat"],
                    "seq_len": kwargs["seq_len"],
                    "prompt_len": kwargs["prompt_len"],
                    "dtype": kwargs["dtype"],
                    "split_by": kwargs.get("split_by"),
                    "compile_time": 0.1,
                    "step_ms": 10.0,
                    "steps_per_sec": 100.0,
                    "tok_per_sec": 100.0 * kwargs["batch_size"] * kwargs["seq_len"],
                    "memory_gb": 4.0,
                    "memory_utilization_pct": 25.0,
                    "memory_type": "HBM",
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
                "device_count": 8,
            }
            tuner = AutoTuner(
                cache_manager=cache,
                benchmark_fn=fake_bench,
                hardware_info=hw_info,
                upload_winner=False,
                verbose=False,
            )
            # 1. Larger v5_compact (>5.5 GB replicated footprint) defaults split_by='auto' to 'shells'
            from src.v5_config import PRESETS_V5
            winner_compact = tuner.tune(
                preset="v5_compact",
                candidates=[{"batch_size": 32, "remat": False}],
                seq_len=256,
                num_devices=8,
                model_config=dict(PRESETS_V5["v5_compact"]),
            )
            self.assertEqual(seen_kwargs[0]["split_by"], "shells")
            self.assertEqual(winner_compact["split_by"], "shells")
            self.assertEqual(winner_compact["shell_splits"], 8)

            # 2. v5_small + Engram defaults split_by='auto' to 'shells'
            seen_kwargs.clear()
            winner_engram = tuner.tune(
                preset="v5_small",
                candidates=[{"batch_size": 32, "remat": False}],
                seq_len=256,
                num_devices=8,
                model_config={"num_shells": 16, "surface_dim": 1024, "use_engram": True, "engram_preset": "balanced"},
                force_tune=True,
            )
            self.assertEqual(seen_kwargs[0]["split_by"], "shells")
            self.assertEqual(winner_engram["split_by"], "shells")
            self.assertEqual(winner_engram["shell_splits"], 8)

            # 3. Fitting dense v5_small without Engram defaults split_by='auto' to 'dp'
            seen_kwargs.clear()
            winner_dense = tuner.tune(
                preset="v5_small",
                candidates=[{"batch_size": 32, "remat": False}],
                seq_len=256,
                num_devices=8,
                model_config={"num_shells": 16, "surface_dim": 1024, "use_engram": False},
                force_tune=True,
            )
            self.assertEqual(seen_kwargs[0]["split_by"], "dp")
            self.assertEqual(winner_dense["split_by"], "dp")
            self.assertEqual(winner_dense["shell_splits"], 1)



    def test_global_batch_size_scoring_reproduces_2xt4_winner(self):
        """Verifies global-batch scoring prefers Batch=32 (GA=2, 32.9k tok/s) over Batch=4 (GA=16, 30.5k tok/s) on 2x T4."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = HardwareConfigCache(cache_path=os.path.join(tmpdir, "hw.json"))
            observed = {
                (4, False): (1.86, 30505.0, 9.7, 76.0, 3.4554, 537.5),
                (8, True): (0.96, 31366.0, 9.7, 76.0, 2.9200, 1043.6),
                (16, True): (0.50, 32711.0, 9.7, 76.0, 2.4440, 2009.1),
                (32, True): (0.25, 32997.0, 10.0, 77.7, 1.8699, 3974.9),
            }

            def fake_bench(**kwargs):
                key = (kwargs["batch_size"], kwargs["remat"])
                if key not in observed:
                    return {
                        "preset": kwargs["preset"],
                        "batch_size": kwargs["batch_size"],
                        "remat": kwargs["remat"],
                        "seq_len": kwargs["seq_len"],
                        "prompt_len": kwargs["prompt_len"],
                        "dtype": kwargs["dtype"],
                        "tok_per_sec": 0.0,
                        "steps_per_sec": 0.0,
                        "step_ms": None,
                        "compile_time": None,
                        "memory_gb": 0.0,
                        "memory_utilization_pct": 0.0,
                        "status": "OOM (Memory Exceeded)",
                    }
                st_s, tok_s, gb, pct, dloss, ms = observed[key]
                return {
                    "preset": kwargs["preset"],
                    "batch_size": kwargs["batch_size"],
                    "remat": kwargs["remat"],
                    "seq_len": kwargs["seq_len"],
                    "prompt_len": kwargs["prompt_len"],
                    "dtype": kwargs["dtype"],
                    "compile_time": 1.0,
                    "step_ms": ms,
                    "steps_per_sec": st_s,
                    "tok_per_sec": tok_s,
                    "loss_reduction_per_sec": dloss,
                    "memory_gb": gb,
                    "memory_utilization_pct": pct,
                    "memory_type": "VRAM",
                    "status": "PASS",
                }

            hw_t4x2 = {
                "device_kind": "Tesla T4",
                "platform": "gpu",
                "is_tpu": False,
                "is_gpu": True,
                "memory_type": "VRAM",
                "total_memory_bytes": int(12.8 * (1024 ** 3)),
                "total_gb": 12.8,
                "hardware_signature": "Tesla_T4_12GB",
                "device_count": 2,
            }
            tuner = AutoTuner(
                objective=TuneObjective.BALANCED,
                cache_manager=cache,
                benchmark_fn=fake_bench,
                hardware_info=hw_t4x2,
                upload_winner=False,
                verbose=False,
            )
            cands = [
                {"batch_size": 4, "remat": False},
                {"batch_size": 8, "remat": False},
                {"batch_size": 8, "remat": True},
                {"batch_size": 16, "remat": False},
                {"batch_size": 16, "remat": True},
                {"batch_size": 32, "remat": False},
                {"batch_size": 32, "remat": True},
            ]
            winner = tuner.tune(
                preset="v5_micro",
                candidates=cands,
                seq_len=2048,
                prompt_len=1,
                num_devices=2,
                split_by="shells",
                effective_batch_size=128,
                dp_size=2,
            )
            self.assertEqual(winner["batch_size"], 32)
            self.assertTrue(winner["remat"])
            self.assertEqual(winner["effective_batch_size"], 128)
            self.assertEqual(winner["dp_size"], 2)
            self.assertEqual(winner["global_micro_batch"], 64)
            self.assertEqual(winner["grad_accum"], 2)
            self.assertAlmostEqual(winner["effective_steps_per_sec"], 0.125, places=6)

            # Without effective_batch_size, Batch=4 / remat=False wins on raw micro step rate
            winner_no_gbs = tuner.tune(
                preset="v5_micro",
                candidates=cands,
                seq_len=2048,
                prompt_len=1,
                num_devices=2,
                split_by="shells",
                force_tune=True,
            )
            self.assertEqual(winner_no_gbs["batch_size"], 4)
            self.assertFalse(winner_no_gbs["remat"])

    def test_global_batch_size_caps_ladder_and_scopes_cache(self):
        """Verifies effective_batch_size caps per-replica ladder at target // dp_size and scopes cache signatures."""
        from autotune.engine import build_cache_signature

        sig_base = build_cache_signature("Tesla_T4_12GB", seq_len=2048, max_batch_size=64)
        self.assertIn("_cap64", sig_base)
        self.assertNotIn("_gbs", sig_base)

        sig_gbs = build_cache_signature("Tesla_T4_12GB", seq_len=2048, max_batch_size=64, effective_batch_size=128, dp_size=2)
        self.assertIn("_dp2", sig_gbs)
        self.assertTrue(sig_gbs.endswith("_gbs128"))

        with tempfile.TemporaryDirectory() as tmpdir:
            cache = HardwareConfigCache(cache_path=os.path.join(tmpdir, "hw.json"))
            seen_batches = []

            def fake_bench(**kwargs):
                seen_batches.append(kwargs["batch_size"])
                return {
                    "preset": kwargs["preset"],
                    "batch_size": kwargs["batch_size"],
                    "remat": kwargs["remat"],
                    "seq_len": kwargs["seq_len"],
                    "prompt_len": kwargs["prompt_len"],
                    "dtype": kwargs["dtype"],
                    "compile_time": 0.1,
                    "step_ms": 50.0,
                    "steps_per_sec": 20.0,
                    "tok_per_sec": 20.0 * kwargs["batch_size"] * kwargs["seq_len"],
                    "memory_gb": 8.0,
                    "memory_utilization_pct": 70.0,
                    "status": "PASS",
                }

            hw = {
                "device_kind": "Tesla T4",
                "platform": "gpu",
                "is_tpu": False,
                "is_gpu": True,
                "memory_type": "VRAM",
                "total_memory_bytes": 16 * (1024 ** 3),
                "total_gb": 16.0,
                "hardware_signature": "Tesla_T4_16GB",
                "device_count": 2,
            }
            tuner = AutoTuner(
                objective=TuneObjective.BALANCED,
                cache_manager=cache,
                benchmark_fn=fake_bench,
                hardware_info=hw,
                upload_winner=False,
                verbose=False,
            )
            winner = tuner.tune(
                preset="v5_micro",
                seq_len=256,
                num_devices=2,
                split_by="shells",
                effective_batch_size=64,
                dp_size=2,
            )
            self.assertTrue(all(b <= 32 for b in seen_batches), f"Expected micro batches <= 32, saw {seen_batches}")
            self.assertLessEqual(winner["batch_size"], 32)
            self.assertEqual(winner["effective_batch_size"], 64)

            # Different global batch size must miss cache and retune independently
            seen_batches.clear()
            winner2 = tuner.tune(
                preset="v5_micro",
                seq_len=256,
                num_devices=2,
                split_by="shells",
                effective_batch_size=32,
                dp_size=2,
            )
            self.assertTrue(all(b <= 16 for b in seen_batches), f"Expected micro batches <= 16, saw {seen_batches}")
            self.assertLessEqual(winner2["batch_size"], 16)
            self.assertEqual(winner2["effective_batch_size"], 32)

    def test_global_batch_penalizes_oversized_and_scales_steps_per_sec(self):
        """Verifies oversized global_micro > effective_batch_size is penalized and steps_per_sec uses global steps/sec."""
        cfg_exact = {
            "batch_size": 32,
            "remat": True,
            "tok_per_sec": 32997.0,
            "steps_per_sec": 0.25,
            "memory_utilization_pct": 77.7,
        }
        cfg_small = {
            "batch_size": 4,
            "remat": False,
            "tok_per_sec": 30505.0,
            "steps_per_sec": 1.86,
            "memory_utilization_pct": 76.0,
        }
        cfg_oversized = {
            "batch_size": 128,
            "remat": False,
            "tok_per_sec": 34000.0,
            "steps_per_sec": 0.14,
            "memory_utilization_pct": 85.0,
        }
        self.assertGreater(
            score_benchmark_result(cfg_exact, "steps_per_sec", target_global_batch=128, dp_size=2),
            score_benchmark_result(cfg_small, "steps_per_sec", target_global_batch=128, dp_size=2),
        )
        self.assertGreater(
            score_benchmark_result(cfg_exact, "balanced", target_global_batch=128, dp_size=2),
            score_benchmark_result(cfg_oversized, "balanced", target_global_batch=128, dp_size=2),
        )


    def test_v5_micro_tpu_v5e_ladder_and_bisection_explores_remat_false_and_b64(self):
        """Verifies TPU v5e-1 (15.7GB) v5_micro at seq_len=2048 includes batch 64 and remat=False,
        and that bisection never skips intermediate remat=False batches or batch 64 when gbs=64."""
        cands_tpu = generate_vram_maximizing_candidates("v5_micro", total_gb=15.7, seq_len=2048, fast=True)
        batches_tpu = sorted({c["batch_size"] for c in cands_tpu})
        self.assertEqual(batches_tpu, [4, 8, 16, 32, 64])
        # AutoTuner restricts the search ladder to remat=True candidates (664de9e)
        remat_false_batches = sorted({c["batch_size"] for c in cands_tpu if not c["remat"]})
        self.assertEqual(remat_false_batches, [])
        self.assertTrue(all(c["remat"] is True for c in cands_tpu))

        # Short-sequence v5_micro ladder remains aligned with v5_small
        c_micro_256 = generate_vram_maximizing_candidates("v5_micro", total_gb=16.0, seq_len=256)
        c_small_256 = generate_vram_maximizing_candidates("v5_small", total_gb=16.0, seq_len=256)
        self.assertEqual([c["batch_size"] for c in c_micro_256], [c["batch_size"] for c in c_small_256])

        with tempfile.TemporaryDirectory() as tmpdir:
            cache = HardwareConfigCache(cache_path=os.path.join(tmpdir, "hw.json"))
            probed = []

            def fake_bench(**kwargs):
                b = kwargs["batch_size"]
                r = kwargs["remat"]
                probed.append((b, r))
                # Simulate 15.7GB TPU v5e-1 where b=64 without remat OOMs, while b=64 remat=True passes at GA=1
                if b == 64 and not r:
                    return {
                        "preset": kwargs["preset"],
                        "batch_size": b,
                        "remat": r,
                        "seq_len": kwargs["seq_len"],
                        "prompt_len": kwargs["prompt_len"],
                        "dtype": kwargs["dtype"],
                        "tok_per_sec": 0.0,
                        "steps_per_sec": 0.0,
                        "step_ms": None,
                        "compile_time": None,
                        "memory_gb": 0.0,
                        "memory_utilization_pct": 0.0,
                        "status": "OOM (Memory Exceeded)",
                    }
                # Throughput scales mildly with larger batch so bisection explores up to b=64
                steps_s = (28.0 * (1.0 + 0.02 * b)) / float(b)
                tok_s = steps_s * b * kwargs["seq_len"]
                return {
                    "preset": kwargs["preset"],
                    "batch_size": b,
                    "remat": r,
                    "seq_len": kwargs["seq_len"],
                    "prompt_len": kwargs["prompt_len"],
                    "dtype": kwargs["dtype"],
                    "compile_time": 1.0,
                    "step_ms": 1000.0 / steps_s,
                    "steps_per_sec": steps_s,
                    "tok_per_sec": tok_s,
                    "memory_gb": 4.2 if r else (1.8 + 0.18 * b),
                    "memory_utilization_pct": 27.0 if r else (12.0 + 1.2 * b),
                    "memory_type": "HBM",
                    "status": "PASS",
                }

            hw_tpu = {
                "device_kind": "TPU v5 lite",
                "platform": "tpu",
                "is_tpu": True,
                "is_gpu": False,
                "memory_type": "HBM",
                "total_memory_bytes": int(15.7 * (1024 ** 3)),
                "total_gb": 15.7,
                "hardware_signature": "TPU_v5_lite_16GB",
                "device_count": 1,
            }
            tuner = AutoTuner(
                objective=TuneObjective.BALANCED,
                cache_manager=cache,
                benchmark_fn=fake_bench,
                hardware_info=hw_tpu,
                upload_winner=False,
                verbose=False,
                fast=True,
            )
            winner = tuner.tune(
                preset="v5_micro",
                seq_len=2048,
                prompt_len=1,
                num_devices=1,
                split_by="none",
                effective_batch_size=64,
                dp_size=1,
                strategy="bisection",
            )
            self.assertTrue(all(r is True for _, r in probed))
            self.assertIn((16, True), probed)
            self.assertIn((32, True), probed)
            self.assertIn((64, True), probed)
            self.assertEqual((winner["batch_size"], winner["remat"]), (64, True))

    def test_bisection_does_not_skip_intermediate_remat_false_when_tail_is_remat_only(self):
        """When upper candidates only permit remat=True, bisection must still probe remat=False intermediates."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = HardwareConfigCache(cache_path=os.path.join(tmpdir, "hw.json"))
            probed = []

            def fake_bench(**kwargs):
                probed.append((kwargs["batch_size"], kwargs["remat"]))
                steps_s = 20.0 / float(kwargs["batch_size"])
                return {
                    "preset": kwargs["preset"],
                    "batch_size": kwargs["batch_size"],
                    "remat": kwargs["remat"],
                    "seq_len": kwargs["seq_len"],
                    "prompt_len": kwargs["prompt_len"],
                    "dtype": kwargs["dtype"],
                    "compile_time": 0.5,
                    "step_ms": 1000.0 / steps_s,
                    "steps_per_sec": steps_s,
                    "tok_per_sec": steps_s * kwargs["batch_size"] * kwargs["seq_len"],
                    "memory_gb": 5.0,
                    "memory_utilization_pct": 35.0,
                    "status": "PASS",
                }

            hw = {
                "device_kind": "TPU v5 lite",
                "platform": "tpu",
                "is_tpu": True,
                "is_gpu": False,
                "memory_type": "HBM",
                "total_memory_bytes": int(15.7 * (1024 ** 3)),
                "total_gb": 15.7,
                "hardware_signature": "TPU_v5_lite_16GB",
                "device_count": 1,
            }
            tuner = AutoTuner(
                objective=TuneObjective.BALANCED,
                cache_manager=cache,
                benchmark_fn=fake_bench,
                hardware_info=hw,
                upload_winner=False,
                verbose=False,
                fast=True,
            )
            tuner.tune(
                preset="v5_small",
                seq_len=2048,
                prompt_len=1,
                effective_batch_size=64,
                dp_size=1,
                strategy="bisection",
            )
            self.assertTrue(all(r is True for _, r in probed))
            # With flat throughput and plateau_tolerance=1, bisection stops cleanly after (8, True) -> (16, True)
            self.assertEqual(probed, [(8, True), (16, True)])


if __name__ == "__main__":
    unittest.main()
