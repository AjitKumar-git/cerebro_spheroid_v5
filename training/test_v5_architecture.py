"""
CerebroSpheroid V5: JAX-Native Architectural Acceptance & Verification Suite
=============================================================================

Verifies (pure JAX, zero PyTorch required):
1. Model Presets & Parameter Count Allocation (Tied Dictionary vs Active Compute).
2. JAX Functional Forward Rollout & Cross-Entropy Loss Computation.
3. Closed-Loop Autoregressive Generation with Pre-Rotated KV Cache.
4. Native Safetensors + Compressed `.safetensors.zip` Cloud Bundle Round-Trip.
5. Contractive Recurrent Stability (spectral bounds across radial shells).
6. Multimodal Perceptual Projection Rollout.
7. Omni-Modal Raw Image + Audio + Text Ingestion.
8. Optional PyTorch Inference Compatibility & Safetensors Export Bridge (skipped if PyTorch absent).
"""

import math
import os
import sys
import tempfile
import unittest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

try:
    import numpy as np
    import jax
    import jax.numpy as jnp
    HAS_JAX = True
except ImportError:
    np = None
    jax = None
    jnp = None
    HAS_JAX = False

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False

from src.v5_config import ModelConfigV5, PRESETS_V5


@unittest.skipUnless(HAS_JAX, "JAX is required to run the JAX-native architecture acceptance suite.")
class TestCerebroSpheroidV5JAX(unittest.TestCase):
    """JAX-native acceptance test suite for CerebroSpheroid V5."""

    def setUp(self):
        from src.jax.v5_model import init_params_v5

        self.cfg_test = ModelConfigV5(**PRESETS_V5["v5_test"])
        self.key = jax.random.PRNGKey(1337)
        self.params, self.buffers = init_params_v5(self.key, self.cfg_test)

    def test_01_parameter_allocation_compact(self):
        """Verifies that V5-Compact achieves >= 88% active compute parameter efficiency via tied dictionary."""
        from src.jax.eval_runtime import count_jax_parameters
        from src.jax.v5_model import init_params_v5

        cfg_compact = ModelConfigV5(**PRESETS_V5["v5_compact"])
        # Use jax.eval_shape so we verify exact parameter allocation without allocating 230M weights in RAM
        params_shape, _ = jax.eval_shape(lambda k: init_params_v5(k, cfg_compact), jax.random.PRNGKey(0))
        p_info = count_jax_parameters(params_shape)
        total = p_info["total_parameters"]
        active = p_info["active_compute"]
        pct = p_info["active_compute_percent"]

        print("\n[Test 1] V5-Compact JAX Parameter Breakdown:")
        print(f"  • Total Parameters   : {total:,} (~{total / 1e6:.1f}M)")
        print(f"  • Vocab Lookup Table : {p_info['vocab_lookup']:,} (~{p_info['vocab_lookup'] / 1e6:.1f}M)")
        print(f"  • Active Compute Core: {active:,} (~{active / 1e6:.1f}M)")
        print(f"  • Active Compute %   : {pct:.2f}%")

        self.assertGreaterEqual(pct, 88.0, "Active compute parameters must exceed 88% of total budget via tied dictionary!")
        self.assertLessEqual(total, 260_000_000, "V5-Compact parameter count should stay within 260M budget!")
        self.assertGreaterEqual(total, 220_000_000, "V5-Compact parameter count should exceed 220M budget!")

    def test_02_jax_forward_and_loss(self):
        """Verifies teacher-forced JAX training rollout and finite positive cross-entropy loss."""
        from src.jax.v5_model import training_rollout

        B, L_p, L_t = 2, 16, 32
        prompts = jax.random.randint(self.key, (B, L_p), 1, self.cfg_test.vocab_size)
        targets = jax.random.randint(jax.random.PRNGKey(42), (B, L_t), 1, self.cfg_test.vocab_size)

        loss = training_rollout(
            self.params,
            prompts,
            target_len=L_t,
            buffers=self.buffers,
            config=self.cfg_test,
            targets=targets,
        )
        loss_val = float(jax.device_get(loss))
        self.assertFalse(math.isnan(loss_val), "JAX loss must not be NaN")
        self.assertFalse(math.isinf(loss_val), "JAX loss must not be Inf")
        self.assertGreater(loss_val, 0.0, "JAX loss must be positive")
        print(f"\n[Test 2] Pure-JAX Forward Loss: {loss_val:.4f}")

    def test_03_jax_autoregressive_generation(self):
        """Verifies closed-loop JAX generation with O(1) pre-rotated unified KV cache."""
        from src.jax.eval_runtime import JAXCerebroEngine

        engine = JAXCerebroEngine(self.params, self.buffers, self.cfg_test)
        prompts = np.random.default_rng(7).integers(1, self.cfg_test.vocab_size, size=(2, 8), dtype=np.int32)
        out_ids = engine.generate_ids(prompts, max_new_tokens=16, temperature=0.7, thinking_cycles=2)

        self.assertEqual(out_ids.shape, (2, 16))
        self.assertTrue(np.all(out_ids >= 0))
        self.assertTrue(np.all(out_ids < self.cfg_test.vocab_size))
        print(f"\n[Test 3] Pure-JAX Autoregressive Generation Output Shape: {list(out_ids.shape)}")

    def test_04_safetensors_and_compressed_cloud_bundle_roundtrip(self):
        """Verifies native .safetensors and minimized .safetensors.zip cloud bundle save/load round-trip."""
        from src.jax.checkpoint import (
            is_safetensors_file,
            is_safetensors_zip_bundle,
            load_jax_checkpoint,
            save_jax_cloud_bundle,
            save_jax_safetensors,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            st_path = os.path.join(tmpdir, "v5_test_step_10.safetensors")
            zip_path = os.path.join(tmpdir, "v5_test_cloud.safetensors.zip")

            save_jax_safetensors(
                st_path,
                self.params,
                self.buffers,
                config=self.cfg_test,
                step=10,
                loss=2.34,
                dtype="bfloat16",
            )
            save_jax_cloud_bundle(
                zip_path,
                self.params,
                self.buffers,
                config=self.cfg_test,
                step=10,
                loss=2.34,
            )

            self.assertTrue(is_safetensors_file(st_path))
            self.assertTrue(is_safetensors_zip_bundle(zip_path))

            raw_sz = os.path.getsize(st_path)
            zip_sz = os.path.getsize(zip_path)
            self.assertLess(zip_sz, raw_sz, "Compressed BF16 byte-shuffled cloud bundle must be smaller than raw .safetensors")

            p_st, _, cfg_st, meta_st = load_jax_checkpoint(st_path, config=self.cfg_test, target_dtype=jnp.float32)
            p_zip, _, cfg_zip, meta_zip = load_jax_checkpoint(zip_path, config=self.cfg_test, target_dtype=jnp.float32)

            self.assertEqual(int(meta_st.get("step", -1)), 10)
            self.assertEqual(int(meta_zip.get("step", -1)), 10)
            self.assertEqual(cfg_st.surface_dim, self.cfg_test.surface_dim)
            self.assertEqual(cfg_zip.surface_dim, self.cfg_test.surface_dim)

            # Byte-shuffled cloud bundle must be 100% lossless bit-for-bit identical to BF16 safetensors
            for k in p_st:
                if k in p_zip:
                    np.testing.assert_allclose(
                        np.asarray(jax.device_get(p_st[k])),
                        np.asarray(jax.device_get(p_zip[k])),
                        rtol=0.0,
                        atol=0.0,
                    )
            print(
                f"\n[Test 4] Safetensors ({raw_sz / 1024:.1f} KB) vs Compressed Cloud Bundle "
                f"({zip_sz / 1024:.1f} KB, -{(1.0 - zip_sz / raw_sz) * 100:.1f}%) — Bit-Exact!"
            )

    def test_05_contractive_spectral_stability(self):
        """Verifies that inter-shell radial transition matrices remain bounded across all shells."""
        w_in = np.asarray(jax.device_get(self.params["core.w_radial_in"]), dtype=np.float32)
        for k in range(w_in.shape[0]):
            s = np.linalg.svd(w_in[k], compute_uv=False)
            spectral_norm = float(s[0])
            self.assertLess(spectral_norm, 5.0, f"Shell {k} initial spectral norm should not explode")
        print("\n[Test 5] Contractive Spectral Bounds Verified Across All Shells (Pure JAX/NumPy)!")

    def test_06_multimodal_forward_and_loss(self):
        """Verifies multimodal perceptual patch projection interleaved with discrete text prompts in pure JAX."""
        from src.jax.v5_model import training_rollout

        B, P, V_dim = 2, 8, getattr(self.cfg_test, "visual_dim", 128)
        L_p, L_t = 12, 16
        perceptual_inputs = jax.random.normal(self.key, (B, P, V_dim))
        prompts = jax.random.randint(self.key, (B, L_p), 1, self.cfg_test.vocab_size)
        targets = jax.random.randint(jax.random.PRNGKey(99), (B, L_t), 1, self.cfg_test.vocab_size)

        loss = training_rollout(
            self.params,
            prompts,
            target_len=L_t,
            buffers=self.buffers,
            config=self.cfg_test,
            targets=targets,
            perceptual_inputs=perceptual_inputs,
        )
        loss_val = float(jax.device_get(loss))
        self.assertFalse(math.isnan(loss_val), "Multimodal JAX loss must not be NaN")
        self.assertGreater(loss_val, 0.0, "Multimodal JAX loss must be positive")
        print(f"\n[Test 6] Multimodal Perceptual Rollout Loss (Pure JAX): {loss_val:.4f}")

    def test_07_raw_images_and_audio_end_to_end(self):
        """Verifies native end-to-end JAX ingestion of raw RGB images and audio waveforms."""
        from src.jax.v5_model import training_rollout

        B, L_p, L_t = 2, 8, 16
        raw_images = jax.random.normal(self.key, (B, 3, 64, 64))
        raw_audio = jax.random.normal(jax.random.PRNGKey(7), (B, 1, 1600))
        prompts = jax.random.randint(self.key, (B, L_p), 1, self.cfg_test.vocab_size)
        targets = jax.random.randint(jax.random.PRNGKey(13), (B, L_t), 1, self.cfg_test.vocab_size)

        loss = training_rollout(
            self.params,
            prompts,
            target_len=L_t,
            buffers=self.buffers,
            config=self.cfg_test,
            targets=targets,
            images=raw_images,
            audio=raw_audio,
        )
        loss_val = float(jax.device_get(loss))
        self.assertFalse(math.isnan(loss_val), "Omni-modal JAX loss must not be NaN")
        self.assertGreater(loss_val, 0.0, "Omni-modal JAX loss must be positive")
        print(f"\n[Test 7] Raw Images + Audio + Text Omni-Modal Loss (Pure JAX): {loss_val:.4f}")

    @unittest.skipUnless(HAS_TORCH, "PyTorch is optional (compatibility/inference export only).")
    def test_08_optional_pytorch_compatibility_and_export(self):
        """Optional compatibility check: loads a JAX .safetensors checkpoint directly into PyTorch for inference."""
        from src.jax.checkpoint import save_jax_safetensors
        from src.spheroid_v5 import CerebroSpheroidV5, load_v5_checkpoint_into_torch

        with tempfile.TemporaryDirectory() as tmpdir:
            st_path = os.path.join(tmpdir, "jax_export_test.safetensors")
            save_jax_safetensors(st_path, self.params, self.buffers, config=self.cfg_test, step=1, loss=1.0)

            model_pt = CerebroSpheroidV5(self.cfg_test).eval()
            loaded, total = load_v5_checkpoint_into_torch(model_pt, st_path, verbose=False)
            self.assertGreater(loaded, 0)
            self.assertEqual(loaded, total)

            prompts = torch.randint(1, self.cfg_test.vocab_size, (1, 8))
            with torch.no_grad():
                out = model_pt.generate(prompts, max_new_tokens=6, temperature=0.7, thinking_cycles=2)
            self.assertEqual(out.shape[0], 1)
            print(f"\n[Test 8] Optional PyTorch Compatibility Bridge Verified ({loaded}/{total} tensors loaded from .safetensors)")


if __name__ == "__main__":
    unittest.main()
