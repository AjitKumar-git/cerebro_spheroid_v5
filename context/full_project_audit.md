# Full Project Audit

- **Date:** 2026-12-10
- **Branch / HEAD:** `main` @ `a3ebcfe` (synced with `origin/main`)

## 1. Goal & Scope
Maintain an exhaustive architectural, training-vs-inference compatibility, data engineering, static analysis, and security audit across the `cerebro_spheroid_v5` repository; enforce strict `AGENTS.md` invariants (zero `README.md` files, zero Google Drive dependencies, bare BF16 weight uploads, SmolLM2 4-stage curriculum parity, 100% unlocked concentric shells, SCMER regularizer, and `#![forbid(unsafe_code)]` across the Rust DEE crate); align model presets and token budgets for TPU/GPU compute; and ensure all ingested DeepCode/DeepWeb/DeepMath/DeepSynth data passes deterministic structural and compiler validation.

## 2. Key Decisions & Architecture
- **1:1 Training-vs-Inference Compatibility (`749a072`):**
  - `src/jax/checkpoint.py`: `load_v5_checkpoint_into_torch` dynamically derives `num_shells`, `num_sensory_layers`, `use_centralized_readout`, `use_shell_tap`, `use_sensory_core_coupling`, `use_sequential_cascade`, and `preserve_shell_norm_clamp` directly from serialized tensor keys and shapes so trained checkpoints load into PyTorch without manual flag overrides.
  - `src/jax/quantize.py` & `src/jax/v5_model.py`: Preserved `top_k_resonance` and `preserve_shell_norm_clamp` during INT8/INT4 quantization and guarded `_encode_sensory_cached_step` when `use_sensory_core_coupling=True`.
  - `src/jax/eval_runtime.py`, `src/knowledge_inference_harness.py`, `eval/run_benchmark.py`: Forwarded `top_k_resonance` and `preserve_shell_norm_clamp` in causal KV prefill and switched default deliberation mode from `"auto"` to `"adaptive"` to match trained halting-gate calibration.
- **Rescaled Model Presets & Token Budgets (`749a072`, `3bbced7`, `fc87e7e`):**
  - `v5_micro` (`38M active / 41M total`): `surface_dim=384, radial_dim=192, num_shells=8, num_heads=6, num_sensory_layers=4, num_shortcut_tracts=24, top_k_tracts=12` — target budget **10B tokens**.
  - `v5_small` (`304M active / 338M total`, 350M-class MXU-aligned): `surface_dim=1024, radial_dim=384, num_shells=16, num_heads=8, num_sensory_layers=6, num_shortcut_tracts=48, top_k_tracts=16` — `~115k tok/s` on v5e-8 (`~28B–32B tokens` in $250 / ~75 hrs Spot; `~6.5B` Chinchilla target), target budget **25B tokens**.
  - `v5_compact` (`1.14B active / 1.34B total`, rescaled 1B-class high-MFU tier): `surface_dim=2048, radial_dim=768, num_shells=16, num_heads=16, num_sensory_layers=6, num_shortcut_tracts=64, top_k_tracts=16` — `~36k tok/s` on v5e-8 (`~9B–10.5B tokens` in $250 Spot; `~23B` Chinchilla target), target budget **10B tokens**.
  - `v5_base` (`3.31B active / 4.29B total`, rescaled 4.3B flagship tier): `surface_dim=3072, radial_dim=1024, num_shells=20, num_heads=24, num_sensory_layers=10, num_shortcut_tracts=128, top_k_tracts=24` — `~12k tok/s` on v5e-8 (`~66B` Chinchilla target), target budget **30B tokens**.
  - `v5_large` (`8.24B active / 10.49B total`, 10B-class pod tier): `surface_dim=4096, radial_dim=1536, num_shells=28, num_heads=32, num_sensory_layers=16, num_shortcut_tracts=160, top_k_tracts=32`.
- **Rust DEE Engine Hardening & Multi-Language Compiler Checks (`0abeb11`, `d954a52`, `a3ebcfe`):**
  - Enforced `#![forbid(unsafe_code)]` across `tools/dee/src/lib.rs` and `tools/dee/src/main.rs` with zero `unsafe` blocks anywhere in `tools/dee/src/`.
  - Added cross-batch persistent MinHash LSH state (`PersistentLshState` / `--lsh-state`), benchmark canary & AI-slop decontamination (`PurgeReason::BenchmarkContaminationOrAiSlop`), comment-prefixed code detection (`is_code_document`), and domain-aware code/math curriculum routing (`estimate_code_grade_level`, `estimate_math_grade_level`).
  - Added lightweight compiler & syntax validation across all 8 DeepCode languages (`python`, `rust`, `typescript`, `javascript`, `go`, `cpp`, `c`, `java`) in both `tools/dee/src/code_validator.rs` and `deploy/kaggle/{deepcode_builder,tool_dataset}/deepcode_builder.py` (including in-memory `ast.parse` for Python).

## 3. Recent Commits & Verified Results
- `a3ebcfe` — **Multi-Language DeepCode Compiler & Syntax Validation:** Added 8-language detection, backtick template/raw string handling, git merge-conflict rejection, Python `ast.parse`, and per-language grammar checks across Rust DEE `CodeValidator` and Python `deepcode_builder.py`.
- `d954a52` — **Zero-Unsafe Rust DEE Invariant:** Removed `unsafe` block from `pedagogical_scorer.rs`, added `#![forbid(unsafe_code)]` to `lib.rs` and `main.rs`, and expanded `test_09_rust_dee_zero_unsafe_and_no_readme_invariant` across all `.rs` files.
- `0abeb11` — **DEE Cross-Batch LSH, Curriculum Routing & Decontamination:** Added `PersistentLshState` (`--lsh-state`), code/math grade estimators, benchmark canary filter, and CSV header filtering across all 8 Kaggle dataset builders.
- `fc87e7e` — **350M `v5_small` Preset:** Rescaled `v5_small` (and `tpu_v5e_1`, `tpu_v6e_1`, `tpu_v6e` hardware profiles) to the 350M-class MXU-aligned configuration (`d=1024, r=384, L=6, K=16`).
- `3bbced7` — **Token Budget Alignment:** Updated Colab/Kaggle notebooks and `colab/run_one_click_tpu.py` token budgets (`v5_micro`: 10B, `v5_small`: 25B, `v5_compact`: 10B, `v5_base`: 30B).
- `749a072` — **Training-Inference Compatibility Audit:** Synchronized checkpoint shape inference, quantization flags, causal KV prefill parameters, and shell utilization auditing (`scripts/audit_shell_utilization.py`).
- **Verification Suite Passed:**
  - `python3 -m unittest tests/test_dee_and_hf_audit_fixes.py tests/test_security_and_audit_fixes.py tests/test_identity_sanitizer.py`

## 4. Current State & Next Steps
- **Git State:** `main` synced with `origin/main` (`AjitKumar-git/cerebro_spheroid_v5.git`).
- **All-Zero Early Gate Note:** At early pretraining steps (e.g., step 750), `core.halting_gate.weight`, `core.laminar_in_gate`, `core.laminar_out_gate`, and `motor.spectral_residual_gate` are expected zero-initialized identity/residual gates (`scripts/audit_shell_utilization.py` classifies them under `expected_zero_init_gates` rather than dead weights).
- **Next Steps:**
  1. Re-compile and upload the updated `dee` binary to Kaggle dataset `ajitsheoran/deepweb-builder-tool` when refreshing Kaggle CPU builder workers.
  2. Continue `v5_micro` (10B budget) / `v5_small` (350M, 25B budget) pretraining and monitor shell utilization via `scripts/audit_shell_utilization.py`.
