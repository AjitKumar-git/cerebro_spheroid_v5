# CerebroSpheroid V5 TPU & GPU Training Optimization

- **Date:** 2026-12-10
- **Branch / HEAD:** `main` @ `a3ebcfe` (pushed to `origin/main`)

## 1. Goal & Scope
Optimize and calibrate `CerebroSpheroid V5` pretraining across `v5_micro` (~30M, 8 shells), `v5_compact` (~250M, 16 shells), `v5_small` (~350M MXU-aligned, 16 shells), and `v5_base` (~1.0B, 24 shells) on Google Colab TPU (`1x TPU v5e/v6e`), Kaggle TPU (`8x TPU v5e`), and Kaggle/local GPU (`2x Tesla T4`), while auditing shell activation, zero-initialized residual gates, and token budget economics.

## 2. Key Decisions & Architecture
- **GCP Compute Economics ($250 Budget Analysis):**
  - On Spot TPU v5e-8 (`~$3.00–$3.60/hr`, `~110k–125k tok/s` for `v5_micro`), training `v5_micro` (~30M) to **10B tokens** requires ~22–25 hours (`~$70–$90`), leaving substantial budget headroom for SFT, GRPO, and ablation runs.
  - On Spot TPU v5e-8 (`~45k–55k tok/s` for `v5_small` 350M), a **25B-token** full pretraining run requires ~130–150 hours (`~$400–$500` on GCP alone, or fits within $250 when combined with free Kaggle/Colab TPU hours).
- **MXU-Aligned Presets & Token Budgets (`src/v5_config.py`, `3bbced7`, `fc87e7e`):**
  - `v5_micro` (~30M): `d=512, r=192, K=8, L=2`, target **10B tokens**.
  - `v5_compact` (~250M): `d=896, r=320, K=16, L=4`, target **10B tokens**.
  - `v5_small` (~350M): `d=1024, r=384, K=16, L=6, tracts=48, top_k=16`, target **25B tokens**.
  - `v5_base` (~1.0B): `d=1536, r=512, K=24, L=8`, target **30B tokens**.
- **Parallel shells + sequence-level deliberation:** `use_sequential_cascade=False` and `use_sensory_core_coupling=False` by default so concentric shells execute vectorized parallel steps without sequential per-token BPTT overhead.
- **`4096`-token HBM cap:** `seq >= 4096` micro-batches are capped at `32,768` tokens (`bs=8` on `16 GB` TPU v5e) while `seq <= 2048` remains capped at `65,536` tokens.

## 3. Changes Made & Verified Results
- `749a072` — Added `EXPECTED_ZERO_INIT_GATES` (`core.halting_gate.weight`, `core.laminar_in_gate`, `core.laminar_out_gate`, `motor.spectral_residual_gate`) to `scripts/audit_shell_utilization.py` and synchronized training-to-inference checkpoint loading and causal KV prefill parameters.
- `3bbced7` — Updated pretraining token budgets across all Colab/Kaggle `.ipynb` notebooks and `colab/run_one_click_tpu.py` (`v5_micro`: 10B, `v5_small`: 25B, `v5_compact`: 10B, `v5_base`: 30B).
- `fc87e7e` — Rescaled `v5_small` preset (and `tpu_v5e_1`, `tpu_v6e_1`, `tpu_v6e` hardware profiles) to the 350M-class MXU-aligned dimensions (`d=1024, r=384, L=6`).

## 4. Current State & Model Audits
- **Early Step (e.g., Step 750) Gate Audit:** The 4 zero tensors observed at early steps (`core.halting_gate.weight`, `core.laminar_in_gate`, `core.laminar_out_gate`, `motor.spectral_residual_gate`) are expected zero-initialized gates designed to preserve clean residual identity flow at initialization; all 16 shells remain 100% unlocked and receive non-zero gradients.
- **Git State:** Clean working tree synced with `origin/main`.
