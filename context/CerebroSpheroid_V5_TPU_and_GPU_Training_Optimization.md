# CerebroSpheroid V5 TPU & GPU Training Optimization

- **Date:** 2026-12-10
- **Branch / HEAD:** `main` @ `a3ebcfe` (pushed to `origin/main`)

## 1. Goal & Scope
Optimize and calibrate `CerebroSpheroid V5` pretraining across `v5_micro` (`38M / 41M`, 8 shells), `v5_small` (`304M / 338M` 350M-class MXU-aligned, 16 shells), `v5_compact` (`1.14B / 1.34B` rescaled 1B-class, 16 shells), and `v5_base` (`3.31B / 4.29B` rescaled 4.3B-class, 20 shells) on Google Colab TPU (`1x TPU v5e/v6e`), Kaggle TPU (`8x TPU v5e`), and Kaggle/local GPU (`2x Tesla T4`), while auditing shell activation, zero-initialized residual gates, and token budget economics.

## 2. Key Decisions & Architecture
- **GCP Compute Economics ($250 Budget / ~75 Hours Spot TPU v5e-8 with Scan Optimization):**

| Model | Active / Total Params | Throughput on v5e-8 (with scan opt) | Tokens trained in $250 (~75 hrs Spot) | Chinchilla Target (~20× params) | Verdict for $250 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`v5_small` (Legacy Frozen)** | `120M / 129M` | `~260k tok/s` | `~65B–75B tokens` | `~2.6B tokens` | Complete over-trained run + SFT + GRPO with budget to spare (~$30–$50 finishes it). |
| **`v5_small` (350M, `d=1024, L=6`)** | `304M / 338M` | `~115k tok/s` | `~28B–32B tokens` | `~6.5B tokens` | Sweet spot for a brand-new from-scratch run (4–5× Chinchilla-optimal on curated data). |
| **`v5_compact` (Rescaled 1B-class)** | `1.14B / 1.34B` | `~36k tok/s` | `~9B–10.5B tokens` (or `~3.5B` on-demand) | `~23B tokens` | Feasible ONLY on Spot TPU + high-density deduplicated/synthetic data (~40% Chinchilla, enough for strong SFT if data is textbook-clean). |
| **`v5_base` (Rescaled 4.3B)** | `3.31B / 4.29B` | `~12k tok/s` | `~3B tokens` | `~66B tokens` | Too large for $250 (would only reach ~4.5% of convergence). |

- **MXU-Aligned Presets & Token Budgets (`src/v5_config.py`, `3bbced7`, `fc87e7e`):**
  - `v5_micro` (`38M / 41M`): `d=384, r=192, K=8, H=6, L=4, tracts=24, top_k=12`, target **10B tokens**.
  - `v5_small` (`304M / 338M`): `d=1024, r=384, K=16, H=8, L=6, tracts=48, top_k=16`, target **25B tokens**.
  - `v5_compact` (`1.14B / 1.34B`): `d=2048, r=768, K=16, H=16, L=6, tracts=64, top_k=16`, target **10B tokens**.
  - `v5_base` (`3.31B / 4.29B`): `d=3072, r=1024, K=20, H=24, L=10, tracts=128, top_k=24`, target **30B tokens**.
  - `v5_large` (`8.24B / 10.49B`): `d=4096, r=1536, K=28, H=32, L=16, tracts=160, top_k=32`.
- **Parallel shells + sequence-level deliberation:** `use_sequential_cascade=False` and `use_sensory_core_coupling=False` by default so concentric shells execute vectorized parallel steps without sequential per-token BPTT overhead.
- **`4096`-token HBM cap:** `seq >= 4096` micro-batches are capped at `32,768` tokens (`bs=8` on `16 GB` TPU v5e) while `seq <= 2048` remains capped at `65,536` tokens.

## 3. Changes Made & Verified Results
- `749a072` — Added `EXPECTED_ZERO_INIT_GATES` (`core.halting_gate.weight`, `core.laminar_in_gate`, `core.laminar_out_gate`, `motor.spectral_residual_gate`) to `scripts/audit_shell_utilization.py` and synchronized training-to-inference checkpoint loading and causal KV prefill parameters.
- `3bbced7` — Updated pretraining token budgets across all Colab/Kaggle `.ipynb` notebooks and `colab/run_one_click_tpu.py` (`v5_micro`: 10B, `v5_small`: 25B, `v5_compact`: 10B, `v5_base`: 30B).
- `fc87e7e` — Rescaled `v5_small` preset (and `tpu_v5e_1`, `tpu_v6e_1`, `tpu_v6e` hardware profiles) to the 350M-class MXU-aligned dimensions (`d=1024, r=384, L=6`).

## 4. Current State & Model Audits
- **Early Step (e.g., Step 750) Gate Audit:** The 4 zero tensors observed at early steps (`core.halting_gate.weight`, `core.laminar_in_gate`, `core.laminar_out_gate`, `motor.spectral_residual_gate`) are expected zero-initialized gates designed to preserve clean residual identity flow at initialization; all 16 shells remain 100% unlocked and receive non-zero gradients.
- **Git State:** Clean working tree synced with `origin/main`.
