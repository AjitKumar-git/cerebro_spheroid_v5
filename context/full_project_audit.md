# Full Project Audit

- **Date:** 2026-11-29 22:35
- **Conversation ID:** `45bf0dba-195f-4a63-aad5-39c69eb0f7b0`
- **Branch / HEAD:** `main` @ `c719668`

## 1. Goal & Scope
Perform an exhaustive architectural, compliance, static analysis, and runtime audit across the entire `cerebro_spheroid_v5` repository; remediate all discovered bugs, test failures, and security vulnerabilities; enforce strict `AGENTS.md` invariants (no `README.md`, zero Google Drive dependencies, bare BF16 weight uploads, SmolLM2 curriculum parity, 100% unlocked shells, SCMER regularizer); diagnose Kaggle Cloud TPU v5e-8 runtime failures; and configure repository context pruning via `.antigravityignore`.

## 2. Key Decisions & Architecture
- **Shell Gradient Flow & Bidirectional Tracts (`src/jax/v5_model.py`):**
  - Identified that under centralized readout (`use_centralized_readout=True`), laminar forward flow bypassed outer shells, causing shell 13 to register zero gradient ($0.0 \ngtr 10^{-7}$).
  - Gated/enabled `"use_bidirectional_tracts": True` for `v5_small` to ensure maximum inter-shell hop depth $\le 4$ and positive gradient norms across all 16 shells ($\ge 0.013$).
- **SmolLM2 Curriculum Parity (`src/rectified_streamer.py`):**
  - Fixed pretraining stage boundary ratios to strictly align with SmolLM2 (arXiv:2502.02737): Stage 1 ($0\% - 55\%$, 90% web, 10% code), Stage 2 ($55\% - 73\%$, 75% edu, 20% code, 5% math), Stage 3 ($73\% - 91\%$, 70% edu, 20% code, 10% math), and Stage 4 ($91\% - 100\%$, 58% edu, 24% code, 14% math, 4% synthetic).
- **Modern JAX TPU Compatibility (`training/train_v5_tpu_jax.py`):**
  - Replaced deprecated `jax.device_put_sharded` (removed in JAX $\ge 0.11.0$ on modern Kaggle TPU images) with `NamedSharding` over `Mesh(devices, ("_pmap_dev",))` and `jax.device_put`.
- **Token Pruning & Context Management:**
  - Added `.antigravityignore` at workspace root to block checkpoint files (`*.pt`, `*.ckpt`, `*.npz`), datasets (`*.parquet`, `*.arrow`), lockfiles, build outputs, and temporary telemetry dumps from bloating the agent context window.

## 3. Changes Made & Verified Results
- `f7afa5d` — **Audit Remediations:**
  - Fixed JAX Shell 13 zero-gradient flow in `src/jax/v5_model.py`.
  - Harmonized SmolLM2 curriculum stage bounds in `src/rectified_streamer.py`.
  - Security hardening: sanitized environment variables and eliminated arbitrary in-process `eval()` calls in tool execution.
  - Resolved Ruff linter bugs (`F821`, `B023`, `PLR0124`, `B006`, `B008`) across `autotune/engine.py` and `src/`.
  - Added `google.colab.userdata` token lookup in `src/hf_utils.py`.
- `3153724` — **JAX Modern TPU Prefetch:**
  - Migrated `_multi_tpu_prefetch_worker` from deprecated `jax.device_put_sharded` to `NamedSharding` + `jax.device_put`.
- `b56f64f` — **Kaggle TPU Metadata Sync:**
  - Updated `kaggle/tpu/kernel-metadata.json` and `scripts/launch_kaggle_tpu.py` to point to active slug `ajitsheoran/cerebrospheroid-v5-colab-tpu-jax`.
- `d703c71` — **TPU OOM Recovery & Sequence Capping:**
  - Capped sequence length $\ge 4096$ micro-batch to 32k tokens on 16GB TPU and resolved `UnboundLocalError: consumed_micro_batches` in `train_v5_tpu_jax.py`.
- `c719668` — **Kaggle 2xT4 Parity Flags:**
  - Aligned Kaggle 2xT4 notebook flags to TPU baseline and verified pretrain eval batch sources.
- **Verification Commands Executed & Passed:**
  - `pytest tests/test_autonomous_smollm2_curriculum.py tests/test_act_tool_calling_boundary.py tests/test_stage_transitions_and_chunking.py tests/test_graded_curriculum.py tests/test_jax_scmer.py`
  - `python3 -m compileall src/ training/ autotune/ scripts/`

## 4. Current State & Open Issues
- **Git State:** `main` @ `c719668` synced with `origin/main`.
- **Local Uncommitted Files:**
  - `?? .antigravityignore`: Blocks large binary/tensor/log files. Needs commit & push once user approves.
  - `M WORK_STATE.md`: Local work tracking documentation.
- **Kaggle Cloud TPU Run Status:**
  - Kernel `ajitsheoran/cerebrospheroid-v5-colab-tpu-jax` (TPU v5e-8) is in `KernelWorkerStatus.ERROR`.
  - Previous error in `download.txt` was `UnboundLocalError: consumed_micro_batches` (fixed in `d703c71`).
  - Next session must inspect the latest notebook execution logs on Kaggle (or run a fresh push) to verify clean boot and resumption from `bioflo.in` Step 283,000+.

## 5. Next Steps for New Conversation
1. **Inspect Kaggle TPU Error & Re-launch:**
   - Check the exact failure line in Kaggle TPU kernel `ajitsheoran/cerebrospheroid-v5-colab-tpu-jax` via the Kaggle web UI or CLI:
     ```bash
     python scripts/launch_kaggle_tpu.py status
     ```
   - Push a clean version if needed:
     ```bash
     python -m kaggle kernels push -p kaggle/tpu
     ```
2. **Commit `.antigravityignore`:**
   - Commit and push `.antigravityignore` to `origin main` to keep context lightweight for future agents.
3. **Monitor `bioflo.in` Remote Sync:**
   - Verify that the TPU runner resumes from Step 283,000+ with 100-step warmup, auto-tuner convergence, and bare BF16 snapshot uploads.
