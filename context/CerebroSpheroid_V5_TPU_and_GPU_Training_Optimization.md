# CerebroSpheroid V5 TPU & GPU Training Optimization

- **Date:** 2026-11-29 22:31 IST
- **Conversation ID:** `c3326418-790d-4e70-a8da-7701ecafaa42`
- **Branch / HEAD:** `main` @ `c719668` (pushed to `origin/main`)

## 1. Goal & Scope
Optimize and debug `CerebroSpheroid V5` pretraining across `v5_small` (105.9M, 16 shells) and `v5_compact` (250.3M, 32 shells) on Google Colab TPU (`1x TPU v5 lite`), Kaggle TPU (`8x TPU v5 lite`), and Kaggle GPU (`2x Tesla T4`), while auditing shell activation, thinking-cycle sensitivity, and loss progression.

## 2. Key Decisions & Architecture
- **Parallel shells + sequence-level deliberation:** Disabled `use_sequential_cascade` and per-token `use_sensory_core_coupling` across both TPU/JAX and PyTorch GPU trainers (and removed both flags from `resolve_checkpoint_arch_overrides`) so `v5_compact` and `v5_small` run vectorized parallel shells without the 128× per-token `deliberate_step` overhead.
- **Keep `*_small.ipynb` notebooks intact:** All small-model notebooks were left untouched per user request.
- **Scaled SmolLM2 4-phase pretraining with FineWeb-Edu Phase 0:** Phase boundaries scale proportionally with `target_tokens` (baseline `15.7B / 15.7B / 5.0B / 5.0B` out of `41.4B`), and Phase 0 uses `edu_academic` (90% FineWeb-Edu / 10% Code).
- **`4096`-token HBM cap:** `seq >= 4096` micro-batches are capped at `32,768` tokens (`bs=8` on `16 GB` TPU v5e) while `seq <= 2048` remains capped at `65,536` tokens.

## 3. Changes Made & Verified Results
- `bc2a711` — Allowlisted `ModelConfigV5` in `safe_torch_load` ([src/jax/checkpoint.py](file:///home/ajit/Documents/Startup/Active_Development/cerebro_spheroid_v5/src/jax/checkpoint.py)) so JAX resumes PyTorch-saved checkpoints cleanly.
- `400a546` & `83750f3` — Added `compute_pretrain_phase_boundaries` and `describe_pretrain_phases` in [src/rectified_streamer.py](file:///home/ajit/Documents/Startup/Active_Development/cerebro_spheroid_v5/src/rectified_streamer.py) and wired into [training/train_v5_tpu_jax.py](file:///home/ajit/Documents/Startup/Active_Development/cerebro_spheroid_v5/training/train_v5_tpu_jax.py); switched Phase 0 to `edu_academic` (`FineWeb-Edu`).
- `332fd5d` & `a644ed8` — Set `use_sequential_cascade=False` and `use_sensory_core_coupling=False` in [training/train_v5_tpu_jax.py](file:///home/ajit/Documents/Startup/Active_Development/cerebro_spheroid_v5/training/train_v5_tpu_jax.py) and [scripts/train_v5_graded_curriculum.py](file:///home/ajit/Documents/Startup/Active_Development/cerebro_spheroid_v5/scripts/train_v5_graded_curriculum.py).
- `9aaf27e` — Bumped `EFFECTIVE_BATCH = 128` in [colab/CerebroSpheroid_V5_Colab_TPU_JAX.ipynb](file:///home/ajit/Documents/Startup/Active_Development/cerebro_spheroid_v5/colab/CerebroSpheroid_V5_Colab_TPU_JAX.ipynb) to match AutoTuner's `batch_size=128` (`122,736 tok/s`, `43.5%` HBM).
- `d703c71` — Added `_cap_batch_for_seq` (`32,768` token cap for `seq >= 4096`), initialized `consumed_micro_batches` before `try:`, and flushed `_multi_tpu_queue` on multi-TPU OOM in [training/train_v5_tpu_jax.py](file:///home/ajit/Documents/Startup/Active_Development/cerebro_spheroid_v5/training/train_v5_tpu_jax.py).
  - **Verified:** `pytest -q tests/test_stage_transitions_and_chunking.py` (`13 passed in 45.49s`).
- `c719668` — Fixed `fixed_eval_batches` in [scripts/train_v5_graded_curriculum.py](file:///home/ajit/Documents/Startup/Active_Development/cerebro_spheroid_v5/scripts/train_v5_graded_curriculum.py) to sample from `RectifiedContiguousPretrainStreamer` when `--dataset-source pretrain` is active (fixing `Eval=9.3455` mismatch), and updated [kaggle/cerebro_spheroid_v5_kaggle_2xt4.ipynb](file:///home/ajit/Documents/Startup/Active_Development/cerebro_spheroid_v5/kaggle/cerebro_spheroid_v5_kaggle_2xt4.ipynb) (`BIOFLO_SYNC_TOKEN`, `PROMPT_LEN=1`, `BATCH_SIZE=12`, `TARGET_BATCH_SIZE=48`, `--selective-loss`, `--z-loss-weight 1e-4`, `--use-bidirectional-tracts`).

## 4. Current State & Model Audits
- **`v5_small` (105.9M, 16 shells):**
  - Latest remote tracker: Step `300,408` (`14.78B / 45.00B` tokens, `32.84%`, `123,921 tok/s` on Kaggle `8× TPU v5 lite`), `loss=3.1754`, `eval=3.7101` (right at `4096` context transition, where the prior run hit the `21.40 GB` OOM fixed in `d703c71`).
  - Weight audit (`Step 290,168`): `15/16` shells active vs `Step 280k`; effective rank of `w_down` (`1280×640`) is `83.0/640` in Shell 0, `286.2/640` in Shell 1, and `496.0–496.7/640` across Shells 2–15 (high remaining capacity).
- **`v5_compact` (250.3M, 32 shells):**
  - Latest local/remote `Step 8,000` checkpoint: `loss=3.6777`, `eval=3.7183`; Step `9,000` (`eval=9.3455`) on `bioflo.in` came from the unpatched Kaggle `2xT4` eval-batch bug fixed in `c719668`.
  - Thinking-cycle probe on `Step 8,000` (`84/84` JAX params): varying cycles (`Fixed-1/2/4/8`, `Adaptive-4`) shifts `Max|dLogit|` by `5.07–5.38` and changes `28%–66%` of top-1 tokens (`halting_gate.bias=0.2178`, active).
- **Local uncommitted files:** `WORK_STATE.md` and `.antigravityignore` (intentionally left uncommitted).

## 5. Next Steps for New Conversation
1. Re-launch Kaggle `8× TPU v5 lite` for `v5_small` (resumes past Step `300,408` at `4096` tokens with `d703c71` HBM cap `batch_size=8`).
2. Re-push/restart Kaggle `2xT4` (`kaggle kernels push -p kaggle/`) if continuing `v5_compact` on GPU, or run Colab TPU `v5_compact` with `9aaf27e` (`EFFECTIVE_BATCH=128`).
3. Monitor `v5_small` `4096`-context `eval_loss` and `v5_compact` throughput/loss on `bioflo.in`.
