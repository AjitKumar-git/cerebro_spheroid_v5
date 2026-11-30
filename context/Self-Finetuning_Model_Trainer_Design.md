# Self-Finetuning Model Trainer Design

- **Date:** 2026-11-29 22:34
- **Conversation ID:** `5836c628-aac2-4473-836a-def7b9b0596c`
- **Branch / HEAD:** `main` @ `c719668`

## 1. Goal & Scope
Design and document an embedded, inference-only micro-trainer inside `CerebroSpheroidV5` (`src/spheroid_v5.py`) that ingests external/live chats (explicitly **not** training on the model's own ungrounded generations), verifies correctness and context suitability under `torch.no_grad()`, performs a single guarded forward-only training pass across all concentric shells, and exports validated chat records back into the SFT dataset pipeline for further training.

## 2. Key Decisions & Architecture
- **No Self-Play on Model's Own Ungrounded Data:** Evaluated three options (MeZO forward-only, fast-weight delta memory, self-play + micro-backprop) and their pros/cons; user rejected training on the model's own outputs in favor of ingesting external/live chats through a verification gate before 1-pass training and dataset export.
- **4-Stage Embedded Pipeline (`src/chat_self_trainer.py` attached to `CerebroSpheroidV5`):**
  1. **Hygiene & Contamination Filter:** Reuse `sanitize_conversation_turn` (`src/identity_sanitizer.py`), `parse_model_output`, and `is_valid_tool_call` (`src/corpus.py`) to strip stray tags and purge third-party identity leaks (`OpenAI`, `Claude`, `DeepSeek`, `Qwen`, etc.).
  2. **Inference-Only Correctness & Context-Fit Gate (`torch.no_grad()`):** Check `AntiDegenerationGuardrails` (`src/cerebro_reward_model.py`), run deterministic `calc`/`python`/`factual` checks via `UnifiedToolDispatcher` (`src/tools/unified_tool_dispatcher.py`) when verifiable, run one baseline forward pass (`deliberation_mode="teacher_forcing"`, `return_hidden_states=True`) to verify CE loss bounds ($L_0$), prompt-centroid vs. motor hidden cosine context alignment, and `ConcentricManifoldExplorer` shell health.
  3. **Guarded One-Pass Forward-Only Update (`mezo_1pass` / `mezo_central`):** Reuse Stage 2's $L_0$ plus 1 seeded Rademacher perturbation pass (`L_+`) in `torch.no_grad()` (or 2 symmetric passes in `mezo_central`), apply `_clamp_spectral_norm` (`src/spheroid_optimizer.py`) to recurrent matrices (`w_radial_in`, `w_radial_out`, `shortcut_weight`, $\rho \le 1.0$), periodic SCMER embedding regularization (`_compute_negative_covariance_grad`), and roll back weights if post-step loss degrades beyond tolerance.
  4. **Closed-Loop Dataset Sink (`data/consolidated/07_chat_ingested/`):** Deduplicate via normalized prompt+response hashes and export in canonical ChatML / 3-tier SFT schema (`chat_ingested_spheroid.jsonl`, `chat_ingested_sharegpt.jsonl`, `chat_ingested.parquet` matching `scripts/build_consolidated_datasets.py` `PARQUET_SCHEMA` for `CerebroV5Dataset` in `src/v5_dataset_loader.py`), plus `chat_rejected_audit.jsonl`.
- **Repo Invariants (`AGENTS.md`):**
  - **Rule 1:** Never create any `README.md` file (including inside `data/consolidated/07_chat_ingested/`).
  - **Rule 5:** Zero persistent optimizer momentum buffers; any saved checkpoint must be bare `torch.bfloat16` `model_state`.
  - **Rule 7 (No Locked Shells):** Perturb/update **all** concentric shells (`0` to `K-1`) alongside `sensory_dnn`, `motor_decoder`, `deliberation_probe`, and `halting_gate`.
  - **Checkpoint Compatibility:** Zero extra persistent `nn.Parameter`s on `CerebroSpheroidV5` so `load_v5_checkpoint_into_torch` remains 100% compatible with existing `v5_small` / `v5_compact` / `v5_base` checkpoints.

## 3. Changes Made & Verified Results
- `6d194e7` (originally authored in this session) — Added **Section 5: Embedded Chat-Ingesting Inference-Only Micro-Trainer** to `docs/NEXT_FEATURES.md` (lines 53–63), capturing the 4-stage pipeline, `mezo_1pass`/`mezo_central`, dataset sink, and CLI/batch ingestion hooks.
- Authored full implementation plan artifact at `/home/ajit/.gemini/antigravity/brain/5836c628-aac2-4473-836a-def7b9b0596c/implementation_plan.md` (planning only; no Python source edits applied yet).
- **Verified:** Read back `docs/NEXT_FEATURES.md` (lines 45–64), verified `implementation_plan.md` exists on disk, and checked `git rev-parse` / `git log` / `git status -s` (`main` @ `c719668`). No `pytest` runs were executed since only planning/documentation files were modified.

## 4. Current State & Open Issues
- **Implementation Status:** Not yet implemented (`src/chat_self_trainer.py` does not exist; `CerebroSpheroidV5` at `src/spheroid_v5.py:1657` and `scripts/chat_cerebro_v5.py` are untouched for this feature).
- **Working Tree (`main` @ `c719668`):** Modified `WORK_STATE.md`, untracked `.antigravityignore` and `context/` (containing `CerebroSpheroid_V5_TPU_and_GPU_Training_Optimization.md`, `v5.md`, and this handoff doc).
- **Open Decisions Pending Confirmation Before Coding:**
  1. Default one-pass estimator: `mezo_1pass` (reuses $L_0$ + 1 perturbed pass, fastest) vs. `mezo_central` (2 perturbed passes, lower variance).
  2. Live chat ingestion trigger in `scripts/chat_cerebro_v5.py` for non-tool conversational turns: explicit `/ingest` / `/approve` only vs. automatic ingestion on gate-passing turns.
  3. Dataset destination: local `data/consolidated/07_chat_ingested/` only vs. optional remote Hugging Face / `bioflo.in` upload hook.

## 5. Next Steps for New Conversation
1. Confirm the 3 open design choices in `implementation_plan.md` / Section 4 above with the user before writing code.
2. Implement `src/chat_self_trainer.py` (`ChatSelfTrainConfig`, `ChatValidationResult`, `ChatDatasetExporter`, `InferenceOnlySelfTrainer`) reusing `src/identity_sanitizer.py`, `src/corpus.py`, `src/cerebro_reward_model.py`, `src/tools/unified_tool_dispatcher.py`, and `src/spheroid_optimizer.py` (`_clamp_spectral_norm`, `_compute_negative_covariance_grad`), without creating any `README.md`.
3. Wire `validate_chat`, `self_train_one_pass`, and `ingest_chat` into `CerebroSpheroidV5` (`src/spheroid_v5.py:1657`), add `/ingest` / `/approve` flags to `scripts/chat_cerebro_v5.py`, and add batch stream CLI `scripts/ingest_chats_and_self_train.py`.
4. Add `tests/test_chat_self_trainer.py` (verifying zero `.backward()`, all-shell updates, tool/leak/repetition rejection, rollback guard, deduplication, and bare BF16 export) and run it with the mandatory `AGENTS.md` §5 suite (`pytest tests/test_chat_self_trainer.py tests/test_autonomous_smollm2_curriculum.py tests/test_act_tool_calling_boundary.py tests/test_stage_transitions_and_chunking.py tests/test_graded_curriculum.py tests/test_jax_scmer.py`).
