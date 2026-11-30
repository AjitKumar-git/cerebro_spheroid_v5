# GRPO

- **Date:** 2026-11-29 22:35
- **Conversation ID:** `0f3587bb-eb4b-4589-908a-f9a86dcc5d7b`
- **Branch / HEAD:** `main` @ `c719668`

## 1. Goal & Scope
Establish and refine the Group Relative Policy Optimization (GRPO) training engine and multi-tier exploration reward model for CerebroSpheroid V5. Anchor the policy to the tool-aligned base checkpoint (`checkpoints/tool_aligned/v5_small_tool_aligned_step_500.pt`, loss 0.1624) and train over 8,743 verified agentic records (`data/consolidated/02_agentic_tools/agentic_tools_sensory_grounded.jsonl`) with deterministic tool verification, cognitive boundary formatting rewards, and unbiased KL stabilization.

## 2. Key Decisions & Architecture
- **Multi-Tier Reward Model (`src/cerebro_reward_model.py`)**:
  - `ToolExecutionEvaluator`: Extracts `<tool_call>` (and functional/JSON tool calls) from candidate rollouts and executes them deterministically via `UnifiedToolDispatcher` (`calc`, `factual`, `python`). Awards $+1.0$ for exact ground-truth matching results, $+0.4$ for clean execution without ground truth, and $-0.4$ for syntax errors or crashing invocations.
  - `ProtocolAndFormattingEvaluator`: Enforces the 3-tier cognitive boundary (`<think>`, `<tool_call>`, `<tool_response>`). Rewards balanced tags ($+0.30$), temporal preparation cues ("calling the calculator to compute...", $+0.25$), waiting/pulsating keep-alive loops ("waiting for tool response...", "background process is running...", $+0.25$), and sensory-grounded complex answers ("by calling the calculator I got...", $+0.20$). Penalizes unclosed tags and legacy/hallucinated tag dialects (`<tool_use>`, `<call:`, `<observation>`).
  - `ProcessVerificationEvaluator`: Evaluates hypothesis generation, self-verification, and self-correction.
  - `CerebroCuriosityRND`: Intrinsic representation novelty via fixed random target network, with predictor familiarity decay on visited representations.
  - `ConcentricManifoldExplorer`: Multi-shell volumetric exploration rewarding active SVD effective rank, radial wave convection velocity, and shell energy entropy across all 16 concentric shells.
  - `TrajectoryDiversityEvaluator`: Leave-one-out 3-gram Jaccard distance and representation cosine dispersion across group rollouts.
  - `AntiDegenerationGuardrails`: Penalizes repetitive n-gram stuttering loops and runaway sequence lengths.
- **GRPO Policy Optimizer (`scripts/train_cerebro_grpo_exploration.py`)**:
  - Group advantage standardization: $A_i = (R_i - \bar{R}) / (\sigma_R + \epsilon)$, with $A_i = 0$ if group variance $\sigma_R < 10^{-6}$.
  - Clipped surrogate loss on token probability ratio $r_{i, t} = \exp(\log \pi_\theta - \log \pi_{\text{old}})$ with clip ratio $\epsilon = 0.20$.
  - Unbiased per-token KL divergence penalty with frozen reference policy $\pi_{\text{ref}}$: $\mathbb{D}_{\text{KL}} = \exp(-\Delta) + \Delta - 1 \ge 0$ with $\beta = 0.04$.
  - Sequence-length normalized masking over valid completion tokens.
  - Full mixed-precision AMP BF16 execution on local GPU (< 1.2 GB VRAM footprint, ~0.51s/step on RTX 3050).
- **Mandatory Repository Directives**:
  - Strict prohibition on creating any `README.md` anywhere in the repository.
  - Zero Google Drive dependency.
  - Bare `torch.bfloat16` weight serialization only; optimizer momentum moments (`m`, `v`, `master_p`) strictly purged from saved checkpoints.
  - 100% unlocked shells across all 16 concentric layers (no shell freezing).
  - No `git push` without explicit user permission.

## 3. Changes Made & Verified Results
- `scripts/train_cerebro_grpo_exploration.py`: Overhauled dataset loading for `agentic_tools_sensory_grounded.jsonl`, updated default checkpoint to `checkpoints/tool_aligned/v5_small_tool_aligned_step_500.pt`, implemented AMP BF16 `compute_grpo_loss` with unbiased KL divergence, added bare BF16 checkpoint saving.
- `src/cerebro_reward_model.py`: Implemented `ToolExecutionEvaluator` and `ProtocolAndFormattingEvaluator`, integrated them into `CerebroExplorationRewardModel`, wired composite reward calculation, updated checkpoint save/load.
- `tests/test_cerebro_reward_model.py`: Added comprehensive unit tests for `ToolExecutionEvaluator` (matching execution, non-crashing execution, error penalty, absence) and `ProtocolAndFormattingEvaluator` (balanced tags, temporal/waiting cues, grounded phrasing, unbalanced/legacy tag penalties).
- `docs/notes.md`: Added architectural summary of refined GRPO & multi-tier exploration reward engine.
- `docs/CEREBRO_V5_DATA_FINETUNING_HANDOVER_SPEC.md`: Dataset and SFT handover documentation.
- **Verified Results**:
  - 5-step GPU calibration run (`python3 scripts/train_cerebro_grpo_exploration.py --num_steps 5 --group_size 4 --max_prompt_len 128 --max_new_tokens 32 --device cuda`): Completed in 3.3s (~0.51s/step), VRAM < 1.2 GB, saved `checkpoints/grpo_exploration/cerebro_grpo_step_5.pt` (verified 100% bare `torch.bfloat16`, 0 optimizer state).
  - Full test suite: **55 passed in 143.77s**:
    `pytest tests/test_act_tool_calling_boundary.py tests/test_autonomous_smollm2_curriculum.py tests/test_stage_transitions_and_chunking.py tests/test_graded_curriculum.py tests/test_jax_scmer.py tests/test_cerebro_reward_model.py`

## 4. Current State & Open Issues
- Working tree clean on branch `main` @ `c719668`.
- Base policy checkpoint: `checkpoints/tool_aligned/v5_small_tool_aligned_step_500.pt` (203 MB, loss `0.1624`).
- Initial GRPO checkpoint: `checkpoints/grpo_exploration/cerebro_grpo_step_5.pt` (bare BF16).
- Verified agentic dataset: 8,743 records in `data/consolidated/02_agentic_tools/agentic_tools_sensory_grounded.jsonl`.
- Tool execution sandbox: `UnifiedToolDispatcher` operational with calculator, factual database, and Python REPL.

## 5. Next Steps for New Conversation
1. Run extended GRPO exploration training run (e.g. 200–500 steps) with:
   ```bash
   python3 scripts/train_cerebro_grpo_exploration.py \
     --model_path checkpoints/tool_aligned/v5_small_tool_aligned_step_500.pt \
     --dataset_path data/consolidated/02_agentic_tools/agentic_tools_sensory_grounded.jsonl \
     --output_dir checkpoints/grpo_exploration \
     --num_steps 200 \
     --group_size 4 \
     --learning_rate 1e-5 \
     --max_prompt_len 256 \
     --max_new_tokens 64 \
     --temperature 0.85 \
     --clip_ratio 0.20 \
     --kl_coef 0.04 \
     --save_interval 50 \
     --device cuda
   ```
2. Benchmark post-GRPO exploration rollouts on arithmetic, factual, and sensory KV needle-in-haystack prompts to measure tool invocation frequency, tool accuracy, and hallucination reduction.
3. If synchronizing checkpoints to remote cloud storage or TPU/Colab nodes, use bare BF16 weights via `deploy/bioflo/sync.php` with `fetch_hf_token_from_website()`.
