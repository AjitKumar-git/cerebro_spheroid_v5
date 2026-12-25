# CerebroSpheroid V5: Next Features & Engineering Backlog

Planned improvements tracked for future development cycles and scaling phases.

---

## 1. Sequence Packing & Multi-Window Extraction

- **Current State**:
  - Training supports fixed sequence lengths (e.g. 512, 1024, 2048, 4096) with homogeneous static shapes for JAX `pmap` / TPU XLA compilation.
  - Documents shorter than the sequence length are padded, while long articles are sampled in slices.
- **Planned Upgrades**:
  1. **Multi-Document Sequence Packing**: Concatenate multiple short documents with attention masking boundaries into a single uniform static shape, driving token loss utilization to ~99.8%.
  2. **Sequential Multi-Window Extraction**: For long documents exceeding 4,096 tokens, stream sequential overlapping windows with recurrent state handoff rather than discarding downstream tokens.

---

## 2. Multi-TPU Distributed Scaling & Pod Coordination

- **Current State**:
  - Single-slice TPU execution (TPU v5e-8, TPU v4-8, TPU v3-8) fully operational via JAX `pmap` Local-SGD.
  - Zero Google Drive dependency; checkpoints saved locally to `/content/checkpoints/` and synced asynchronously to `bioflo.in`.
- **Planned Upgrades**:
  1. **Multi-Node TPU Pod Coordination (`shard_map` / Mesh)**: Transition from Local-SGD `pmap` to JAX `shard_map` across multi-host TPU v4-16 and v5e-16/32 pods.
  2. **Automated Ring All-Gather**: Integrate NCCL/ICI collective primitives for multi-node gradient reduction without host CPU bottlenecks.

---

## 3. Post-Pretraining Cognitive & Tool Dispatch Evaluation

- **Current State**:
  - Strict 3-tier boundary (`<think>`, `<tool_call>`, plain text response) enforced with zero tool loss penalty during pretraining.
  - Test suites verify tool isolation and syntactic boundary emission.
- **Planned Upgrades**:
  1. **Standardized Tool Benchmark Suite**: Implement an automated evaluation benchmark scoring discrete action accuracy across `CALCULATOR`, `FACTUAL_DB`, and `PYTHON` execution on holdout task splits.
  2. **Latent Pondering Energy Metric**: Track the relationship between recurrent thinking cycles ($K=4\dots 8$) and problem complexity across GSM8K and ARC-Challenge tasks.

---

## 4. Token-Free Dynamic Byte Chunking (BLT & H-Net Paradigms for Cerebro V6)

- **Current State (V5)**:
  - 32,000-vocabulary LLaMA BPE tokenizer with tied embedding matrix ($32k \times 768 = 24.6\text{M}$ parameters), consuming $23.2\%$ of `v5_small`'s 106M parameter budget.
  - Active training run streaming past 11.73B tokens on TPU v5e with static BPE sequence shapes.
- **Planned Upgrades (V6)**:
  1. **H-Net Dynamic Chunking (DC) Layer**: Implement an end-to-end learned segmentation boundary gate (Hwang, Wang & Gu, 2025) directly within the outer sensory cortical mantle (Shell 31), replacing static BPE tokenization with $3\times\text{--}6\times$ dynamic byte compression without needing external entropy models.
  2. **Parameter Reallocation to Cortical Shells**: Recover $\sim 24.4\text{M}$ parameters from the 32k vocabulary embedding matrix into deep concentric laminae (expanding shell count or widening radial dimensions).
  3. **TPU Static Patch Masking**: Implement fixed-capacity patch padding ($P_{\text{max}} = 16$) via `jax.lax.associative_scan` and cumulative sum masks to retain native TPU v5e XLA graph caching and avoid compilation jitter.
  4. **Latent Refractory Tracking**: Migrate the inhibition-of-return mechanism from discrete token ID penalties to latent patch representation distances.

---

## 5. Embedded Chat-Ingesting Inference-Only Micro-Trainer

- **Current State**:
  - Inference and interactive chat (`CerebroSpheroidV5.generate*`, `scripts/chat_cerebro_v5.py`) run strictly read-only without validating external chat turns, updating weights online, or exporting curated turns back into the training corpus.
  - Validation and stability primitives (`src/identity_sanitizer.py`, `src/cerebro_reward_model.py`, `src/tools/unified_tool_dispatcher.py`, and `_clamp_spectral_norm` / SCMER in `src/spheroid_optimizer.py`) live only in standalone offline scripts.
- **Planned Upgrades**:
  1. **Embedded Micro-Trainer Inside `CerebroSpheroidV5` (`src/chat_self_trainer.py`)**: Attach `model.validate_chat(...)`, `model.self_train_one_pass(...)`, and `model.ingest_chat(...)` directly inside `CerebroSpheroidV5` with zero extra persistent `nn.Parameter` keys so existing checkpoints (`load_v5_checkpoint_into_torch`) remain 100% compatible.
  2. **Inference-Only Correctness & Context-Suitability Gate**: Validate incoming real/external chats (never ungrounded self-generations) under `torch.no_grad()` using third-party identity decontamination (`sanitize_conversation_turn`), `AntiDegenerationGuardrails`, deterministic tool/math/code checks (`UnifiedToolDispatcher`), CE loss windowing, prompt-response hidden cosine context alignment, and `ConcentricManifoldExplorer` shell health.
  3. **One-Pass Zero-Backprop Update (`mezo_1pass` / `mezo_central`)**: Reuse the validation baseline loss $L_0$ plus a seeded in-place `torch.no_grad()` SPSA perturbation across **all unlocked concentric shells (`0` to `K-1`)** with zero optimizer momentum buffers (preserving bare `bfloat16` compliance), `_clamp_spectral_norm` ($\rho \le 1.0$), periodic SCMER embedding regularization, and automatic loss-degradation rollback.
  4. **Dataset Feedback Sink (`data/consolidated/07_chat_ingested/`)**: Deduplicate and export validated turns in canonical ChatML / 3-tier SFT schema (`chat_ingested_spheroid.jsonl`, `chat_ingested_sharegpt.jsonl`, and `chat_ingested.parquet`) for downstream SFT/TPU training, wired to opt-in `/ingest` and `/approve` commands in `scripts/chat_cerebro_v5.py` and batch stream ingestion (`scripts/ingest_chats_and_self_train.py`).

---

## 6. External Key-Value Memory Architecture (Edge + Server Split)

- **Current State**:
  - `v5_small` uses a single shared sensory KV pair (`[B, 8, L, 80]`) in `encode_sensory` (`src/jax/v5_model.py`), costing only **`2,560 bytes/token`** (`~2.5 KB/token`, or **`10.0 MiB` at 4,096 tokens** in `bfloat16`) — 16× smaller than a 16-layer Transformer of equal width.
  - Working-memory KV is compact and scales easily, while long-term factual breadth is not stored in bloated HBM-resident MoE experts (`use_sparse_mot=False`).
  - `retrieval_injection` (`src/elastic_window.py`) and `<act>`/`tool_call` routing (`act_token_id=31`, `motor.affine_act`) exist, but no external KV cache or host-RAM hash table is wired yet.
- **Planned Upgrades (Post-Pretraining / V5.1+)**:
  1. **Option 1 — Pre-Encoded External KV Bank (Zero-Retraining Inference & Late-SFT)**:
     - Index document chunks (e.g., 256 tokens = `640 KB` each) using **hybrid BM25 + quantized HNSW vector search** with Reciprocal Rank Fusion (RRF) and two-stage reranking, plus hot-shard `(k_ext, v_ext)` caching in host RAM/NVMe (`10M` tokens ≈ `25 GB`, `0` HBM until retrieved).
     - Concatenate retrieved `(k_ext, v_ext)` with prompt `(k_prompt, v_prompt)` into `sensory_kv` (updating `valid_buf` in `generate_causal_prefill_jax` so prepended slots are attended). Leave pretraining untouched; enable `retrieval_injection=True` only in late pretraining / SFT.
  2. **Option 2 — Server-Side $O(1)$ N-Gram Hash / Engram KV Table**:
     - Store a large `int8`/`bf16` fact table (e.g., 20–100 GB in cheap server host RAM, `0` HBM) with deterministic $O(1)$ bigram/trigram hashing on CPU.
     - Inject fetched vectors via a **zero-initialized gate (`gate = 0` at init)** to guarantee zero loss shock on existing checkpoints, trained with **gate dropout** so the model remains functional when deployed without the table.
  3. **Composable Edge + Server Split**:
     - Edge runs compact `v5_small` locally for private, low-latency reasoning (with optional Option 1 local/remote lookup); Server pairs `v5_small` with Option 2 ($O(1)$ RAM table) + Option 1 (indexed search / `<act>` tool calls).


---

## 7. Multimodal Vision & Audio Ingestion, Datasets, and Training Roadmap

- **Current State**:
  - `src/jax/v5_model.py` already initializes multimodal stems (`enable_multimodal=True`, `visual_dim=512`, `audio_dim=512`) and fuses `[vis_flux / audio_flux, txt_emb]` ahead of `encode_sensory`:
    - **Image Stem (`encode_image_stem`)**: Single `16×16` raw-pixel Conv2D (`[512, 3, 16, 16]`) + `RMSNorm`, flattening `(H/16, W/16)` patches directly into 1D RoPE (no 2D spatial embeddings yet).
    - **Audio Stem (`encode_audio_stem`)**: Single 1D Conv (`[512, 1, 400]`, `kernel_size=400`, `stride=160` -> 25 ms window / 10 ms hop at 16 kHz = **100 tokens/sec**).
    - **Pre-Encoded Hook (`perceptual_inputs`)**: `v5_model.py` already accepts `[B, P, 512]` continuous embeddings directly into `project_perceptual`, bypassing raw stems with zero checkpoint key changes.
  - `training/train_v5_tpu_jax.py` currently streams text-only batches (`images=None`, `audio=None`).

- **Planned Vision Upgrades & Dataset Mix (`v5_micro` / `v5_small`)**:
  1. **Input Contract & Resolution Discipline**:
     - Use fixed square letterbox-padded RGB tensors (`[B, 3, H, W]`, `fp16`/`bf16` normalized to `[-1, 1]`) at **`224×224` (196 tokens)** on 2× T4 or **`256×256` (256 tokens) / `384×384` (576 tokens)** on TPU v5e-8 until 2D RoPE / learned 2D patch embeddings are added.
     - **Efficiency Fast-Path (`perceptual_inputs`)**: Pre-extract frozen **SigLIP-SO400M / SigLIP-Base** patch embeddings offline into Parquet/WebDataset shards and project into `visual_dim=512`, reducing required visual training data and compute by 10–50× compared to training a single raw-pixel conv stem from scratch.
  2. **Two-Stage Vision Dataset Mix**:
     - **Stage 1 — Visual Alignment (500K–3M pairs, backbone frozen warmup)**: **PixMo-Cap**, **ShareGPT4V / Recap-DataComp-1B (subset)**, and **LLaVA-Pretrain (LCS-558K)** to align `image_stem.*` + `perceptual.*` before unfreezing shells.
     - **Stage 2 — Multimodal Instruction, OCR & Reasoning SFT (200K–1M examples)**: **SynthDoG**, **TextVQA**, **DocVQA**, **ChartQA**, **InfoVQA** (OCR/tables/charts), **PixMo-AskModelAnything**, **PixMo-Count**, **Cauldron / LLaVA-OneVision subset**, plus **AI2D / ScienceQA / Geometry3K** (diagrams & visual math), blended with **20–30% pure text SFT** to prevent text regression.

- **Planned Audio Input Architecture & Dataset Mix (`v5_micro` / `v5_small`)**:
  1. **Audio Input Decision & Token-Rate Compression**:
     - **Canonical Waveform Spec**: **16 kHz mono PCM** normalized to `[-1, 1]` (matching `kernel_size=400` / `stride=160` = 25 ms / 10 ms already in `encode_audio_stem`), clipped/chunked to 2–15 s (Stage 1) and up to 30 s (Stage 2).
     - **Temporal Downsampling Requirement**: Raw `stride=160` emits **100 Hz (1,000 tokens per 10 s; 3,000 tokens per 30 s)**, exceeding `v5_micro`'s `total_window=2048`. Compress audio tokens down to **12.5 Hz (80 ms/token -> 125 tokens / 10 s, 375 tokens / 30 s)** or **6.25 Hz** using fixed padded buckets (`128 / 256 / 384` tokens) for static XLA/TPU compilation.
     - **Recommended Execution Paths**:
       - **Path A (Immediate / Highest Data Efficiency via `perceptual_inputs`)**: Pre-extract frozen **Whisper-Large-v3-Turbo / Whisper-Small** encoder features (speech) and **BEATs / AST** features (general environmental audio), apply 4×–8× temporal pooling + linear projection to `audio_dim=512`, and feed straight into `perceptual_inputs` with zero backbone parameter bloat.
       - **Path B (Native End-to-End `audio_stem` Upgrade)**: Upgrade `encode_audio_stem` to accept **80/128-bin log-Mel spectrograms** (25 ms window, 10 ms hop) followed by 2×–3× strided Conv1d downsampling (`100 Hz -> 12.5 Hz`) before `project_perceptual`.
  2. **Two-Stage Audio Dataset Mix**:
     - **Stage 1 — Acoustic & Speech Alignment (1K–5K hours, backbone frozen warmup)**:
       - *Speech ASR*: **LibriSpeech (960h)**, **Mozilla Common Voice**, and **GigaSpeech (S/M subset)** for clean speech-to-text alignment.
       - *General Audio & Events*: **AudioCaps**, **Clotho**, and **WavCaps** for environmental sounds, music, emotion, and acoustic scenes.
     - **Stage 2 — Spoken Instruction & Audio Reasoning SFT (150K–500K examples)**:
       - *Audio QA*: **OpenAQA**, **AudioSet-QA**, and **Clotho-AQA** (multi-step reasoning over speech + ambient sound).
       - *Spoken Prompts*: **VoiceAssistant-400K** plus synthetic multi-speaker TTS renders (e.g., Kokoro / Piper) of existing clean Cerebro text SFT prompts so the model handles spoken questions directly into `<think>` + answer, blended with **20–30% pure text SFT**.

- **Training Pipeline Integration (`training/train_v5_tpu_jax.py`)**:
  1. **Unified Shard Format**: Store JPEG images, 16 kHz mono FLAC/Opus audio (or pre-extracted `fp16` SigLIP/Whisper pooled embeddings), and prompt/target JSON in sequential **WebDataset `.tar` or Parquet shards** with deterministic perceptual/audio deduplication.
  2. **2-Phase Multimodal Freeze Warmup**: Reuse the existing `--freeze_backbone` / phase-1 warmup pattern (already implemented for Engram) to warm up `image_stem.*`, `audio_stem.*`, and `perceptual.*` before full-model joint SFT.
  3. **Fixed Modality Padding Buckets**: Pad visual tokens (`196 / 256 / 576`) and audio tokens (`128 / 256 / 384`) to static bucket shapes so JAX/XLA caches a single compiled SPMD graph on both 2× T4 and TPU v5e-8.

---

## 6. Elastic Latent Recurrence: Loop-Budget Conditioning & `loop_draft` (Cerebro V6)

- **Why (Empirical Motivation from `v5_small` + NVIDIA Dory 2.0 Validation)**:
  - On `v5_small_midtrain` (trained at `thinking_cycles=2`), real-text evaluation showed huge gains at the trained depth (`c=1`: PPL `41.70` → `c=2`: PPL **`13.43`**), but severe collapse at untrained depths (`c=3`: PPL `322.36`, `c=4`: PPL **`8,112.30`**) because the concentric shells have no signal indicating *which* cycle they are executing or the total loop budget `C`.
  - NVIDIA Nemotron Labs' **Dory 2.0 (`Dory2.0-4B`, Dec 2026)** independently validated the exact same 3-block looped thesis (*input block → shared recurrent core looped 1–4× with 2 loops as sweet spot → output block*, paired with fixed-size recurrent state) and solved multi-depth stability with explicit loop conditioning and `loop_draft` self-speculative decoding.

- **Planned Upgrades (Cerebro V6)**:
  1. **Loop-Budget Conditioning (`(cycle_idx, total_cycles)`)**:
     - Inject a compact conditioning embedding `e_loop(i, C)` (e.g., 256D) encoding current cycle index `i` and requested total budget `C`, projected via low-rank per-shell adapters into each shell's SwiGLU / inward-cascade residual.
     - Lets every shell distinguish *intermediate refinement pass* vs. *final exit pass*, enabling **one single checkpoint** to run smoothly across `C ∈ {1, 2, 3, 4}` without OOD logit blowup.
  2. **Randomized Loop-Budget Training**:
     - Sample `C ~ {1, 2, 3, 4}` per batch/sequence during pretraining and midtraining (with higher weight on `C=2` as the default efficiency sweet spot) so all budgets remain well-calibrated.
     - Always persist `thinking_cycles`, `max_thinking_cycles`, and `thinking_bptt_cycles` in checkpoint metadata so `infer_v5_config_from_checkpoint` never falls back to a mismatched preset default.
  3. **Self-Speculative Decoding (`loop_draft`)**:
     - Use the same weights to draft tokens fast at `C=1` and verify/refine with `C=2..4` in parallel, unlocking free inference speedup with zero extra draft-model VRAM.
  4. **Recurrent Consolidation Prefix-LM (RCP-LM) Native Mode**:
     - Train with one unified context/deliberation contract from step 0 (avoiding the `22.59 → 7.49` transition shock seen when shifting `v5_small` from `prompt_len=1` to `prompt_len=512`), pairing periodic bidirectional consolidation of `[prompt + generated]` with the fixed-size `[K, D]` core state and rolling compaction for long conversations.

---

## 7. Dual-Pathway Selective Book-Attention (`DP-SBA`, Cerebro V6)

- **Design Goal**: Replace brute-force quadratic attention (`1.34 GFLOPs/tok` at `64K`) **without** sliding-window blind spots or blurry linear-attention RNN compression. Mirrors human reading: **skim filler into a gist, then open the exact book page to verify details on demand**.
- **Empirical Grounding**: Counterfactual needle-swap testing on `v5_small_midtrain` (Step 15,000) showed `0.0000` shift from irrelevant filler vs. `6.2421` nats shift from a relevant needle at the exact same early distance (`~2.3M×` selectivity, exact Top-1 recall out to `555` tokens back), with `thinking_cycles=2` strengthening long-range margins.

- **Architecture (Reusing Existing V5 Building Blocks)**:
  1. **Salience-Gated Ingestion (Filler Filtering)**:
     - Lightweight learned salience gate `s_t = sigmoid(w_s^T RMSNorm(h_t) + gamma * H_t)` combining hidden representation and predictive surprise/entropy `H_t`.
     - Low-salience filler stays only in the tiny local scratchpad and decays immediately; high-salience tokens/spans (entities, digits, definitions, code signatures, `<think>` conclusions; e.g., top `10–15%`) write **raw, unmodified `(K, V)`** into a paged **KV Book** (`page_size = 32`).
     - Each page stores one compact **Table-of-Contents (TOC)** summary key `k_page` (`[D]`) via attention/mean pooling, compressing `64K` tokens into `~200–300` indexed pages.
  2. **Pathway 1 — Fast Gist & Core Stream (Default, Always-On, `O(L)`)**:
     - Runs the fixed-size `[K, D]` concentric spheroid core + a tiny local window (`128–256` recent tokens) for fluency and local syntax.
  3. **Pathway 2 — On-Demand "Open the Book" Verification (Exact Cross-Attention)**:
     - Triggered inside `thinking_cycles` (Cycle 0 = fast gist draft; Cycle 1+ / `halting_gate` uncertainty = verify against the book).
     - `core.deliberation_probe` queries only the compact TOC vectors (`~256` keys), opens the **top-`m` pages** (e.g., `m = 4` × `32` = `128` raw tokens), and runs **exact full cross-attention** directly over those unmodified `K/V` vectors to confirm facts verbatim.
- **Target Compute @ `64K` Context**: `~0.01–0.02 GFLOPs/tok` attention overhead (vs. `1.34 GFLOPs/tok` full quadratic attention), while retaining verbatim exact recall of distant facts.
- **Existing Codebase Hooks**: `pack_sensory_memory_kv_jax` / `memory_kv` (paged KV Book), `core.deliberation_probe` (TOC lookup query), and `core.halting_gate` + `thinking_cycles` (open-book trigger).

---

## 8. Multi-Spheroid Corpus-Callosum Interconnects (Cerebro V7)

- **Goal**: Connect two or more specialized `v5_micro` / `v5_small` spheroids (e.g., *Language + Math/Code*, or *Text + Vision/Audio JEPA*) like brain hemispheres—enabling modular training on small hardware and continual learning without overwriting existing weights.
- **3 Integration Tiers**:
  1. **Gated Latent Bridge *(~1–5M params, lowest risk)***:
     - Project Hemisphere A's concentric shell state `[B, K, D]` (or cached `sensory_kv`) through a small linear / cross-attention adapter into Hemisphere B's `perceptual_inputs` or shell residual.
     - Gate initialized at `-4.0` (`sigmoid(-4.0) ≈ 0.018`) so both pretrained hemispheres preserve their baseline behavior at Step 0.
  2. **Weight-Space Merging *(Zero training)***:
     - SLERP / Task Arithmetic / TIES-merge strictly for checkpoints branched from the **same parent initialization** (do not merge independently seeded models).
  3. **Bidirectional Dual-Hemisphere *(Native V7 architecture)***:
     - Two-way sparse axonal bridge tracts linking Hemisphere A and B shells directly, paired with a lightweight token/task router.
- **Tradeoff vs. Monolithic Scaling**:
  - *Wins*: Modular training, low VRAM footprint, plug-and-play modalities, continual learning without catastrophic forgetting.
  - *Limits*: Narrower cross-model bandwidth than one jointly trained larger spheroid of equal total FLOPs.

