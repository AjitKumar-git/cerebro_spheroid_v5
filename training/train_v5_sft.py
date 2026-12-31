#!/usr/bin/env python3
"""
🧠 CerebroSpheroid V5: Supervised Fine-Tuning (SFT) & Conversational Alignment Engine
=====================================================================================
Specialized instruction-tuning and conversational alignment engine for CerebroSpheroid V5:
  • Base Checkpoint Loading : Automatically initializes from the 900k pre-trained champion weights.
  • Instruction Loss Masking: Strict -100 target padding on ChatML prompts (<|im_start|>...<|im_end|>);
                              loss is backpropagated solely on assistant targets (<think>/<tool_call>/answer).
  • Hardware Auto-Tuning    : Full TPU v5e/v6e MXU hardware optimization, auto-adopting verified batch
                              ladder parameters (Batch 128 @ 390k tok/s) and effective batch scaling.
  • Gradient Accumulation   : Multi-micro-step gradient accumulation for target effective batch size (256/128).
  • Curated SFT Data Blend   :
      - 30% SmolTalk Everyday Conversations & OpenHermes-100k (Instruction following & STEM)
      - 25% Smol-Magpie-Ultra & Apigen-80k (Multi-turn deductive reasoning & agentic tool calls)
      - 20% GSM8K & MetaMathQA (Step-by-step mathematical reasoning with #### anchors)
      - 15% SmolTalk Self-OSS-Instruct (Indented Python algorithms & software implementation)
      - 10% FineWeb-Edu 4.0 Replay (Invariant science anchor preventing catastrophic forgetting)
  • SFT Optimizer Dynamics   :
      - Spheroid Optimizer with low learning rate: 3.0e-5 -> 3.0e-6 (cosine cooldown)
      - Conservative weight decay: 0.01 (preserves foundational manifold topology)
      - 500-step smooth linear warmup with Loss Window Governor
  • Continuous Live Probing  : Generates and logs actual assistant responses to test prompts every 500 steps.
  • Bi-directional Cloud Sync: Asynchronously syncs SFT latest and champion checkpoints and live token
                              telemetry (breakdown by dataset) to bioflo.in.

Usage:
  python3 training/train_v5_sft.py --preset tpu_v5e_1 --effective-batch-size 256 --total-steps 50000 --lr 3e-5
  python3 training/train_v5_sft.py --preset auto --total-steps 50000
"""

from __future__ import annotations

import argparse
import datetime
import gc
import json
import math
import os
os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")
import random
import signal
import sys
import time
from functools import partial
from typing import Any, Dict, List, Optional, Tuple, Union

import jax
import jax.numpy as jnp
from jax import lax
import numpy as np

# Ensure repository root is on sys.path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.corpus import build_tokenizer, format_chatml_prompt, format_stimulus_prompt, format_motor_response, encode_no_special
from src.v5_config import PRESETS_V5
from src.cloud_sync import (
    get_sync_token,
    push_checkpoint,
    pull_checkpoint,
    push_remote_loss_history,
    fetch_remote_loss_history,
    check_remote_manifest,
    detect_source_environment,
    push_remote_token_tracker,
)
from src.jax.v5_model import (
    ModelConfigV5,
    init_params_v5,
    training_rollout,
    emit_step,
    encode_sensory,
    rms_norm,
)
from src.jax.checkpoint import (
    load_raw_checkpoint_dict,
    adapt_and_load_checkpoint_weights,
    discover_latest_checkpoint,
    AsyncCheckpointManager,
)
from autotune import (
    resolve_jax_compute_dtype,
    run_auto_tuner,
    is_oom_error,
    TrainingOOMHandler,
)
from src.jax.oom_recovery import build_oom_stash_payload
from src.jax.data_streamer import LinguisticDataStreamer
from src.jax.spheroid_optimizer import init_spheroid_opt_state, build_spheroid_train_engine
from src.elastic_window import (
    build_online_dataset_iterator,
    build_canonical_eval_split,
    get_default_elastic_buckets,
    ElasticBucketBatcher,
    PrefetchedBatcher,
)


def parse_sft_args(args_list: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CerebroSpheroid V5 Supervised Fine-Tuning (SFT) & Conversational Alignment Engine"
    )
    parser.add_argument("--hf-token", "--hf_token", dest="hf_token", type=str, default=None, help="Hugging Face API token for authenticated dataset streaming")
    parser.add_argument("--preset", type=str, default="auto", choices=["auto", "v5_micro", "v5_small", "v5_compact", "v5_base", "v5_large", "tpu_v5e_1", "tpu_v6e_1"], help="Architecture preset")
    parser.add_argument("--sft_model_name", "--sft-model-name", dest="sft_model_name", type=str, default=None, help="Cloud sync and checkpoint model name (default: {preset}_sft)")
    parser.add_argument("--pretrained_checkpoint", "--pretrained-checkpoint", dest="pretrained_checkpoint", type=str, default=None, help="Path to pre-trained base checkpoint (auto-discovered if None)")
    parser.add_argument("--resume_sft", "--resume-sft", dest="resume_sft", action="store_true", default=False, help="Resume an in-progress SFT run from {preset}_sft_latest.pt")
    parser.add_argument("--fresh_sft", "--fresh-sft", dest="fresh_sft", action="store_true", default=False, help="Force fresh SFT initialization from foundation pre-trained base model, ignoring any existing SFT checkpoints")
    parser.add_argument("--total_steps", "--total-steps", dest="total_steps", type=int, default=50_000, help="Total SFT steps (default: 50,000)")
    parser.add_argument("--target_tokens", "--target-tokens", dest="target_tokens", type=int, default=None, help="Optional token ingestion budget for SFT")
    parser.add_argument("--batch_size", "--batch-size", dest="batch_size", type=int, default=None, help="Micro-batch size per device (auto-selected via hardware config if None)")
    parser.add_argument("--effective_batch_size", "--effective-batch-size", dest="effective_batch_size", type=int, default=256, help="Target global effective batch size (default: 256 for TPU, 128 for GPU; automatically computes grad_accum)")
    parser.add_argument("--max_batch_size", "--max-batch-size", dest="max_batch_size", type=int, default=128, help="Cap on auto-tuned micro-batch size (default: 128)")
    parser.add_argument("--grad_accum", "--grad-accum", dest="grad_accum", type=int, default=1, help="Gradient accumulation micro-steps per optimizer update")
    parser.add_argument("--prompt_len", "--prompt-len", dest="prompt_len", type=int, default=512, help="Sensory context prompt length (default: 512 tokens)")
    parser.add_argument("--seq_len", "--seq-len", dest="seq_len", type=int, default=1024, help="Motor action target length (default: 1024 tokens)")
    parser.add_argument("--max_seq_len", "--max-seq-len", dest="max_seq_len", type=int, default=None, help="Expanded RoPE context horizon for SFT (defaults to >= prompt_len+seq_len; supports up to 1,048,576)")
    parser.add_argument("--sensory_position_steps", "--sensory-position-steps", dest="sensory_position_steps", type=int, default=None, help="Optional learned sensory position table override for SFT (auto-grows up to 8192)")
    parser.add_argument("--max_phase_steps", "--max-phase-steps", dest="max_phase_steps", type=int, default=None, help="Optional learned motor phase table override for SFT (auto-grows up to 8192)")
    parser.add_argument("--rope_theta", "--rope-theta", dest="rope_theta", type=float, default=None, help="Optional RoPE base frequency override (auto ABF-scales above 32k when omitted)")
    parser.add_argument("--lr", type=float, default=3.0e-5, help="Peak SFT learning rate (default: 3.0e-5)")
    parser.add_argument("--min_lr", "--min-lr", dest="min_lr", type=float, default=3.0e-6, help="SFT floor learning rate (default: 3.0e-6)")
    parser.add_argument("--warmup_steps", "--warmup-steps", dest="warmup_steps", type=int, default=500, help="Linear warmup steps (default: 500)")
    parser.add_argument("--weight_decay", "--weight-decay", dest="weight_decay", type=float, default=0.01, help="SFT weight decay (default: 0.01)")
    parser.add_argument("--repetition_penalty", "--repetition-penalty", dest="repetition_penalty", type=float, default=1.20, help="Motor action repetition penalty (default: 1.20)")
    parser.add_argument("--scmer-lambda", "--scmer_lambda", dest="scmer_lambda", type=float, default=0.001, help="Selective Cosine-Margin Embedding Regularization strength (default: 0.001)")
    parser.add_argument("--scmer-margin", "--scmer_margin", dest="scmer_margin", type=float, default=0.10, help="Cosine margin threshold m above which positive similarity is penalized")
    parser.add_argument("--scmer-subsample", "--scmer_subsample", dest="scmer_subsample", type=int, default=512, help="Number of token embedding rows sampled per regularizer event")
    parser.add_argument("--scmer-pair-samples", "--scmer_pair_samples", dest="scmer_pair_samples", type=int, default=8192, help="Number of unique unordered token pairs sampled without replacement")
    parser.add_argument("--scmer-interval", "--scmer_interval", dest="scmer_interval", type=int, default=8, help="Apply SCMER regularization every N optimizer updates")
    parser.add_argument("--save_interval", "--save-interval", dest="save_interval", type=int, default=250, help="Checkpoint save step interval (default: 250)")
    parser.add_argument("--eval_interval", "--eval-interval", dest="eval_interval", type=int, default=100, help="Validation step interval (default: 100)")
    parser.add_argument("--probe_interval", "--probe-interval", dest="probe_interval", type=int, default=500, help="Live generation probe step interval (default: 500)")
    parser.add_argument("--checkpoint_dir", "--checkpoint-dir", dest="checkpoint_dir", type=str, default="/content/checkpoints" if os.path.exists("/content") else "checkpoints/sft", help="Checkpoint storage directory")
    parser.add_argument("--scratch_dir", dest="scratch_dir", type=str, default="/tmp/cerebro_v5_sft", help="Fast local disk for staging")
    parser.add_argument("--cloud_sync", "--cloud-sync", dest="cloud_sync", action=argparse.BooleanOptionalAction, default=True, help="Live bi-directional sync with bioflo.in")
    parser.add_argument("--cloud_url", dest="cloud_url", type=str, default="https://bioflo.in/api/cerebro/sync.php", help="bioflo.in sync endpoint")
    parser.add_argument(
        "--cloud_token",
        dest="cloud_token",
        type=str,
        default=get_sync_token(),
        help="Sync token (defaults to BIOFLO_SYNC_TOKEN environment variable or website vault)",
    )
    parser.add_argument("--sampling_p", "--sampling-p", dest="sampling_p", type=float, default=1.0, help="Sampling probability for deliberation (1.0 for teacher forcing, 0.5 for scheduled deliberation)")
    parser.add_argument("--deliberation_mode", dest="deliberation_mode", type=str, default="teacher_forcing", choices=["teacher_forcing", "scheduled", "pitfall_recovery", "internal"], help="Deliberation mode")
    parser.add_argument("--confidence_thinking", "--confidence-thinking", dest="confidence_thinking", action=argparse.BooleanOptionalAction, default=False, help="Enable calibrated confidence-gated adaptive thinking cycles for SFT & dynamic early-exit inference (default: False)")
    parser.add_argument("--thinking_cycles", "--thinking-cycles", dest="thinking_cycles", type=int, default=None, help="Explicit fixed thinking_cycles override (e.g. 2 to match v5_small Phase 1 checkpoint)")
    parser.add_argument("--num_sensory_layers", "--num-sensory-layers", dest="num_sensory_layers", type=int, default=None, help="Override num_sensory_layers (auto-inferred from pretrained checkpoint if omitted)")
    parser.add_argument("--min_thinking_cycles", "--min-thinking-cycles", dest="min_thinking_cycles", type=int, default=1, help="Minimum deliberation cycles before confidence early-exit can trigger (default: 1)")
    parser.add_argument("--max_thinking_cycles", "--max-thinking-cycles", dest="max_thinking_cycles", type=int, default=6, help="Maximum deliberation cycles for confidence-gated SFT thinking (default: 6; raise to 8 for deep reasoning)")
    parser.add_argument("--thinking_halt_threshold", "--thinking-halt-threshold", dest="thinking_halt_threshold", type=float, default=0.80, help="Confidence threshold for dynamic early exit during inference (default: 0.80)")
    parser.add_argument("--thinking_confidence_weight", "--thinking-confidence-weight", dest="thinking_confidence_weight", type=float, default=0.15, help="Calibrated BCE supervision weight for core.halting_gate during SFT (default: 0.15)")
    parser.add_argument("--thinking_target_cycles", "--thinking-target-cycles", dest="thinking_target_cycles", type=float, default=2.5, help="PonderNet geometric prior mean cycle budget to prevent halting collapse (default: 2.5)")
    parser.add_argument("--thinking_cost_weight", "--thinking-cost-weight", dest="thinking_cost_weight", type=float, default=0.005, help="PonderNet geometric KL regularization weight during SFT (default: 0.005)")
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "bf16", "fp16", "fp32"], help="Matrix compute dtype")
    parser.add_argument("--remat", type=str, default="false", choices=["true", "false", "auto"], help="Activation rematerialization (default: false for peak throughput)")
    parser.add_argument("--auto_tune", "--auto-tune", dest="auto_tune", action=argparse.BooleanOptionalAction, default=True, help="Verify hardware config with AutoTuner or reuse cached optimal config")
    parser.add_argument("--force_tune", "--force-tune", dest="force_tune", action=argparse.BooleanOptionalAction, default=False, help="Re-benchmark batch ladder even if cached config exists")
    parser.add_argument("--tune_objective", "--tune-objective", dest="tune_objective", type=str, default="tok_per_sec", choices=["tok_per_sec", "tokens/sec", "balanced", "steps_per_sec", "steps/s", "loss_reduction_per_sec", "loss_reduction_sec", "loss reduction/sec"], help="AutoTuner objective: 'tok_per_sec' (throughput), 'steps_per_sec' (update rate), 'loss_reduction_per_sec' (dLoss/dt), or 'balanced'")
    parser.add_argument("--target_eval_loss", "--target-eval-loss", dest="target_eval_loss", type=float, default=0.60, help="Target held-out evaluation loss for convergence (default: 0.60)")
    parser.add_argument("--consistent_eval_threshold", "--consistent-eval-threshold", dest="consistent_eval_threshold", type=int, default=3, help="Consecutive evaluations required <= target-eval-loss to confirm convergence (default: 3)")
    parser.add_argument("--dataset_source", "--data-source", dest="dataset_source", type=str, default="conversational_sft", help="SFT streaming dataset mixture ('conversational_sft' for AjitKumar-Bio frontier/agentic/anti-sycophancy + DeepWeb/DeepSynth replay, or 'chat_thinking' for local offline 15k CoT)")
    parser.add_argument("--inject_retrieval", "--inject-retrieval", dest="inject_retrieval", action=argparse.BooleanOptionalAction, default=False, help="Mix ~10%% long-context retrieval curriculum samples from data/retrieval_curriculum_data.jsonl into SFT")
    parser.add_argument("--elastic_buckets", "--elastic-buckets", dest="elastic_buckets", action=argparse.BooleanOptionalAction, default=False, help="Use multi-bucket elastic SFT windows up to (prompt_len, seq_len) so short chats are not padded to full long-context length")
    parser.add_argument("--procedural_parquet", "--procedural-parquet", dest="procedural_parquet", type=str, default=None, help="Optional local Parquet/JSONL file (e.g. world_knowledge_procedural_sft.parquet) to mix into SFT with memory_text -> memory_ids grounding")
    parser.add_argument("--procedural_ratio", "--procedural-ratio", dest="procedural_ratio", type=float, default=0.25, help="Sampling ratio [0.0, 1.0] for --procedural_parquet rows mixed with --dataset_source")
    parser.add_argument("--memory_len", "--memory-len", dest="memory_len", type=int, default=0, help="Fixed token length for memory_text -> memory_ids sensory_kv injection (defaults to 128 when --procedural_parquet is set)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for local procedural dataset mixing")
    parser.add_argument("--loss_window_governor", "--loss-window-governor", dest="loss_window_governor", action=argparse.BooleanOptionalAction, default=True, help="Automatically damp LR when loss climbs")
    parser.add_argument("--loss_ceiling", "--loss-ceiling", dest="loss_ceiling", type=float, default=2.50, help="Loss ceiling threshold for governor")
    parser.add_argument("--loss_floor", "--loss-floor", dest="loss_floor", type=float, default=0.40, help="Loss floor threshold for governor")
    parser.add_argument("--encephalization_warmup_steps", "--encephalization-warmup-steps", dest="encephalization_warmup_steps", type=int, default=1000, help="Steps to smoothly transition motor surface readout from core to outer mantle")
    parser.add_argument("--opt_memory_mode", "--opt-memory-mode", dest="opt_memory_mode", type=str, default="compact", choices=["compact", "exact", "fp32"], help="Optimizer memory mode: compact (BF16 m + stochastic rounding, default), exact (BF16 m + uint16 low-bit residual), or fp32")
    parser.add_argument("--num_mtp_heads", "--num-mtp-heads", dest="num_mtp_heads", type=int, default=1, help="Multi-Token Prediction (MTP) heads for native speculative decoding (default: 1 = off; set 2..4 during SFT)")
    parser.add_argument("--mtp_loss_weight", "--mtp-loss-weight", dest="mtp_loss_weight", type=float, default=0.3, help="Auxiliary loss weight for MTP speculative heads when --num_mtp_heads > 1 (default: 0.3)")
    parser.add_argument("--mp_size", "--mp-size", dest="mp_size", type=int, default=0, help="Tensor/model-parallel shard count across devices (0=auto: split across multi-GPU, 1=single-device)")
    parser.add_argument("--chatml_prompts", "--chatml-prompts", dest="chatml_prompts", action=argparse.BooleanOptionalAction, default=True, help="Format SFT prompts and live probes in canonical ChatML (default: True)")
    parser.add_argument("--elastic_window", "--elastic-window", dest="elastic_window", action=argparse.BooleanOptionalAction, default=False, help="Enable multi-bucket elastic prompt/target shapes for L > 1 midtrain-to-SFT transition (default: False)")
    parser.add_argument("--rest_em_jsonl", "--rest-em-jsonl", dest="rest_em_jsonl", type=str, default=None, help="Optional SNR-teacher ReST-EM filtered JSONL file to mix into SFT")
    parser.add_argument("--rest_em_ratio", "--rest-em-ratio", dest="rest_em_ratio", type=float, default=0.25, help="Sampling ratio [0.0, 1.0] for --rest_em_jsonl trajectories mixed into SFT (default: 0.25)")

    parsed = parser.parse_args(args_list)
    raw_args = args_list if args_list is not None else sys.argv[1:]
    parsed.remat_explicit = any(
        arg == "--remat" or arg.startswith("--remat=")
        for arg in raw_args
    )
    parsed.batch_size_explicit = any(
        arg in ("--batch_size", "--batch-size") or arg.startswith(("--batch_size=", "--batch-size="))
        for arg in raw_args
    )
    return parsed


# Interactive test prompts for live generation probing during SFT
SFT_PROBE_PROMPTS = [
    "hi",
    "what is earth?",
    "python script to sort a list",
    "What is 15 + 27?",
    "what is a pixel?",
    "what is the capital of Germany?",
    "Write a clean Python function that checks if a given string is a palindrome:",
    "select all users from database where age > 21",
    "If Tom has 15 books and gives 4 to Alice and 3 to Bob, how many books does Tom have left?",
]


def run_live_probe(
    params: Dict[str, jnp.ndarray],
    buffers: Tuple[jnp.ndarray, jnp.ndarray],
    config: ModelConfigV5,
    tokenizer: Any,
    prompt_len: int,
    gen_len: int = 512,
    chatml_prompts: bool = True,
):
    """Executes live greedy autoregressive rollout on test prompts to inspect conversational alignment."""
    print("\n" + "-" * 76)
    print("🔬 [SFT Live Conversational & Reasoning Probe]")
    print("-" * 76)

    for idx, p_text in enumerate(SFT_PROBE_PROMPTS, 1):
        formatted_prompt = format_chatml_prompt(p_text) if chatml_prompts else format_stimulus_prompt(p_text)
        if hasattr(tokenizer, "encode"):
            raw_ids = encode_no_special(tokenizer, formatted_prompt)
        else:
            raw_ids = [1] * len(formatted_prompt.split())

        if len(raw_ids) > prompt_len:
            prefix_len = min(32, prompt_len // 4)
            suffix_len = prompt_len - prefix_len
            p_trimmed = raw_ids[:prefix_len] + raw_ids[-suffix_len:]
        else:
            p_trimmed = raw_ids if raw_ids else [0]
        # Pass unpadded prompt identically to generate_text_jax chat inference
        p_arr = jnp.asarray([p_trimmed], dtype=jnp.int32)

        try:
            # Autoregressive generation rollout (targets=None, feedback_tokens=None)
            logits_out = training_rollout(
                params=params,
                prompts=p_arr,
                target_len=gen_len,
                buffers=buffers,
                config=config,
                feedback_tokens=None,
                targets=None,
                remat=False,
                repetition_penalty=1.20,
            )
            gen_ids = np.asarray(jnp.argmax(logits_out[0], axis=-1))

            eos_id = getattr(tokenizer, "eos_token_id", 2) or 2
            valid_ids = []
            for t_id in gen_ids:
                if int(t_id) == eos_id:
                    break
                valid_ids.append(int(t_id))

            if hasattr(tokenizer, "decode"):
                raw_text = tokenizer.decode(valid_ids).strip()
            else:
                raw_text = f"[Tokens: {len(valid_ids)}]"

            # Clean output display using 3-tier cognitive parser
            from src.corpus import parse_model_output
            parsed = parse_model_output(raw_text)

            print(f"▶ Q{idx}: {p_text}")
            if parsed.get("thinking"):
                print(f"  💭 Thought: {parsed['thinking']}")
            if parsed.get("tool_calls"):
                print(f"  ⚡ Action : {parsed['tool_calls']}")
            ans_display = parsed.get("answer") or parsed.get("raw") or "..."
            print(f"  🧠 Answer : {ans_display}\n")
        except Exception as e:
            print(f"  [Probe notice for Q{idx}: {e}]")

    print("-" * 76 + "\n")


def main(args=None):
    if args is None:
        args = parse_sft_args()

    # 0. Hugging Face Authentication & Token Resolution
    from src.hf_utils import setup_hf_token
    setup_hf_token(getattr(args, "hf_token", None), verbose=True)

    # Graceful shutdown handling
    shutdown_requested = False

    def sig_handler(sig, frame):
        nonlocal shutdown_requested
        print("\n🛑 [SFT Shutdown] Received termination signal. Flushing checkpoint safely...")
        shutdown_requested = True

    signal.signal(signal.SIGINT, sig_handler)
    signal.signal(signal.SIGTERM, sig_handler)

    devices = jax.devices()
    num_devices = len(devices)
    dev_kind = devices[0].device_kind.lower() if devices else ""
    backend = jax.default_backend().lower()
    is_tpu = "tpu" in dev_kind or "tpu" in backend

    # Hardware & Preset Resolution
    if args.preset == "auto":
        if "v6" in dev_kind or "trillium" in dev_kind:
            args.preset = "tpu_v6e_1"
        elif "v5" in dev_kind or is_tpu:
            args.preset = "tpu_v5e_1"
        else:
            args.preset = "v5_small"

    base_preset = "v5_small" if args.preset in ("tpu_v5e_1", "tpu_v6e_1") else args.preset
    sft_model_name = args.sft_model_name or f"{base_preset}_sft"

    # Hardware Auto-Tuning & Micro-Batch Optimization
    remat_choice = True if str(args.remat).lower() == "true" else False
    max_bs = getattr(args, "max_batch_size", None) or 128

    req_mp_cfg = int(getattr(args, "mp_size", 0) or 0)
    _will_use_mp = num_devices > 1 and (req_mp_cfg > 1 or req_mp_cfg == 0)
    if _will_use_mp and not getattr(args, "force_tune", False):
        _auto_mp = min(num_devices, 2) if (is_tpu or num_devices >= 2) else 1
        _target_mp = num_devices if (req_mp_cfg == 0 and not is_tpu) else (_auto_mp if req_mp_cfg == 0 else req_mp_cfg)
        _eff_fsdp = max(1, num_devices // max(1, _target_mp))
        if not getattr(args, "batch_size_explicit", False) or args.batch_size is None:
            args.batch_size = _eff_fsdp if is_tpu else (2 if args.seq_len <= 2048 else 1)
        elif args.batch_size % _eff_fsdp != 0:
            args.batch_size = max(_eff_fsdp, (int(args.batch_size) // _eff_fsdp) * _eff_fsdp)
        remat_choice = True if str(args.remat).lower() in ("true", "auto") else False
        print(
            f"🧩 [SFT SPMD] Skipping single-device autotuner; starting with batch_size={args.batch_size}, "
            f"remat={remat_choice} across {num_devices} devices (fsdp={_eff_fsdp}, mp={_target_mp})."
        )
    elif getattr(args, "auto_tune", True):
        best_cfg = run_auto_tuner(
            preset=args.preset,
            seq_len=args.seq_len,
            dtype=args.dtype,
            use_cached_config=not getattr(args, "force_tune", False),
            force_tune=getattr(args, "force_tune", False),
            upload_winner=True,
            cloud_url=args.cloud_url,
            cloud_token=args.cloud_token,
            verbose=True,
            tune_objective=getattr(args, "tune_objective", "tok_per_sec"),
            prompt_len=args.prompt_len,
            max_batch_size=max_bs,
            effective_batch_size=(int(args.effective_batch_size) if (getattr(args, "effective_batch_size", None) or 0) > 0 else None),
            dp_size=1,
            opt_memory_mode=getattr(args, "opt_memory_mode", "compact"),
        )
        if not getattr(args, "batch_size_explicit", False) or args.batch_size is None:
            args.batch_size = best_cfg["batch_size"]
        if str(args.remat).lower() == "auto":
            remat_choice = bool(best_cfg["remat"])
        elif not getattr(args, "remat_explicit", False) and bool(best_cfg.get("remat", False)):
            remat_choice = True
        else:
            remat_choice = (str(args.remat).lower() == "true")
        try:
            from autotune.adapters.v5 import clear_v5_adapter_cache
            clear_v5_adapter_cache()
            jax.clear_caches()
            gc.collect()
        except Exception:
            pass
        print(f"\n⚡ Applying Tuned Hyperparameters for SFT: batch_size={args.batch_size}, remat={remat_choice}")
        if "tok_per_sec" in best_cfg and best_cfg["tok_per_sec"] > 0:
            m_type = best_cfg.get("memory_type", "HBM" if is_tpu else "VRAM")
            v_gb = best_cfg.get("memory_gb", best_cfg.get("vram_gb", 0))
            v_pct = best_cfg.get("memory_utilization_pct", best_cfg.get("vram_utilization_pct", 0))
            sps = best_cfg.get("steps_per_sec", 0.0)
            sps_str = f"{sps:.2f} steps/s | " if sps and sps > 0 else ""
            print(f"⚡ Target Benchmark Speed: {sps_str}{best_cfg['tok_per_sec']:,.0f} tok/s ({m_type}: {v_gb:.1f} GB, {v_pct:.1f}% utilization)")
    elif args.batch_size is None:
        if is_tpu:
            args.batch_size = 128
        else:
            args.batch_size = 16
    elif max_bs is not None:
        args.batch_size = min(int(args.batch_size), int(max_bs))

    # Effective Batch Size & Gradient Accumulation
    eff_target = getattr(args, "effective_batch_size", None)
    if eff_target is not None and eff_target > 0:
        if args.batch_size > eff_target:
            args.batch_size = eff_target
        args.grad_accum = max(1, eff_target // max(1, args.batch_size))
        eff_bs = args.batch_size * args.grad_accum
        print(f"⚡ [SFT Batch Scaling] Target Effective Batch Size: {eff_bs} (Micro Batch: {args.batch_size} × Grad Accum: {args.grad_accum})")
    else:
        args.grad_accum = getattr(args, "grad_accum", 1)
        eff_bs = args.batch_size * args.grad_accum

    eff_batch_size = eff_bs
    oom_handler = TrainingOOMHandler(
        initial_batch_size=args.batch_size,
        effective_batch_size=eff_batch_size,
        initial_grad_accum=args.grad_accum,
        remat=remat_choice,
        min_batch_size=1,
        verbose=True,
    )
    tokens_per_opt_step = eff_batch_size * (args.prompt_len + args.seq_len)
    if getattr(args, "target_tokens", None) is not None and args.target_tokens > 0:
        calculated_steps = int(math.ceil(float(args.target_tokens) / max(1.0, float(tokens_per_opt_step))))
        args.total_steps = calculated_steps
        print(f"🎯 [Target Token Budget] {args.target_tokens/1e9:.2f} Billion Tokens -> Scheduled for {args.total_steps:,} Steps (at {tokens_per_opt_step:,} tok/step)")

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.scratch_dir, exist_ok=True)

    if "HF_HOME" not in os.environ:
        os.environ["HF_HOME"] = "/tmp/hf_cache"
    os.makedirs(os.environ["HF_HOME"], exist_ok=True)

    if args.sampling_p < 1.0 - 1e-4 and args.deliberation_mode == "teacher_forcing":
        args.deliberation_mode = "scheduled"

    print("=" * 84)
    print("🧠 CEREBROSPHEROID V5: CONVERSATIONAL & REASONING SFT ENGINE")
    print("=" * 84)
    print(f"  Architecture Preset : {args.preset} (Base: {base_preset})")
    print(f"  SFT Model Registry  : {sft_model_name}")
    print(f"  Total SFT Steps     : {args.total_steps:,}")
    print(f"  Batch Configuration : Micro Batch {args.batch_size} × Grad Accum {args.grad_accum} = Effective Batch {eff_batch_size}")
    print(f"  Context Budget      : Prompt={args.prompt_len} tok | Target={args.seq_len} tok")
    print(f"  Deliberation Policy : Mode={args.deliberation_mode} | Sampling P={args.sampling_p:.2f}")
    print(f"  Speculative MTP     : num_mtp_heads={max(1, int(args.num_mtp_heads))} (loss_weight={args.mtp_loss_weight:g})")
    if getattr(args, "confidence_thinking", False):
        print(
            f"  Confidence Thinking : ENABLED | Cycles={args.min_thinking_cycles}..{args.max_thinking_cycles} "
            f"(target_avg={args.thinking_target_cycles:g}, halt_thresh={args.thinking_halt_threshold:.2f}, "
            f"conf_w={args.thinking_confidence_weight:g}, kl_w={args.thinking_cost_weight:g})"
        )
    else:
        print("  Confidence Thinking : DISABLED (fixed preset thinking_cycles)")
    print(f"  Learning Rate Decay : {args.lr:g} -> {args.min_lr:g} ({args.warmup_steps} step warmup)")
    print(f"  Convergence Target  : Held-out Loss <= {args.target_eval_loss:.4f} (Consecutive threshold: {args.consistent_eval_threshold})")
    print(f"  Weight Decay        : {args.weight_decay:g}")
    print(f"  Cloud Sync          : {args.cloud_sync} (Endpoint: {args.cloud_url})")
    print(f"  Checkpoints Dir     : {args.checkpoint_dir}")
    print("=" * 84)

    # 1. Model Configuration & Memory Buffers
    config_dict = PRESETS_V5.get(base_preset, PRESETS_V5["v5_small"]).copy()
    if getattr(args, "num_sensory_layers", None) is not None:
        config_dict["num_sensory_layers"] = max(1, int(args.num_sensory_layers))
    elif getattr(args, "pretrained_checkpoint", None) and os.path.exists(args.pretrained_checkpoint):
        try:
            _peek_ckpt = load_raw_checkpoint_dict(args.pretrained_checkpoint)
            if isinstance(_peek_ckpt, dict) and _peek_ckpt.get("num_sensory_layers") is not None:
                _inferred_sl = max(1, int(_peek_ckpt["num_sensory_layers"]))
                if _inferred_sl != int(config_dict.get("num_sensory_layers", 1)):
                    print(f"🔎 Auto-matched num_sensory_layers={_inferred_sl} from checkpoint metadata (preset was {config_dict.get('num_sensory_layers')}).")
                    config_dict["num_sensory_layers"] = _inferred_sl
        except Exception:
            pass
    if getattr(args, "thinking_cycles", None) is not None:
        config_dict["thinking_cycles"] = max(1, int(args.thinking_cycles))
    config_dict["num_mtp_heads"] = max(1, int(args.num_mtp_heads))
    if getattr(args, "confidence_thinking", False):
        min_c = max(1, int(getattr(args, "min_thinking_cycles", 1)))
        max_c = max(min_c, int(getattr(args, "max_thinking_cycles", 6)))
        config_dict["use_adaptive_thinking"] = True
        config_dict["use_confidence_thinking"] = True
        config_dict["min_thinking_cycles"] = min_c
        config_dict["max_thinking_cycles"] = max_c
        config_dict["thinking_halt_threshold"] = float(getattr(args, "thinking_halt_threshold", 0.80))
        config_dict["thinking_confidence_loss_weight"] = float(getattr(args, "thinking_confidence_weight", 0.15))
        config_dict["thinking_target_avg_cycles"] = float(getattr(args, "thinking_target_cycles", 2.5))
        config_dict["thinking_cost_weight"] = float(getattr(args, "thinking_cost_weight", 0.005))
    config = ModelConfigV5(**config_dict)
    import dataclasses as _dc
    from src.v5_config import MAX_AUTO_LEARNED_POS_STEPS, MAX_CONTEXT_LENGTH, resolve_long_context_rope_theta
    req_sft_ctx = min(
        MAX_CONTEXT_LENGTH,
        max(
            int(getattr(config, "max_seq_len", 2048)),
            int(args.prompt_len) + int(args.seq_len),
            int(getattr(args, "max_seq_len", 0) or 0),
        ),
    )
    auto_sft_pos = min(req_sft_ctx, MAX_AUTO_LEARNED_POS_STEPS)
    eff_sft_sens_pos = (
        max(1, min(int(args.sensory_position_steps), MAX_CONTEXT_LENGTH))
        if getattr(args, "sensory_position_steps", None) is not None
        else max(int(getattr(config, "sensory_position_steps", 2048)), auto_sft_pos)
    )
    eff_sft_phase_steps = (
        max(1, min(int(args.max_phase_steps), MAX_CONTEXT_LENGTH))
        if getattr(args, "max_phase_steps", None) is not None
        else max(int(getattr(config, "max_phase_steps", 2048)), auto_sft_pos)
    )
    if getattr(args, "rope_theta", None) is not None:
        eff_sft_theta = float(args.rope_theta)
    elif req_sft_ctx > 32768:
        eff_sft_theta = max(
            float(getattr(config, "rope_theta", 500000.0)),
            resolve_long_context_rope_theta(req_sft_ctx),
        )
    else:
        eff_sft_theta = float(getattr(config, "rope_theta", 500000.0))
    config = _dc.replace(
        config,
        max_seq_len=max(req_sft_ctx, eff_sft_sens_pos, eff_sft_phase_steps),
        sensory_position_steps=eff_sft_sens_pos,
        max_phase_steps=eff_sft_phase_steps,
        rope_theta=eff_sft_theta,
    )
    target_dtype, dtype_str = resolve_jax_compute_dtype(args.dtype)

    init_rng = jax.random.PRNGKey(42)
    params, buffers = init_params_v5(init_rng, config=config)
    params = {k: v.astype(target_dtype) for k, v in params.items()}

    # 2. Base Checkpoint Loading or SFT Resumption
    start_step = 0
    start_cumulative_tokens = 0
    best_eval_loss = float("inf")
    loaded_source = None

    # Candidate paths for resuming an in-progress SFT run (native .safetensors prioritized over legacy .pt)
    sft_candidates = [
        args.pretrained_checkpoint if (args.pretrained_checkpoint and "sft" in os.path.basename(args.pretrained_checkpoint)) else None,
        os.path.join(args.checkpoint_dir, f"{sft_model_name}_latest.safetensors"),
        os.path.join(args.checkpoint_dir, f"{sft_model_name}_best.safetensors"),
        os.path.join(args.checkpoint_dir, f"{base_preset}_sft_latest.safetensors"),
        os.path.join(args.checkpoint_dir, f"{base_preset}_sft_best.safetensors"),
        os.path.join(args.checkpoint_dir, "v5_small_sft_latest.safetensors"),
        os.path.join(args.checkpoint_dir, "v5_small_sft_best.safetensors"),
        os.path.join(REPO_ROOT, "checkpoints", f"{sft_model_name}_latest.safetensors"),
        os.path.join(REPO_ROOT, "checkpoints", f"{sft_model_name}_best.safetensors"),
        os.path.join(REPO_ROOT, "checkpoints", f"{base_preset}_sft_latest.safetensors"),
        os.path.join(REPO_ROOT, "checkpoints", f"{base_preset}_sft_best.safetensors"),
        os.path.join(args.checkpoint_dir, f"{sft_model_name}_latest.pt"),
        os.path.join(args.checkpoint_dir, f"{sft_model_name}_best.pt"),
        os.path.join(args.checkpoint_dir, f"{base_preset}_sft_latest.pt"),
        os.path.join(args.checkpoint_dir, f"{base_preset}_sft_best.pt"),
        os.path.join(args.checkpoint_dir, "v5_small_sft_latest.pt"),
        os.path.join(args.checkpoint_dir, "v5_small_sft_best.pt"),
        os.path.join(REPO_ROOT, "checkpoints", f"{sft_model_name}_latest.pt"),
        os.path.join(REPO_ROOT, "checkpoints", f"{sft_model_name}_best.pt"),
        os.path.join(REPO_ROOT, "checkpoints", f"{base_preset}_sft_latest.pt"),
        os.path.join(REPO_ROOT, "checkpoints", f"{base_preset}_sft_best.pt"),
        os.path.join(REPO_ROOT, "checkpoints", "v5_small_sft_master_diverse.pt"),
        os.path.join(REPO_ROOT, "checkpoints", "v5_small_sft_best.pt"),
    ]
    sft_resume_path = next((p for p in sft_candidates if p and os.path.exists(p)), None)

    if getattr(args, "fresh_sft", False):
        args.resume_sft = False
        sft_resume_path = None
        print("🌱 [Option A] Fresh SFT requested: discarding any existing SFT checkpoints and loading pre-trained foundation weights.")

    # If resume_sft is requested but not found locally, attempt remote pull from bioflo.in
    if args.resume_sft and not sft_resume_path and args.cloud_sync:
        print(f"\n📥 SFT checkpoint not found locally. Checking remote manifest for [{sft_model_name}] on bioflo.in...")
        try:
            manifest = check_remote_manifest(model=sft_model_name, url=args.cloud_url, token=args.cloud_token)
            models_dict = manifest.get("models", {}) or {}
            flat_manifest = manifest.get("manifest", {}) or {}
            target_remote_sft = None
            for cand_name in (sft_model_name, f"{base_preset}_sft", "v5_small_sft"):
                flat_entry = flat_manifest.get(f"{cand_name}_latest") or {}
                if cand_name in models_dict or int(flat_entry.get("size_bytes", 0) or 0) > 0:
                    target_remote_sft = cand_name
                    break

            if target_remote_sft:
                dest_file = os.path.join(args.checkpoint_dir, f"{sft_model_name}_latest.pt")
                print(f"🔄 [cloud_sync] Pulling remote SFT checkpoint [{target_remote_sft}] to {dest_file}...")
                success = pull_checkpoint(
                    local_dest=dest_file,
                    target_type="latest",
                    model=target_remote_sft,
                    url=args.cloud_url,
                    token=args.cloud_token,
                )
                if success and os.path.exists(dest_file):
                    sft_resume_path = dest_file
        except Exception as e:
            print(f"⚠️ Remote SFT pull notice: {e}")

    if args.resume_sft and not sft_resume_path:
        raise RuntimeError(
            f"--resume_sft was requested for [{sft_model_name}], but no local or remote SFT checkpoint could be loaded. "
            "Refusing to silently fall back to base pretraining weights."
        )

    if args.resume_sft and sft_resume_path:
        print(f"\n🔄 [SFT Resume] Resuming in-progress SFT from: {sft_resume_path}")
        ckpt = load_raw_checkpoint_dict(sft_resume_path)
        start_step = int(ckpt.get("step", 0))
        start_cumulative_tokens = int(ckpt.get("cumulative_tokens", 0))
        best_eval_loss = float(ckpt.get("eval_loss", float("inf")))
        _resumed_sl = ckpt.get("num_sensory_layers")
        if _resumed_sl is not None and int(_resumed_sl) != int(getattr(config, "num_sensory_layers", 1)):
            print(f"🔎 Auto-matched num_sensory_layers={int(_resumed_sl)} from resumed SFT checkpoint (was {config.num_sensory_layers}).")
            config = _dc.replace(config, num_sensory_layers=max(1, int(_resumed_sl)))
            params, buffers = init_params_v5(init_rng, config=config)
        restored, buffers = adapt_and_load_checkpoint_weights(ckpt, params, target_dtype, config, buffers=buffers, apply_net2net=False)
        print(f"✓ Resumed SFT Step {start_step:,} (Eval Loss: {best_eval_loss:.4f}, Restored: {restored}/{len(params)} arrays)")
        loaded_source = sft_resume_path
    else:
        # Discover or download base pre-trained foundation model (.safetensors prioritized over .pt)
        cand_paths = [
            args.pretrained_checkpoint,
            os.path.join(args.checkpoint_dir, f"{args.preset}_latest.safetensors"),
            os.path.join(args.checkpoint_dir, f"{args.preset}_best.safetensors"),
            os.path.join(args.checkpoint_dir, f"{base_preset}_latest.safetensors"),
            os.path.join(args.checkpoint_dir, f"{base_preset}_best.safetensors"),
            os.path.join(args.checkpoint_dir, "v5_small_latest.safetensors"),
            os.path.join(args.checkpoint_dir, "v5_small_best.safetensors"),
            os.path.join(REPO_ROOT, "checkpoints", f"{base_preset}_latest.safetensors"),
            os.path.join(REPO_ROOT, "checkpoints", f"{base_preset}_best.safetensors"),
            os.path.join(REPO_ROOT, "checkpoints", f"{base_preset}_bioflo_latest.safetensors"),
            os.path.join(REPO_ROOT, "checkpoints", "sft", f"{base_preset}_latest.safetensors"),
            os.path.join(args.checkpoint_dir, f"{args.preset}_latest.pt"),
            os.path.join(args.checkpoint_dir, f"{args.preset}_best.pt"),
            os.path.join(args.checkpoint_dir, f"{base_preset}_latest_step900k.pt"),
            os.path.join(args.checkpoint_dir, f"{base_preset}_latest.pt"),
            os.path.join(args.checkpoint_dir, f"{base_preset}_best.pt"),
            os.path.join(args.checkpoint_dir, "v5_small_latest_step900k.pt"),
            os.path.join(args.checkpoint_dir, "v5_small_latest.pt"),
            os.path.join(args.checkpoint_dir, "v5_small_best.pt"),
            os.path.join(REPO_ROOT, "checkpoints", f"{base_preset}_latest_step900k.pt"),
            os.path.join(REPO_ROOT, "checkpoints", f"{base_preset}_latest.pt"),
            os.path.join(REPO_ROOT, "checkpoints", f"{base_preset}_best.pt"),
            os.path.join(REPO_ROOT, "checkpoints", f"{base_preset}_bioflo_latest.pt"),
            os.path.join(REPO_ROOT, "checkpoints", "sft", f"{base_preset}_latest.pt"),
            os.path.join(REPO_ROOT, "checkpoints", "sft", f"{base_preset}_best.pt"),
            os.path.join(REPO_ROOT, "checkpoints", "v5_small_latest_step900k.pt"),
            os.path.join(REPO_ROOT, "checkpoints", "v5_small_latest.pt"),
            os.path.join(REPO_ROOT, "checkpoints", "v5_small_best.pt"),
        ]
        base_ckpt_path = next((p for p in cand_paths if p and os.path.exists(p)), None)

        if not base_ckpt_path and args.cloud_sync:
            print(f"\n📥 Base pre-trained checkpoint not found locally. Inspecting remote manifest on bioflo.in...")
            try:
                manifest = check_remote_manifest(url=args.cloud_url, token=args.cloud_token)
                models_dict = manifest.get("models", {})
                target_remote_model = base_preset
                if args.preset in models_dict:
                    target_remote_model = args.preset
                elif "v5_small" in models_dict:
                    target_remote_model = "v5_small"

                dest_file = os.path.join(args.checkpoint_dir, f"{args.preset}_latest.pt")
                print(f"🔄 [cloud_sync] Downloading [{target_remote_model}] latest.pt from {args.cloud_url}...")
                success = pull_checkpoint(
                    local_dest=dest_file,
                    target_type="latest",
                    model=target_remote_model,
                    url=args.cloud_url,
                    token=args.cloud_token,
                )
                if success and os.path.exists(dest_file):
                    base_ckpt_path = dest_file
            except Exception as e:
                print(f"⚠️ Remote sync notice: {e}")

        if base_ckpt_path and os.path.exists(base_ckpt_path):
            print(f"\n🚀 Loading base pre-trained foundation weights from: {os.path.basename(base_ckpt_path)}...")
            ckpt = load_raw_checkpoint_dict(base_ckpt_path)
            pretrain_step = int(ckpt.get("step", 0))
            pretrain_loss = float(ckpt.get("loss", ckpt.get("eval_loss", 0.0)))
            restored, buffers = adapt_and_load_checkpoint_weights(ckpt, params, target_dtype, config, buffers=buffers, apply_net2net=False)
            print(f"✅ Foundation Model Loaded: Step {pretrain_step:,} (Loss: {pretrain_loss:.4f}) | Adapted {restored}/{len(params)} arrays.")
            print("🌱 Initializing SFT Step 0 with calibrated pre-trained weights!")
            start_step = 0
            best_eval_loss = float("inf")
            loaded_source = base_ckpt_path
        else:
            print("⚠️ Warning: No pre-trained checkpoint found. Training SFT from initialized parameters.")

    # 3. Tokenizer Verification
    tokenizer = build_tokenizer()
    pad_id = getattr(tokenizer, "pad_token_id", 0) or 0

    # 4. Asynchronous Checkpoint Manager
    ckpt_mgr = AsyncCheckpointManager(
        local_dir=args.scratch_dir,
        target_dir=args.checkpoint_dir,
        cloud_sync=args.cloud_sync,
        cloud_url=args.cloud_url,
        cloud_token=args.cloud_token,
        min_cloud_upload_interval_sec=120.0,
    )

    # 5. Spheroid SFT Train Step Engine
    param_masks = None

    compute_grad_step, apply_opt_step = build_spheroid_train_engine(
        config,
        buffers,
        pad_id=pad_id,
        weight_decay=args.weight_decay,
        repetition_penalty=args.repetition_penalty,
        remat=remat_choice,
        deliberation_mode=args.deliberation_mode,
        param_masks=param_masks,
        scmer_lambda=args.scmer_lambda,
        scmer_margin=args.scmer_margin,
        scmer_subsample=args.scmer_subsample,
        scmer_pair_samples=args.scmer_pair_samples,
        scmer_interval=args.scmer_interval,
    )

    @jax.jit
    def sft_single_step_fn(p, opt_s, q_batch, r_batch, cur_lr, feedback_tokens=None, sampling_p=1.0, encephalization_alpha=1.0, target_weights=None, memory_ids=None):
        loss_val, grads = compute_grad_step(
            p, q_batch, r_batch, feedback_tokens=feedback_tokens, sampling_p=sampling_p, deliberation_mode=args.deliberation_mode, encephalization_alpha=encephalization_alpha, target_weights=target_weights, memory_ids=memory_ids
        )
        new_p, new_opt_s = apply_opt_step(p, opt_s, grads, cur_lr)
        return new_p, new_opt_s, loss_val

    # Initialize fresh Spheroid optimizer state
    opt_state = init_spheroid_opt_state(params, memory_mode=getattr(args, "opt_memory_mode", "compact"))

    # Multi-device 2D FSDP x MP sharding (8x TPU v5e-8 -> fsdp=4, mp=2; 2x T4 GPU -> fsdp=1, mp=2)
    spmd_mesh = None
    spmd_fsdp_size, spmd_mp_size = 1, 1
    req_mp = int(getattr(args, "mp_size", 0) or 0)
    if num_devices > 1 and (req_mp > 1 or req_mp == 0):
        from src.jax.sharding import (
            create_v5_mesh,
            get_mesh_axis_sizes,
            resolve_valid_mp_size,
            shard_buffers,
            shard_opt_state,
            shard_params,
        )
        target_mp = (min(num_devices, 2) if is_tpu else num_devices) if req_mp == 0 else req_mp
        eff_mp = resolve_valid_mp_size(num_devices, requested_mp_size=target_mp, config=config)
        if eff_mp > 1:
            use_devs = devices if is_tpu else devices[:eff_mp]
            spmd_mesh = create_v5_mesh(devices=use_devs, mp_size=eff_mp, config=config)
            spmd_fsdp_size, spmd_mp_size = get_mesh_axis_sizes(spmd_mesh)
            params = shard_params(params, spmd_mesh)
            buffers = shard_buffers(buffers, spmd_mesh)
            opt_state = shard_opt_state(opt_state, spmd_mesh)
            print(
                f"🧩 [SFT SPMD] Sharded model across {len(use_devs)} devices "
                f"(fsdp={spmd_fsdp_size}, mp={spmd_mp_size}) — {dev_kind}"
            )

    # 6. SFT Multi-Corpus Data Ingestion & Prefetching
    host_ram_gb = 64.0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as _mf:
            for _ml in _mf:
                if _ml.startswith("MemTotal:"):
                    host_ram_gb = int(_ml.split()[1]) / (1024.0 * 1024.0)
                    break
    except Exception:
        pass
    low_mem_mode = host_ram_gb <= 32.0
    if low_mem_mode:
        print(f"🧠 [Memory Guard] Host RAM={host_ram_gb:.1f}GB <= 32GB -> enabling single-stream low_memory mode & queue_size=2")

    print(f"\n📦 Initializing Curated Reasoning & Conversational SFT Streamer (Source: {args.dataset_source})...")
    sft_data_iter = build_online_dataset_iterator(
        dataset_source=args.dataset_source,
        total_steps=args.total_steps,
        inject_retrieval=bool(getattr(args, "inject_retrieval", False)),
        low_memory=low_mem_mode,
    )
    if args.procedural_parquet:
        if args.memory_len <= 0:
            args.memory_len = 128
        proc_path = os.path.abspath(args.procedural_parquet)
        if not os.path.exists(proc_path):
            raise FileNotFoundError(f"--procedural_parquet file not found: {proc_path}")
        if proc_path.endswith(".jsonl") or proc_path.endswith(".json"):
            with open(proc_path, "r", encoding="utf-8") as f:
                proc_rows = [json.loads(line) for line in f if line.strip()]
        else:
            try:
                import pyarrow.parquet as pq
                proc_rows = pq.read_table(proc_path).to_pylist()
            except ImportError:
                import pandas as pd
                proc_rows = pd.read_parquet(proc_path).to_dict(orient="records")
        if not proc_rows:
            raise ValueError(f"--procedural_parquet has 0 rows: {proc_path}")
        for r in proc_rows:
            if isinstance(r, dict) and "_dataset" not in r:
                r["_dataset"] = "procedural_knowledge_sft"
        proc_ratio = max(0.0, min(1.0, float(args.procedural_ratio)))
        print(f"🧩 Mixing {len(proc_rows):,} procedural rows from {os.path.basename(proc_path)} at ratio={proc_ratio:.2f} (memory_len={args.memory_len})")

        def _mixed_sft_iter(base_iter, local_rows, ratio: float, seed: int):
            rng = random.Random(seed + 1337)
            idx_order = list(range(len(local_rows)))
            rng.shuffle(idx_order)
            pos = 0
            while True:
                if ratio >= 1.0 or (ratio > 0.0 and rng.random() < ratio):
                    if pos >= len(idx_order):
                        rng.shuffle(idx_order)
                        pos = 0
                    yield local_rows[idx_order[pos]]
                    pos += 1
                else:
                    try:
                        yield next(base_iter)
                    except StopIteration:
                        if ratio <= 0.0:
                            break
                        if pos >= len(idx_order):
                            rng.shuffle(idx_order)
                            pos = 0
                        yield local_rows[idx_order[pos]]
                        pos += 1

        sft_data_iter = _mixed_sft_iter(sft_data_iter, proc_rows, proc_ratio, getattr(args, "seed", 42))

    import itertools
    try:
        first_row = next(sft_data_iter)
        sft_chain_iter = itertools.chain([first_row], sft_data_iter)
    except StopIteration:
        sft_chain_iter = sft_data_iter

    if getattr(args, "elastic_buckets", False) and (args.prompt_len + args.seq_len) > 2048:
        buckets = []
        for b_name, bp, bs in [
            ("sft_short", min(512, args.prompt_len), min(512, args.seq_len)),
            ("sft_mid", min(1024, args.prompt_len), min(1024, args.seq_len)),
            ("sft_long", args.prompt_len, args.seq_len),
        ]:
            if not any(p == bp and s == bs for _, p, s in buckets):
                buckets.append((b_name, bp, bs))
    else:
        buckets = [("sft_static", args.prompt_len, args.seq_len)]
    # Strictly mask trailing SFT target padding and slot-0 feedback with -100 so loss only backprops on real response tokens
    batcher = ElasticBucketBatcher(
        tokenizer,
        sft_chain_iter,
        batch_size=args.batch_size,
        total_window=args.prompt_len + args.seq_len,
        buckets=buckets,
        framework="numpy",
        target_pad_id=-100,
        return_feedback=True,
        memory_len=args.memory_len,
    )
    prefetched_sft = PrefetchedBatcher(batcher, queue_size=2 if low_mem_mode else 16)

    def _unpack_batch(batch_tuple):
        if len(batch_tuple) == 6:
            return batch_tuple[2], batch_tuple[3], batch_tuple[4], batch_tuple[5]
        if len(batch_tuple) == 5:
            return batch_tuple[2], batch_tuple[3], batch_tuple[4], None
        if len(batch_tuple) == 4:
            if hasattr(batch_tuple[0], "shape") and hasattr(batch_tuple[1], "shape"):
                return batch_tuple[0], batch_tuple[1], batch_tuple[2], batch_tuple[3]
            return batch_tuple[2], batch_tuple[3], None, None
        if len(batch_tuple) == 3:
            return batch_tuple[0], batch_tuple[1], batch_tuple[2], None
        return batch_tuple[0], batch_tuple[1], None, None

    # 7. Canonical SFT Evaluation Split
    eval_batches, eval_domains = [], []
    try:
        eval_batches, eval_domains = build_canonical_eval_split(
            tokenizer=tokenizer,
            batch_size=args.batch_size,
            prompt_len=args.prompt_len,
            target_len=args.seq_len,
            target_pad_id=-100,
            pad_id=pad_id,
            low_memory=low_mem_mode,
        )
        print(f"✅ Canonical SFT Evaluation Split: {len(eval_batches)} domains prepared.")
    except Exception as e:
        print(f"⚠️ Canonical validation setup notice: {e}")

    @jax.jit
    def eval_step_loss(p, q_b, r_b, fb_b=None):
        return training_rollout(
            params=p,
            prompts=q_b,
            target_len=r_b.shape[1],
            buffers=buffers,
            config=config,
            feedback_tokens=fb_b,
            feedback_is_shifted=True,
            pad_id=pad_id,
            targets=r_b,
            remat=False,
            pure_teacher_forcing=True,
            deliberation_mode="teacher_forcing",
            repetition_penalty=1.0,
        )

    # 8. Learning Rate Schedule for SFT
    def get_sft_lr(step_idx: int) -> float:
        if step_idx < args.warmup_steps:
            return float(args.lr * (float(step_idx) / max(1.0, float(args.warmup_steps))))
        progress = float(step_idx - args.warmup_steps) / max(1.0, float(args.total_steps - args.warmup_steps))
        ratio = min(1.0, max(0.0, progress))
        coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
        return float(args.min_lr + (args.lr - args.min_lr) * coeff)

    # 9. Main SFT Training Loop
    print("\n" + "=" * 84)
    print(f"🚀 Starting SFT Training ({start_step:,} -> {args.total_steps:,} Steps)")
    print(f"   • Peak SFT LR      : {args.lr:g} (cooldown floor: {args.min_lr:g})")
    print(f"   • Effective Batch  : {eff_batch_size} (Micro: {args.batch_size} × Grad Accum: {args.grad_accum})")
    print(f"   • Prompt / Target  : {args.prompt_len} tok / {args.seq_len} tok (Prompt tokens masked: -100)")
    print(f"   • Live Probing     : Every {args.probe_interval} steps")
    print(f"   • Cloud Registry   : {sft_model_name}")
    print("=" * 84 + "\n")

    step = start_step
    t_start = time.time()
    t_last_log = time.time()
    step_window_tokens = 0
    step_window_count = 0
    cumulative_tokens = start_cumulative_tokens
    last_eval_loss = float("inf")
    ema_loss: Optional[float] = None
    consecutive_target_evals = 0
    converged_target_met = False
    lr_damp_factor = 1.0

    try:
        while step < args.total_steps and not shutdown_requested:
            prev_step = step
            step += 1

            cur_lr = get_sft_lr(step) * lr_damp_factor

            # SFT Loss Window Governor Dynamic Damping
            if getattr(args, "loss_window_governor", True) and ema_loss is not None:
                if ema_loss > args.loss_ceiling:
                    alpha_gov = min(1.0, (ema_loss - args.loss_ceiling) / 0.5)
                elif ema_loss < args.loss_floor:
                    alpha_gov = -min(0.5, (args.loss_floor - ema_loss) / 0.5)
                else:
                    alpha_gov = 0.0
            else:
                alpha_gov = 0.0

            if alpha_gov > 0.0:
                cur_lr = cur_lr * (1.0 - 0.4 * alpha_gov)

            # All shells remain fully trainable; the full mantle/core encesphalization is active immediately.
            enc_alpha = 1.0

            # SFT Optimization Step with Multi-Step Gradient Accumulation & OOM Fallback
            step_executed = False
            while not step_executed:
                prompt_b, target_b, feedback_b, memory_b = None, None, None, None
                try:
                    if args.grad_accum > 1:
                        acc_grads = None
                        loss_acc = 0.0
                        step_tokens = 0
                        inv_accum = 1.0 / float(args.grad_accum)
                        for _ in range(args.grad_accum):
                            batch_data = oom_handler.slicer.get_micro_batch(
                                args.batch_size, lambda: _unpack_batch(prefetched_sft.get_batch())
                            )
                            if len(batch_data) == 4:
                                prompt_b, target_b, feedback_b, memory_b = batch_data
                            else:
                                prompt_b, target_b, feedback_b = batch_data
                                memory_b = None
                            g_loss, micro_grads = compute_grad_step(
                                params, prompt_b, target_b, feedback_tokens=feedback_b,
                                sampling_p=args.sampling_p, deliberation_mode=args.deliberation_mode,
                                encephalization_alpha=enc_alpha, memory_ids=memory_b,
                            )
                            acc_grads = (
                                micro_grads
                                if acc_grads is None
                                else jax.tree_util.tree_map(lambda a, b: a + b, acc_grads, micro_grads)
                            )
                            loss_acc = loss_acc + g_loss
                            step_tokens += prompt_b.shape[0] * (prompt_b.shape[1] + target_b.shape[1])
                        acc_grads = jax.tree_util.tree_map(lambda a, _inv=inv_accum: a * _inv, acc_grads)
                        loss_val = float(loss_acc * inv_accum)
                        params, opt_state = apply_opt_step(params, opt_state, acc_grads, cur_lr)
                    else:
                        batch_data = oom_handler.slicer.get_micro_batch(
                            args.batch_size, lambda: _unpack_batch(prefetched_sft.get_batch())
                        )
                        if len(batch_data) == 4:
                            prompt_b, target_b, feedback_b, memory_b = batch_data
                        else:
                            prompt_b, target_b, feedback_b = batch_data
                            memory_b = None
                        params, opt_state, loss = sft_single_step_fn(
                            params,
                            opt_state,
                            prompt_b,
                            target_b,
                            cur_lr,
                            feedback_tokens=feedback_b,
                            sampling_p=args.sampling_p,
                            encephalization_alpha=enc_alpha,
                            memory_ids=memory_b,
                        )
                        loss_val = float(loss)
                        step_tokens = prompt_b.shape[0] * (prompt_b.shape[1] + target_b.shape[1])
                    step_executed = True
                except Exception as e_sft:
                    if not is_oom_error(e_sft) or args.batch_size <= 1:
                        raise
                    failed_tup = build_oom_stash_payload(
                        prompt_b=prompt_b,
                        target_b=target_b,
                        feedback_b=feedback_b,
                        memory_b=memory_b,
                        as_list=False,
                    )
                    args.batch_size, args.grad_accum = oom_handler.handle_oom(
                        e_sft, step=step, failed_batch=failed_tup
                    )
                    oom_handler.update_streamer(prefetched_sft)

            # Divergence Watchdog
            if math.isfinite(loss_val) and loss_val <= 4.5:
                ema_loss = loss_val if ema_loss is None else (0.95 * ema_loss + 0.05 * loss_val)
            else:
                print(f"\n⚠️ [SFT Divergence Watchdog] Non-finite or elevated loss ({loss_val}) at Step {step:,}! Stabilizing optimizer momentum...")
                ema_loss = last_eval_loss if math.isfinite(last_eval_loss) else 2.50
                lr_damp_factor = max(0.1, lr_damp_factor * 0.75)

            step_window_tokens += step_tokens
            step_window_count += 1
            cumulative_tokens += step_tokens

            # Console Progress
            if (prev_step == start_step) or (step % 10 == 0):
                now_log = time.time()
                elapsed_log = now_log - t_last_log
                t_last_log = now_log
                steps_per_sec = step_window_count / max(elapsed_log, 1e-6)
                tok_per_sec = step_window_tokens / max(elapsed_log, 1e-6)
                gov_str = f" | Gov: {alpha_gov:.2f}" if alpha_gov > 0.01 else ""
                print(
                    f"[SFT Step {step:5d}/{args.total_steps}] "
                    f"Loss: {loss_val:6.4f} | "
                    f"EMA: {ema_loss:6.4f} | "
                    f"Steps/s: {steps_per_sec:5.2f} | "
                    f"Tok/s: {tok_per_sec:7,.0f} | "
                    f"LR: {cur_lr:.2e}{gov_str} | "
                    f"Elapsed: {now_log - t_start:5.1f}s"
                )
                step_window_tokens = 0
                step_window_count = 0

            # Canonical SFT Evaluation Split
            crossed_eval = bool(eval_batches) and (step % args.eval_interval == 0)
            if crossed_eval:
                val_losses = [float(eval_step_loss(params, vp, vt, vfb)) for vp, vt, vfb in eval_batches]
                eval_loss = float(np.mean(val_losses)) if val_losses else float("inf")
                last_eval_loss = eval_loss
                eval_ppl = math.exp(min(eval_loss, 20.0))
                is_champion = eval_loss < best_eval_loss

                champ_tag = "🏆 (NEW SFT CHAMPION)" if is_champion else ""
                print(f"📊 [SFT Eval @ Step {step:,}] Composite Loss: {eval_loss:.4f} | PPL: {eval_ppl:.2f} {champ_tag}")
                if len(val_losses) == len(eval_domains):
                    for d_name, d_val in zip(eval_domains, val_losses):
                        d_ppl = math.exp(min(d_val, 20.0))
                        print(f"   ├─ {d_name:<26}: Loss {d_val:.4f} (PPL: {d_ppl:.2f})")

                # Convergence detection
                if eval_loss <= args.target_eval_loss:
                    consecutive_target_evals += 1
                    print(f"🎯 [SFT Convergence] Step {step:,} eval loss {eval_loss:.4f} <= target {args.target_eval_loss:.4f} ({consecutive_target_evals}/{args.consistent_eval_threshold})")
                    if consecutive_target_evals >= args.consistent_eval_threshold:
                        converged_target_met = True
                        print(f"🏆 [SFT Converged] Reached target held-out loss {args.target_eval_loss:.4f} consistently across {consecutive_target_evals} evaluations!")
                else:
                    consecutive_target_evals = 0

                if is_champion or converged_target_met:
                    if is_champion:
                        best_eval_loss = eval_loss
                    best_fname = f"{sft_model_name}_best.safetensors"
                    meta_best = {
                        "step": step,
                        "eval_loss": eval_loss,
                        "loss": float(loss_val),
                        "ema_loss": ema_loss if ema_loss is not None else float(loss_val),
                        "ppl": eval_ppl,
                        "preset": base_preset,
                        "model": sft_model_name,
                        "use_rope": bool(getattr(config, "use_rope", True)),
                        "rope_theta": float(getattr(config, "rope_theta", 500000.0)),
                        "max_seq_len": int(getattr(config, "max_seq_len", 2048)),
                        "sensory_position_steps": int(getattr(config, "sensory_position_steps", 2048)),
                        "max_phase_steps": int(getattr(config, "max_phase_steps", 2048)),
                        "sync_model": sft_model_name,
                        "cumulative_tokens": cumulative_tokens,
                        "effective_batch_size": eff_batch_size,
                        "prompt_len": int(args.prompt_len),
                        "tokens_by_dataset": batcher.get_tokens_by_dataset() if hasattr(batcher, "get_tokens_by_dataset") else {},
                        "converged": bool(converged_target_met),
                        "use_adaptive_thinking": bool(getattr(config, "use_adaptive_thinking", False)),
                        "use_confidence_thinking": bool(getattr(config, "use_confidence_thinking", False)),
                        "min_thinking_cycles": int(getattr(config, "min_thinking_cycles", 1)),
                        "max_thinking_cycles": int(getattr(config, "max_thinking_cycles", 6)),
                        "thinking_halt_threshold": float(getattr(config, "thinking_halt_threshold", 0.80)),
                        "thinking_target_avg_cycles": float(getattr(config, "thinking_target_avg_cycles", 2.5)),
                        "timestamp": time.time(),
                    }
                    ckpt_mgr.dispatch(params, buffers, best_fname, meta_dict=meta_best, block_if_busy=False)

                    if converged_target_met:
                        conv_fname = f"{sft_model_name}_converged.safetensors"
                        ckpt_mgr.dispatch(params, buffers, conv_fname, meta_dict=meta_best, block_if_busy=False)

                    if args.cloud_sync:
                        try:
                            champ_rec = {
                                "step": step,
                                "loss": float(loss_val),
                                "eval_loss": eval_loss,
                                "status": "CONVERGED_SFT_CHAMPION" if converged_target_met else "NEW_SFT_CHAMPION",
                                "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                                "source": detect_source_environment(),
                            }
                            push_remote_loss_history(
                                model=sft_model_name,
                                records=[champ_rec],
                                url=args.cloud_url,
                                token=args.cloud_token,
                            )
                        except Exception:
                            pass

            # Live Conversational & Reasoning Generation Probe
            if step % args.probe_interval == 0:
                run_live_probe(
                    params=params,
                    buffers=buffers,
                    config=config,
                    tokenizer=tokenizer,
                    prompt_len=args.prompt_len,
                    gen_len=128,
                    chatml_prompts=bool(getattr(args, "chatml_prompts", True)),
                )

            # Checkpoint Saving & Remote Token Telemetry
            if step % args.save_interval == 0:
                latest_fname = f"{sft_model_name}_latest.safetensors"
                meta_latest = {
                    "step": step,
                    "loss": float(loss_val),
                    "ema_loss": ema_loss if ema_loss is not None else float(loss_val),
                    "eval_loss": last_eval_loss if math.isfinite(last_eval_loss) else float(loss_val),
                    "best_eval_loss": best_eval_loss,
                    "preset": base_preset,
                    "model": sft_model_name,
                    "use_rope": bool(getattr(config, "use_rope", True)),
                    "rope_theta": float(getattr(config, "rope_theta", 500000.0)),
                    "max_seq_len": int(getattr(config, "max_seq_len", 2048)),
                    "sensory_position_steps": int(getattr(config, "sensory_position_steps", 2048)),
                    "max_phase_steps": int(getattr(config, "max_phase_steps", 2048)),
                    "sync_model": sft_model_name,
                    "cumulative_tokens": cumulative_tokens,
                    "effective_batch_size": eff_batch_size,
                    "prompt_len": int(args.prompt_len),
                    "tokens_by_dataset": batcher.get_tokens_by_dataset() if hasattr(batcher, "get_tokens_by_dataset") else {},
                    "converged": bool(converged_target_met),
                    "use_adaptive_thinking": bool(getattr(config, "use_adaptive_thinking", False)),
                    "use_confidence_thinking": bool(getattr(config, "use_confidence_thinking", False)),
                    "min_thinking_cycles": int(getattr(config, "min_thinking_cycles", 1)),
                    "max_thinking_cycles": int(getattr(config, "max_thinking_cycles", 6)),
                    "thinking_halt_threshold": float(getattr(config, "thinking_halt_threshold", 0.80)),
                    "thinking_target_avg_cycles": float(getattr(config, "thinking_target_avg_cycles", 2.5)),
                    "timestamp": time.time(),
                }
                ckpt_mgr.dispatch(params, buffers, latest_fname, meta_dict=meta_latest)

                if args.cloud_sync:
                    try:
                        latest_rec = {
                            "step": step,
                            "loss": float(loss_val),
                            "eval_loss": last_eval_loss if math.isfinite(last_eval_loss) else None,
                            "status": "SFT_ACTIVE",
                            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                            "source": detect_source_environment(),
                        }
                        push_remote_loss_history(
                            model=sft_model_name,
                            records=[latest_rec],
                            url=args.cloud_url,
                            token=args.cloud_token,
                        )

                        # Push live token ingestion metrics & dataset breakdown
                        ds_stats = batcher.get_tokens_by_dataset() if hasattr(batcher, "get_tokens_by_dataset") else {}
                        push_remote_token_tracker(
                            model=sft_model_name,
                            cumulative_tokens=cumulative_tokens,
                            target_tokens=getattr(args, "target_tokens", None) or (args.total_steps * eff_batch_size * (args.prompt_len + args.seq_len)),
                            tokens_by_dataset=ds_stats,
                            effective_batch_size=eff_batch_size,
                            step=step,
                            loss=float(loss_val),
                            tok_per_sec=float(tok_per_sec) if "tok_per_sec" in locals() else 0.0,
                            url=args.cloud_url,
                            token=args.cloud_token,
                        )
                    except Exception:
                        pass

    except Exception as e:
        print(f"\n⚠️ Encountered SFT exception: {e}")
        import traceback
        traceback.print_exc()
        raise
    finally:
        print(f"\n💾 Flushing final SFT checkpoint state for Step {step:,}...")
        final_fname = f"{sft_model_name}_latest.safetensors"
        final_meta = {
            "step": step,
            "loss": float(loss_val) if "loss_val" in locals() else 0.0,
            "ema_loss": ema_loss if ema_loss is not None else 0.0,
            "eval_loss": best_eval_loss,
            "preset": base_preset,
            "model": sft_model_name,
            "use_rope": bool(getattr(config, "use_rope", True)),
            "rope_theta": float(getattr(config, "rope_theta", 500000.0)),
            "max_seq_len": int(getattr(config, "max_seq_len", 2048)),
            "sensory_position_steps": int(getattr(config, "sensory_position_steps", 2048)),
            "max_phase_steps": int(getattr(config, "max_phase_steps", 2048)),
            "sync_model": sft_model_name,
            "cumulative_tokens": cumulative_tokens if "cumulative_tokens" in locals() else 0,
            "effective_batch_size": eff_batch_size if "eff_batch_size" in locals() else 256,
            "tokens_by_dataset": batcher.get_tokens_by_dataset() if "batcher" in locals() and hasattr(batcher, "get_tokens_by_dataset") else {},
            "use_adaptive_thinking": bool(getattr(config, "use_adaptive_thinking", False)),
            "use_confidence_thinking": bool(getattr(config, "use_confidence_thinking", False)),
            "min_thinking_cycles": int(getattr(config, "min_thinking_cycles", 1)),
            "max_thinking_cycles": int(getattr(config, "max_thinking_cycles", 6)),
            "thinking_halt_threshold": float(getattr(config, "thinking_halt_threshold", 0.80)),
            "thinking_target_avg_cycles": float(getattr(config, "thinking_target_avg_cycles", 2.5)),
            "timestamp": time.time(),
        }
        ckpt_mgr.flush(params, buffers, final_fname, meta_dict=final_meta)
        ckpt_mgr.shutdown(wait=True)
        if prefetched_sft is not None:
            prefetched_sft.shutdown()

        if args.cloud_sync and "batcher" in locals() and hasattr(batcher, "get_tokens_by_dataset"):
            try:
                push_remote_token_tracker(
                    model=sft_model_name,
                    cumulative_tokens=cumulative_tokens if "cumulative_tokens" in locals() else 0,
                    target_tokens=getattr(args, "target_tokens", None) or (args.total_steps * (eff_batch_size if "eff_batch_size" in locals() else 256) * (args.prompt_len + args.seq_len)),
                    tokens_by_dataset=batcher.get_tokens_by_dataset(),
                    effective_batch_size=eff_batch_size if "eff_batch_size" in locals() else 256,
                    step=step,
                    loss=float(loss_val) if "loss_val" in locals() else 0.0,
                    tok_per_sec=float(tok_per_sec) if "tok_per_sec" in locals() else 0.0,
                    url=args.cloud_url,
                    token=args.cloud_token,
                )
            except Exception:
                pass

        print(f"🎉 SFT session successfully completed at Step {step:,}!")


def run_sft_training(**kwargs):
    """Programmatic entrypoint for notebooks and scripts."""
    args = parse_sft_args([])
    for k, v in kwargs.items():
        if hasattr(args, k):
            setattr(args, k, v)
        elif k == "checkpoint_dir":
            setattr(args, "checkpoint_dir", v)
        elif k == "max_steps":
            setattr(args, "total_steps", v)
        elif k == "batch_size":
            setattr(args, "batch_size", v)
    return main(args)


if __name__ == "__main__":
    main()
