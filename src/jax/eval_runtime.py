"""
CerebroSpheroid V5: Pure JAX Evaluation, Scoring & Fast Inference Runtime.

Provides a unified, PyTorch-free JAX runtime (`JAXCerebroEngine`) for:
  - Autoregressive text generation (single-TPU/GPU and multi-device Tensor Parallel)
  - Simultaneous Tri-Head generation (`generate_tri_stream_jax`)
  - Exact log-likelihood continuation scoring for industry benchmarks
    (ARC, HellaSwag, MMLU, Winogrande, OpenBookQA)
  - Direct loading of native `.safetensors`, compressed `.safetensors.zip` cloud
    bundles, and legacy `.pt` checkpoints
"""

from __future__ import annotations

import math
import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

import jax
import jax.numpy as jnp

from src.corpus import clean_motor_response, format_stimulus_prompt, parse_model_output
from src.v5_config import ModelConfigV5, PRESETS_V5
from .checkpoint import (
    infer_v5_config_from_checkpoint,
    load_jax_checkpoint,
)
from .sharding import create_v5_mesh, resolve_valid_mp_size, shard_buffers, shard_params
from .v5_model import (
    build_fast_generate_fn,
    generate_best_of_n_speculative_jax,
    generate_causal_prefill_jax,
    generate_skeleton_of_thought_jax,
    generate_tri_stream_jax,
    init_params_v5,
    training_rollout,
)


def _resolve_eval_dtype(dtype: str = "auto"):
    backend = jax.default_backend().lower()
    if dtype == "auto":
        if backend == "tpu":
            return jnp.bfloat16
        if backend == "gpu":
            dev_kind = jax.devices()[0].device_kind.lower() if jax.devices() else ""
            if any(tok in dev_kind for tok in ("a100", "h100", "h200", "l4", "l40", "b100", "b200", "rtx 30", "rtx 40", "rtx 50", "a10", "a6000")):
                return jnp.bfloat16
            return jnp.float32
        return jnp.float32
    d = dtype.lower()
    if d in ("bf16", "bfloat16"):
        return jnp.bfloat16
    if d in ("fp16", "float16"):
        return jnp.float16
    return jnp.float32


def count_jax_parameters(params: Dict[str, Any]) -> Dict[str, Any]:
    """Computes total, vocab lookup, and active compute parameter counts for a JAX param PyTree."""
    total = int(sum(int(np.prod(v.shape)) for v in params.values()))
    vocab = int(np.prod(params["sensory.embedding.weight"].shape)) if "sensory.embedding.weight" in params else 0
    active = max(0, total - vocab)
    pct = (float(active) / float(max(total, 1))) * 100.0
    return {
        "total_parameters": total,
        "vocab_lookup": vocab,
        "active_compute": active,
        "active_compute_percent": pct,
    }


class JAXCerebroEngine:
    """Unified pure-JAX inference, benchmark scoring, and evaluation engine for CerebroSpheroid V5."""

    def __init__(
        self,
        params: Dict[str, jnp.ndarray],
        buffers: Tuple[jnp.ndarray, jnp.ndarray],
        config: ModelConfigV5,
        meta: Optional[Dict[str, Any]] = None,
        mesh: Optional[Any] = None,
    ):
        self.params = params
        self.buffers = buffers
        self.config = config
        self.meta = meta or {}
        self.mesh = mesh
        self._fast_gen_fn = None
        self._score_jit_cache: Dict[Tuple[int, int], Any] = {}
        self._rng = jax.random.PRNGKey(0)

    def _build_eval_config(self) -> ModelConfigV5:
        """Builds a clean evaluation config with all auxiliary training regularizers disabled."""
        fields = {f.name: getattr(self.config, f.name) for f in self.config.__dataclass_fields__.values()}
        fields.update({
            "use_selective_loss": False,
            "z_loss_weight": 0.0,
            "use_energy_regularization": False,
            "energy_reg_weight": 0.0,
            "use_adaptive_thinking": False,
            "use_confidence_thinking": False,
            "thinking_confidence_loss_weight": 0.0,
            "thinking_cost_weight": 0.0,
            "router_loss_weight": 0.0,
            "num_mtp_heads": 1,
        })
        return ModelConfigV5(**fields)

    def _is_sft_checkpoint(self) -> bool:
        """Detects whether the loaded model is an SFT / instruction-tuned checkpoint."""
        meta = self.meta or {}
        for k in ("stage", "model", "sync_model", "checkpoint", "preset", "ckpt_path"):
            val = str(meta.get(k, "")).lower()
            if any(tok in val for tok in ("sft", "instruct", "chat", "grpo", "aligned")):
                return True
        return False

    def _uses_full_prompt_deliberation(self) -> bool:
        """Returns True only for SFT/instruct checkpoints trained with multi-token prompt slots."""
        if not self._is_sft_checkpoint():
            return False
        meta = self.meta or {}
        if "prompt_len" in meta and meta["prompt_len"] is not None:
            try:
                if int(meta["prompt_len"]) <= 1:
                    return False
            except (TypeError, ValueError):
                pass
        return True

    @classmethod
    def from_preset(
        cls,
        preset: str = "v5_small",
        dtype: str = "auto",
        seed: int = 42,
        mp_size: int = 1,
    ) -> "JAXCerebroEngine":
        cfg_dict = dict(PRESETS_V5.get(preset, PRESETS_V5["v5_small"]))
        cfg = ModelConfigV5(**cfg_dict)
        target_dtype = _resolve_eval_dtype(dtype)
        params, buffers = init_params_v5(jax.random.PRNGKey(seed), cfg)
        params = {k: v.astype(target_dtype) if jnp.issubdtype(v.dtype, jnp.floating) else v for k, v in params.items()}
        mesh = None
        devices = jax.devices()
        if len(devices) > 1 and mp_size > 1:
            eff_mp = resolve_valid_mp_size(len(devices), requested_mp_size=mp_size, config=cfg)
            if eff_mp > 1:
                mesh = create_v5_mesh(devices[:eff_mp], mp_size=eff_mp)
                params = shard_params(params, mesh)
                buffers = shard_buffers(buffers, mesh)
        return cls(params=params, buffers=buffers, config=cfg, meta={"preset": preset}, mesh=mesh)

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str,
        default_preset: str = "v5_small",
        dtype: str = "auto",
        use_rope: Optional[bool] = None,
        mp_size: int = 1,
        engram_cartridge: Optional[str] = None,
        max_seq_len: Optional[int] = None,
        sensory_position_steps: Optional[int] = None,
        max_phase_steps: Optional[int] = None,
        rope_theta: Optional[float] = None,
    ) -> "JAXCerebroEngine":
        target_dtype = _resolve_eval_dtype(dtype)
        cfg = infer_v5_config_from_checkpoint(
            ckpt_path,
            default_preset=default_preset,
            max_seq_len=max_seq_len,
            sensory_position_steps=sensory_position_steps,
            max_phase_steps=max_phase_steps,
            rope_theta=rope_theta,
        )
        if use_rope is not None:
            cfg.use_rope = bool(use_rope)
        params, buffers, cfg, meta = load_jax_checkpoint(
            ckpt_path,
            config=cfg,
            target_dtype=target_dtype,
            default_preset=default_preset,
        )
        if engram_cartridge:
            from .engram_cartridge import attach_engram_cartridge_to_params
            params, cart_meta = attach_engram_cartridge_to_params(
                params,
                cartridge_path=engram_cartridge,
                config=cfg,
                target_dtype=target_dtype,
                ensure_adapter_proj=True,
                reset_adapter_if_missing_only=True,
            )
            meta = {**(meta or {}), "engram_cartridge": cart_meta}
        mesh = None
        devices = jax.devices()
        if len(devices) > 1 and mp_size > 1:
            eff_mp = resolve_valid_mp_size(len(devices), requested_mp_size=mp_size, config=cfg)
            if eff_mp > 1:
                mesh = create_v5_mesh(devices[:eff_mp], mp_size=eff_mp)
                params = shard_params(params, mesh)
                buffers = shard_buffers(buffers, mesh)
        return cls(params=params, buffers=buffers, config=cfg, meta={**(meta or {}), "ckpt_path": ckpt_path}, mesh=mesh)

    def count_parameters(self) -> Dict[str, Any]:
        return count_jax_parameters(self.params)

    def _get_fast_generator(
        self,
        pad_id: int = 0,
        repetition_penalty: float = 1.2,
        thinking_cycles: Optional[int] = None,
        full_prompt_deliberation: Optional[bool] = None,
    ):
        eff_cycles = int(thinking_cycles) if thinking_cycles is not None else int(self.config.thinking_cycles)
        eff_full_delib = (
            bool(full_prompt_deliberation)
            if full_prompt_deliberation is not None
            else self._uses_full_prompt_deliberation()
        )
        key = (int(pad_id), round(float(repetition_penalty), 4), eff_cycles, eff_full_delib)
        if not isinstance(self._fast_gen_fn, dict):
            self._fast_gen_fn = {}
        if key not in self._fast_gen_fn:
            cfg = self.config
            if eff_cycles != int(self.config.thinking_cycles):
                cfg = ModelConfigV5(**{f.name: getattr(self.config, f.name) for f in self.config.__dataclass_fields__.values()})
                cfg.thinking_cycles = eff_cycles
            self._fast_gen_fn[key] = build_fast_generate_fn(
                config=cfg,
                buffers=self.buffers,
                mesh=self.mesh,
                pad_id=int(pad_id),
                repetition_penalty=float(repetition_penalty),
                full_prompt_deliberation=eff_full_delib,
            )
        return self._fast_gen_fn[key]

    def generate_ids(
        self,
        prompt_ids: Union[List[int], np.ndarray, jnp.ndarray],
        max_new_tokens: int = 64,
        temperature: float = 0.7,
        repetition_penalty: float = 1.2,
        pad_id: int = 0,
        thinking_cycles: Optional[int] = None,
        full_prompt_deliberation: Optional[bool] = None,
    ) -> np.ndarray:
        """Fast JAX autoregressive generation aligned 1:1 with pretrain or SFT training_rollout."""
        arr = np.asarray(prompt_ids, dtype=np.int32)
        if arr.ndim == 1:
            arr = arr[None, :]
        self._rng, sub_key = jax.random.split(self._rng)
        gen_fn = self._get_fast_generator(
            pad_id=pad_id,
            repetition_penalty=repetition_penalty,
            thinking_cycles=thinking_cycles,
            full_prompt_deliberation=full_prompt_deliberation,
        )
        gen_ids = gen_fn(
            self.params,
            arr,
            temperature=float(temperature),
            key=sub_key,
            gen_tokens=int(max_new_tokens),
        )
        out_arr = np.asarray(jax.device_get(gen_ids), dtype=np.int32)
        return out_arr[None, :] if out_arr.ndim == 1 else out_arr

    def generate_rollout_ids(
        self,
        prompt_ids: Union[List[int], np.ndarray, jnp.ndarray],
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        repetition_penalty: float = 1.15,
        pad_id: int = 0,
        pad_prompt_len: int = 128,
        thinking_cycles: Optional[int] = None,
    ) -> np.ndarray:
        """Exact training_rollout-aligned autoregressive generation for SFT/GRPO checkpoints."""
        arr = np.asarray(prompt_ids, dtype=np.int32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if pad_prompt_len > 0 and arr.shape[1] < pad_prompt_len:
            padded = np.full((arr.shape[0], pad_prompt_len), pad_id, dtype=np.int32)
            padded[:, : arr.shape[1]] = arr
            arr = padded
        cfg = self.config
        if thinking_cycles is not None and int(thinking_cycles) != int(self.config.thinking_cycles):
            cfg = ModelConfigV5(**{f.name: getattr(self.config, f.name) for f in self.config.__dataclass_fields__.values()})
            cfg.thinking_cycles = int(thinking_cycles)
        self._rng, sub_key = jax.random.split(self._rng)
        if float(temperature) <= 1e-5:
            logits_out = training_rollout(
                params=self.params,
                prompts=jnp.asarray(arr, dtype=jnp.int32),
                target_len=int(max_new_tokens),
                buffers=self.buffers,
                config=cfg,
                pad_id=pad_id,
                pure_teacher_forcing=False,
                deliberation_mode="teacher_forcing",
                repetition_penalty=float(repetition_penalty),
                return_tokens=False,
            )
            sampled = jnp.argmax(logits_out, axis=-1)
        else:
            _, sampled = training_rollout(
                params=self.params,
                prompts=jnp.asarray(arr, dtype=jnp.int32),
                target_len=int(max_new_tokens),
                buffers=self.buffers,
                config=cfg,
                pad_id=pad_id,
                pure_teacher_forcing=False,
                deliberation_mode="teacher_forcing",
                repetition_penalty=float(repetition_penalty),
                temperature=float(temperature),
                key=sub_key,
                return_tokens=True,
            )
        out_arr = np.asarray(jax.device_get(sampled), dtype=np.int32)
        return out_arr[None, :] if out_arr.ndim == 1 else out_arr

    def generate_text(
        self,
        prompt: str,
        tokenizer: Any,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repetition_penalty: float = 1.2,
        strict_act: bool = False,
        return_parsed: bool = False,
        thinking_cycles: Optional[int] = None,
        raw_prompt: bool = False,
        use_rollout: Optional[bool] = None,
        pad_prompt_len: int = 128,
        **kwargs,
    ) -> Union[str, Dict[str, Any]]:
        """Generates text from a string prompt using pure JAX inference."""
        del top_p, kwargs  # Reserved for API parity with PyTorch generate_text
        pad_id = getattr(tokenizer, "pad_token_id", 0) or 0
        eos_id = getattr(tokenizer, "eos_token_id", 2) or 2
        bos_id = getattr(tokenizer, "bos_token_id", None)
        is_sft = self._is_sft_checkpoint()
        if raw_prompt:
            formatted = prompt
        elif is_sft:
            formatted = (
                prompt
                if "<|im_start|>" in prompt
                else f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
            )
        else:
            formatted = format_stimulus_prompt(prompt)
        prompt_ids = tokenizer.encode(formatted, add_special_tokens=False)
        if not prompt_ids:
            prompt_ids = [int(bos_id) if bos_id is not None else 1]
        elif (not is_sft) and (not raw_prompt) and bos_id is not None and prompt_ids[0] != int(bos_id):
            prompt_ids = [int(bos_id)] + prompt_ids

        # Auto-align v5_micro SFT/GRPO checkpoints trained via training_rollout(prompt_len=128)
        eff_rollout = (
            bool(use_rollout)
            if use_rollout is not None
            else (is_sft and (("<|im_start|>" in prompt) or (not raw_prompt)) and int(getattr(self.config, "surface_dim", 0)) == 384)
        )
        if eff_rollout:
            out_ids = self.generate_rollout_ids(
                prompt_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                repetition_penalty=repetition_penalty,
                pad_id=pad_id,
                pad_prompt_len=pad_prompt_len,
                thinking_cycles=thinking_cycles,
            )[0].tolist()
        else:
            out_ids = self.generate_ids(
                prompt_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                repetition_penalty=repetition_penalty,
                pad_id=pad_id,
                thinking_cycles=thinking_cycles,
                full_prompt_deliberation=self._uses_full_prompt_deliberation() and (not raw_prompt),
            )[0].tolist()

        # Stop at EOS token
        if eos_id in out_ids:
            out_ids = out_ids[: out_ids.index(eos_id)]
        raw_decoded = tokenizer.decode(out_ids, skip_special_tokens=False)
        decoded = raw_decoded
        hit_text_stop = False
        for stop_str in ("<|im_end|>", "</s>"):
            if stop_str in decoded:
                decoded = decoded.split(stop_str, 1)[0]
                hit_text_stop = True
        if return_parsed:
            return parse_model_output(decoded)
        if strict_act or hit_text_stop:
            return clean_motor_response(decoded)
        return tokenizer.decode(out_ids, skip_special_tokens=True)

    def generate_tri_stream(
        self,
        prompt: str,
        tokenizer: Any,
        max_new_tokens: int = 256,
        temperature: float = 0.6,
        repetition_penalty: float = 1.25,
        phased: bool = True,
        **kwargs,
    ) -> Dict[str, Any]:
        """Runs pure-JAX Tri-Head generation (Think / Act / Answer)."""
        del kwargs
        self._rng, sub_key = jax.random.split(self._rng)
        return generate_tri_stream_jax(
            params=self.params,
            buffers=self.buffers,
            config=self.config,
            tokenizer=tokenizer,
            prompt=prompt,
            max_new_tokens=int(max_new_tokens),
            temperature=float(temperature),
            repetition_penalty=float(repetition_penalty),
            rng_key=sub_key,
            phased=phased,
        )

    def has_mtp_heads(self) -> bool:
        """Returns True if trained Multi-Token Prediction (MTP) speculative heads exist in params."""
        return (
            int(getattr(self.config, "num_mtp_heads", 1)) > 1
            and "motor.mtp.1.fc_gate.weight" in self.params
        )

    def generate_best_of_n(
        self,
        prompt: str,
        tokenizer: Any,
        max_new_tokens: int = 128,
        n_samples: int = 4,
        temperature: float = 0.7,
        repetition_penalty: float = 1.15,
        use_speculative: bool = True,
        draft_k: int = 3,
        draft_engine: Optional["JAXCerebroEngine"] = None,
        verifier_fn: Optional[Callable[[str, List[int]], Any]] = None,
        early_exit: bool = True,
        consensus_k: Optional[int] = None,
        chunk_size: int = 32,
        thinking_cycles: Optional[int] = None,
        raw_prompt: bool = False,
        return_parsed: bool = True,
        stop_token_ids: Optional[Sequence[int]] = None,
        answer_extractor_fn: Optional[Callable[[str], str]] = None,
    ) -> Dict[str, Any]:
        """Runs shared-prefix Best-of-N + Speculative Decoding + Early-Exit in pure JAX."""
        pad_id = getattr(tokenizer, "pad_token_id", 0) or 0
        eos_id = getattr(tokenizer, "eos_token_id", 2) or 2
        bos_id = getattr(tokenizer, "bos_token_id", None)
        is_sft = self._is_sft_checkpoint()
        if raw_prompt:
            formatted = prompt
        elif is_sft:
            formatted = (
                prompt
                if "<|im_start|>" in prompt
                else f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
            )
        else:
            formatted = format_stimulus_prompt(prompt)
        prompt_ids = tokenizer.encode(formatted, add_special_tokens=False)
        if not prompt_ids:
            prompt_ids = [int(bos_id) if bos_id is not None else 1]
        elif (not is_sft) and (not raw_prompt) and bos_id is not None and prompt_ids[0] != int(bos_id):
            prompt_ids = [int(bos_id)] + prompt_ids

        cfg = self.config
        if thinking_cycles is not None and int(thinking_cycles) != int(self.config.thinking_cycles):
            cfg = ModelConfigV5(**{f.name: getattr(self.config, f.name) for f in self.config.__dataclass_fields__.values()})
            cfg.thinking_cycles = int(thinking_cycles)

        self._rng, sub_key = jax.random.split(self._rng)
        res = generate_best_of_n_speculative_jax(
            params=self.params,
            prompt_ids=jnp.asarray([prompt_ids], dtype=jnp.int32),
            max_new_tokens=int(max_new_tokens),
            buffers=self.buffers,
            config=cfg,
            n_samples=max(1, int(n_samples)),
            temperature=float(temperature),
            repetition_penalty=float(repetition_penalty),
            key=sub_key,
            mesh=self.mesh,
            tokenizer=tokenizer,
            eos_id=int(eos_id),
            stop_token_ids=stop_token_ids,
            pad_id=int(pad_id),
            use_speculative=bool(use_speculative),
            draft_k=max(1, int(draft_k)),
            draft_params=draft_engine.params if draft_engine is not None else None,
            draft_buffers=draft_engine.buffers if draft_engine is not None else None,
            draft_config=draft_engine.config if draft_engine is not None else None,
            chunk_size=max(1, int(chunk_size)),
            verifier_fn=verifier_fn,
            early_exit=bool(early_exit),
            consensus_k=consensus_k,
            answer_extractor_fn=answer_extractor_fn,
            full_prompt_deliberation=self._uses_full_prompt_deliberation() and (not raw_prompt),
        )
        res["n_samples"] = max(1, int(n_samples))
        if return_parsed:
            win_ids = list(res.get("winner_ids") or [])
            if eos_id in win_ids:
                win_ids = win_ids[: win_ids.index(eos_id)]
            decoded = tokenizer.decode(win_ids, skip_special_tokens=False)
            for stop_str in ("<|im_end|>", "</s>"):
                if stop_str in decoded:
                    decoded = decoded.split(stop_str, 1)[0]
            res["parsed"] = parse_model_output(decoded)
        return res

    def generate_skeleton(
        self,
        prompt: str,
        tokenizer: Any,
        max_outline_tokens: int = 96,
        max_section_tokens: int = 128,
        max_sections: int = 6,
        variants_per_section: int = 1,
        temperature: float = 0.6,
        repetition_penalty: float = 1.15,
        use_speculative: bool = True,
        draft_engine: Optional["JAXCerebroEngine"] = None,
        section_verifier_fn: Optional[Callable[[str, str], float]] = None,
        thinking_cycles: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Runs Skeleton-of-Thought + parallel batched section expansion in pure JAX."""
        cfg = self.config
        if thinking_cycles is not None and int(thinking_cycles) != int(self.config.thinking_cycles):
            cfg = ModelConfigV5(**{f.name: getattr(self.config, f.name) for f in self.config.__dataclass_fields__.values()})
            cfg.thinking_cycles = int(thinking_cycles)

        self._rng, sub_key = jax.random.split(self._rng)
        return generate_skeleton_of_thought_jax(
            params=self.params,
            prompt=prompt,
            tokenizer=tokenizer,
            buffers=self.buffers,
            config=cfg,
            max_outline_tokens=int(max_outline_tokens),
            max_section_tokens=int(max_section_tokens),
            max_sections=int(max_sections),
            variants_per_section=max(1, int(variants_per_section)),
            temperature=float(temperature),
            repetition_penalty=float(repetition_penalty),
            key=sub_key,
            mesh=self.mesh,
            use_speculative=bool(use_speculative),
            draft_params=draft_engine.params if draft_engine is not None else None,
            draft_buffers=draft_engine.buffers if draft_engine is not None else None,
            draft_config=draft_engine.config if draft_engine is not None else None,
            section_verifier_fn=section_verifier_fn,
        )

    def _get_scorer(self, prompt_len: int, target_len: int):
        key = (int(prompt_len), int(target_len))
        if key not in self._score_jit_cache:
            eval_cfg = self._build_eval_config()
            bufs = self.buffers
            mesh = self.mesh

            @jax.jit
            def _score_fn(p, q_ids, tgt_ids, fb_ids, pad_id_val):
                # Returns unweighted mean cross-entropy loss over valid continuation tokens
                return training_rollout(
                    params=p,
                    prompts=q_ids,
                    target_len=target_len,
                    buffers=bufs,
                    config=eval_cfg,
                    feedback_tokens=fb_ids,
                    feedback_is_shifted=True,
                    pad_id=pad_id_val,
                    targets=tgt_ids,
                    remat=False,
                    pure_teacher_forcing=True,
                    repetition_penalty=1.0,
                    use_anchor_loss=False,
                    mesh=mesh,
                )

            self._score_jit_cache[key] = _score_fn
        return self._score_jit_cache[key]

    def score_continuation(
        self,
        prompt_ids: Sequence[int],
        continuation_ids: Sequence[int],
        pad_id: int = 0,
        full_prompt_deliberation: Optional[bool] = None,
    ) -> Tuple[float, float]:
        """Computes (sum_logprob, avg_logprob) of `continuation_ids` given `prompt_ids` in pure JAX.
        - For pretrain checkpoints (`full_prompt_deliberation=False`), uses a 1-token BOS seed in
          `prompts` and passes `prompt_ids[1:] + continuation_ids` as shifted `feedback_tokens`
          (with `-100` target masking on prompt tokens) for 1:1 parity with pretraining rollout.
        - For SFT/instruction checkpoints (`full_prompt_deliberation=True`), passes the full
          bucketed `prompt_ids` into `prompts` so subconscious deliberation cycles and sensory KV
          probing attend over the entire question/stimulus before scoring `continuation_ids`.
        """
        cont = list(continuation_ids)
        if not cont:
            return -1e9, -1e9
        p_ids = list(prompt_ids) or [1]

        use_full_prompt = self._uses_full_prompt_deliberation() if full_prompt_deliberation is None else bool(full_prompt_deliberation)
        horizon_limit = (
            max(int(self.config.max_seq_len), int(self.config.max_phase_steps))
            if bool(getattr(self.config, "use_rope", True))
            else int(self.config.max_phase_steps)
        )
        max_tot = max(32, horizon_limit - 2)
        if len(cont) >= max_tot:
            cont = cont[: max_tot - 1]
        n_cont = len(cont)

        if use_full_prompt:
            tgt_bucket = 8
            while tgt_bucket < n_cont and tgt_bucket < max_tot:
                tgt_bucket <<= 1
            if tgt_bucket < n_cont:
                tgt_bucket = n_cont

            max_p = max(16, int(self.config.max_seq_len) - tgt_bucket - 2)
            if len(p_ids) > max_p:
                p_ids = [p_ids[0]] + p_ids[-(max_p - 1):]
            p_bucket = 32
            while p_bucket < len(p_ids) and p_bucket < max_p:
                p_bucket <<= 1
            if p_bucket < len(p_ids):
                p_bucket = len(p_ids)

            q_arr = np.full((1, p_bucket), int(pad_id), dtype=np.int32)
            q_arr[0, : len(p_ids)] = p_ids

            tgt_arr = np.full((1, tgt_bucket), -100, dtype=np.int32)
            tgt_arr[0, :n_cont] = cont

            fb_arr = np.full((1, tgt_bucket), -100, dtype=np.int32)
            if n_cont > 1:
                fb_arr[0, 1:n_cont] = cont[:-1]

            score_fn = self._get_scorer(p_bucket, tgt_bucket)
        else:
            p_tail = p_ids[1:]
            max_tail = max(0, max_tot - n_cont)
            if len(p_tail) > max_tail:
                p_tail = p_tail[-max_tail:] if max_tail > 0 else []

            all_toks = p_tail + cont
            tot = len(all_toks)
            tot_bucket = 32
            while tot_bucket < tot and tot_bucket < max_tot:
                tot_bucket <<= 1
            if tot_bucket < tot:
                tot_bucket = tot

            q_arr = np.array([[p_ids[0]]], dtype=np.int32)
            tgt_arr = np.full((1, tot_bucket), -100, dtype=np.int32)
            tgt_arr[0, len(p_tail) : len(p_tail) + n_cont] = cont

            # Shifted feedback: [-100 (silence at t=0), all_toks[0], ..., all_toks[tot-2]]
            fb_arr = np.full((1, tot_bucket), -100, dtype=np.int32)
            if tot > 1:
                fb_arr[0, 1:tot] = all_toks[:-1]

            score_fn = self._get_scorer(1, tot_bucket)

        mean_nll = float(jax.device_get(score_fn(self.params, q_arr, tgt_arr, fb_arr, int(pad_id))))
        if not math.isfinite(mean_nll):
            return -1e9, -1e9
        avg_logprob = -mean_nll
        sum_logprob = avg_logprob * float(n_cont)
        return sum_logprob, avg_logprob

    def compute_loss(
        self,
        prompts: Any,
        targets: Any,
        feedback_tokens: Optional[Any] = None,
        pad_id: int = 0,
    ) -> float:
        """Evaluates unweighted teacher-forced cross-entropy loss directly in JAX."""
        p_arr = jnp.asarray(prompts, dtype=jnp.int32)
        t_arr = jnp.asarray(targets, dtype=jnp.int32)
        fb_arr = jnp.asarray(feedback_tokens, dtype=jnp.int32) if feedback_tokens is not None else None
        eval_cfg = self._build_eval_config()
        loss = training_rollout(
            params=self.params,
            prompts=p_arr,
            target_len=int(t_arr.shape[1]),
            buffers=self.buffers,
            config=eval_cfg,
            feedback_tokens=fb_arr,
            feedback_is_shifted=True,
            pad_id=int(pad_id),
            targets=t_arr,
            remat=False,
            pure_teacher_forcing=True,
            repetition_penalty=1.0,
            use_anchor_loss=False,
            mesh=self.mesh,
        )
        return float(jax.device_get(loss))
