#!/usr/bin/env python3
"""
🧠 CerebroSpheroid V5: Dual-Runtime Closed-Loop Knowledge Inference Harness
============================================================================
Unifies Pillar 1 (FACTUAL_DB exact tool calls) and Pillar 2 (dense sensory_kv
Resonance memory injection) across both PyTorch and JAX runtimes:
  1. Dense Sensory Retrieval: selects top-k KV facts using CerebroSpheroid's
     own sensory embeddings within `max_memory_tokens` budget.
  2. Single-Pass Grounded Generation: injects retrieved facts directly into
     `sensory_kv` (via `memory_ids` / `memory_kv`) with prefix RoPE alignment.
  3. Closed-Loop Tool Round-Trip: if the model emits `<tool_call>...</tool_call>`,
     executes it via `UnifiedToolDispatcher` (read-only FACTUAL_DB, kv_get,
     calculator, Python REPL), appends `<tool_response>...</tool_response>`,
     and resumes generation up to `max_tool_turns`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.kv_bank_store import MasterKVBankStore
from src.sensory_memory_retriever import (
    RetrievedFact,
    RetrievedMemoryBatch,
    SensoryEncoderAdapter,
    SensoryMemoryRetriever,
    _encode_text_ids,
)
from src.tools.unified_tool_dispatcher import UnifiedToolDispatcher

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)


@dataclass
class KnowledgeTurnTrace:
    turn_index: int
    raw_output: str
    tool_call: Optional[str] = None
    tool_response: Optional[str] = None


@dataclass
class KnowledgeInferenceResult:
    prompt: str
    final_answer: str
    raw_output: str
    backend: str
    used_tool: bool
    retrieved_facts: List[RetrievedFact] = field(default_factory=list)
    memory_text: str = ""
    turns: List[KnowledgeTurnTrace] = field(default_factory=list)
    used_bank_ids: List[str] = field(default_factory=list)


class KnowledgeInferenceHarness:
    """
    Dual-runtime (PyTorch & JAX) inference orchestrator combining dense
    sensory_kv memory injection with closed-loop FACTUAL_DB tool execution.
    """

    def __init__(
        self,
        backend: str,
        tokenizer: Any,
        factual_engine: Optional[Any] = None,
        dispatcher: Optional[UnifiedToolDispatcher] = None,
        retriever: Optional[SensoryMemoryRetriever] = None,
        torch_model: Optional[Any] = None,
        jax_params: Optional[Dict[str, Any]] = None,
        jax_buffers: Optional[Tuple[Any, Any]] = None,
        config: Optional[Any] = None,
        pad_id: int = 0,
        top_k: int = 6,
        min_similarity: float = 0.35,
        max_memory_tokens: int = 192,
        bank_store: Optional[MasterKVBankStore] = None,
        default_bank_ids: Optional[Sequence[str]] = None,
    ):
        if backend not in ("torch", "jax"):
            raise ValueError(f"Unsupported backend: {backend!r}")
        self.backend = backend
        self.tokenizer = tokenizer
        self.torch_model = torch_model
        self.jax_params = jax_params
        self.jax_buffers = jax_buffers
        self.config = config
        self.pad_id = int(pad_id)
        self.top_k = int(top_k)
        self.min_similarity = float(min_similarity)
        self.max_memory_tokens = int(max_memory_tokens)
        self.bank_store = bank_store
        self.default_bank_ids: List[str] = [str(b) for b in (default_bank_ids or [])]

        self.dispatcher = dispatcher or UnifiedToolDispatcher(factual_engine=factual_engine)
        if retriever is not None:
            self.retriever = retriever
        else:
            encoder = (
                SensoryEncoderAdapter.from_torch(torch_model, pad_id=pad_id)
                if backend == "torch"
                else SensoryEncoderAdapter.from_jax(jax_params, config, pad_id=pad_id)
            )
            self.retriever = SensoryMemoryRetriever(
                encoder=encoder,
                tokenizer=tokenizer,
                default_top_k=top_k,
                default_min_similarity=min_similarity,
                default_max_memory_tokens=max_memory_tokens,
            )
            if factual_engine is not None:
                self.retriever.sync_from_engine(factual_engine)

    @classmethod
    def from_torch(
        cls,
        model: Any,
        tokenizer: Any,
        factual_engine: Optional[Any] = None,
        dispatcher: Optional[UnifiedToolDispatcher] = None,
        retriever: Optional[SensoryMemoryRetriever] = None,
        **kwargs: Any,
    ) -> "KnowledgeInferenceHarness":
        return cls(
            backend="torch",
            tokenizer=tokenizer,
            factual_engine=factual_engine,
            dispatcher=dispatcher,
            retriever=retriever,
            torch_model=model,
            config=getattr(model, "config", None),
            **kwargs,
        )

    @classmethod
    def from_jax(
        cls,
        params: Dict[str, Any],
        buffers: Tuple[Any, Any],
        config: Any,
        tokenizer: Any,
        factual_engine: Optional[Any] = None,
        dispatcher: Optional[UnifiedToolDispatcher] = None,
        retriever: Optional[SensoryMemoryRetriever] = None,
        **kwargs: Any,
    ) -> "KnowledgeInferenceHarness":
        return cls(
            backend="jax",
            tokenizer=tokenizer,
            factual_engine=factual_engine,
            dispatcher=dispatcher,
            retriever=retriever,
            jax_params=params,
            jax_buffers=buffers,
            config=config,
            **kwargs,
        )

    def _generate_single_turn(
        self,
        formatted_prompt: str,
        memory_token_ids: List[int],
        max_new_tokens: int = 128,
        temperature: float = 0.2,
        repetition_penalty: float = 1.15,
        seed: int = 42,
        memory_kv: Optional[Tuple[Any, Any]] = None,
        memory_valid_mask: Optional[Any] = None,
        memory_keys_pre_rotated: bool = False,
        use_causal_prefill: bool = False,
    ) -> str:
        from src.corpus import encode_no_special

        p_ids = encode_no_special(self.tokenizer, formatted_prompt)
        if not p_ids:
            p_ids = [1]

        if self.backend == "torch":
            import torch

            dev = next(self.torch_model.parameters()).device
            p_tensor = torch.tensor([p_ids], dtype=torch.long, device=dev)
            m_tensor = (
                torch.tensor([memory_token_ids], dtype=torch.long, device=dev)
                if (memory_kv is None and memory_token_ids)
                else None
            )
            gen_fn = (
                self.torch_model.generate_causal_prefill
                if (use_causal_prefill and hasattr(self.torch_model, "generate_causal_prefill"))
                else self.torch_model.generate
            )
            with torch.no_grad():
                out_ids = gen_fn(
                    p_tensor,
                    max_new_tokens=max_new_tokens,
                    temperature=max(float(temperature), 1e-4),
                    repetition_penalty=repetition_penalty,
                    memory_ids=m_tensor,
                    memory_kv=memory_kv,
                    memory_valid_mask=memory_valid_mask,
                    memory_keys_pre_rotated=memory_keys_pre_rotated,
                    pad_id=self.pad_id,
                )
            gen_ids = out_ids[0].tolist()
        else:
            import jax
            import jax.numpy as jnp
            from src.jax.v5_model import generate_causal_prefill_jax, training_rollout

            p_arr = jnp.asarray([p_ids], dtype=jnp.int32)
            m_arr = (
                jnp.asarray([memory_token_ids], dtype=jnp.int32)
                if (memory_kv is None and memory_token_ids)
                else None
            )
            if use_causal_prefill:
                sampled = generate_causal_prefill_jax(
                    params=self.jax_params,
                    prompt_ids=p_arr,
                    buffers=self.jax_buffers,
                    config=self.config,
                    max_new_tokens=max_new_tokens,
                    temperature=float(temperature),
                    repetition_penalty=repetition_penalty,
                    key=jax.random.PRNGKey(int(seed)),
                    memory_ids=m_arr,
                    memory_kv=memory_kv,
                    memory_valid_mask=memory_valid_mask,
                    memory_keys_pre_rotated=memory_keys_pre_rotated,
                    pad_id=self.pad_id,
                )
            else:
                _, sampled = training_rollout(
                    params=self.jax_params,
                    prompts=p_arr,
                    target_len=max_new_tokens,
                    buffers=self.jax_buffers,
                    config=self.config,
                    pad_id=self.pad_id,
                    repetition_penalty=repetition_penalty,
                    temperature=float(temperature),
                    key=jax.random.PRNGKey(int(seed)),
                    return_tokens=True,
                    memory_ids=m_arr,
                    memory_kv=memory_kv,
                    memory_valid_mask=memory_valid_mask,
                    memory_keys_pre_rotated=memory_keys_pre_rotated,
                )
            gen_ids = [int(x) for x in sampled[0]]

        decoded = self.tokenizer.decode(gen_ids, skip_special_tokens=False)
        for stop_str in ("<|im_end|>", "</s>"):
            if stop_str in decoded:
                decoded = decoded.split(stop_str)[0]
        return decoded.strip()

    @staticmethod
    def _extract_answer(raw_text: str) -> str:
        from src.corpus import clean_motor_response, parse_model_output

        parsed = parse_model_output(raw_text)
        ans = parsed.get("answer") or ""
        if ans.strip():
            return ans.strip()
        return clean_motor_response(raw_text).strip()

    def _resolve_composed_banks(
        self,
        prompt: str,
        bank_ids: Optional[Sequence[str]] = None,
        auto_select_banks: bool = False,
        bank_kinds: Optional[Sequence[str]] = ("skill", "domain_kb", "context"),
        bank_top_k: int = 2,
        bank_min_similarity: float = 0.25,
        memory_buckets: Optional[Sequence[int]] = None,
    ) -> Tuple[List[str], Optional[Tuple[Any, Any]], Optional[Any], bool]:
        """Resolves and composes persistent KV banks once per request (`[system | skill | domain]`)."""
        if self.bank_store is None:
            return [], None, None, False

        ordered_ids: List[str] = []
        for bid in list(self.default_bank_ids) + list(bank_ids or []):
            if bid and bid not in ordered_ids:
                ordered_ids.append(bid)

        if auto_select_banks and self.retriever is not None and str(prompt or "").strip():
            q_ids = _encode_text_ids(self.tokenizer, str(prompt).strip())
            if q_ids:
                q_vec = self.retriever.encoder.encode_token_batches([q_ids], batch_size=1)[0]
                ckpt_sig = self.retriever.encoder.checkpoint_signature()
                matches = self.bank_store.search_banks(
                    q_vec,
                    top_k=bank_top_k,
                    kinds=bank_kinds,
                    checkpoint_id=ckpt_sig,
                    min_similarity=bank_min_similarity,
                )
                for rec in matches:
                    if rec.bank_id not in ordered_ids:
                        ordered_ids.append(rec.bank_id)

        if not ordered_ids:
            return [], None, None, False

        dev = next(self.torch_model.parameters()).device if (self.backend == "torch" and self.torch_model is not None) else None
        mem_kv, mem_mask, pre_rot = self.bank_store.compose_banks(
            ordered_ids,
            backend=self.backend,
            memory_buckets=memory_buckets,
            device=dev,
        )
        return ordered_ids, mem_kv, mem_mask, pre_rot

    def answer(
        self,
        prompt: str,
        enable_sensory_kv: bool = True,
        enable_tool_loop: bool = True,
        max_tool_turns: int = 3,
        max_new_tokens: int = 128,
        temperature: float = 0.2,
        repetition_penalty: float = 1.15,
        top_k: Optional[int] = None,
        min_similarity: Optional[float] = None,
        max_memory_tokens: Optional[int] = None,
        seed: int = 42,
        bank_ids: Optional[Sequence[str]] = None,
        auto_select_banks: bool = False,
        bank_kinds: Optional[Sequence[str]] = ("skill", "domain_kb", "context"),
        bank_top_k: int = 2,
        bank_min_similarity: float = 0.25,
        memory_buckets: Optional[Sequence[int]] = None,
        use_causal_prefill: bool = False,
    ) -> KnowledgeInferenceResult:
        """
        Executes unified tri-pillar inference:
          - Loads and composes persistent KV banks (`[system_kv | skill_kv | domain_kv]`)
            when `bank_store` is configured, or retrieves top-k sensory facts into `memory_ids`.
          - Decodes response; if `<tool_call>` is emitted and `enable_tool_loop=True`,
            runs `UnifiedToolDispatcher` and feeds `<tool_response>` back into context,
            reusing the composed `memory_kv` prefix across all turns with zero re-encoding.
        """
        used_bank_ids: List[str] = []
        composed_kv: Optional[Tuple[Any, Any]] = None
        composed_mask: Optional[Any] = None
        composed_pre_rot = False

        if enable_sensory_kv and self.bank_store is not None:
            used_bank_ids, composed_kv, composed_mask, composed_pre_rot = self._resolve_composed_banks(
                prompt=prompt,
                bank_ids=bank_ids,
                auto_select_banks=auto_select_banks,
                bank_kinds=bank_kinds,
                bank_top_k=bank_top_k,
                bank_min_similarity=bank_min_similarity,
                memory_buckets=memory_buckets,
            )

        mem_batch = (
            self.retriever.retrieve(
                prompt,
                top_k=top_k if top_k is not None else self.top_k,
                min_similarity=min_similarity if min_similarity is not None else self.min_similarity,
                max_memory_tokens=max_memory_tokens if max_memory_tokens is not None else self.max_memory_tokens,
            )
            if (enable_sensory_kv and composed_kv is None and self.retriever.num_indexed > 0)
            else RetrievedMemoryBatch(query=prompt)
        )

        context = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        turns: List[KnowledgeTurnTrace] = []
        used_tool = False
        last_raw = ""

        n_turns = max(1, (int(max_tool_turns) + 1) if enable_tool_loop else 1)
        for turn_idx in range(n_turns):
            raw_out = self._generate_single_turn(
                formatted_prompt=context,
                memory_token_ids=mem_batch.memory_token_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                repetition_penalty=repetition_penalty,
                seed=seed + turn_idx,
                memory_kv=composed_kv,
                memory_valid_mask=composed_mask,
                memory_keys_pre_rotated=composed_pre_rot,
                use_causal_prefill=use_causal_prefill,
            )
            last_raw = raw_out
            m_tc = _TOOL_CALL_RE.search(raw_out)
            if enable_tool_loop and m_tc and turn_idx < n_turns - 1:
                tool_payload = m_tc.group(1).strip()
                tool_resp = self.dispatcher.execute_raw_call_string(tool_payload)
                used_tool = True
                turns.append(
                    KnowledgeTurnTrace(
                        turn_index=turn_idx,
                        raw_output=raw_out,
                        tool_call=tool_payload,
                        tool_response=tool_resp,
                    )
                )
                # Cut right after </tool_call> so any premature hallucinated continuation is discarded
                end_pos = m_tc.end()
                prefix_up_to_call = raw_out[:end_pos].strip()
                context = f"{context}{prefix_up_to_call}\n<tool_response> {tool_resp} </tool_response>\n"
                continue

            turns.append(KnowledgeTurnTrace(turn_index=turn_idx, raw_output=raw_out))
            break

        return KnowledgeInferenceResult(
            prompt=prompt,
            final_answer=self._extract_answer(last_raw),
            raw_output=last_raw,
            backend=self.backend,
            used_tool=used_tool,
            retrieved_facts=mem_batch.facts,
            memory_text=mem_batch.memory_text,
            turns=turns,
            used_bank_ids=used_bank_ids,
        )
