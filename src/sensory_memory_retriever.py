#!/usr/bin/env python3
"""
🧠 CerebroSpheroid V5: Dense Sensory Memory Retriever & Versioned Index
========================================================================
Implements Pillar 2's dense retrieval engine using CerebroSpheroid's own sensory
encoder embeddings (with 1:1 JAX and PyTorch parity) to retrieve top-k facts
from FactualKnowledgeEngine's unified kv_facts catalog and prepare compact
memory token prefixes for direct Arcuate Fasciculus sensory_kv injection.

Key Properties:
  - Zero external embedding models: reuses CerebroSpheroid's own sensory_dnn /
    encode_sensory representations so retrieval geometry aligns with Resonance.
  - Checkpoint & KV-revision versioned: detects checkpoint swaps (full rebuild)
    and incremental KV updates via per-fact content_hash diffs.
  - Strict token budget enforcement (`max_memory_tokens`, default 192) to stay
    compatible with static XLA prompt buckets and max_seq_len=2048.
  - Safe serialization: .npz embeddings + .meta.json (zero pickle).
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np


@dataclass
class RetrievedFact:
    fact_id: int
    key: str
    fact_text: str
    similarity: float
    entity: str = ""
    attribute: str = ""
    value: str = ""
    domain: str = ""


@dataclass
class RetrievedMemoryBatch:
    query: str
    facts: List[RetrievedFact] = field(default_factory=list)
    memory_text: str = ""
    memory_token_ids: List[int] = field(default_factory=list)
    truncated: bool = False


def _encode_text_ids(tokenizer: Any, text: str) -> List[int]:
    """Tokenizes text without adding special BOS/EOS tokens."""
    if hasattr(tokenizer, "encode"):
        try:
            ids = tokenizer.encode(text, add_special_tokens=False)
        except TypeError:
            ids = tokenizer.encode(text)
        return [int(i) for i in ids]
    raise TypeError("Tokenizer must provide an .encode(text) method.")


def _pad_batch(sequences: List[List[int]], pad_id: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Right-pads a list of token-ID sequences into [B, L] int32 and [B, L] bool mask."""
    if not sequences:
        return np.zeros((0, 1), dtype=np.int32), np.zeros((0, 1), dtype=bool)
    max_len = max(max(len(s) for s in sequences), 1)
    B = len(sequences)
    arr = np.full((B, max_len), int(pad_id), dtype=np.int32)
    mask = np.zeros((B, max_len), dtype=bool)
    for i, seq in enumerate(sequences):
        if seq:
            n = len(seq)
            arr[i, :n] = seq
            mask[i, :n] = True
        else:
            mask[i, 0] = True
    return arr, mask


def _pool_and_normalize_np(flux_np: np.ndarray, valid_mask_np: np.ndarray, pool_mode: str = "mean") -> np.ndarray:
    """
    Pools [B, L, D] sensory flux over valid positions and L2-normalizes to unit vectors [B, D].
    Shared float32 implementation ensures 1:1 numerical parity between PyTorch and JAX.
    """
    flux_f32 = flux_np.astype(np.float32, copy=False)
    mask_f32 = valid_mask_np.astype(np.float32, copy=False)  # [B, L]
    if pool_mode == "recency":
        L = flux_f32.shape[1]
        pos_idx = np.arange(L, dtype=np.float32)[None, :]
        last_valid = np.max(np.where(mask_f32 > 0.0, pos_idx, 0.0), axis=1, keepdims=True)
        weights = np.exp(0.05 * (pos_idx - last_valid)) * mask_f32
    else:
        weights = mask_f32
    denom = np.maximum(np.sum(weights, axis=1, keepdims=True), 1e-8)
    pooled = np.sum(flux_f32 * weights[:, :, None], axis=1) / denom  # [B, D]
    norms = np.linalg.norm(pooled, axis=-1, keepdims=True)
    return pooled / np.maximum(norms, 1e-8)


class SensoryEncoderAdapter:
    """
    Unified dual-runtime wrapper around CerebroSpheroid V5's sensory encoder.
    Supports either:
      - PyTorch: `SensoryEncoderAdapter.from_torch(model, pad_id=0)`
      - JAX:     `SensoryEncoderAdapter.from_jax(params, config, pad_id=0)`
    """

    def __init__(
        self,
        backend: str,
        torch_model: Optional[Any] = None,
        jax_params: Optional[Dict[str, Any]] = None,
        config: Optional[Any] = None,
        pad_id: int = 0,
        pool_mode: str = "mean",
    ):
        if backend not in ("torch", "jax"):
            raise ValueError(f"Unsupported backend: {backend!r}. Expected 'torch' or 'jax'.")
        self.backend = backend
        self.torch_model = torch_model
        self.jax_params = jax_params
        self.config = config
        self.pad_id = int(pad_id)
        self.pool_mode = pool_mode

    @classmethod
    def from_torch(cls, model: Any, pad_id: int = 0, pool_mode: str = "mean") -> "SensoryEncoderAdapter":
        return cls(backend="torch", torch_model=model, config=getattr(model, "config", None), pad_id=pad_id, pool_mode=pool_mode)

    @classmethod
    def from_jax(
        cls,
        params: Dict[str, Any],
        config: Any,
        pad_id: int = 0,
        pool_mode: str = "mean",
    ) -> "SensoryEncoderAdapter":
        return cls(backend="jax", jax_params=params, config=config, pad_id=pad_id, pool_mode=pool_mode)

    @property
    def surface_dim(self) -> int:
        if self.config is not None and hasattr(self.config, "surface_dim"):
            return int(self.config.surface_dim)
        if self.backend == "torch" and self.torch_model is not None:
            return int(self.torch_model.sensory_dnn.embedding.embedding_dim)
        if self.backend == "jax" and self.jax_params is not None:
            return int(self.jax_params["sensory.embedding.weight"].shape[1])
        raise ValueError("Cannot determine surface_dim from sensory encoder.")

    def checkpoint_signature(self) -> str:
        """
        Computes a deterministic cross-runtime fingerprint of the sensory encoder weights.
        Identical PyTorch and JAX checkpoints yield the exact same signature.
        """
        if self.backend == "torch":
            w_emb = self.torch_model.sensory_dnn.embedding.weight.detach().float().cpu().numpy()
            w_norm = self.torch_model.sensory_dnn.norm_out.weight.detach().float().cpu().numpy()
        else:
            w_emb = np.asarray(self.jax_params["sensory.embedding.weight"], dtype=np.float32)
            w_norm = np.asarray(self.jax_params["sensory.norm_out.weight"], dtype=np.float32)

        sample_emb = np.round(w_emb.ravel()[:256], 4).astype(np.float32).tobytes()
        sample_norm = np.round(w_norm.ravel()[:128], 4).astype(np.float32).tobytes()
        h = hashlib.sha256()
        h.update(f"{w_emb.shape}|{w_norm.shape}|{self.pool_mode}|".encode("utf-8"))
        h.update(sample_emb)
        h.update(sample_norm)
        return h.hexdigest()[:16]

    def encode_token_batches(self, sequences: List[List[int]], batch_size: int = 64) -> np.ndarray:
        """Encodes variable-length token-ID sequences into unit-normalized [N, D] float32 vectors."""
        if not sequences:
            return np.zeros((0, self.surface_dim), dtype=np.float32)

        outputs: List[np.ndarray] = []
        bs = max(1, int(batch_size))
        for start in range(0, len(sequences), bs):
            chunk = sequences[start : start + bs]
            arr_np, mask_np = _pad_batch(chunk, pad_id=self.pad_id)

            if self.backend == "torch":
                import torch
                dev = next(self.torch_model.parameters()).device
                inp = torch.as_tensor(arr_np, dtype=torch.long, device=dev)
                attn_mask = torch.as_tensor(mask_np, dtype=torch.bool, device=dev).unsqueeze(1).unsqueeze(2)
                was_training = self.torch_model.training
                self.torch_model.eval()
                with torch.no_grad():
                    flux, _ = self.torch_model.sensory_dnn(inp, pos_offset=0, is_causal=False, attn_mask=attn_mask)
                if was_training:
                    self.torch_model.train()
                flux_np = flux.detach().float().cpu().numpy()
            else:
                import jax.numpy as jnp
                from src.jax.v5_model import encode_sensory
                inp = jnp.asarray(arr_np, dtype=jnp.int32)
                attn_mask = jnp.asarray(mask_np, dtype=jnp.bool_)[:, None, None, :]
                flux, _ = encode_sensory(
                    self.jax_params,
                    inp,
                    config=self.config,
                    pos_offset=0,
                    is_causal=False,
                    attn_mask=attn_mask,
                )
                flux_np = np.asarray(flux, dtype=np.float32)

            outputs.append(_pool_and_normalize_np(flux_np, mask_np, pool_mode=self.pool_mode))

        return np.concatenate(outputs, axis=0)

    def encode_memory_kv(
        self,
        memory_token_ids: Union[Sequence[int], np.ndarray],
        batch_size: int = 1,
    ) -> Tuple[Any, Any, Any]:
        """
        Encodes a memory prefix token sequence into pre-RoPE (K_mem, V_mem) tensors of shape
        [B, H, L_mem, head_dim] and memory_valid_mask [B, L_mem] (PyTorch) or [B, 1, 1, L_mem] (JAX).
        """
        ids = [int(t) for t in memory_token_ids]
        if not ids:
            raise ValueError("memory_token_ids must be non-empty.")

        if self.backend == "torch":
            import torch
            dev = next(self.torch_model.parameters()).device
            tok_t = torch.tensor([ids], dtype=torch.long, device=dev).expand(batch_size, -1).contiguous()
            valid_mask = (tok_t != self.pad_id)
            safe_mask = torch.where(valid_mask.any(dim=1, keepdim=True), valid_mask, torch.ones_like(valid_mask))
            attn_mask = safe_mask.unsqueeze(1).unsqueeze(2)
            with torch.no_grad():
                _, (k_mem, v_mem) = self.torch_model.sensory_dnn(tok_t, pos_offset=0, is_causal=False, attn_mask=attn_mask)
            return k_mem, v_mem, valid_mask
        else:
            import jax.numpy as jnp
            from src.jax.v5_model import encode_sensory
            tok_j = jnp.broadcast_to(jnp.asarray([ids], dtype=jnp.int32), (batch_size, len(ids)))
            valid_mask = (tok_j != self.pad_id)[:, None, None, :]
            _, (k_mem, v_mem) = encode_sensory(
                self.jax_params,
                tok_j,
                config=self.config,
                pos_offset=0,
                is_causal=False,
                attn_mask=valid_mask,
            )
            return k_mem, v_mem, valid_mask


class SensoryMemoryRetriever:
    """
    Dense retrieval & sensory_kv memory prefix packager over FactualKnowledgeEngine's kv_facts.
    """

    def __init__(
        self,
        encoder: SensoryEncoderAdapter,
        tokenizer: Any,
        default_top_k: int = 6,
        default_min_similarity: float = 0.35,
        default_max_memory_tokens: int = 192,
    ):
        self.encoder = encoder
        self.tokenizer = tokenizer
        self.default_top_k = int(default_top_k)
        self.default_min_similarity = float(default_min_similarity)
        self.default_max_memory_tokens = int(default_max_memory_tokens)

        self.embeddings: np.ndarray = np.zeros((0, encoder.surface_dim), dtype=np.float32)
        self.facts: List[Dict[str, Any]] = []
        self.checkpoint_signature: str = encoder.checkpoint_signature()
        self.kv_revision: int = -1

    @property
    def num_indexed(self) -> int:
        return len(self.facts)

    def sync_from_engine(
        self,
        factual_engine: Any,
        domain: Optional[str] = None,
        batch_size: int = 64,
        force_rebuild: bool = False,
    ) -> Dict[str, int]:
        """
        Synchronizes the dense sensory index with FactualKnowledgeEngine's kv_facts.
        Reuses cached embeddings for unchanged content_hash rows when checkpoint_signature matches;
        performs a full rebuild automatically if model weights changed.
        """
        current_sig = self.encoder.checkpoint_signature()
        current_rev = factual_engine.get_kv_revision() if hasattr(factual_engine, "get_kv_revision") else 0
        rows = factual_engine.get_all_kv_facts(domain=domain)

        sig_changed = (current_sig != self.checkpoint_signature) or force_rebuild
        if (not sig_changed) and (current_rev == self.kv_revision) and (len(rows) == len(self.facts)):
            return {"total": len(rows), "reused": len(rows), "embedded": 0, "rebuilt": 0}

        existing_by_key: Dict[str, Tuple[str, np.ndarray]] = {}
        if not sig_changed and len(self.facts) == self.embeddings.shape[0]:
            for idx, f in enumerate(self.facts):
                existing_by_key[f["key"]] = (f.get("content_hash", ""), self.embeddings[idx])

        reused_indices: Dict[int, np.ndarray] = {}
        to_embed_indices: List[int] = []
        to_embed_seqs: List[List[int]] = []

        for i, row in enumerate(rows):
            cached = existing_by_key.get(row["key"])
            if cached is not None and cached[0] == row.get("content_hash", ""):
                reused_indices[i] = cached[1]
            else:
                to_embed_indices.append(i)
                to_embed_seqs.append(_encode_text_ids(self.tokenizer, row["fact_text"]))

        new_embs = self.encoder.encode_token_batches(to_embed_seqs, batch_size=batch_size) if to_embed_seqs else np.zeros((0, self.encoder.surface_dim), dtype=np.float32)

        N = len(rows)
        D = self.encoder.surface_dim
        merged = np.zeros((N, D), dtype=np.float32)
        for idx, vec in reused_indices.items():
            merged[idx] = vec
        for pos, idx in enumerate(to_embed_indices):
            merged[idx] = new_embs[pos]

        self.embeddings = merged
        self.facts = rows
        self.checkpoint_signature = current_sig
        self.kv_revision = current_rev
        return {
            "total": N,
            "reused": len(reused_indices),
            "embedded": len(to_embed_indices),
            "rebuilt": 1 if sig_changed else 0,
        }

    def index_fact_records(self, records: List[Dict[str, Any]], batch_size: int = 64) -> int:
        """Directly indexes an in-memory list of fact dicts (useful for tests & ephemeral KV stores)."""
        normalized: List[Dict[str, Any]] = []
        seqs: List[List[int]] = []
        for idx, r in enumerate(records):
            ent = str(r.get("entity", "")).strip()
            attr = str(r.get("attribute", "")).strip()
            val = str(r.get("value", "")).strip()
            key = str(r.get("key") or f"{ent}::{attr}".lower()).strip()
            fact_text = str(r.get("fact_text") or (f"{ent} {attr}: {val}." if ent and attr else f"{key}: {val}.")).strip()
            normalized.append({
                "fact_id": int(r.get("fact_id", idx + 1)),
                "key": key,
                "entity": ent,
                "attribute": attr,
                "value": val,
                "domain": str(r.get("domain", "general")),
                "fact_text": fact_text,
                "content_hash": str(r.get("content_hash", hashlib.sha256(fact_text.encode("utf-8")).hexdigest()[:16])),
            })
            seqs.append(_encode_text_ids(self.tokenizer, fact_text))
        self.embeddings = self.encoder.encode_token_batches(seqs, batch_size=batch_size)
        self.facts = normalized
        self.checkpoint_signature = self.encoder.checkpoint_signature()
        return len(normalized)

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        min_similarity: Optional[float] = None,
        max_memory_tokens: Optional[int] = None,
        header: str = "[Memory] ",
    ) -> RetrievedMemoryBatch:
        """
        Retrieves top-k semantically closest KV facts using CerebroSpheroid sensory embeddings
        and packs them into a compact token sequence bounded by `max_memory_tokens`.
        """
        k = self.default_top_k if top_k is None else max(1, int(top_k))
        thresh = self.default_min_similarity if min_similarity is None else float(min_similarity)
        tok_budget = self.default_max_memory_tokens if max_memory_tokens is None else max(1, int(max_memory_tokens))

        if self.embeddings.shape[0] == 0 or not str(query or "").strip():
            return RetrievedMemoryBatch(query=str(query or ""))

        q_ids = _encode_text_ids(self.tokenizer, str(query).strip())
        q_vec = self.encoder.encode_token_batches([q_ids], batch_size=1)[0]  # [D]
        sims = self.embeddings @ q_vec  # [N]

        n_facts = sims.shape[0]
        top_n = min(k, n_facts)
        if top_n < n_facts:
            part_idx = np.argpartition(-sims, top_n - 1)[:top_n]
            ranked_idx = part_idx[np.argsort(-sims[part_idx])]
        else:
            ranked_idx = np.argsort(-sims)

        selected: List[RetrievedFact] = []
        for idx in ranked_idx:
            score = float(sims[idx])
            if score < thresh:
                continue
            row = self.facts[int(idx)]
            selected.append(RetrievedFact(
                fact_id=int(row["fact_id"]),
                key=str(row["key"]),
                fact_text=str(row["fact_text"]),
                similarity=score,
                entity=str(row.get("entity", "")),
                attribute=str(row.get("attribute", "")),
                value=str(row.get("value", "")),
                domain=str(row.get("domain", "")),
            ))

        if not selected:
            return RetrievedMemoryBatch(query=str(query))

        # Pack facts into memory_token_ids strictly within max_memory_tokens
        packed_facts: List[RetrievedFact] = []
        packed_texts: List[str] = []
        current_ids: List[int] = _encode_text_ids(self.tokenizer, header) if header else []
        truncated = False

        for fact in selected:
            prefix = "" if not packed_texts else " "
            piece_ids = _encode_text_ids(self.tokenizer, prefix + fact.fact_text)
            if len(current_ids) + len(piece_ids) <= tok_budget:
                current_ids.extend(piece_ids)
                packed_texts.append(fact.fact_text)
                packed_facts.append(fact)
            else:
                if not packed_facts:
                    # Ensure at least the top-1 fact fits by truncating to budget
                    rem = max(0, tok_budget - len(current_ids))
                    if rem > 0:
                        current_ids.extend(piece_ids[:rem])
                        packed_texts.append(fact.fact_text)
                        packed_facts.append(fact)
                truncated = True
                break

        memory_text = (header + " ".join(packed_texts)).strip() if packed_texts else ""
        return RetrievedMemoryBatch(
            query=str(query),
            facts=packed_facts,
            memory_text=memory_text,
            memory_token_ids=current_ids[:tok_budget],
            truncated=truncated,
        )

    def save(self, base_path: str) -> Tuple[str, str]:
        """Persists dense embeddings (.npz) and metadata (.meta.json) safely without pickle."""
        root = base_path[:-4] if base_path.endswith(".npz") else base_path
        npz_path = f"{root}.npz"
        meta_path = f"{root}.meta.json"
        os.makedirs(os.path.dirname(os.path.abspath(npz_path)), exist_ok=True)

        np.savez(npz_path, embeddings=self.embeddings.astype(np.float32))
        meta = {
            "checkpoint_signature": self.checkpoint_signature,
            "kv_revision": self.kv_revision,
            "surface_dim": int(self.encoder.surface_dim),
            "pool_mode": self.encoder.pool_mode,
            "facts": self.facts,
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False)
        return npz_path, meta_path

    def load(self, base_path: str) -> bool:
        """Loads a previously persisted dense index. Returns True if loaded cleanly."""
        root = base_path[:-4] if base_path.endswith(".npz") else base_path
        npz_path = f"{root}.npz"
        meta_path = f"{root}.meta.json"
        if not (os.path.exists(npz_path) and os.path.exists(meta_path)):
            return False

        with np.load(npz_path, allow_pickle=False) as data:
            embs = np.asarray(data["embeddings"], dtype=np.float32)
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        self.embeddings = embs
        self.facts = list(meta.get("facts", []))
        self.checkpoint_signature = str(meta.get("checkpoint_signature", ""))
        self.kv_revision = int(meta.get("kv_revision", -1))
        return True
