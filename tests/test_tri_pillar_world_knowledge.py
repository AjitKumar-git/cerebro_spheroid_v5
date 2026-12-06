"""
Test Suite: Tri-Pillar World Knowledge Architecture for CerebroSpheroid V5
==========================================================================
End-to-end and cross-runtime (PyTorch <-> JAX) verification covering:
  - Pillar 1: Unified `kv_facts` SQLite store, built-in 17-table sync,
    JSON/JSONL/CSV/Parquet KV imports, instant upsert + kv_revision tracking,
    and UnifiedToolDispatcher multi-kwarg/kv_get/read-only SQL routing.
  - Pillar 2: Dense SensoryMemoryRetriever (checkpoint signature parity,
    embedding cosine similarity > 0.9999 across PyTorch & JAX, incremental
    content_hash sync, rebuild on weight change, token-budget enforcement,
    safe .npz/.meta.json persistence), direct `sensory_kv` injection parity
    across PyTorch `forward`/`generate`/`generate_causal_prefill` and JAX
    `training_rollout`/`generate_causal_prefill_jax`/`build_fast_generate_fn`,
    and dual-runtime KnowledgeInferenceHarness closed-loop tool execution.
  - Pillar 3: Procedural 4-mode SFT + ~10% replay dataset builder & Parquet/JSONL
    export, KnowledgeRoutingEvaluator + CerebroExplorationRewardModel decision-
    boundary ranking, and differentiable GRPO loss with `memory_ids` injection
    in both JAX (`grpo_policy_loss_jax`) and PyTorch (`compute_grpo_loss`).
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, WORKSPACE_ROOT)

from src.cerebro_reward_model import (
    CerebroExplorationRewardModel,
    KnowledgeRoutingEvaluator,
)
from src.factual_knowledge_engine import FactualKnowledgeEngine
from src.jax.checkpoint import adapt_jax_to_torch_state_dict
from src.jax.grpo_knowledge import (
    compute_group_advantages_np,
    grpo_policy_loss_jax,
    score_knowledge_group_rollouts,
)
from src.jax.v5_model import (
    build_fast_generate_fn,
    generate_causal_prefill_jax,
    init_params_v5,
    training_rollout,
)
from src.knowledge_inference_harness import KnowledgeInferenceHarness
from src.sensory_memory_retriever import (
    SensoryEncoderAdapter,
    SensoryMemoryRetriever,
)
from src.spheroid_v5 import (
    CerebroSpheroidV5,
    ModelConfigV5,
    PRESETS_V5,
    load_v5_checkpoint_into_torch,
)
from src.tools.unified_tool_dispatcher import UnifiedToolDispatcher
from scripts.build_procedural_knowledge_sft_dataset import (
    build_procedural_knowledge_dataset,
    export_procedural_knowledge_datasets,
)
from scripts.train_cerebro_grpo_exploration import compute_grpo_loss


class SimpleWordTokenizer:
    """Deterministic lightweight tokenizer for fast self-contained tests."""

    def __init__(self, vocab_size: int = 256):
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2
        self._tok2id = {"<pad>": 0, "<s>": 1, "</s>": 2}
        self._id2tok = {0: "<pad>", 1: "<s>", 2: "</s>"}

    def _id_for_piece(self, piece: str) -> int:
        if piece not in self._tok2id:
            # Stable hash into [3, vocab_size - 1]
            h = 3 + (sum((i + 1) * ord(ch) for i, ch in enumerate(piece)) % (self.vocab_size - 3))
            self._tok2id[piece] = h
            self._id2tok.setdefault(h, piece)
        return self._tok2id[piece]

    def encode(self, text: str, add_special_tokens: bool = False):
        pieces = [p for p in str(text).replace("\n", " ").split(" ") if p]
        if not pieces:
            return [1]
        return [self._id_for_piece(p) for p in pieces]

    def decode(self, ids, skip_special_tokens: bool = False):
        out = []
        for i in ids:
            ii = int(i)
            if skip_special_tokens and ii in (0, 1, 2):
                continue
            out.append(self._id2tok.get(ii, f"t{ii}"))
        return " ".join(out)


@pytest.fixture(scope="module")
def parity_pair():
    """Creates a matched PyTorch + JAX V5 pair with identical weights and RoPE enabled."""
    cfg_dict = dict(PRESETS_V5["v5_test"])
    cfg_dict["vocab_size"] = 256
    cfg_dict["use_rope"] = True
    cfg_dict["top_k_resonance"] = 0
    cfg_dict["use_deliberation_probe"] = False
    cfg_dict["use_adaptive_thinking"] = False
    cfg_dict["thinking_cycles"] = 2
    cfg_dict["sensory_position_steps"] = 256
    cfg_dict["max_phase_steps"] = 256
    cfg_dict["max_seq_len"] = 256
    cfg = ModelConfigV5(**cfg_dict)

    jax_params, jax_buffers = init_params_v5(jax.random.PRNGKey(123), cfg)
    pt_state = adapt_jax_to_torch_state_dict(jax_params, config=cfg)

    torch_model = CerebroSpheroidV5(cfg)
    load_v5_checkpoint_into_torch(torch_model, pt_state, verbose=False)
    torch_model.eval()

    return cfg, jax_params, jax_buffers, torch_model


# =============================================================================
# PILLAR 1: Unified FACTUAL_DB KV Store & Tool Dispatcher
# =============================================================================


def test_pillar1_kv_facts_builtin_sync_and_instant_upsert(tmp_path: Path):
    db_path = str(tmp_path / "factual_test.db")
    engine = FactualKnowledgeEngine(db_path=db_path)

    all_facts = engine.get_all_kv_facts()
    assert len(all_facts) > 50, "Built-in tables should auto-sync into kv_facts on init"
    rev0 = engine.get_kv_revision()

    # Exact lookup on built-in synced fact
    france_cap = engine.kv_get(entity="France", attribute="capital")
    assert france_cap and "Paris" in france_cap[0]["value"]

    # Instant zero-retraining upsert + revision bump
    inserted = engine.upsert_kv_facts([
        {"entity": "Helios-901", "attribute": "access code", "value": "K9941-X2", "domain": "custom_ops"},
    ])
    assert inserted == 1
    assert engine.get_kv_revision() == rev0 + 1

    hit = engine.kv_get(entity="Helios-901", attribute="access code")
    assert hit and hit[0]["value"] == "K9941-X2"

    # Update existing key instantly
    engine.upsert_kv_facts([
        {"entity": "Helios-901", "attribute": "access code", "value": "K9941-Z9", "domain": "custom_ops"},
    ])
    hit2 = engine.kv_get(key="helios-901::access code")
    assert hit2 and hit2[0]["value"] == "K9941-Z9"
    assert engine.get_kv_revision() == rev0 + 2


def test_pillar1_ingest_json_jsonl_csv_parquet_and_dispatcher(tmp_path: Path):
    db_path = str(tmp_path / "ingest_test.db")
    engine = FactualKnowledgeEngine(db_path=db_path)

    # 1. JSON dict
    json_dict_path = tmp_path / "facts_dict.json"
    json_dict_path.write_text(json.dumps({"Orion-7::docking bay": "Bay-4B"}), encoding="utf-8")
    assert engine.ingest_kv_file(str(json_dict_path), domain="import_json_dict") == 1

    # 2. JSON list
    json_list_path = tmp_path / "facts_list.json"
    json_list_path.write_text(
        json.dumps([{"entity": "Vesper-2", "attribute": "primary port", "value": "44321"}]),
        encoding="utf-8",
    )
    assert engine.ingest_kv_file(str(json_list_path), domain="import_json_list") == 1

    # 3. JSONL
    jsonl_path = tmp_path / "facts.jsonl"
    jsonl_path.write_text(
        json.dumps({"entity": "Kestrel-5", "attribute": "firmware build", "value": "v5.4.1"}) + "\n",
        encoding="utf-8",
    )
    assert engine.ingest_kv_file(str(jsonl_path), domain="import_jsonl") == 1

    # 4. CSV
    csv_path = tmp_path / "facts.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["entity", "attribute", "value"])
        w.writeheader()
        w.writerow({"entity": "Aether-8", "attribute": "checksum tag", "value": "0xdeadbe"})
    assert engine.ingest_kv_file(str(csv_path), domain="import_csv") == 1

    # 5. Parquet
    pq_path = tmp_path / "facts.parquet"
    tbl = pa.Table.from_pydict({
        "entity": ["Quasar-12"],
        "attribute": ["vault key"],
        "value": ["Q8820-M4"],
    })
    pq.write_table(tbl, str(pq_path))
    assert engine.ingest_kv_file(str(pq_path), domain="import_parquet") == 1

    # Verify UnifiedToolDispatcher routing (multi-kwarg, kv_get, read-only SQL, write-rejection)
    dispatcher = UnifiedToolDispatcher(factual_engine=engine)
    assert "Bay-4B" in dispatcher.execute_raw_call_string('kv_get(key="orion-7::docking bay")')
    assert "44321" in dispatcher.execute_raw_call_string('factual_db(entity="Vesper-2", attribute="primary port")')
    assert "v5.4.1" in dispatcher.execute_raw_call_string('kv_lookup(entity="Kestrel-5", attribute="firmware build")')
    assert "0xdeadbe" in dispatcher.execute_raw_call_string(
        "sql_query(\"SELECT value FROM kv_facts WHERE key='aether-8::checksum tag';\")"
    )
    assert "Q8820-M4" in dispatcher.execute_raw_call_string(
        '{"name": "kv_get", "arguments": {"entity": "Quasar-12", "attribute": "vault key"}}'
    )

    # Read-only sandbox enforcement: write SQL must be rejected
    bad_sql = dispatcher.execute_raw_call_string('sql_query("DELETE FROM kv_facts;")')
    assert "error" in bad_sql.lower() or "security" in bad_sql.lower() or "only" in bad_sql.lower()
    assert len(engine.kv_get(key="quasar-12::vault key")) == 1


# =============================================================================
# PILLAR 2: Dense Sensory Retriever & Cross-Runtime sensory_kv Injection Parity
# =============================================================================


def test_pillar2_sensory_encoder_adapter_torch_jax_parity(parity_pair):
    cfg, jax_params, _, torch_model = parity_pair

    enc_pt = SensoryEncoderAdapter.from_torch(torch_model, pad_id=0)
    enc_jx = SensoryEncoderAdapter.from_jax(jax_params, cfg, pad_id=0)

    assert enc_pt.checkpoint_signature() == enc_jx.checkpoint_signature()

    seqs = [
        [5, 12, 33, 44, 19],
        [7, 8, 9],
        [101, 55, 42, 77, 88, 99, 11],
    ]
    emb_pt = enc_pt.encode_token_batches(seqs, batch_size=2)
    emb_jx = enc_jx.encode_token_batches(seqs, batch_size=2)

    assert emb_pt.shape == emb_jx.shape == (3, cfg.surface_dim)
    cos_sims = np.sum(emb_pt * emb_jx, axis=-1)
    max_diff = float(np.max(np.abs(emb_pt - emb_jx)))
    assert np.all(cos_sims > 0.9999), f"Expected cosine > 0.9999, got {cos_sims}"
    assert max_diff < 1e-4, f"Expected max_diff < 1e-4, got {max_diff}"


def test_pillar2_retriever_sync_incremental_rebuild_budget_and_persistence(tmp_path: Path, parity_pair):
    cfg, jax_params, _, torch_model = parity_pair
    tok = SimpleWordTokenizer(vocab_size=cfg.vocab_size)
    db_path = str(tmp_path / "retriever.db")
    engine = FactualKnowledgeEngine(db_path=db_path)
    engine.upsert_kv_facts([
        {"entity": "Cobalt-42", "attribute": "access code", "value": "C42-ALPHA", "domain": "ops"},
        {"entity": "Zephyr-99", "attribute": "primary port", "value": "55123", "domain": "ops"},
        {"entity": "Solstice-3", "attribute": "checksum tag", "value": "0x123456", "domain": "ops"},
    ])

    enc_pt = SensoryEncoderAdapter.from_torch(torch_model, pad_id=0)
    retriever = SensoryMemoryRetriever(
        encoder=enc_pt,
        tokenizer=tok,
        default_top_k=3,
        default_min_similarity=-1.0,
        default_max_memory_tokens=16,
    )

    stats1 = retriever.sync_from_engine(engine, domain="ops")
    assert stats1["total"] == 3 and stats1["embedded"] == 3 and stats1["reused"] == 0

    # No-op sync when unchanged
    stats2 = retriever.sync_from_engine(engine, domain="ops")
    assert stats2["embedded"] == 0 and stats2["reused"] == 3

    # Incremental update: add 1 fact -> 3 reused, 1 embedded
    engine.upsert_kv_facts([
        {"entity": "Lyra-7", "attribute": "vault key", "value": "L7-OMEGA", "domain": "ops"},
    ])
    stats3 = retriever.sync_from_engine(engine, domain="ops")
    assert stats3["total"] == 4 and stats3["reused"] == 3 and stats3["embedded"] == 1 and stats3["rebuilt"] == 0

    # Exact self-query should retrieve top-1 with similarity ~ 1.0 and respect max_memory_tokens
    batch = retriever.retrieve("Cobalt-42 access code: C42-ALPHA.", top_k=3, min_similarity=-1.0, max_memory_tokens=12)
    assert len(batch.facts) >= 1
    assert batch.facts[0].entity == "Cobalt-42"
    assert batch.facts[0].similarity > 0.99
    assert len(batch.memory_token_ids) <= 12

    # Save & load round-trip (zero pickle)
    base_idx = str(tmp_path / "dense_idx")
    npz_path, meta_path = retriever.save(base_idx)
    assert os.path.exists(npz_path) and os.path.exists(meta_path)

    enc_jx = SensoryEncoderAdapter.from_jax(jax_params, cfg, pad_id=0)
    retriever2 = SensoryMemoryRetriever(encoder=enc_jx, tokenizer=tok, default_min_similarity=-1.0)
    assert retriever2.load(base_idx) is True
    assert retriever2.num_indexed == 4
    assert retriever2.checkpoint_signature == enc_jx.checkpoint_signature()

    # Weight perturbation triggers automatic full rebuild
    perturbed_params = dict(jax_params)
    perturbed_params["sensory.embedding.weight"] = jax_params["sensory.embedding.weight"] + 0.05
    retriever2.encoder = SensoryEncoderAdapter.from_jax(perturbed_params, cfg, pad_id=0)
    stats_rebuild = retriever2.sync_from_engine(engine, domain="ops")
    assert stats_rebuild["rebuilt"] == 1 and stats_rebuild["embedded"] == 4 and stats_rebuild["reused"] == 0


def test_pillar2_sensory_kv_injection_torch_jax_numerical_parity(parity_pair):
    cfg, jax_params, jax_buffers, torch_model = parity_pair

    prompts_np = np.array([[5, 11, 23, 41, 17], [9, 14, 28, 0, 0]], dtype=np.int32)
    targets_np = np.array([[13, 19, 29, 31], [21, 22, 24, 25]], dtype=np.int32)
    # Include trailing pad token in row 1 to test masked memory prefix parity
    mem_np = np.array([[60, 61, 62, 63, 64, 65], [70, 71, 72, 0, 0, 0]], dtype=np.int32)

    p_pt = torch.as_tensor(prompts_np, dtype=torch.long)
    t_pt = torch.as_tensor(targets_np, dtype=torch.long)
    m_pt = torch.as_tensor(mem_np, dtype=torch.long)

    p_jx = jnp.asarray(prompts_np, dtype=jnp.int32)
    t_jx = jnp.asarray(targets_np, dtype=jnp.int32)
    m_jx = jnp.asarray(mem_np, dtype=jnp.int32)

    # Shifted teacher-forcing feedback matching JAX training_rollout convention: [-100, t0, t1, t2]
    shifted_fb_np = np.concatenate([np.full((2, 1), -100, dtype=np.int32), targets_np[:, :-1]], axis=1)
    fb_pt = torch.as_tensor(shifted_fb_np, dtype=torch.long)
    fb_jx = jnp.asarray(shifted_fb_np, dtype=jnp.int32)

    with torch.no_grad():
        logits_pt_nomem = torch_model(
            p_pt, target_len=4, feedback_tokens=fb_pt, sampling_p=1.0, pure_teacher_forcing=True
        )
        logits_pt_mem_ids = torch_model(
            p_pt, target_len=4, feedback_tokens=fb_pt, sampling_p=1.0, pure_teacher_forcing=True, memory_ids=m_pt
        )
        # Pre-encoded memory_kv equivalence in PyTorch
        mem_valid_pt = (m_pt != 0)
        _, mem_kv_pt = torch_model.sensory_dnn(
            m_pt, pos_offset=0, is_causal=False, attn_mask=mem_valid_pt.unsqueeze(1).unsqueeze(2)
        )
        logits_pt_mem_kv = torch_model(
            p_pt,
            target_len=4,
            feedback_tokens=fb_pt,
            sampling_p=1.0,
            pure_teacher_forcing=True,
            memory_kv=mem_kv_pt,
            memory_valid_mask=mem_valid_pt,
        )

    logits_jx_nomem = training_rollout(
        params=jax_params,
        prompts=p_jx,
        target_len=4,
        buffers=jax_buffers,
        config=cfg,
        feedback_tokens=fb_jx,
        sampling_p=1.0,
        feedback_is_shifted=True,
        pure_teacher_forcing=True,
    )
    logits_jx_mem_ids = training_rollout(
        params=jax_params,
        prompts=p_jx,
        target_len=4,
        buffers=jax_buffers,
        config=cfg,
        feedback_tokens=fb_jx,
        sampling_p=1.0,
        feedback_is_shifted=True,
        pure_teacher_forcing=True,
        memory_ids=m_jx,
    )
    from src.jax.v5_model import encode_sensory
    mem_valid_jx = (m_jx != 0)[:, None, None, :]
    _, mem_kv_jx = encode_sensory(
        jax_params, m_jx, config=cfg, pos_offset=0, is_causal=False, attn_mask=mem_valid_jx
    )
    logits_jx_mem_kv = training_rollout(
        params=jax_params,
        prompts=p_jx,
        target_len=4,
        buffers=jax_buffers,
        config=cfg,
        feedback_tokens=fb_jx,
        sampling_p=1.0,
        feedback_is_shifted=True,
        pure_teacher_forcing=True,
        memory_kv=mem_kv_jx,
        memory_valid_mask=mem_valid_jx,
    )

    pt_nomem = logits_pt_nomem.float().cpu().numpy()
    pt_mem_ids = logits_pt_mem_ids.float().cpu().numpy()
    pt_mem_kv = logits_pt_mem_kv.float().cpu().numpy()
    jx_nomem = np.asarray(logits_jx_nomem, dtype=np.float32)
    jx_mem_ids = np.asarray(logits_jx_mem_ids, dtype=np.float32)
    jx_mem_kv = np.asarray(logits_jx_mem_kv, dtype=np.float32)

    # 1. Injecting memory_ids must measurably alter motor logits via Resonance
    assert np.max(np.abs(pt_mem_ids - pt_nomem)) > 1e-3
    assert np.max(np.abs(jx_mem_ids - jx_nomem)) > 1e-3

    # 2. memory_ids vs pre-encoded memory_kv must be bit-equivalent within each runtime
    assert float(np.max(np.abs(pt_mem_ids - pt_mem_kv))) < 1e-5
    assert float(np.max(np.abs(jx_mem_ids - jx_mem_kv))) < 1e-5

    # 3. Strict cross-runtime PyTorch <-> JAX parity with RoPE + masked memory_ids
    cross_diff_nomem = float(np.max(np.abs(pt_nomem - jx_nomem)))
    cross_diff_mem = float(np.max(np.abs(pt_mem_ids - jx_mem_ids)))
    assert cross_diff_nomem < 1e-3, f"Baseline PyTorch/JAX diff too high: {cross_diff_nomem}"
    assert cross_diff_mem < 1e-3, f"Memory-injected PyTorch/JAX diff too high: {cross_diff_mem}"


def test_pillar2_causal_prefill_and_fast_generate_buckets_parity(parity_pair):
    cfg, jax_params, jax_buffers, torch_model = parity_pair

    prompt_np = np.array([[4, 8, 15, 16, 23, 42]], dtype=np.int32)
    mem_np = np.array([[50, 51, 52, 53]], dtype=np.int32)

    with torch.no_grad():
        pt_prefill = torch_model.generate_causal_prefill(
            torch.as_tensor(prompt_np, dtype=torch.long),
            max_new_tokens=6,
            temperature=0.0,
            repetition_penalty=1.0,
            memory_ids=torch.as_tensor(mem_np, dtype=torch.long),
        )

    jx_prefill = generate_causal_prefill_jax(
        params=jax_params,
        prompt_ids=jnp.asarray(prompt_np, dtype=jnp.int32),
        max_new_tokens=6,
        buffers=jax_buffers,
        config=cfg,
        temperature=0.0,
        repetition_penalty=1.0,
        memory_ids=jnp.asarray(mem_np, dtype=jnp.int32),
    )

    assert pt_prefill.shape == (1, 6)
    assert isinstance(jx_prefill, list) and len(jx_prefill) == 6
    assert pt_prefill[0].tolist() == jx_prefill

    # Test JAX static bucketed fast_generate with memory_buckets=(0, 8, 16)
    fast_gen = build_fast_generate_fn(
        config=cfg,
        buffers=jax_buffers,
        max_new_tokens=4,
        prompt_buckets=(16,),
        memory_buckets=(0, 8, 16),
    )
    out_none = fast_gen(jax_params, jnp.asarray(prompt_np, dtype=jnp.int32), memory_ids=None, temperature=0.0)
    out_short = fast_gen(jax_params, jnp.asarray(prompt_np, dtype=jnp.int32), memory_ids=jnp.asarray(mem_np, dtype=jnp.int32), temperature=0.0)
    out_med = fast_gen(
        jax_params,
        jnp.asarray(prompt_np, dtype=jnp.int32),
        memory_ids=jnp.asarray([[50, 51, 52, 53, 54, 55, 56, 57, 58, 59]], dtype=jnp.int32),
        temperature=0.0,
    )
    assert out_none.shape == (1, 4)
    assert out_short.shape == (1, 4)
    assert out_med.shape == (1, 4)


def test_pillar2_knowledge_inference_harness_dual_runtime_and_closed_loop(tmp_path: Path, parity_pair):
    cfg, jax_params, jax_buffers, torch_model = parity_pair
    tok = SimpleWordTokenizer(vocab_size=cfg.vocab_size)
    db_path = str(tmp_path / "harness.db")
    engine = FactualKnowledgeEngine(db_path=db_path)
    engine.upsert_kv_facts([
        {"entity": "Meridian-5", "attribute": "access code", "value": "M5-7744", "domain": "ops"},
    ])

    harness_pt = KnowledgeInferenceHarness.from_torch(
        model=torch_model,
        tokenizer=tok,
        factual_engine=engine,
        min_similarity=-1.0,
        top_k=2,
        max_memory_tokens=32,
    )
    harness_jx = KnowledgeInferenceHarness.from_jax(
        params=jax_params,
        buffers=jax_buffers,
        config=cfg,
        tokenizer=tok,
        factual_engine=engine,
        min_similarity=-1.0,
        top_k=2,
        max_memory_tokens=32,
    )

    res_pt = harness_pt.answer("What is the access code of Meridian-5?", max_new_tokens=6, temperature=0.0)
    res_jx = harness_jx.answer("What is the access code of Meridian-5?", max_new_tokens=6, temperature=0.0)
    assert res_pt.backend == "torch" and len(res_pt.retrieved_facts) >= 1 and len(res_pt.turns) == 1
    assert res_jx.backend == "jax" and len(res_jx.retrieved_facts) >= 1 and len(res_jx.turns) == 1

    # Verify closed-loop <tool_call> -> UnifiedToolDispatcher -> <tool_response> multi-turn orchestration
    scripted_outputs = [
        '<think>Look up Meridian-5 access code.</think>\n<tool_call> factual_db(entity="Meridian-5", attribute="access code") </tool_call>',
        "The access code of Meridian-5 is M5-7744.",
    ]
    seen_contexts = []

    def fake_turn(formatted_prompt, memory_token_ids, **kwargs):
        seen_contexts.append(formatted_prompt)
        return scripted_outputs[len(seen_contexts) - 1]

    harness_jx._generate_single_turn = fake_turn  # type: ignore[method-assign]
    loop_res = harness_jx.answer("What is the access code of Meridian-5?", enable_tool_loop=True, max_tool_turns=2)
    assert loop_res.used_tool is True
    assert len(loop_res.turns) == 2
    assert "M5-7744" in (loop_res.turns[0].tool_response or "")
    assert "<tool_response>" in seen_contexts[1] and "M5-7744" in seen_contexts[1]
    assert "M5-7744" in loop_res.final_answer


# =============================================================================
# PILLAR 3: Procedural SFT Dataset Builder & GRPO Reward Shaping (JAX + PyTorch)
# =============================================================================


def test_pillar3_procedural_sft_dataset_builder_and_export(tmp_path: Path):
    db_path = str(tmp_path / "sft_builder.db")
    engine = FactualKnowledgeEngine(db_path=db_path)

    samples = build_procedural_knowledge_dataset(
        factual_engine=engine,
        num_samples=100,
        zero_prior_ratio=0.5,
        replay_ratio=0.10,
        seed=7,
    )
    assert len(samples) == 100

    mode_counts = {}
    for s in samples:
        mode_counts[s["mode"]] = mode_counts.get(s["mode"], 0) + 1

    assert mode_counts.get("replay") == 10
    for mode in ("direct_resonance", "tool_required", "closed_loop_extract", "abstain"):
        assert mode_counts.get(mode, 0) >= 20, f"Missing balanced samples for mode={mode}: {mode_counts}"

    # Verify direct_resonance samples always include memory_text and NO <tool_call>
    for s in samples:
        if s["mode"] == "direct_resonance":
            assert "[Memory]" in s["memory_text"]
            assert "<tool_call>" not in s["output"]
        elif s["mode"] == "tool_required":
            assert "<tool_call>" in s["output"] and "</tool_call>" in s["output"]
        elif s["mode"] == "closed_loop_extract":
            assert "<tool_response>" in s["input"] and s["ground_truth"] in s["output"]
        elif s["mode"] == "abstain":
            assert "<tool_response>" in s["input"]

    sft_pq = str(tmp_path / "proc_sft.parquet")
    grpo_jl = str(tmp_path / "proc_grpo.jsonl")
    export_procedural_knowledge_datasets(samples, sft_pq, grpo_jl)

    tbl = pq.read_table(sft_pq)
    assert tbl.num_rows == 100
    with open(grpo_jl, "r", encoding="utf-8") as f:
        grpo_rows = [json.loads(line) for line in f if line.strip()]
    assert len(grpo_rows) == 90  # Excludes replay rows


def test_pillar3_knowledge_routing_reward_model_decision_boundaries(tmp_path: Path):
    db_path = str(tmp_path / "reward_test.db")
    engine = FactualKnowledgeEngine(db_path=db_path)
    engine.upsert_kv_facts([
        {"entity": "Cygnus-11", "attribute": "access code", "value": "CYG-909", "domain": "ops"},
    ])
    dispatcher = UnifiedToolDispatcher(factual_engine=engine)
    rm = CerebroExplorationRewardModel(dispatcher=dispatcher)

    # 1. direct_resonance_grounding: direct hit >> redundant tool_call >> hallucination
    q_prompt = "What is the access code of Cygnus-11?"
    r_direct_hit = rm.score_single_trajectory(
        prompt=q_prompt,
        response_text="The access code of Cygnus-11 is CYG-909.",
        token_ids=[1, 2, 3, 4, 5],
        task_category="direct_resonance_grounding",
        ground_truth="CYG-909",
    )["total_reward"]
    r_direct_redundant = rm.score_single_trajectory(
        prompt=q_prompt,
        response_text='<tool_call> factual_db(entity="Cygnus-11", attribute="access code") </tool_call>',
        token_ids=[1, 2, 3, 4, 5],
        task_category="direct_resonance_grounding",
        ground_truth="CYG-909",
    )["total_reward"]
    r_direct_halluc = rm.score_single_trajectory(
        prompt=q_prompt,
        response_text="The access code of Cygnus-11 is FAKE-000.",
        token_ids=[1, 2, 3, 4, 5],
        task_category="direct_resonance_grounding",
        ground_truth="CYG-909",
    )["total_reward"]
    assert r_direct_hit > r_direct_redundant
    assert r_direct_hit > r_direct_halluc

    # 2. factual_tool_required: valid DB tool call >> guessing without tool
    r_tool_ok = rm.score_single_trajectory(
        prompt=q_prompt,
        response_text='<think>Query DB.</think>\n<tool_call> factual_db(entity="Cygnus-11", attribute="access code") </tool_call>',
        token_ids=[1, 2, 3, 4, 5, 6],
        task_category="factual_tool_required",
        ground_truth="CYG-909",
        expected_tool_call='factual_db(entity="Cygnus-11", attribute="access code")',
    )["total_reward"]
    r_tool_guess = rm.score_single_trajectory(
        prompt=q_prompt,
        response_text="The access code of Cygnus-11 is CYG-111.",
        token_ids=[1, 2, 3, 4, 5],
        task_category="factual_tool_required",
        ground_truth="CYG-909",
        expected_tool_call='factual_db(entity="Cygnus-11", attribute="access code")',
    )["total_reward"]
    assert r_tool_ok > r_tool_guess

    # 3. closed_loop_kv_extract: exact copy >> hallucination
    r_ext_ok = rm.score_single_trajectory(
        prompt=q_prompt,
        response_text="The database returned CYG-909.",
        token_ids=[1, 2, 3, 4],
        task_category="closed_loop_kv_extract",
        ground_truth="CYG-909",
    )["total_reward"]
    r_ext_bad = rm.score_single_trajectory(
        prompt=q_prompt,
        response_text="The database returned WRONG-123.",
        token_ids=[1, 2, 3, 4],
        task_category="closed_loop_kv_extract",
        ground_truth="CYG-909",
    )["total_reward"]
    assert r_ext_ok > r_ext_bad

    # 4. knowledge_abstention: calibrated abstention >> fabrication
    r_abs_ok = rm.score_single_trajectory(
        prompt="What is the vault key of Unknown-999?",
        response_text="No matching record was found in the knowledge database, so this value is unknown.",
        token_ids=[1, 2, 3, 4, 5, 6],
        task_category="knowledge_abstention",
        ground_truth="",
    )["total_reward"]
    r_abs_fab = rm.score_single_trajectory(
        prompt="What is the vault key of Unknown-999?",
        response_text="The vault key is XYZ-9999.",
        token_ids=[1, 2, 3, 4],
        task_category="knowledge_abstention",
        ground_truth="",
    )["total_reward"]
    assert r_abs_ok > r_abs_fab


def test_pillar3_grpo_loss_with_memory_ids_jax_and_torch(parity_pair):
    cfg, jax_params, jax_buffers, torch_model = parity_pair

    candidates = [
        {"text": "The access code is CYG-909.", "tokens": [10, 11, 12, 13]},
        {"text": "The access code is WRONG.", "tokens": [10, 11, 14, 15]},
    ]
    scored, adv_np = score_knowledge_group_rollouts(
        candidates=candidates,
        task_category="direct_resonance_grounding",
        ground_truth="CYG-909",
    )
    assert len(scored) == 2
    assert adv_np[0] > 0.0 and adv_np[1] < 0.0

    prompts_np = np.array([[5, 11, 23], [5, 11, 23]], dtype=np.int32)
    comp_np = np.array([[10, 11, 12, 13], [10, 11, 14, 15]], dtype=np.int32)
    mem_np = np.array([[60, 61, 62, 63], [60, 61, 62, 63]], dtype=np.int32)

    # JAX differentiable GRPO step with memory_ids injected
    def loss_fn(p):
        loss, metrics = grpo_policy_loss_jax(
            params=p,
            ref_params=jax_params,
            prompts=jnp.asarray(prompts_np, dtype=jnp.int32),
            completion_ids=jnp.asarray(comp_np, dtype=jnp.int32),
            advantages=jnp.asarray(adv_np, dtype=jnp.float32),
            buffers=jax_buffers,
            config=cfg,
            memory_ids=jnp.asarray(mem_np, dtype=jnp.int32),
        )
        return loss, metrics

    (loss_jx, metrics_jx), grads_jx = jax.value_and_grad(loss_fn, has_aux=True)(jax_params)
    assert np.isfinite(float(loss_jx))
    assert np.isfinite(float(metrics_jx["kl_div"]))
    emb_grad_norm = float(jnp.linalg.norm(grads_jx["sensory.embedding.weight"]))
    assert emb_grad_norm > 0.0, "GRPO gradients must flow back into sensory embeddings"

    # PyTorch differentiable GRPO step with memory_ids injected
    torch_model.train()
    ref_model = CerebroSpheroidV5(cfg)
    ref_model.load_state_dict(torch_model.state_dict())
    ref_model.eval()

    loss_pt, metrics_pt = compute_grpo_loss(
        policy_model=torch_model,
        ref_model=ref_model,
        prompt_ids=torch.as_tensor(prompts_np, dtype=torch.long),
        completion_ids=torch.as_tensor(comp_np, dtype=torch.long),
        advantages=torch.as_tensor(adv_np, dtype=torch.float32),
        memory_ids=torch.as_tensor(mem_np, dtype=torch.long),
    )
    loss_pt.backward()
    assert torch.isfinite(loss_pt).item()
    assert torch_model.sensory_dnn.embedding.weight.grad is not None
    assert float(torch_model.sensory_dnn.embedding.weight.grad.norm().item()) > 0.0
    torch_model.zero_grad(set_to_none=True)
    torch_model.eval()


def test_sft_elastic_batcher_memory_text_and_spheroid_engine(parity_pair):
    from src.elastic_window import ElasticBucketBatcher
    from src.jax.spheroid_optimizer import build_spheroid_train_engine

    cfg, jax_params, jax_buffers, _ = parity_pair
    tok = SimpleWordTokenizer(vocab_size=cfg.vocab_size)

    rows = [
        {"prompt": "hello world", "response": "hi there", "memory_text": "alpha beta gamma", "_dataset": "sft"},
        {"prompt": "foo bar", "response": "baz qux", "_dataset": "sft"},
        {"prompt": "one two", "response": "three four", "memory_text": "delta epsilon", "_dataset": "sft"},
        {"prompt": "five six", "response": "seven eight", "memory_text": "", "_dataset": "sft"},
    ]

    # Default memory_len=0 preserves 5-tuple
    batcher_default = ElasticBucketBatcher(
        tok, iter(rows), batch_size=2, total_window=32,
        buckets=[("sft_static", 16, 16)], framework="numpy", target_pad_id=-100, return_feedback=True,
    )
    b_def = batcher_default.next_batch()
    assert len(b_def) == 5

    # memory_len=16 returns 6-tuple with memory_ids
    batcher_mem = ElasticBucketBatcher(
        tok, iter(rows), batch_size=2, total_window=32,
        buckets=[("sft_static", 16, 16)], framework="numpy", target_pad_id=-100, return_feedback=True, memory_len=16,
    )
    b_mem = batcher_mem.next_batch()
    assert len(b_mem) == 6
    _, _, q_b, r_b, fb_b, mem_b = b_mem
    assert q_b.shape == (2, 16)
    assert r_b.shape == (2, 16)
    assert fb_b.shape == (2, 16)
    assert mem_b.shape == (2, 16)
    assert np.any(mem_b[0] != 0)
    assert np.all(mem_b[1] == 0)

    # Spheroid compute_grad_step forwards memory_ids into training_rollout
    compute_grad_step, _ = build_spheroid_train_engine(
        cfg, jax_buffers, pad_id=0, remat=False,
    )
    loss_val, grads = compute_grad_step(
        jax_params,
        jnp.asarray(q_b, dtype=jnp.int32),
        jnp.asarray(r_b, dtype=jnp.int32),
        feedback_tokens=jnp.asarray(fb_b, dtype=jnp.int32),
        memory_ids=jnp.asarray(mem_b, dtype=jnp.int32),
    )
    assert np.isfinite(float(loss_val))
    assert float(jnp.linalg.norm(grads["sensory.embedding.weight"])) > 0.0
