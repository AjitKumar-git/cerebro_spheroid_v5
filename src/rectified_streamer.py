"""
Rectified Contiguous Pretraining Streamer for CerebroSpheroid V5
=================================================================
Streams 100% loss-bearing contiguous token blocks exclusively from the
AjitKumar-Bio Deep datasets on Hugging Face Hub:
1. Web & Educational Prose : AjitKumar-Bio/DeepWeb
2. Software & Code         : AjitKumar-Bio/DeepCode
3. Mathematical Reasoning  : AjitKumar-Bio/DeepMath
4. Synthetic Textbooks     : AjitKumar-Bio/DeepSynth
5. Optional Retrieval      : Synthetic long-context key-value retrieval blocks

Guarantees:
- 100% loss-bearing tokens: Continuous unbroken sequence blocks.
- Zero third-party/commercial dataset fallback contamination.
- Shard-shuffled streaming with automatic mid-stream reconnection & backoff.
- True token-budget enforcement: quotas tracked and enforced by token count.
- Multi-threaded asynchronous prefetch queue to prevent TPU starvation.
"""

from __future__ import annotations

import collections
import glob
import hashlib
import json
import os
import queue
import random
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np

try:
    from src.identity_sanitizer import is_identity_contaminated
except ImportError:
    try:
        from identity_sanitizer import is_identity_contaminated
    except ImportError:
        def is_identity_contaminated(text: str):
            return False, None

try:
    from src.elastic_window import is_eval_holdout
except ImportError:
    def is_eval_holdout(text: str, mod: int = 100) -> bool:
        if not text or not isinstance(text, str):
            return False
        norm = text.strip()
        if not norm:
            return False
        digest = hashlib.blake2b(norm[:2048].encode("utf-8", errors="ignore"), digest_size=8).digest()
        return (int.from_bytes(digest, "little") % max(2, int(mod))) == 0

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


# Canonical Hugging Face Deep pretraining corpora (owned & curated under AjitKumar-Bio)
DEEP_DATASETS: Dict[str, str] = {
    "broad_web": "AjitKumar-Bio/DeepWeb",
    "edu_academic": "AjitKumar-Bio/DeepWeb",
    "code": "AjitKumar-Bio/DeepCode",
    "math": "AjitKumar-Bio/DeepMath",
    "cosmopedia": "AjitKumar-Bio/DeepSynth",
}

DEEP_PHASE_CONFIGS: Tuple[str, str, str, str] = (
    "stage1_fundamental",
    "stage2_intermediate",
    "stage3_advanced",
    "stage4_research",
)


class TokenQuotaManager:
    """Tracks token consumption across domains and determines which domain needs tokens next."""

    def __init__(self, target_shares: Dict[str, float]):
        self.target_shares = {k: float(v) for k, v in target_shares.items()}
        total_share = sum(self.target_shares.values())
        self.target_shares = {k: v / total_share for k, v in self.target_shares.items()}
        self.counts: Dict[str, int] = collections.defaultdict(int)
        self.lock = threading.Lock()

    def update_target_shares(self, new_shares: Dict[str, float]) -> None:
        """Dynamically updates target shares across domains without clearing historical token counts."""
        with self.lock:
            total_share = sum(max(0.0, float(v)) for v in new_shares.values())
            if total_share <= 0.0:
                return
            self.target_shares = {k: max(0.0, float(v)) / total_share for k, v in new_shares.items()}

    def record_tokens(self, domain: str, num_tokens: int):
        with self.lock:
            self.counts[domain] += int(num_tokens)

    def get_next_domain(self) -> str:
        """Returns the domain that is currently furthest below its target token allocation."""
        with self.lock:
            total_tokens = sum(self.counts.values())
            if total_tokens == 0:
                # Pick domain with largest target share
                return max(self.target_shares.items(), key=lambda x: x[1])[0]

            def deficit(domain: str) -> float:
                target_tokens = total_tokens * self.target_shares.get(domain, 0.0)
                actual_tokens = self.counts.get(domain, 0)
                return target_tokens - actual_tokens

            return max(self.target_shares.keys(), key=deficit)

    def get_snapshot(self) -> Dict[str, Any]:
        with self.lock:
            total = sum(self.counts.values())
            res = {}
            for d, target in self.target_shares.items():
                cnt = self.counts.get(d, 0)
                pct = (cnt / total * 100.0) if total > 0 else 0.0
                res[d] = {
                    "tokens": cnt,
                    "actual_pct": round(pct, 2),
                    "target_pct": round(target * 100.0, 1),
                }
            res["total_tokens"] = total
            return res


def generate_synthetic_retrieval_doc(seq_len: int = 4096, seed: Optional[int] = None) -> str:
    """
    Generates a 4096-token synthetic document containing a key-value needle
    placed at a randomized depth (10% to 90%), testing associative memory.
    """
    rng = random.Random(seed)
    keys = ["sapphire_phoenix", "emerald_falcon", "crimson_dragon", "silver_nebula", "golden_compass", "quantum_vortex"]
    values = ["delta_9921", "omega_4412", "sigma_7733", "alpha_1089", "theta_5564", "zeta_3320"]

    idx = rng.randint(0, len(keys) - 1)
    k_name = keys[idx]
    v_val = values[idx]

    needle = f"\n\n[SECRET ARCHIVE RECORD: The access key for {k_name} is strictly verified as {v_val}.]\n\n"
    query = f"\n\nQuery: What is the access key for {k_name}?\nAnswer: The access key for {k_name} is {v_val}."

    filler_paragraphs = [
        "Atmospheric turbulence in planetary convective cells is governed by Navier-Stokes hydrodynamic equations with non-linear advection and Coriolis acceleration.",
        "Silicon carbide semiconductor power modules exhibit low switching losses and superior thermal conductivity under extreme high-voltage conditions.",
        "Cellular metabolic pathways utilize nicotinamide adenine dinucleotide (NADH) and flavin adenine dinucleotide (FADH2) as electron donors in oxidative phosphorylation.",
        "Algorithmic complexity of self-balancing binary search trees maintains O(log N) worst-case time bounds for insertion, deletion, and lookup operations.",
        "Geological sediment stratigraphy indicates cyclical climate fluctuations driven by Milankovitch orbital eccentricity and axial precession over multi-millennial epochs.",
        "Electromagnetic wave propagation through dielectric waveguides satisfies boundary conditions derived from Maxwell curl equations with finite mode dispersion.",
    ]

    doc_parts = []
    target_words = int(seq_len * 0.75)  # approximate 4096 tokens
    words_written = 0

    insertion_point = int(target_words * rng.uniform(0.15, 0.80))
    needle_inserted = False

    while words_written < target_words:
        if not needle_inserted and words_written >= insertion_point:
            doc_parts.append(needle)
            words_written += len(needle.split())
            needle_inserted = True
        else:
            p = rng.choice(filler_paragraphs)
            doc_parts.append(p)
            words_written += len(p.split())

    if not needle_inserted:
        doc_parts.append(needle)

    doc_parts.append(query)
    return " ".join(doc_parts)


class RectifiedContiguousPretrainStreamer:
    """
    High-Throughput Token-Weighted Contiguous Document Streamer.
    Packs continuous text from 5 audited domains (70/15/7/5/3) into full
    4096-token sequence blocks with 100% loss-bearing next-token supervision.
    """

    def __init__(
        self,
        tokenizer: Any,
        batch_size: int = 8,
        block_size: int = 4096,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        queue_size: int = 16,
        stage: str = "pretrain",
        target_shares: Optional[Dict[str, float]] = None,
        progress_getter: Optional[Any] = None,
        total_steps: int = 1_500_000,
        tokens_getter: Optional[Any] = None,
        target_tokens: int = 41_400_000_000,
        min_edu_score: float = 3.0,
        domain_loss_weights: Optional[Dict[str, float]] = None,
        reasoning_weight: float = 1.0,
        filter_model_leaks: bool = True,
        vocab_size: int = 32000,
        shuffle_seed: Optional[int] = None,
        shuffle_buffer: int = 1000,
        config_name: Optional[str] = None,
        exclude_eval_holdout: bool = True,
    ):
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.block_size = block_size
        self._config_lock = threading.Lock()
        self.vocab_size = int(vocab_size)
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        if not (0 <= self.bos_token_id < self.vocab_size):
            raise ValueError(f"bos_token_id={self.bos_token_id} out of range for vocab_size={self.vocab_size}")
        if not (0 <= self.eos_token_id < self.vocab_size):
            raise ValueError(f"eos_token_id={self.eos_token_id} out of range for vocab_size={self.vocab_size}")
        if self.tokenizer is not None and hasattr(self.tokenizer, "__len__"):
            tok_len = len(self.tokenizer)
            if tok_len > self.vocab_size:
                raise ValueError(
                    f"Tokenizer vocabulary size ({tok_len}) exceeds configured model vocab_size ({self.vocab_size})."
                )
        self.stage = stage.lower()
        self.min_edu_score = float(min_edu_score)
        self.domain_loss_weights = domain_loss_weights or {}
        self.reasoning_weight = float(reasoning_weight)
        self.filter_model_leaks = filter_model_leaks
        self.config_name = config_name if config_name not in (None, "", "default") else None
        self.exclude_eval_holdout = bool(exclude_eval_holdout)
        self.progress_getter = progress_getter
        self.total_steps = max(1, int(total_steps))
        self.tokens_getter = tokens_getter
        self.target_tokens = max(1, int(target_tokens))
        self.shuffle_seed = int(shuffle_seed) if shuffle_seed is not None else ((int(time.time() * 1000) ^ os.getpid()) & 0x7FFFFFFF)
        self.shuffle_buffer = max(0, int(shuffle_buffer))
        self.dynamic_curriculum = target_shares is None
        self.running = True
        self.fatal_error: Optional[Exception] = None

        if target_shares is not None:
            self.shares = target_shares
        else:
            self.shares = self._smollm2_shares()
        self.quota_mgr = TokenQuotaManager(self.shares)
        self.batch_queue: queue.Queue = queue.Queue(maxsize=queue_size)

        # Token buffers per domain
        self.buffers: Dict[str, List[int]] = {d: [] for d in self.shares.keys()}

        # Launch background worker
        self.worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.worker_thread.start()

    @staticmethod
    def compute_pretrain_phase_boundaries(target_tokens: float) -> Tuple[float, float, float]:
        """Scale the 4-phase SmolLM2 pretraining boundaries (15.7/15.7/5.0/5.0 out of 41.4B) to target_tokens."""
        tgt = max(1.0, float(target_tokens))
        return (
            tgt * (15.7 / 41.4),
            tgt * (31.4 / 41.4),
            tgt * (36.4 / 41.4),
        )

    @classmethod
    def describe_pretrain_phases(cls, target_tokens: float, cur_tokens: float = 0.0) -> Tuple[str, str]:
        """Return (phases_summary_line, active_phase_line) scaled to target_tokens."""
        tgt = max(1.0, float(target_tokens))
        p0_end, p1_end, p2_end = cls.compute_pretrain_phase_boundaries(tgt)
        d0 = p0_end / 1e9
        d1 = (p1_end - p0_end) / 1e9
        d2 = (p2_end - p1_end) / 1e9
        d3 = (tgt - p2_end) / 1e9
        summary = (
            f"90/10 DeepWeb/DeepCode ({d0:.1f}B) -> 75/20/5 DeepWeb/Code/Math ({d1:.1f}B) -> "
            f"70/20/10 DeepWeb/Code/Math ({d2:.1f}B) -> 58/24/14/4 DeepWeb/Code/Math/Synth ({d3:.1f}B)"
        )
        if cur_tokens < p0_end:
            active = f"Phase 0 (0-{p0_end/1e9:.1f}B: 90% DeepWeb / 10% DeepCode)"
        elif cur_tokens < p1_end:
            active = f"Phase 1 ({p0_end/1e9:.1f}B-{p1_end/1e9:.1f}B: 75% DeepWeb / 20% DeepCode / 5% DeepMath)"
        elif cur_tokens < p2_end:
            active = f"Phase 2 ({p1_end/1e9:.1f}B-{p2_end/1e9:.1f}B: 70% DeepWeb / 20% DeepCode / 10% DeepMath)"
        else:
            active = f"Phase 3 ({p2_end/1e9:.1f}B-{tgt/1e9:.1f}B: 58% DeepWeb / 24% DeepCode / 14% DeepMath / 4% DeepSynth)"
        return summary, active

    def _get_active_phase_config(self) -> Optional[str]:
        """Returns the explicit config_name if pinned, else maps progress to stage1..stage4 HF phase configs."""
        if self.config_name is not None:
            return self.config_name
        if not self.dynamic_curriculum or getattr(self, "stage", "pretrain") in (
            "deep_reasoning", "reasoning", "midtrain", "midtraining"
        ):
            return None
        cur_tokens: Optional[float] = None
        if getattr(self, "tokens_getter", None) is not None:
            try:
                cur_tokens = max(0.0, float(self.tokens_getter()))
            except Exception:
                cur_tokens = 0.0
        elif self.progress_getter is not None:
            try:
                val = float(self.progress_getter())
                if val > 10_000_000:
                    cur_tokens = max(0.0, val)
            except Exception:
                cur_tokens = 0.0

        if cur_tokens is not None:
            p0_end, p1_end, p2_end = self.compute_pretrain_phase_boundaries(self.target_tokens)
            if cur_tokens < p0_end:
                return DEEP_PHASE_CONFIGS[0]
            if cur_tokens < p1_end:
                return DEEP_PHASE_CONFIGS[1]
            if cur_tokens < p2_end:
                return DEEP_PHASE_CONFIGS[2]
            return DEEP_PHASE_CONFIGS[3]

        progress = 0.0
        if self.progress_getter is not None:
            try:
                progress = float(self.progress_getter()) / float(self.total_steps)
            except Exception:
                progress = 0.0
        progress = min(1.0, max(0.0, progress))
        if progress < 0.55:
            return DEEP_PHASE_CONFIGS[0]
        if progress < 0.73:
            return DEEP_PHASE_CONFIGS[1]
        if progress < 0.91:
            return DEEP_PHASE_CONFIGS[2]
        return DEEP_PHASE_CONFIGS[3]

    def _smollm2_shares(self) -> Dict[str, float]:
        """Return the SmolLM2 developmental mixture scaled proportionally to self.target_tokens."""
        if getattr(self, "stage", "pretrain") in ("deep_reasoning", "reasoning", "midtrain", "midtraining"):
            return {
                "edu_academic": 0.40,
                "math": 0.30,
                "cosmopedia": 0.15,
                "code": 0.15,
            }

        # 4-phase pretraining schedule scaled proportionally to self.target_tokens
        # (baseline 41.4B = 15.7B + 15.7B + 5.0B + 5.0B)
        # All phases use FineWeb-Edu (edu_academic) for web content
        cur_tokens: Optional[float] = None
        if getattr(self, "tokens_getter", None) is not None:
            try:
                cur_tokens = max(0.0, float(self.tokens_getter()))
            except Exception:
                cur_tokens = 0.0
        elif self.progress_getter is not None:
            try:
                val = float(self.progress_getter())
                if val > 10_000_000:
                    cur_tokens = max(0.0, val)
            except Exception:
                cur_tokens = 0.0

        if cur_tokens is not None:
            p0_end, p1_end, p2_end = self.compute_pretrain_phase_boundaries(self.target_tokens)
            if cur_tokens < p0_end:
                return {"edu_academic": 0.90, "code": 0.10}
            if cur_tokens < p1_end:
                return {"edu_academic": 0.75, "code": 0.20, "math": 0.05}
            if cur_tokens < p2_end:
                return {"edu_academic": 0.70, "code": 0.20, "math": 0.10}
            return {"edu_academic": 0.58, "code": 0.24, "math": 0.14, "cosmopedia": 0.04}

        progress = 0.0
        if self.progress_getter is not None:
            try:
                progress = float(self.progress_getter()) / float(self.total_steps)
            except Exception:
                progress = 0.0
        progress = min(1.0, max(0.0, progress))

        if progress < 0.55:
            return {"edu_academic": 0.90, "code": 0.10}
        if progress < 0.73:
            return {"edu_academic": 0.75, "code": 0.20, "math": 0.05}
        if progress < 0.91:
            return {"edu_academic": 0.70, "code": 0.20, "math": 0.10}
        return {"edu_academic": 0.58, "code": 0.24, "math": 0.14, "cosmopedia": 0.04}

    def transition_to_deep_reasoning(self, reasoning_shares: Optional[Dict[str, float]] = None) -> None:
        """Transitions streamer from broad web pretraining to high-density mathematical & deductive reasoning."""
        self.stage = "deep_reasoning"
        self.shares = reasoning_shares or {
            "math": 0.35,
            "cosmopedia": 0.35,
            "code": 0.20,
            "edu_academic": 0.10,
        }
        self.dynamic_curriculum = False
        self.quota_mgr.update_target_shares(self.shares)
        for domain in self.shares:
            self.buffers.setdefault(domain, [])
        print(f"\n🧠 [Streamer Transition] Streamer switched to DEEP REASONING curriculum mixture:")
        for d, s in self.shares.items():
            print(f"   • {d:<14}: {s*100:.1f}%")

    def update_shares(self, new_shares: Dict[str, float]) -> None:
        """Dynamically rebalances target domain quotas in-flight without worker interruption."""
        tot = sum(max(0.0, float(v)) for v in new_shares.values())
        if tot <= 0.0:
            return
        self.shares = {k: max(0.0, float(v)) / tot for k, v in new_shares.items()}
        self.quota_mgr.update_target_shares(self.shares)
        for domain in self.shares:
            self.buffers.setdefault(domain, [])

    def _refresh_curriculum_shares(self) -> None:
        if not self.dynamic_curriculum:
            return
        new_shares = self._smollm2_shares()
        if new_shares != self.shares:
            old_shares = self.shares
            self.shares = new_shares
            self.quota_mgr.update_target_shares(self.shares)
            for domain in new_shares:
                self.buffers.setdefault(domain, [])
            pct_str = ", ".join(f"{d}: {w*100:.0f}%" for d, w in new_shares.items())
            print(f"\n🌊 [Dataset Mixture Transition] Ingested tokens crossed curriculum boundary: Updated target shares to {pct_str}", flush=True)

    def _cycle_corpus(self, corpus: List[str]) -> Iterator[str]:
        """Cycles indefinitely through a diverse list of multi-paragraph passages."""
        idx = 0
        n = len(corpus)
        while self.running:
            yield corpus[idx % n]
            idx += 1

    def _stream_deep_repo(
        self,
        repo_id: str,
        domain: str,
        min_chars: int = 150,
        emoji: str = "🌐",
        text_fields: Tuple[str, ...] = ("text",),
        max_consecutive_failures: int = 8,
    ) -> Iterator[str]:
        """Streams cleanly and exclusively from an AjitKumar-Bio Deep dataset with shard shuffling and automatic reconnection."""
        from datasets import load_dataset
        from src.hf_utils import get_hf_token

        domain_offset = sum(ord(ch) for ch in domain) * 997
        epoch = 0
        consecutive_failures = 0
        last_err: Optional[Exception] = None

        while self.running:
            try:
                hf_tok = get_hf_token()
                kw: Dict[str, Any] = {"split": "train", "streaming": True}
                if hf_tok:
                    kw["token"] = hf_tok
                active_cfg = self._get_active_phase_config()
                if epoch == 0 and consecutive_failures == 0:
                    cfg_suffix = f"/{active_cfg}" if active_cfg else ""
                    print(f"{emoji} [Streamer] Connecting to {repo_id}{cfg_suffix}...", flush=True)
                else:
                    print(f"🔄 [Streamer] Reconnecting to {repo_id} (epoch={epoch}, retry={consecutive_failures})...", flush=True)
                ds = load_dataset(repo_id, active_cfg, **kw) if active_cfg else load_dataset(repo_id, **kw)
                if self.shuffle_buffer > 0 and hasattr(ds, "shuffle"):
                    seed_val = (self.shuffle_seed + domain_offset + epoch * 7919 + consecutive_failures * 313) & 0x7FFFFFFF
                    try:
                        ds = ds.shuffle(seed=seed_val, buffer_size=self.shuffle_buffer)
                    except Exception:
                        pass

                yielded_any = False
                for row in ds:
                    if not self.running:
                        return
                    text = ""
                    if isinstance(row, dict):
                        for field in text_fields:
                            val = row.get(field)
                            if val and isinstance(val, str):
                                text = val
                                break
                    elif isinstance(row, str):
                        text = row
                    if text and len(text) > min_chars:
                        consecutive_failures = 0
                        yielded_any = True
                        yield text

                # Completed full epoch cleanly; cycle with a fresh shuffle seed
                epoch += 1
                if not yielded_any:
                    consecutive_failures += 1
                    if consecutive_failures >= max_consecutive_failures:
                        raise RuntimeError(f"Dataset {repo_id} returned 0 valid rows across {max_consecutive_failures} attempts.")
                    time.sleep(min(15.0, 1.5 * consecutive_failures))
            except Exception as e:
                last_err = e
                consecutive_failures += 1
                if consecutive_failures >= max_consecutive_failures:
                    raise RuntimeError(
                        f"❌ [Streamer Fatal] '{domain}' stream from {repo_id} failed after {max_consecutive_failures} consecutive retries: {last_err}. "
                        f"Cleanly stopping training without falling back to third-party or mock data."
                    ) from last_err
                wait_s = min(30.0, (2.0 ** min(5, consecutive_failures - 1)) + random.uniform(0.5, 1.5))
                print(
                    f"⚠️ [Streamer] Transient interruption on {repo_id} ({e}). "
                    f"Reconnecting in {wait_s:.1f}s ({consecutive_failures}/{max_consecutive_failures})...",
                    flush=True,
                )
                time.sleep(wait_s)

    def _open_fineweb_stream(self) -> Iterator[str]:
        """Streams broad clean web text exclusively from AjitKumar-Bio/DeepWeb."""
        return self._stream_deep_repo(DEEP_DATASETS["broad_web"], domain="broad_web", min_chars=200, emoji="🌐")

    def _open_edu_stream(self) -> Iterator[str]:
        """Streams educational/academic web text exclusively from AjitKumar-Bio/DeepWeb."""
        return self._stream_deep_repo(DEEP_DATASETS["edu_academic"], domain="edu_academic", min_chars=200, emoji="📚")

    def _open_code_stream(self) -> Iterator[str]:
        """Streams clean code exclusively from AjitKumar-Bio/DeepCode."""
        return self._stream_deep_repo(
            DEEP_DATASETS["code"],
            domain="code",
            min_chars=100,
            emoji="💻",
            text_fields=("text", "content", "code"),
        )

    def _open_math_stream(self) -> Iterator[str]:
        """Streams mathematical text exclusively from AjitKumar-Bio/DeepMath."""
        return self._stream_deep_repo(DEEP_DATASETS["math"], domain="math", min_chars=150, emoji="📐")

    def _open_cosmopedia_stream(self) -> Iterator[str]:
        """Streams synthetic textbook text exclusively from AjitKumar-Bio/DeepSynth."""
        return self._stream_deep_repo(DEEP_DATASETS["cosmopedia"], domain="cosmopedia", min_chars=150, emoji="🧪")

    def _open_retrieval_stream(self) -> Iterator[str]:
        """Generates continuous long-context associative retrieval documents."""
        doc_id = 0
        while self.running:
            doc = generate_synthetic_retrieval_doc(seq_len=self.block_size, seed=doc_id)
            doc_id += 1
            yield doc

    def _worker_loop(self):
        """Background prefetch loop that fills domain buffers and packages 4096-token batches."""
        stream_openers = {
            "broad_web": self._open_fineweb_stream,
            "code": self._open_code_stream,
            "edu_academic": self._open_edu_stream,
            "math": self._open_math_stream,
            "cosmopedia": self._open_cosmopedia_stream,
            "retrieval": self._open_retrieval_stream,
        }
        try:
            streams = {}
            self._refresh_curriculum_shares()
            for d in self.shares.keys():
                if d in stream_openers:
                    streams[d] = stream_openers[d]()
                else:
                    raise RuntimeError(f"❌ [Streamer Fatal] Domain '{d}' has no configured stream opener.")

            active_phase_cfg = self._get_active_phase_config()
            while self.running:
                self._refresh_curriculum_shares()
                new_phase_cfg = self._get_active_phase_config()
                if new_phase_cfg != active_phase_cfg:
                    print(f"\n📚 [Dataset Phase Transition] Switching Deep phase config: {active_phase_cfg} -> {new_phase_cfg}", flush=True)
                    active_phase_cfg = new_phase_cfg
                    streams.clear()
                with self._config_lock:
                    cur_block_size = int(self.block_size)
                    cur_batch_size = int(self.batch_size)
                # Assemble one batch of cur_batch_size blocks
                batch_prompts = []
                batch_targets = []
                batch_weights = []

                for _ in range(cur_batch_size):
                    # Choose domain by token deficit
                    chosen_domain = self.quota_mgr.get_next_domain()
                    if chosen_domain not in streams:
                        if chosen_domain not in stream_openers:
                            raise RuntimeError(f"❌ [Streamer Fatal] Domain '{chosen_domain}' has no configured stream opener.")
                        streams[chosen_domain] = stream_openers[chosen_domain]()
                    buf = self.buffers[chosen_domain]

                    # Top up buffer until we have cur_block_size tokens
                    stream_it = streams[chosen_domain]
                    while len(buf) < cur_block_size:
                        try:
                            doc_text = next(stream_it)
                        except StopIteration:
                            raise RuntimeError(f"❌ [Streamer Fatal] Online stream for domain '{chosen_domain}' exhausted unexpectedly.")

                        # Online Third-Party Model Leak Sanitization & Deterministic Eval Holdout Exclusion
                        if self.filter_model_leaks:
                            is_bad, _ = is_identity_contaminated(doc_text)
                            if is_bad:
                                continue
                        if self.exclude_eval_holdout and is_eval_holdout(doc_text):
                            continue

                        # Tokenize in bounded character chunks (<= 16k chars) to prevent HF >100k sequence length warnings
                        CHUNK_CHAR_SIZE = 16384
                        if len(doc_text) <= CHUNK_CHAR_SIZE:
                            text_chunks = [doc_text]
                        else:
                            text_chunks = [doc_text[ci : ci + CHUNK_CHAR_SIZE] for ci in range(0, len(doc_text), CHUNK_CHAR_SIZE)]

                        truncated_doc = False
                        if hasattr(self.tokenizer, "encode"):
                            # Use fast Rust batch encoding when multiple chunks exist
                            if len(text_chunks) > 1 and callable(self.tokenizer):
                                try:
                                    encoded_chunks = self.tokenizer(text_chunks, add_special_tokens=False)["input_ids"]
                                except Exception:
                                    encoded_chunks = [self.tokenizer.encode(c_text, add_special_tokens=False) for c_text in text_chunks]
                            else:
                                encoded_chunks = [self.tokenizer.encode(c_text, add_special_tokens=False) for c_text in text_chunks]
                        else:
                            encoded_chunks = [[ord(c) % self.vocab_size for c in c_text] for c_text in text_chunks]

                        for toks in encoded_chunks:
                            if toks and hasattr(self.tokenizer, "encode"):
                                min_t, max_t = min(toks), max(toks)
                                if min_t < 0 or max_t >= self.vocab_size:
                                    bad_t = min_t if min_t < 0 else max_t
                                    raise ValueError(
                                        f"Tokenizer emitted out-of-range token ID {bad_t} for vocab_size={self.vocab_size}."
                                    )
                            buf.extend(toks)
                            if len(buf) >= cur_block_size * 2:
                                truncated_doc = True
                                break
                        if not truncated_doc:
                            buf.append(self.eos_token_id)

                    # Extract exactly cur_block_size tokens
                    chunk = buf[:cur_block_size]
                    self.buffers[chosen_domain] = buf[cur_block_size:]
                    self.quota_mgr.record_tokens(chosen_domain, len(chunk))

                    # Build full-sequence pretraining pair:
                    # Prompt: 1 token (BOS seed)
                    # Target: cur_block_size tokens (100% loss-bearing)
                    batch_prompts.append([self.bos_token_id])
                    batch_targets.append(chunk)

                    # Loss weight construction:
                    # 1. Base domain weight (per-block loss multiplier)
                    domain_w = float(self.domain_loss_weights.get(chosen_domain, 1.0))
                    seq_weights = np.full(len(chunk), domain_w, dtype=np.float32)

                    # 2. Per-token reasoning/anchor weighting if configured (> 1.0)
                    if self.reasoning_weight > 1.0:
                        # Scale reasoning or code tokens if applicable
                        if chosen_domain in ("math", "code", "edu_academic"):
                            seq_weights *= float(self.reasoning_weight)

                    batch_weights.append(seq_weights)

                # Convert to arrays
                p_arr = np.asarray(batch_prompts, dtype=np.int32)
                t_arr = np.asarray(batch_targets, dtype=np.int32)
                w_arr = np.asarray(batch_weights, dtype=np.float32)

                # Feed to bounded queue without deadlocking on stop()
                payload = {"prompt": p_arr, "target": t_arr, "weights": w_arr}
                while self.running:
                    try:
                        self.batch_queue.put(payload, block=True, timeout=0.5)
                        break
                    except queue.Full:
                        continue
        except Exception as e:
            self.fatal_error = e
            self.running = False
            print(f"❌ [Streamer Fatal] Background prefetch loop encountered error: {e}")
            try:
                self.batch_queue.put({"error": e}, block=False)
            except Exception:
                pass

    def __iter__(self):
        return self

    def __next__(self) -> Dict[str, np.ndarray]:
        if self.fatal_error is not None:
            raise RuntimeError(f"❌ [Streamer Fatal] Data streamer stopped with error: {self.fatal_error}") from self.fatal_error

        while self.running or not self.batch_queue.empty():
            try:
                batch = self.batch_queue.get(block=True, timeout=1.0)
            except queue.Empty:
                if self.fatal_error is not None:
                    raise RuntimeError(f"❌ [Streamer Fatal] Data streamer stopped with error: {self.fatal_error}") from self.fatal_error
                if not self.running:
                    break
                continue

            if isinstance(batch, dict) and "error" in batch:
                raise RuntimeError(f"❌ [Streamer Fatal] Streamer worker encountered error: {batch['error']}") from batch["error"]

            # If a curriculum transition occurred while a batch was in-flight, discard stale-dimension batch
            with self._config_lock:
                exp_block = self.block_size
                exp_batch = self.batch_size
            if batch["target"].shape[1] == exp_block and batch["target"].shape[0] == exp_batch:
                return batch

        if self.fatal_error is not None:
            raise RuntimeError(f"❌ [Streamer Fatal] Data streamer stopped with error: {self.fatal_error}") from self.fatal_error
        raise StopIteration

    def get_batch(self, return_weights: bool = False):
        """Returns (prompt, target) or (prompt, target, weights) tuple matching trainer interface."""
        batch = next(self)
        if return_weights:
            return batch["prompt"], batch["target"], batch["weights"]
        return batch["prompt"], batch["target"]

    def next_batch(self, bucket_idx: Optional[int] = None, return_weights: bool = False):
        """Returns (prompt, target, feedback) or (prompt, target, feedback, weights) tuple."""
        batch = next(self)
        if return_weights:
            return batch["prompt"], batch["target"], None, batch["weights"]
        return batch["prompt"], batch["target"], None

    def stop(self):
        """Stops background worker thread cleanly without deadlocking on a full queue."""
        self.running = False
        while True:
            try:
                self.batch_queue.get_nowait()
            except (queue.Empty, Exception):
                break

    def update_block_size(self, new_block_size: int, new_batch_size: Optional[int] = None):
        """Dynamically updates block size and batch size for curriculum transitions."""
        with self._config_lock:
            self.block_size = int(new_block_size)
            if new_batch_size is not None:
                self.batch_size = int(new_batch_size)
        # Drain any buffered old-sized batches so trainer immediately receives new-sized batches
        while True:
            try:
                self.batch_queue.get_nowait()
            except (queue.Empty, Exception):
                break

    def get_token_mix_status(self) -> str:
        """Returns concise single-line breakdown of actual token percentages."""
        snap = self.quota_mgr.get_snapshot()
        total_m = snap["total_tokens"] / 1e6
        parts = []
        label_map = {
            "broad_web": "DeepWeb",
            "edu_academic": "DeepWeb",
            "code": "DeepCode",
            "math": "DeepMath",
            "cosmopedia": "DeepSynth",
            "retrieval": "Retr",
        }
        for k in self.shares.keys():
            pct = snap.get(k, {}).get("actual_pct", 0.0)
            lbl = label_map.get(k, k)
            parts.append(f"{lbl}: {pct:4.1f}%")
        return f"{' | '.join(parts)} ({total_m:5.1f}M tok)"
