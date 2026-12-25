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
    "deepsft": "AjitKumar-Bio/DeepSFT",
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

    def get_domains_by_deficit(self) -> List[str]:
        """Returns active domains ordered from largest token deficit to smallest."""
        with self.lock:
            active = [d for d, w in self.target_shares.items() if w > 0.0]
            if not active:
                active = list(self.target_shares.keys())
            total_tokens = sum(self.counts.values())
            if total_tokens == 0:
                return sorted(active, key=lambda d: self.target_shares.get(d, 0.0), reverse=True)

            def deficit(domain: str) -> float:
                target_tokens = total_tokens * self.target_shares.get(domain, 0.0)
                actual_tokens = self.counts.get(domain, 0)
                return target_tokens - actual_tokens

            return sorted(active, key=deficit, reverse=True)

    def get_next_domain(self) -> str:
        """Returns the domain that is currently furthest below its target token allocation."""
        ranked = self.get_domains_by_deficit()
        return ranked[0]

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
        prompt_len: int = 1,
        pad_token_id: int = 0,
    ):
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.block_size = block_size
        self.prompt_len = max(1, int(prompt_len))
        self.pad_token_id = int(pad_token_id)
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
        self._prompt_rng = random.Random(self.shuffle_seed ^ 0x5A5A)
        self.dynamic_curriculum = target_shares is None
        self.running = True
        self.fatal_error: Optional[Exception] = None

        if target_shares is not None:
            self.shares = target_shares
        else:
            self.shares = self._smollm2_shares()
        self.quota_mgr = TokenQuotaManager(self.shares)
        self.batch_queue: queue.Queue = queue.Queue(maxsize=queue_size)

        # Token buffers and parallel per-domain ready-block prefetch queues so a slow
        # HuggingFace Parquet shard download on one domain NEVER starves all TPUs.
        self.buffers: Dict[str, List[int]] = {d: [] for d in self.shares.keys()}
        self._domain_queues: Dict[str, queue.Queue] = {}
        self._domain_threads: Dict[str, threading.Thread] = {}
        self._domain_stops: Dict[str, threading.Event] = {}
        self._domain_phase_cfgs: Dict[str, Optional[str]] = {}
        self._domain_errors: Dict[str, Exception] = {}
        self._domain_lock = threading.Lock()
        self._tok_lock = threading.Lock()
        self._stream_gen: int = 0
        # Compact int32 numpy blocks (4 B/tok vs ~36 B/tok for Python list[int]) + tighter Colab cap.
        _min_dom_q = 16 if os.path.exists("/content") else 32
        self._domain_block_queue_size: int = max(_min_dom_q, int(queue_size) * 2)

        # Launch background packer worker (which manages per-domain producer threads)
        self.worker_thread = threading.Thread(target=self._worker_loop, name="StreamerBatchPacker", daemon=True)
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
        _stage_low = getattr(self, "stage", "pretrain")
        if _stage_low in ("midtrain_phase2", "midtrain_p2", "midtraining_phase2", "midtraining_p2"):
            cur_tokens = 0.0
            if getattr(self, "tokens_getter", None) is not None:
                try:
                    cur_tokens = max(0.0, float(self.tokens_getter()))
                except Exception:
                    cur_tokens = 0.0
            tgt = max(1.0, float(getattr(self, "target_tokens", 4_000_000_000) or 4_000_000_000))
            in_cooldown = (cur_tokens / tgt) >= 0.75
            return {
                "edu_academic": 0.10 if in_cooldown else 0.15,
                "math": 0.25,
                "cosmopedia": 0.20,
                "code": 0.15,
                "deepsft": 0.30 if in_cooldown else 0.25,
            }

        if _stage_low in ("deep_reasoning", "reasoning", "midtrain", "midtraining"):
            cur_tokens = 0.0
            if getattr(self, "tokens_getter", None) is not None:
                try:
                    cur_tokens = max(0.0, float(self.tokens_getter()))
                except Exception:
                    cur_tokens = 0.0
            tgt = max(1.0, float(getattr(self, "target_tokens", 4_000_000_000) or 4_000_000_000))
            in_cooldown = (cur_tokens / tgt) >= 0.75
            return {
                "edu_academic": 0.10 if in_cooldown else 0.20,
                "math": 0.30,
                "cosmopedia": 0.25,
                "code": 0.15,
                "deepsft": 0.20 if in_cooldown else 0.10,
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

    def _open_deepsft_midtrain_stream(self) -> Iterator[str]:
        """Streams ChatML+<think> conversational/reasoning samples from AjitKumar-Bio/DeepSFT for midtraining."""
        from datasets import load_dataset
        from src.hf_utils import get_hf_token

        repo_id = DEEP_DATASETS["deepsft"]
        print(f"💬 [Streamer] Connecting to {repo_id} (ChatML+<think> midtraining)...", flush=True)
        epoch = 0
        consecutive_failures = 0
        while self.running:
            try:
                hf_tok = get_hf_token()
                kw: Dict[str, Any] = {
                    "split": "train",
                    "streaming": True,
                    "columns": ["text", "messages", "domain"],
                }
                if hf_tok:
                    kw["token"] = hf_tok
                try:
                    ds = load_dataset(repo_id, **kw)
                except TypeError:
                    kw.pop("columns", None)
                    ds = load_dataset(repo_id, **kw)
                if self.shuffle_buffer > 0 and hasattr(ds, "shuffle"):
                    seed_val = (self.shuffle_seed + 4242 + epoch * 7919 + consecutive_failures * 313) & 0x7FFFFFFF
                    try:
                        ds = ds.shuffle(seed=seed_val, buffer_size=self.shuffle_buffer)
                    except Exception:
                        pass
                yielded_any = False
                for row in ds:
                    if not self.running:
                        return
                    if not isinstance(row, dict):
                        continue
                    if str(row.get("domain", "")).lower() == "agentic":
                        continue
                    msgs_raw = row.get("messages")
                    if isinstance(msgs_raw, list) and any(
                        isinstance(m, dict) and (
                            m.get("tool_calls")
                            or m.get("function_call")
                            or str(m.get("role", "")).strip().lower() == "tool"
                        )
                        for m in msgs_raw
                    ):
                        continue
                    text = str(row.get("text", "")).strip()
                    if not text or "<|im_start|>" not in text:
                        if isinstance(msgs_raw, list) and msgs_raw:
                            parts = []
                            for m in msgs_raw:
                                if isinstance(m, dict):
                                    role = str(m.get("role", "user")).strip().lower()
                                    content = str(m.get("content", "")).strip()
                                    if content:
                                        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
                            text = "\n".join(parts)
                    if (
                        text
                        and len(text) > 150
                        and "<tool_call>" not in text
                        and "<|tool_call|>" not in text
                        and "<tool_response>" not in text
                    ):
                        consecutive_failures = 0
                        yielded_any = True
                        yield text
                epoch += 1
                if not yielded_any:
                    consecutive_failures += 1
                    time.sleep(min(15.0, 1.5 * consecutive_failures))
            except Exception as e:
                consecutive_failures += 1
                if consecutive_failures >= 15:
                    raise RuntimeError(f"❌ [Streamer Fatal] deepsft midtrain stream failed: {e}") from e
                time.sleep(min(30.0, 2.0 ** min(5, consecutive_failures - 1)))

    def _open_retrieval_stream(self) -> Iterator[str]:
        """Generates continuous long-context associative retrieval documents."""
        doc_id = 0
        while self.running:
            doc = generate_synthetic_retrieval_doc(seq_len=self.block_size, seed=doc_id)
            doc_id += 1
            yield doc

    def _tokenize_doc_into_buffer(self, doc_text: str, buf: List[int], cur_block_size: int) -> None:
        """Filters and tokenizes a single document into `buf` with bounded chunking."""
        if self.filter_model_leaks:
            is_bad, _ = is_identity_contaminated(doc_text)
            if is_bad:
                return
        if self.exclude_eval_holdout and is_eval_holdout(doc_text):
            return

        CHUNK_CHAR_SIZE = 16384
        if len(doc_text) <= CHUNK_CHAR_SIZE:
            text_chunks = [doc_text]
        else:
            text_chunks = [doc_text[ci : ci + CHUNK_CHAR_SIZE] for ci in range(0, len(doc_text), CHUNK_CHAR_SIZE)]

        truncated_doc = False
        with self._tok_lock:
            if hasattr(self.tokenizer, "encode"):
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

    @staticmethod
    def _drain_queue_nowait(q: queue.Queue) -> None:
        while True:
            try:
                q.get_nowait()
            except (queue.Empty, Exception):
                break

    def _stop_all_domain_producers(self) -> None:
        with self._domain_lock:
            stops = list(self._domain_stops.values())
            queues = list(self._domain_queues.values())
            self._domain_stops.clear()
            self._domain_threads.clear()
            self._domain_queues.clear()
            self._domain_phase_cfgs.clear()
            self._domain_errors.clear()
        for ev in stops:
            ev.set()
        for q in queues:
            self._drain_queue_nowait(q)

    def _domain_producer_loop(
        self,
        domain: str,
        opener: Any,
        stop_ev: threading.Event,
        dom_q: queue.Queue,
    ) -> None:
        """Independent per-domain streaming & tokenization producer thread."""
        buf: List[int] = []
        try:
            stream_it = opener()
            while self.running and not stop_ev.is_set():
                with self._config_lock:
                    cur_prompt_len = int(getattr(self, "prompt_len", 1))
                    cur_target_len = int(self.block_size)
                    cur_block_size = (cur_prompt_len + cur_target_len) if cur_prompt_len > 1 else cur_target_len
                    cur_gen = int(self._stream_gen)

                while len(buf) < cur_block_size:
                    if not self.running or stop_ev.is_set():
                        return
                    try:
                        doc_text = next(stream_it)
                    except StopIteration:
                        raise RuntimeError(f"❌ [Streamer Fatal] Online stream for domain '{domain}' exhausted unexpectedly.")
                    self._tokenize_doc_into_buffer(doc_text, buf, cur_block_size)

                chunk = np.asarray(buf[:cur_block_size], dtype=np.int32)
                del buf[:cur_block_size]
                item = (cur_gen, chunk)
                while self.running and not stop_ev.is_set():
                    with self._config_lock:
                        if self._stream_gen != cur_gen:
                            # Block size or phase changed while waiting; drop stale chunk
                            break
                    try:
                        dom_q.put(item, block=True, timeout=0.25)
                        break
                    except queue.Full:
                        continue
        except Exception as exc:
            if self.running and not stop_ev.is_set():
                with self._domain_lock:
                    self._domain_errors[domain] = exc
                print(f"⚠️ [Streamer Domain '{domain}'] Producer error: {exc}", flush=True)

    def _ensure_domain_producer(
        self,
        domain: str,
        phase_cfg: Optional[str],
        stream_openers: Dict[str, Any],
    ) -> queue.Queue:
        with self._domain_lock:
            existing_q = self._domain_queues.get(domain)
            existing_t = self._domain_threads.get(domain)
            existing_cfg = self._domain_phase_cfgs.get(domain)
            if (
                existing_q is not None
                and existing_cfg == phase_cfg
                and existing_t is not None
                and existing_t.is_alive()
            ):
                return existing_q
            if existing_q is not None and existing_cfg == phase_cfg and domain in self._domain_errors:
                return existing_q

            if domain not in stream_openers:
                raise RuntimeError(f"❌ [Streamer Fatal] Domain '{domain}' has no configured stream opener.")

            old_stop = self._domain_stops.pop(domain, None)
            if old_stop is not None:
                old_stop.set()
            old_q = self._domain_queues.pop(domain, None)
            if old_q is not None:
                self._drain_queue_nowait(old_q)
            self._domain_errors.pop(domain, None)

            stop_ev = threading.Event()
            dom_q: queue.Queue = queue.Queue(maxsize=self._domain_block_queue_size)
            t = threading.Thread(
                target=self._domain_producer_loop,
                args=(domain, stream_openers[domain], stop_ev, dom_q),
                name=f"DomainStreamer-{domain}",
                daemon=True,
            )
            self._domain_stops[domain] = stop_ev
            self._domain_queues[domain] = dom_q
            self._domain_threads[domain] = t
            self._domain_phase_cfgs[domain] = phase_cfg
            t.start()
            return dom_q

    def _pop_ready_block(
        self,
        ranked_domains: List[str],
        active_phase_cfg: Optional[str],
        stream_openers: Dict[str, Any],
        cur_block_size: int,
    ) -> Tuple[str, List[int]]:
        """
        Pulls one `cur_block_size`-token block prioritizing the highest-deficit domain,
        but falls back seamlessly to any buffered ready domain if the top domain is
        momentarily blocked on a HuggingFace Parquet shard download.
        """
        dom_queues = {
            d: self._ensure_domain_producer(d, active_phase_cfg, stream_openers)
            for d in ranked_domains
        }
        primary = ranked_domains[0]

        while self.running:
            # 1. Fast path: immediate non-blocking pop from highest-deficit domain
            try:
                _, chunk = dom_queues[primary].get_nowait()
                if len(chunk) == cur_block_size:
                    return primary, chunk
                continue
            except queue.Empty:
                pass

            # 2. If another active domain already has pre-tokenized blocks ready while `primary`
            #    is fetching a slow remote shard, yield from the highest-deficit ready domain
            #    so multi-TPU compute never stalls (TokenQuotaManager self-corrects afterward).
            if len(ranked_domains) > 1:
                # Brief 10ms wait for primary before falling back, keeping exact ratios when healthy
                try:
                    _, chunk = dom_queues[primary].get(block=True, timeout=0.01)
                    if len(chunk) == cur_block_size:
                        return primary, chunk
                    continue
                except queue.Empty:
                    pass

                for alt_d in ranked_domains[1:]:
                    try:
                        _, chunk = dom_queues[alt_d].get_nowait()
                        if len(chunk) == cur_block_size:
                            return alt_d, chunk
                    except queue.Empty:
                        continue

            # 3. Check if all active producers have fatally errored
            with self._domain_lock:
                if ranked_domains and all(d in self._domain_errors for d in ranked_domains):
                    first_err = self._domain_errors[ranked_domains[0]]
                    raise RuntimeError(
                        f"❌ [Streamer Fatal] All active domain producers failed (e.g. '{ranked_domains[0]}': {first_err})."
                    ) from first_err

            # 4. All queues currently empty (e.g. cold startup): brief bounded wait on primary
            try:
                _, chunk = dom_queues[primary].get(block=True, timeout=0.1)
                if len(chunk) == cur_block_size:
                    return primary, chunk
            except queue.Empty:
                continue

        raise StopIteration

    def _worker_loop(self):
        """Background batch-packer loop consuming from parallel per-domain producer threads."""
        stream_openers = {
            "broad_web": self._open_fineweb_stream,
            "code": self._open_code_stream,
            "edu_academic": self._open_edu_stream,
            "math": self._open_math_stream,
            "cosmopedia": self._open_cosmopedia_stream,
            "deepsft": self._open_deepsft_midtrain_stream,
            "retrieval": self._open_retrieval_stream,
        }
        try:
            self._refresh_curriculum_shares()
            active_phase_cfg = self._get_active_phase_config()
            for d in self.shares.keys():
                self._ensure_domain_producer(d, active_phase_cfg, stream_openers)

            while self.running:
                self._refresh_curriculum_shares()
                new_phase_cfg = self._get_active_phase_config()
                if new_phase_cfg != active_phase_cfg:
                    print(f"\n📚 [Dataset Phase Transition] Switching Deep phase config: {active_phase_cfg} -> {new_phase_cfg}", flush=True)
                    active_phase_cfg = new_phase_cfg
                    with self._config_lock:
                        self._stream_gen += 1
                    self._stop_all_domain_producers()
                    for d in self.shares.keys():
                        self._ensure_domain_producer(d, active_phase_cfg, stream_openers)

                with self._config_lock:
                    cur_prompt_len = int(getattr(self, "prompt_len", 1))
                    cur_block_size = int(self.block_size)
                    cur_batch_size = int(self.batch_size)
                    cur_total_len = (cur_prompt_len + cur_block_size) if cur_prompt_len > 1 else cur_block_size

                batch_targets = []
                batch_weights = []
                short_prompt_lens = tuple(c for c in (1, 4, 16, 32, 64, 128, 256) if c < cur_prompt_len)
                prompt_rng = getattr(self, "_prompt_rng", None)
                if prompt_rng is None:
                    prompt_rng = random.Random(0)
                    self._prompt_rng = prompt_rng
                pad_tok_id = int(getattr(self, "pad_token_id", 0))
                p_arr = (
                    np.full((cur_batch_size, cur_prompt_len), pad_tok_id, dtype=np.int32)
                    if cur_prompt_len > 1
                    else None
                )

                for seq_i in range(cur_batch_size):
                    if not self.running:
                        break
                    ranked_domains = self.quota_mgr.get_domains_by_deficit()
                    try:
                        chosen_domain, chunk = self._pop_ready_block(
                            ranked_domains, active_phase_cfg, stream_openers, cur_total_len
                        )
                    except StopIteration:
                        break

                    self.quota_mgr.record_tokens(chosen_domain, len(chunk))

                    if cur_prompt_len > 1:
                        # Contiguous zero-RoPE-gap multi-token prompt split with BOS anchor replay:
                        # - 50% full cur_prompt_len tokens (multi-token prompt conditioning)
                        # - 25% exact left-padded [PAD..., BOS] anchor (preserves Phase 1 prompt_len=1 recurrent head)
                        # - 25% left-padded real suffix across short_prompt_lens (length generalization)
                        if (seq_i % 2 == 0) or not short_prompt_lens:
                            p_arr[seq_i] = chunk[:cur_prompt_len]
                        elif prompt_rng.random() < 0.5:
                            p_arr[seq_i, cur_prompt_len - 1] = self.bos_token_id
                        else:
                            real_p = prompt_rng.choice(short_prompt_lens)
                            p_arr[seq_i, cur_prompt_len - real_p :] = chunk[cur_prompt_len - real_p : cur_prompt_len]
                        t_row = chunk[cur_prompt_len:]
                    else:
                        t_row = chunk

                    batch_targets.append(t_row)

                    # Loss weight construction:
                    domain_w = float(self.domain_loss_weights.get(chosen_domain, 1.0))
                    seq_weights = np.full(len(t_row), domain_w, dtype=np.float32)

                    if self.reasoning_weight > 1.0:
                        if chosen_domain in ("math", "code", "edu_academic"):
                            seq_weights *= float(self.reasoning_weight)

                    batch_weights.append(seq_weights)

                if not self.running or len(batch_targets) < cur_batch_size:
                    break

                # Convert to arrays without allocating per-row Python prompt lists
                if cur_prompt_len <= 1:
                    p_arr = np.full((cur_batch_size, 1), self.bos_token_id, dtype=np.int32)
                t_arr = np.stack(batch_targets, axis=0).astype(np.int32, copy=False)
                w_arr = np.stack(batch_weights, axis=0).astype(np.float32, copy=False)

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
            self._stop_all_domain_producers()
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
                exp_prompt = int(getattr(self, "prompt_len", 1))
                exp_block = self.block_size
                exp_batch = self.batch_size
            if (
                batch["target"].shape[1] == exp_block
                and batch["target"].shape[0] == exp_batch
                and batch["prompt"].shape[1] == exp_prompt
            ):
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
        """Stops background packer and per-domain producer threads cleanly without deadlocking."""
        self.running = False
        self._stop_all_domain_producers()
        self._drain_queue_nowait(self.batch_queue)

    def update_block_size(
        self,
        new_block_size: int,
        new_batch_size: Optional[int] = None,
        new_prompt_len: Optional[int] = None,
    ):
        """Dynamically updates block size, prompt length, and batch size for curriculum transitions."""
        with self._config_lock:
            self.block_size = int(new_block_size)
            if new_prompt_len is not None:
                self.prompt_len = max(1, int(new_prompt_len))
            if new_batch_size is not None:
                self.batch_size = int(new_batch_size)
            self._stream_gen += 1
        # Drain any buffered old-sized blocks/batches so trainer immediately receives new-sized batches
        with self._domain_lock:
            dom_qs = list(self._domain_queues.values())
        for dq in dom_qs:
            self._drain_queue_nowait(dq)
        self._drain_queue_nowait(self.batch_queue)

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
            "deepsft": "DeepSFT",
            "retrieval": "Retr",
        }
        for k in self.shares.keys():
            pct = snap.get(k, {}).get("actual_pct", 0.0)
            lbl = label_map.get(k, k)
            parts.append(f"{lbl}: {pct:4.1f}%")
        return f"{' | '.join(parts)} ({total_m:5.1f}M tok)"
