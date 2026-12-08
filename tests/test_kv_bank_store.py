#!/usr/bin/env python3
"""
Regression test suite for CerebroSpheroid V5 Persistent Master KV Bank Store,
Composable RoPE Stacking, Internet Manifest Sync, and PyTorch/Harness Wiring.

Runs cleanly in both pure-Python stdlib environments and full ML environments.
"""

from __future__ import annotations

import ast
import functools
import http.server
import math
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.kv_bank_store import (
    MasterKVBankStore,
    _validate_safe_remote_url,
    compose_kv_banks,
    decode_safetensors_bytes,
    encode_safetensors_bytes,
)


def _make_kv(B: int, H: int, L: int, D: int, seed_offset: float = 0.0):
    """Generates deterministic 4D [B, H, L, D] KV lists without requiring NumPy."""
    k = [
        [
            [
                [math.sin(seed_offset + 0.17 * b + 0.31 * h + 0.53 * l + 0.11 * d) for d in range(D)]
                for l in range(L)
            ]
            for h in range(H)
        ]
        for b in range(B)
    ]
    v = [
        [
            [
                [math.cos(seed_offset + 0.23 * b + 0.19 * h + 0.41 * l + 0.07 * d) for d in range(D)]
                for l in range(L)
            ]
            for h in range(H)
        ]
        for b in range(B)
    ]
    return k, v


def _flatten_floats(x):
    if hasattr(x, "ravel"):
        return [float(v) for v in x.ravel().tolist()]
    if isinstance(x, (list, tuple)):
        out = []
        for item in x:
            out.extend(_flatten_floats(item))
        return out
    return [float(x)]


def _shape_of(x):
    if hasattr(x, "shape"):
        return tuple(int(d) for d in x.shape)
    dims = []
    cur = x
    while isinstance(cur, (list, tuple)):
        dims.append(len(cur))
        cur = cur[0] if cur else []
    return tuple(dims)


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


class TestMasterKVBankStore(unittest.TestCase):

    def test_bf16_and_int8_safetensors_roundtrip_and_wire_savings(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with MasterKVBankStore(tmpdir) as store:
                k, v = _make_kv(1, 4, 32, 16, seed_offset=1.5)
                mask = [[True] * 32]

                rec_bf16 = store.put_bank(
                    "skill/python-bf16",
                    k,
                    v,
                    mask,
                    kind="skill",
                    domain="coding",
                    raw_text="Use pytest and type annotations.",
                    checkpoint_id="ckpt_v5_001",
                    wire_dtype="bf16",
                    pre_rotated=False,
                )
                rec_int8 = store.put_bank(
                    "skill/python-int8",
                    k,
                    v,
                    mask,
                    kind="skill",
                    domain="coding",
                    raw_text="Use pytest and type annotations.",
                    checkpoint_id="ckpt_v5_001",
                    wire_dtype="int8",
                    pre_rotated=False,
                )

                # int8 wire quantization should be significantly smaller than bf16
                self.assertLess(rec_int8.byte_size, rec_bf16.byte_size)

                loaded_bf16 = store.load_bank("skill/python-bf16")
                loaded_int8 = store.load_bank("skill/python-int8")

                orig_k = _flatten_floats(k)
                bf16_k = _flatten_floats(loaded_bf16.k_mem)
                int8_k = _flatten_floats(loaded_int8.k_mem)

                self.assertEqual(len(orig_k), len(bf16_k))
                max_bf16_err = max(abs(a - b) for a, b in zip(orig_k, bf16_k))
                max_int8_err = max(abs(a - b) for a, b in zip(orig_k, int8_k))
                self.assertLess(max_bf16_err, 0.01)
                self.assertLess(max_int8_err, 0.02)

    def test_safetensors_rejects_corrupted_offsets(self):
        good = encode_safetensors_bytes({"a": ("F32", (2,), b"\x00" * 8)}, metadata={"k": "v"})
        tensors, meta = decode_safetensors_bytes(good)
        self.assertEqual(meta["k"], "v")
        self.assertEqual(tensors["a"][1], (2,))

        with self.assertRaises(ValueError):
            decode_safetensors_bytes(b"short")
        with self.assertRaises(ValueError):
            decode_safetensors_bytes(good[:-4])  # truncated payload

    def test_composable_bank_stacking_strips_padding_and_blocks_prerotated_concat(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with MasterKVBankStore(tmpdir) as store:
                # 3 composable banks with trailing padding that must be stripped before concat
                k1, v1 = _make_kv(1, 2, 4, 8, seed_offset=0.1)
                m1 = [[True, True, False, False]]  # 2 real tokens
                k2, v2 = _make_kv(1, 2, 5, 8, seed_offset=1.1)
                m2 = [[True, True, True, False, False]]  # 3 real tokens
                k3, v3 = _make_kv(1, 2, 4, 8, seed_offset=2.1)
                m3 = [[True, True, True, True]]  # 4 real tokens

                store.put_bank("system/default", k1, v1, m1, kind="system_prompt", domain="core", checkpoint_id="c1", pre_rotated=False)
                store.put_bank("skill/sql", k2, v2, m2, kind="skill", domain="data", checkpoint_id="c1", pre_rotated=False)
                store.put_bank("kb/finance", k3, v3, m3, kind="domain_kb", domain="finance", checkpoint_id="c1", pre_rotated=False)
                store.put_bank("standalone/prerot", k1, v1, m1, kind="system_prompt", domain="core", checkpoint_id="c1", pre_rotated=True)

                # Stacking 3 composable banks -> 2 + 3 + 4 = 9 real tokens, bucketed once to 16
                (k_stack, v_stack), m_stack, pre_rot = store.compose_banks(
                    ["system/default", "skill/sql", "kb/finance"],
                    backend="numpy",
                    memory_buckets=(16, 32),
                )
                self.assertFalse(pre_rot)
                self.assertEqual(_shape_of(k_stack), (1, 2, 16, 8))
                self.assertEqual(_shape_of(v_stack), (1, 2, 16, 8))
                flat_m = [bool(x) for x in _flatten_floats(m_stack)]
                self.assertEqual(flat_m[:9], [True] * 9)
                self.assertEqual(flat_m[9:], [False] * 7)

                # Single pre-rotated bank preserves pre_rotated=True
                _, _, single_pre_rot = store.compose_banks(["standalone/prerot"], backend="numpy")
                self.assertTrue(single_pre_rot)

                # Stacking a pre-rotated bank with another bank must raise ValueError
                with self.assertRaises(ValueError):
                    store.compose_banks(["standalone/prerot", "skill/sql"], backend="numpy")

    def test_vector_search_stale_checkpoint_detection_and_tamper_check(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with MasterKVBankStore(tmpdir) as store:
                k, v = _make_kv(1, 2, 3, 4)
                m = [[True, True, True]]
                store.put_bank(
                    "skill/rust",
                    k,
                    v,
                    m,
                    kind="skill",
                    domain="systems",
                    raw_text="Rust borrow checker workflow",
                    checkpoint_id="ckpt_old",
                    query_vec=[1.0, 0.0, 0.0, 0.0],
                )
                store.put_bank(
                    "skill/sql",
                    k,
                    v,
                    m,
                    kind="skill",
                    domain="data",
                    raw_text="Parameterized SQL queries",
                    checkpoint_id="ckpt_new",
                    query_vec=[0.0, 1.0, 0.0, 0.0],
                )

                hits = store.search_banks([0.98, 0.1, 0.0, 0.0], top_k=2, kinds=["skill"])
                self.assertEqual(hits[0].bank_id, "skill/rust")
                self.assertGreater(hits[0].similarity, 0.9)

                stale = store.find_stale_banks("ckpt_new")
                self.assertEqual([b.bank_id for b in stale], ["skill/rust"])
                self.assertEqual(stale[0].raw_text, "Rust borrow checker workflow")

                # Tamper with persisted shard on disk -> verify_hash must fail
                shard_file = Path(tmpdir) / stale[0].shard_relpath
                shard_bytes = bytearray(shard_file.read_bytes())
                shard_bytes[-1] ^= 0xFF
                shard_file.write_bytes(bytes(shard_bytes))
                store._hot_cache.clear()
                with self.assertRaises(ValueError):
                    store.load_bank("skill/rust", verify_hash=True)

                # Delete bank and confirm GC
                self.assertTrue(store.delete_bank("skill/sql"))
                self.assertIsNone(store.get_bank_meta("skill/sql"))

    def test_incremental_manifest_sync_over_http_and_url_safety_guards(self):
        # URL & path safety checks (default strict mode)
        for bad_url in (
            "file:///etc/passwd",
            "http://example.com/manifest.json",
            "https://localhost/manifest.json",
            "https://127.0.0.1/manifest.json",
            "https://169.254.169.254/latest/meta-data/",
            "https://10.0.0.5/manifest.json",
        ):
            with self.assertRaises(ValueError, msg=f"Should reject unsafe URL: {bad_url}"):
                _validate_safe_remote_url(bad_url)

        with tempfile.TemporaryDirectory() as src_dir, tempfile.TemporaryDirectory() as dst_dir:
            with MasterKVBankStore(src_dir) as src_store:
                k1, v1 = _make_kv(1, 2, 4, 8, seed_offset=0.2)
                k2, v2 = _make_kv(1, 2, 6, 8, seed_offset=0.9)
                src_store.put_bank("system/core", k1, v1, [[True] * 4], kind="system_prompt", domain="core", checkpoint_id="c2", query_vec=[1.0, 0.0])
                src_store.put_bank("skill/math", k2, v2, [[True] * 6], kind="skill", domain="math", checkpoint_id="c2", wire_dtype="int8", query_vec=[0.0, 1.0])

                # Reject path traversal in bank_id and shard hash
                with self.assertRaises(ValueError):
                    src_store._safe_shard_path("../../etc/passwd")
                with self.assertRaises(ValueError):
                    src_store._validate_bank_id("bad bank id with spaces; DROP TABLE kv_banks;")

                handler = functools.partial(_QuietHandler, directory=src_dir)
                server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
                port = server.server_address[1]
                base_url = f"http://127.0.0.1:{port}"
                src_store.write_manifest(base_url=base_url)

                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    with MasterKVBankStore(dst_dir) as dst_store:
                        stats1 = dst_store.sync_from_manifest(
                            f"{base_url}/manifest.json",
                            allowed_hosts=["127.0.0.1"],
                            allow_insecure_http=True,
                        )
                        self.assertEqual(stats1, {"downloaded": 2, "up_to_date": 0, "skipped": 0})

                        # Second sync is an incremental no-op
                        stats2 = dst_store.sync_from_manifest(
                            f"{base_url}/manifest.json",
                            allowed_hosts=["127.0.0.1"],
                            allow_insecure_http=True,
                        )
                        self.assertEqual(stats2, {"downloaded": 0, "up_to_date": 2, "skipped": 0})

                        # Synced banks compose and load cleanly
                        (k_s, _), _, pre_rot = dst_store.compose_banks(["system/core", "skill/math"], backend="numpy")
                        self.assertFalse(pre_rot)
                        self.assertEqual(_shape_of(k_s), (1, 2, 10, 8))

                        # Tampered remote shard rejected before commit
                        bad_manifest = src_store.export_manifest(base_url=base_url)
                        bad_manifest["banks"][0]["bank_id"] = "skill/tampered"
                        bad_manifest["banks"][0]["shard_sha256"] = "0" * 64
                        with self.assertRaises(ValueError):
                            dst_store.sync_from_manifest(
                                bad_manifest,
                                allowed_hosts=["127.0.0.1"],
                                allow_insecure_http=True,
                            )
                        self.assertIsNone(dst_store.get_bank_meta("skill/tampered"))
                finally:
                    server.shutdown()
                    server.server_close()

    def test_pytorch_generate_supports_memory_keys_pre_rotated(self):
        pt_src = (REPO_ROOT / "src" / "pytorch" / "spheroid_v5.py").read_text(encoding="utf-8")
        tree = ast.parse(pt_src)
        cls_node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "CerebroSpheroidV5")
        gen_fn = next(n for n in cls_node.body if isinstance(n, ast.FunctionDef) and n.name == "generate")
        fn_src = ast.get_source_segment(pt_src, gen_fn) or ""

        self.assertIn("memory_keys_pre_rotated: bool = False", fn_src)
        self.assertIn("delib_keys_pre_rotated = True", fn_src)
        self.assertIn("keys_pre_rotated=delib_keys_pre_rotated", fn_src)
        self.assertIn("offset=L_mem", fn_src)
        self.assertIn("offset=L_prompt", fn_src)
        self.assertIn("offset=L_prompt + 1 + t", fn_src)

    def test_knowledge_inference_harness_reuses_composed_banks_across_turns(self):
        harness_src = (REPO_ROOT / "src" / "knowledge_inference_harness.py").read_text(encoding="utf-8")
        self.assertIn("bank_store: Optional[MasterKVBankStore] = None", harness_src)
        self.assertIn("def _resolve_composed_banks(", harness_src)
        self.assertIn("memory_keys_pre_rotated=composed_pre_rot", harness_src)
        self.assertIn("used_bank_ids=used_bank_ids", harness_src)

        cli_src = (REPO_ROOT / "scripts" / "kv_bank_cli.py").read_text(encoding="utf-8")
        for cmd in ("export-manifest", "pack-text", "repack", "sync"):
            self.assertIn(cmd, cli_src)


if __name__ == "__main__":
    unittest.main()
