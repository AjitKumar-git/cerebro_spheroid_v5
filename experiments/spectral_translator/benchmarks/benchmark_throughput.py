"""Throughput benchmark for Physical <-> Discrete Spectral translation."""

from __future__ import annotations

from pathlib import Path
import sys
import time
import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from spectral_translator import (
    BytesAdapter,
    Patch2DAdapter,
    Signal1DAdapter,
    StructuredJSONAdapter,
    TextUTF8Adapter,
)


def main() -> None:
    cases = [
        ("bytes", BytesAdapter(), b"A" * 4096),
        ("text_utf8", TextUTF8Adapter(), "Universal spectral representation. " * 120),
        ("structured_json", StructuredJSONAdapter(), {"items": list(range(200)), "ok": True}),
        ("signal_1d", Signal1DAdapter(), np.sin(np.linspace(0, 20, 4096, dtype=np.float32))),
        ("patch_2d", Patch2DAdapter(), np.random.default_rng(0).normal(size=(64, 64)).astype(np.float32)),
    ]

    for name, adapter, payload in cases:
        t0 = time.perf_counter()
        iters = 50
        for _ in range(iters):
            pkt = adapter.encode(payload)
            _ = adapter.decode(pkt)
        elapsed = time.perf_counter() - t0
        print(f"{name:16s} | {iters / elapsed:8.1f} roundtrips/s | {pkt.num_frames:3d} frames")


if __name__ == "__main__":
    main()
