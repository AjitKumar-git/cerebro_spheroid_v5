"""Reconstruction fidelity & bits-per-element benchmark across all modalities."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from spectral_translator import (
    BytesAdapter,
    Patch2DAdapter,
    Signal1DAdapter,
    StructuredJSONAdapter,
    TensorAdapter,
    TextUTF8Adapter,
)
from spectral_translator.validation import measure_roundtrip


def main() -> None:
    rng = np.random.default_rng(42)
    cases = [
        ("bytes", BytesAdapter(), bytes(range(256)) * 4),
        ("text_utf8", TextUTF8Adapter(), "CerebroSpheroid V5 DSR experiment " * 30),
        ("structured_json", StructuredJSONAdapter(), {"a": list(range(100)), "b": {"x": 1.5}}),
        ("signal_1d", Signal1DAdapter(), np.sin(np.linspace(0, 8 * np.pi, 1280, dtype=np.float32))),
        ("patch_2d", Patch2DAdapter(), rng.normal(size=(32, 32)).astype(np.float32)),
        ("tensor_exact", TensorAdapter(encoding_mode="lossless_symbolic"), rng.normal(size=(4, 160)).astype(np.float32)),
        ("tensor_spectral", TensorAdapter(encoding_mode="bounded_loss_spectral"), rng.normal(size=(4, 160)).astype(np.float32)),
    ]

    for name, adapter, payload in cases:
        res = measure_roundtrip(adapter, payload)
        print(f"{name:16s} -> {res}")


if __name__ == "__main__":
    main()
