"""
Cross-Modal Statistical Consistency Experiment (Section 11)
===========================================================

Encodes text, signals, images, and structured JSON into the shared 640-coeff
coordinate system and compares their per-band code distributions, saturation,
and utilization.
"""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from spectral_translator import (
    Patch2DAdapter,
    Signal1DAdapter,
    StructuredJSONAdapter,
    TextUTF8Adapter,
)
from spectral_translator.quantization import default_structural_bands


def main() -> None:
    rng = np.random.default_rng(7)
    bands = default_structural_bands(640)

    samples = [
        ("text_utf8", TextUTF8Adapter(), "The quick brown fox jumps over the lazy dog. " * 20),
        ("structured_json", StructuredJSONAdapter(), {"records": [{"id": i, "v": i * 0.5} for i in range(40)]}),
        ("signal_1d", Signal1DAdapter(), np.sin(np.linspace(0, 6 * np.pi, 1280, dtype=np.float32))),
        ("patch_2d", Patch2DAdapter(), np.outer(np.sin(np.linspace(0, 3.14, 32)), np.cos(np.linspace(0, 3.14, 32))).astype(np.float32)),
    ]

    print(f"{'Modality':16s} | {'Mode':21s} | {'DC std':8s} | {'Low std':8s} | {'Mid std':8s} | {'High std':8s}")
    print("-" * 82)
    for name, adapter, data in samples:
        pkt = adapter.encode(data)
        stds = {
            b: float(np.std(pkt.codes[:, sl].astype(np.float64)))
            for b, sl in bands.slices().items()
        }
        print(
            f"{name:16s} | {pkt.encoding_mode:21s} | "
            f"{stds['dc']:8.2f} | {stds['low']:8.2f} | {stds['mid']:8.2f} | {stds['high']:8.2f}"
        )


if __name__ == "__main__":
    main()
