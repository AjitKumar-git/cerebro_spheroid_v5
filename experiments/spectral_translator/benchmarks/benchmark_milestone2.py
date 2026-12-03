"""
Milestone 2 Benchmark: Representation Unification
=================================================

Runs Experiments A, B, and C:
  A. Shared scalar embedding parameter audit (< 1M params) & transform-family descriptor
  B. Representation equivalence on a single underlying signal across 4 physical forms
  C. Strict effective compression accounting (R_effective on actual serialized NPZ & JSON)
"""

from __future__ import annotations

from pathlib import Path
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from spectral_translator import (
    BytesAdapter,
    Patch2DAdapter,
    Signal1DAdapter,
    SpectralModelDecoder,
    SpectralModelEncoder,
    StructuredJSONAdapter,
    TensorAdapter,
    TextUTF8Adapter,
)
from spectral_translator.validation import measure_effective_compression


def main() -> None:
    print("=== EXPERIMENT A: BRIDGE PARAMETER AUDIT & SHARED EMBEDDING ===")
    encoder = SpectralModelEncoder(spectral_dim=640, surface_dim=640)
    decoder = SpectralModelDecoder(surface_dim=640, spectral_dim=640)
    enc_params = sum(p.numel() for p in encoder.parameters())
    dec_params = sum(p.numel() for p in decoder.parameters())
    print(f"  Encoder params : {enc_params:,}")
    print(f"  Decoder params : {dec_params:,}")
    print(f"  Total bridge   : {enc_params + dec_params:,} (down from 13,572,768)")

    sig = np.round(np.sin(np.linspace(0.0, 4.0 * np.pi, 640, dtype=np.float32)), 5)
    p_sig = Signal1DAdapter().encode(sig)
    t0 = time.perf_counter()
    for _ in range(50):
        h = encoder(p_sig)
        _ = decoder.to_packet(h, p_sig)
    dt = time.perf_counter() - t0
    print(f"  Bridge speed   : {50 / dt:.1f} fwd-bwd/s | H shape={tuple(h.shape)}")

    print("\n=== EXPERIMENT B: REPRESENTATION EQUIVALENCE (SAME 640-SAMPLE SIGNAL) ===")
    forms = [
        ("signal_1d", Signal1DAdapter().encode(sig), Signal1DAdapter(), sig),
        ("tensor_spec", TensorAdapter(encoding_mode="bounded_loss_spectral").encode(sig), TensorAdapter(encoding_mode="bounded_loss_spectral"), sig),
        ("bytes", BytesAdapter().encode(sig.tobytes()), BytesAdapter(), sig.tobytes()),
        ("structured_json", StructuredJSONAdapter().encode(sig.tolist()), StructuredJSONAdapter(), sig.tolist()),
    ]
    latents = {}
    with torch.no_grad():
        for name, pkt, adapter, orig in forms:
            recon = adapter.decode(pkt)
            if name in ("signal_1d", "tensor_spec"):
                rmse = float(np.sqrt(np.mean((sig - recon) ** 2)))
            elif name == "bytes":
                rmse = float(np.sqrt(np.mean((sig - np.frombuffer(recon, dtype=np.float32)) ** 2)))
            else:
                rmse = float(np.sqrt(np.mean((sig - np.array(recon, dtype=np.float32)) ** 2)))

            h_lat = encoder(pkt).mean(dim=1)  # [1, 640] pooled surface state
            latents[name] = h_lat
            desc0 = pkt.coefficient_descriptor(0)
            print(
                f"  {name:16s} | domain={desc0.coefficient_domain:15s} | frames={pkt.num_frames:2d} | "
                f"phys_rmse={rmse:.6f} | ||H||={float(h_lat.norm()):.2f}"
            )

    cos_sig_ten = float(F.cosine_similarity(latents["signal_1d"], latents["tensor_spec"]).item())
    cos_sig_byt = float(F.cosine_similarity(latents["signal_1d"], latents["bytes"]).item())
    cos_byt_jsn = float(F.cosine_similarity(latents["bytes"], latents["structured_json"]).item())
    print(f"  Untrained cosine(signal_1d, tensor_spec) = {cos_sig_ten:.4f}")
    print(f"  Untrained cosine(signal_1d, bytes)       = {cos_sig_byt:.4f}")
    print(f"  Untrained cosine(bytes, structured_json) = {cos_byt_jsn:.4f}")

    print("\n=== EXPERIMENT C: STRICT SERIALIZED COMPRESSION ACCOUNTING ===")
    rng = np.random.default_rng(99)
    comp_cases = [
        ("text_utf8 (4KB)", TextUTF8Adapter().encode("Universal spectral representation! " * 120), len(("Universal spectral representation! " * 120).encode("utf-8")) * 8),
        ("bytes (4KB)", BytesAdapter().encode(bytes(range(256)) * 16), 4096 * 8),
        ("signal_1d (1280)", Signal1DAdapter().encode(np.sin(np.linspace(0, 10, 1280, dtype=np.float32))), 1280 * 32),
        ("patch_2d (64x64)", Patch2DAdapter().encode(rng.normal(size=(64, 64)).astype(np.float32)), 64 * 64 * 32),
    ]
    for label, pkt, orig_bits in comp_cases:
        c = measure_effective_compression(pkt, orig_bits)
        print(
            f"  {label:18s} | orig={c['original_bits']:6d}b | npz={c['npz_bits']:6d}b (R={c['r_effective_npz']:.2f}x) | "
            f"json={c['json_bits']:7d}b (R={c['r_effective_json']:.2f}x) | H={c['code_entropy_bits_per_coeff']:.2f} bpc"
        )


if __name__ == "__main__":
    main()
