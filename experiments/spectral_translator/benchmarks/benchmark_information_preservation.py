"""
Milestone 1 Benchmark: Information Preservation Under Spectral Translation
=========================================================================

Evaluates:
  Test 1 - Exact symbolic recovery (UTF-8, binary, nested JSON, integer tensors)
  Test 2 - Continuous reconstruction (sinusoid, impulse, noise, composite, 2D patch)
           with RMSE, max abs error, PSNR, and Compression Ratio (CR = orig_bits / encoded_bits)
  Test 3 - Distribution analysis (per-band code utilization, saturation, entropy)
  Test 4 - Model compatibility (640-dim projection, parameter count, throughput, inference)
  Same-Signal Multi-Form Experiment - encodes the exact same signal as float32 Tensor,
           raw IEEE-754 Bytes, and Structured JSON array to compare spectral structure.
"""

from __future__ import annotations

from pathlib import Path
import sys
import time
import numpy as np
import torch
import torch.nn as nn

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
    load_spectral_config,
)
from spectral_translator.quantization import default_structural_bands, quantize_fsq, dequantize_fsq
from spectral_translator.transforms import forward_dct, frame_1d
from spectral_translator.quantization import normalize_frames
from spectral_translator.validation import measure_roundtrip


def _encoded_bits(pkt) -> int:
    """Computes effective encoded bits of discrete codes + float64 norm metadata."""
    if pkt.encoding_mode == "lossless_symbolic":
        # 9 bits/coeff covers [-255, 255] integer lifting range
        code_bits = int(pkt.codes.size) * 9
    else:
        bands = default_structural_bands(pkt.frame_dim)
        code_bits = 0
        for name, sl in bands.slices().items():
            width = sl.stop - sl.start
            levels = pkt.quantization_levels[name]
            bpc = float(np.log2(2 * levels + 1))
            code_bits += int(pkt.num_frames * width * bpc)
    meta_bits = (pkt.normalization_mean.size + pkt.normalization_scale.size) * 64
    return int(code_bits + meta_bits)


def _shannon_entropy(codes: np.ndarray) -> float:
    _, counts = np.unique(codes, return_counts=True)
    probs = counts / np.sum(counts)
    return float(-np.sum(probs * np.log2(probs)))


def main() -> None:
    cfg = load_spectral_config()
    rng = np.random.default_rng(2026)

    print("=== TEST 1: EXACT SYMBOLIC RECOVERY (Target: 100%) ===")
    sym_cases = [
        ("text_utf8", TextUTF8Adapter(), "Spectral DSR: α_k ∈ ℝ^640; 日本語/हिन्दी " * 25, len("Spectral DSR: α_k ∈ ℝ^640; 日本語/हिन्दी ".encode("utf-8")) * 25 * 8),
        ("bytes", BytesAdapter(), bytes(range(256)) * 4, 1024 * 8),
        ("structured_json", StructuredJSONAdapter(), {"nested": {"id": 42, "vals": list(range(50))}, "ok": True}, None),
        ("int_tensor", TensorAdapter(encoding_mode="lossless_symbolic"), rng.integers(-1000, 1000, size=(2, 320), dtype=np.int32), 640 * 32),
    ]
    for name, adapter, data, orig_bits in sym_cases:
        pkt = adapter.encode(data)
        recon = adapter.decode(pkt, strict=True)
        ok = bool(np.array_equal(recon, data)) if isinstance(data, np.ndarray) else (recon == data)
        if orig_bits is None:
            orig_bits = pkt.original_length * 8
        cr = orig_bits / max(_encoded_bits(pkt), 1)
        print(f"  {name:16s} | exact={ok} | frames={pkt.num_frames:2d} | CR={cr:.3f}x")

    print("\n=== TEST 2: CONTINUOUS RECONSTRUCTION & BITRATE ===")
    t = np.linspace(0.0, 10.0 * np.pi, 1280, dtype=np.float32)
    impulse = np.zeros(1280, dtype=np.float32)
    impulse[320] = 10.0
    impulse[960] = -5.0
    composite = (np.sin(t) + 0.5 * np.sin(5.0 * t) + 0.2 * np.cos(17.0 * t)).astype(np.float32)
    noise = rng.normal(0.0, 1.0, size=1280).astype(np.float32)
    x = np.linspace(-1.0, 1.0, 32, dtype=np.float32)
    xx, yy = np.meshgrid(x, x)
    patch = (np.exp(-(xx ** 2 + yy ** 2)) + 0.1 * np.sin(6.0 * xx) * np.cos(6.0 * yy)).astype(np.float32)

    cont_cases = [
        ("sinusoid", Signal1DAdapter(), np.sin(t).astype(np.float32)),
        ("impulse", Signal1DAdapter(), impulse),
        ("composite_freq", Signal1DAdapter(), composite),
        ("gaussian_noise", Signal1DAdapter(), noise),
        ("patch_2d", Patch2DAdapter(), patch),
    ]
    for name, adapter, arr in cont_cases:
        pkt = adapter.encode(arr)
        m = measure_roundtrip(adapter, arr)
        orig_bits = arr.size * arr.itemsize * 8
        cr = orig_bits / max(_encoded_bits(pkt), 1)
        print(
            f"  {name:16s} | RMSE={m['rmse']:.5f} | MaxErr={m['max_error']:.5f} | "
            f"PSNR={m['psnr_db']:6.2f} dB | CR={cr:.2f}x"
        )

    print("\n=== TEST 3: DISTRIBUTION & CODE UTILIZATION ANALYSIS ===")
    bands = cfg.bands
    band_utils = {b: [] for b in ("dc", "low", "mid", "high")}
    labels = []
    for name, adapter, arr in cont_cases:
        pkt = adapter.encode(arr)
        # Reconstruct continuous quantized spectrum directly from pkt.codes for utilization/entropy stats
        _, stats = quantize_fsq(dequantize_fsq(pkt.codes, bands, cfg.fsq), bands, cfg.fsq)
        ent = _shannon_entropy(pkt.codes)
        labels.append(name)
        for b in ("dc", "low", "mid", "high"):
            band_utils[b].append(stats.band_code_utilization[b] * 100.0)
        print(
            f"  {name:16s} | sat={stats.saturation_rate*100:5.2f}% | H={ent:5.2f} bits | "
            + " ".join(f"{b}={stats.band_code_utilization[b]*100:5.1f}%" for b in ("dc", "low", "mid", "high"))
        )

    # Save utilization plot if matplotlib is available
    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
        x_idx = np.arange(len(labels))
        width = 0.18
        for i, b in enumerate(("dc", "low", "mid", "high")):
            ax.bar(x_idx + (i - 1.5) * width, band_utils[b], width, label=b.upper())
        ax.set_xticks(x_idx)
        ax.set_xticklabels(labels, rotation=15)
        ax.set_ylabel("Code Utilization (%)")
        ax.set_title("FSQ Code Utilization by Structural Band")
        ax.legend()
        fig.tight_layout()
        plot_path = Path(__file__).resolve().parent / "spectral_utilization.png"
        fig.savefig(plot_path)
        plt.close(fig)
        print(f"  Saved plot -> {plot_path}")
    except ImportError:
        print("  (matplotlib not installed; skipped plot)")

    print("\n=== TEST 4: 640-DIM MODEL INTERFACE COMPATIBILITY ===")
    encoder = SpectralModelEncoder(spectral_dim=640, surface_dim=640)
    decoder = SpectralModelDecoder(surface_dim=640, spectral_dim=640)
    n_params = sum(p.numel() for p in encoder.parameters()) + sum(p.numel() for p in decoder.parameters())
    dummy_model = nn.Sequential(nn.Linear(640, 640), nn.GELU(), nn.Linear(640, 640))
    pkt_in = Signal1DAdapter().encode(composite)
    t0 = time.perf_counter()
    for _ in range(20):
        h = encoder(pkt_in)
        pkt_out = decoder.to_packet(dummy_model(h), template_packet=pkt_in)
    dt = time.perf_counter() - t0
    print(f"  Bridge params={n_params:,} | shape={tuple(h.shape)} | {20/dt:.1f} fwd-bwd/s | out_codes={pkt_out.codes.shape}")

    print("\n=== SAME-SIGNAL MULTI-FORM EXPERIMENT ===")
    sig = np.round(np.sin(np.linspace(0.0, 2.0 * np.pi, 320, dtype=np.float32)), 4)
    p_sig = Signal1DAdapter().encode(sig)
    p_bytes = BytesAdapter().encode(sig.tobytes())
    p_json = StructuredJSONAdapter().encode(sig.tolist())
    for label, p, dec in [
        ("Signal1D (Mode B)", p_sig, Signal1DAdapter().decode(p_sig)),
        ("Bytes    (Mode A)", p_bytes, np.frombuffer(BytesAdapter().decode(p_bytes), dtype=np.float32)),
        ("JSON     (Mode A)", p_json, np.array(StructuredJSONAdapter().decode(p_json), dtype=np.float32)),
    ]:
        rmse = float(np.sqrt(np.mean((sig - dec) ** 2)))
        print(
            f"  {label} | frames={p.num_frames} | rmse={rmse:.6f} | "
            f"code_mean={float(np.mean(p.codes)):7.2f} | code_std={float(np.std(p.codes)):6.2f}"
        )


if __name__ == "__main__":
    main()
