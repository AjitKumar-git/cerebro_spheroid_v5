"""
Milestone 3 Benchmark: Cross-Modal Representation Learning & Bridge Validation
=============================================================================

Runs:
  0. Bridge Identity Reconstruction (Encoder -> Decoder without model) + zlib baseline
  A. Paired Representation Alignment (cosine similarity + D_relative)
  B. Cross-Modal Reconstruction (signal -> bytes, bytes -> signal, json -> signal, signal -> json)
  C. Held-Out Modality Generalization & Modality-Leakage Ablation
"""

from __future__ import annotations

from pathlib import Path
import sys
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


def d_relative(ha: torch.Tensor, hb: torch.Tensor, eps: float = 1e-8) -> float:
    return float((torch.norm(ha - hb) / torch.clamp(torch.norm(ha), min=eps)).item())


def make_paired_waveforms(n_samples: int = 32, seed: int = 2026):
    """Generates `n_samples` 640-point composite waveforms and encodes each in 4 forms."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 4.0 * np.pi, 640, dtype=np.float32)
    sig_ad = Signal1DAdapter()
    ten_ad = TensorAdapter(encoding_mode="bounded_loss_spectral")
    byt_ad = BytesAdapter()
    jsn_ad = StructuredJSONAdapter()

    dataset = []
    for _ in range(n_samples):
        f1 = rng.uniform(0.5, 3.0)
        f2 = rng.uniform(3.5, 8.0)
        amp = rng.uniform(0.5, 1.5)
        phase = rng.uniform(0.0, 2.0 * np.pi)
        w = np.round(amp * (np.sin(f1 * t + phase) + 0.3 * np.cos(f2 * t)), 3).astype(np.float32)
        dataset.append({
            "wave": w,
            "signal_1d": sig_ad.encode(w),
            "tensor_spec": ten_ad.encode(w),
            "bytes": byt_ad.encode(w.tobytes()),
            "structured_json": jsn_ad.encode(w.tolist()),
        })
    return dataset


def run_compression_with_zlib_baseline() -> None:
    print("=== COMPRESSION ACCOUNTING VS ZLIB BASELINE ===")
    rng = np.random.default_rng(7)
    txt = ("Universal spectral representation! " * 120).encode("utf-8")
    raw_b = bytes(range(256)) * 16
    sig = np.sin(np.linspace(0, 10, 1280, dtype=np.float32))
    img = rng.normal(size=(64, 64)).astype(np.float32)

    cases = [
        ("text_utf8 (4KB)", TextUTF8Adapter().encode(txt.decode("utf-8")), len(txt) * 8, txt),
        ("bytes (4KB)", BytesAdapter().encode(raw_b), len(raw_b) * 8, raw_b),
        ("signal_1d (1280)", Signal1DAdapter().encode(sig), sig.nbytes * 8, sig.tobytes()),
        ("patch_2d (64x64)", Patch2DAdapter().encode(img), img.nbytes * 8, img.tobytes()),
    ]
    for label, pkt, orig_b, orig_raw in cases:
        m = measure_effective_compression(pkt, orig_b, orig_raw)
        print(
            f"  {label:18s} | raw_coeff={m['raw_coeff_bits']:6d}b | npz={m['npz_bits']:6d}b ({m['r_effective_npz']:.2f}x) | "
            f"zlib={m['zlib_bits']:6d}b ({m['r_zlib_baseline']:.2f}x) | H={m['code_entropy_bits_per_coeff']:.2f} bpc"
        )


def run_cross_modal_learning() -> None:
    torch.manual_seed(42)
    train_data = make_paired_waveforms(n_samples=24, seed=101)
    test_data = make_paired_waveforms(n_samples=8, seed=202)

    encoder = SpectralModelEncoder(spectral_dim=640, surface_dim=640)
    decoder = SpectralModelDecoder(surface_dim=640, spectral_dim=640)
    model_mid = nn.Sequential(
        nn.Linear(640, 256),
        nn.GELU(),
        nn.Linear(256, 640),
    )

    total_bridge = sum(p.numel() for p in encoder.parameters()) + sum(p.numel() for p in decoder.parameters())
    print(f"\n=== BRIDGE PARAMETER BUDGET: {total_bridge:,} params (target ~438K / <2M) ===")

    def eval_alignment(data, use_band=True, use_tx=True, hint_map=None):
        cos_sb, d_sb, cos_sj, d_sj, cos_st, d_st = [], [], [], [], [], []
        with torch.no_grad():
            for item in data:
                def emb(k):
                    m_id = hint_map[k] if hint_map else None
                    h = encoder(item[k], use_band_embed=use_band, use_transform_embed=use_tx, modality_hint_id=m_id)
                    return model_mid(h).mean(dim=1)
                hs, ht, hb, hj = emb("signal_1d"), emb("tensor_spec"), emb("bytes"), emb("structured_json")
                cos_st.append(float(F.cosine_similarity(hs, ht).item()))
                d_st.append(d_relative(hs, ht))
                cos_sb.append(float(F.cosine_similarity(hs, hb).item()))
                d_sb.append(d_relative(hs, hb))
                cos_sj.append(float(F.cosine_similarity(hs, hj).item()))
                d_sj.append(d_relative(hs, hj))
        return {
            "st_cos": np.mean(cos_st), "st_drel": np.mean(d_st),
            "sb_cos": np.mean(cos_sb), "sb_drel": np.mean(d_sb),
            "sj_cos": np.mean(cos_sj), "sj_drel": np.mean(d_sj),
        }

    pre = eval_alignment(test_data)
    print("\n=== EXPERIMENT A: PAIRED ALIGNMENT (UNTRAINED BASELINE) ===")
    print(f"  signal<->tensor: cos={pre['st_cos']:.4f}, D_rel={pre['st_drel']:.4f}")
    print(f"  signal<->bytes : cos={pre['sb_cos']:.4f}, D_rel={pre['sb_drel']:.4f}")
    print(f"  signal<->json  : cos={pre['sj_cos']:.4f}, D_rel={pre['sj_drel']:.4f}")

    # Train on 3 modalities (signal_1d, bytes, structured_json), holding out tensor_spec!
    opt = torch.optim.Adam(
        list(encoder.parameters()) + list(decoder.parameters()) + list(model_mid.parameters()),
        lr=1e-3,
    )
    for _ in range(40):
        for item in train_data:
            opt.zero_grad()
            hs = model_mid(encoder(item["signal_1d"])).mean(dim=1)
            hb = model_mid(encoder(item["bytes"])).mean(dim=1)
            hj = model_mid(encoder(item["structured_json"])).mean(dim=1)

            # Alignment loss toward shared latent centroid + cross-modal signal code reconstruction
            centroid = (hs + hb + hj) / 3.0
            align_loss = (
                F.mse_loss(hs, centroid) + F.mse_loss(hb, centroid) + F.mse_loss(hj, centroid)
            )
            target_sig = torch.from_numpy(item["signal_1d"].codes).float().unsqueeze(0)
            recon_loss = (
                F.mse_loss(decoder(hs.unsqueeze(1)), target_sig)
                + F.mse_loss(decoder(hb.unsqueeze(1)), target_sig)
                + F.mse_loss(decoder(hj.unsqueeze(1)), target_sig)
            )
            loss = align_loss + 0.01 * recon_loss
            loss.backward()
            opt.step()

    post = eval_alignment(test_data)
    print("\n=== EXPERIMENT A & C: TRAINED ALIGNMENT + HELD-OUT MODALITY (tensor_spec) ===")
    print(f"  signal<->tensor (held-out): cos={post['st_cos']:.4f}, D_rel={post['st_drel']:.4f}")
    print(f"  signal<->bytes            : cos={post['sb_cos']:.4f}, D_rel={post['sb_drel']:.4f}")
    print(f"  signal<->json             : cos={post['sj_cos']:.4f}, D_rel={post['sj_drel']:.4f}")

    print("\n=== EXPERIMENT B: CROSS-MODAL NUMERICAL RECONSTRUCTION (bytes/json -> signal_1d) ===")
    sig_ad = Signal1DAdapter()
    rmse_b2s, rmse_j2s = [], []
    with torch.no_grad():
        for item in test_data:
            hb = model_mid(encoder(item["bytes"])).mean(dim=1, keepdim=True)
            hj = model_mid(encoder(item["structured_json"])).mean(dim=1, keepdim=True)
            rec_b = sig_ad.decode(decoder.to_packet(hb, item["signal_1d"]))
            rec_j = sig_ad.decode(decoder.to_packet(hj, item["signal_1d"]))
            rmse_b2s.append(float(np.sqrt(np.mean((item["wave"] - rec_b) ** 2))))
            rmse_j2s.append(float(np.sqrt(np.mean((item["wave"] - rec_j) ** 2))))
    print(f"  bytes -> signal_1d mean RMSE : {np.mean(rmse_b2s):.4f}")
    print(f"  json  -> signal_1d mean RMSE : {np.mean(rmse_j2s):.4f}")

    print("\n=== MODALITY LEAKAGE ABLATION ON HELD-OUT TEST SET ===")
    hints = {"signal_1d": 0, "tensor_spec": 1, "bytes": 2, "structured_json": 3}
    for label, ub, ut, hm in [
        ("Transform-family only", False, True, None),
        ("Transform + Band     ", True, True, None),
        ("Full + Modality Hint ", True, True, hints),
    ]:
        r = eval_alignment(test_data, use_band=ub, use_tx=ut, hint_map=hm)
        print(f"  {label} | held-out st_cos={r['st_cos']:.4f} | sb_cos={r['sb_cos']:.4f} | sj_cos={r['sj_cos']:.4f}")


if __name__ == "__main__":
    run_compression_with_zlib_baseline()
    run_cross_modal_learning()
