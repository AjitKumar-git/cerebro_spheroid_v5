"""
Milestone 5 Benchmark: Sequence-Preserving Cross-Attention Translation (10K Signals)
==================================================================================

Evaluates M5-A through M5-G:
  - 10,000 synthetic signals: 8,000 train, 1,000 in-dist test, 1,000 held-out freq test
  - Sequence-preserving 2-layer CrossModalSpectralTranslator (no mean pooling)
  - PhysicalSpectralDecoder predicting in original signal units via differentiable IDCT-II
  - Objective ablation: (1) Phys + Spec vs (2) Phys + Spec + Contrastive + Variance
  - Reports physical RMSE vs Mean-Signal Baseline, effective rank, and Top-1 retrieval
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

from spectral_translator.model_interface import (
    CrossModalSpectralTranslator,
    PhysicalSpectralDecoder,
    SharedScalarSpectralProjection,
)
from spectral_translator.model_interface.objectives import info_nce_loss, vicreg_variance_loss
from spectral_translator.quantization import BandSpec, FSQConfig, default_structural_bands, normalize_frames, quantize_fsq
from spectral_translator.transforms import forward_dct, forward_integer_lifting, frame_1d
from spectral_translator.validation import compute_collapse_diagnostics, cross_modal_retrieval_top1


def generate_split(n: int, f1_range: tuple[float, float], f2_range: tuple[float, float], seed: int):
    """Generates `n` 640-sample waveforms + pre-encoded Signal1D & Bytes spectral codes."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, 640, dtype=np.float32)[None, :]  # [1, 640]
    f1 = rng.uniform(*f1_range, size=(n, 1)).astype(np.float32)
    f2 = rng.uniform(*f2_range, size=(n, 1)).astype(np.float32)
    a1 = rng.uniform(0.5, 1.5, size=(n, 1)).astype(np.float32)
    a2 = rng.uniform(0.1, 0.6, size=(n, 1)).astype(np.float32)
    p1 = rng.uniform(0.0, 2.0 * np.pi, size=(n, 1)).astype(np.float32)
    p2 = rng.uniform(0.0, 2.0 * np.pi, size=(n, 1)).astype(np.float32)
    noise = rng.normal(0.0, 0.02, size=(n, 640)).astype(np.float32)

    waves = a1 * np.sin(2.0 * np.pi * f1 * t + p1) + a2 * np.sin(2.0 * np.pi * f2 * t + p2) + noise

    # Batched Signal1D (Mode B: normalize -> DCT-II -> FSQ)
    normed, mean, scale = normalize_frames(waves)
    spec_gt = forward_dct(normed, axis=-1)
    bands = default_structural_bands(640)
    fsq_cfg = FSQConfig.default()
    sig_codes, _ = quantize_fsq(spec_gt, bands, fsq_cfg)  # [N, 640]

    # Batched Bytes (Mode A: float32 raw bytes [N, 2560] -> [N, 4, 640] -> integer lifting)
    raw_u8 = np.frombuffer(waves.astype(np.float32).tobytes(), dtype=np.uint8).reshape(n, 4, 640)
    byte_codes = forward_integer_lifting(raw_u8.astype(np.int32), levels=3)  # [N, 4, 640]

    return {
        "waves": torch.from_numpy(waves).to(torch.float32),                 # [N, 640]
        "spec_gt": torch.from_numpy(spec_gt).to(torch.float32),             # [N, 640]
        "mean": torch.from_numpy(mean).to(torch.float32).unsqueeze(-1),     # [N, 1, 1]
        "scale": torch.from_numpy(scale).to(torch.float32).unsqueeze(-1),   # [N, 1, 1]
        "sig_codes": torch.from_numpy(sig_codes).to(torch.long).unsqueeze(1),  # [N, 1, 640]
        "byte_codes": torch.from_numpy(byte_codes).to(torch.long),          # [N, 4, 640]
    }


def train_and_eval(
    label: str,
    train_d,
    test_id,
    test_ood,
    w_contrast: float,
    w_var: float,
    epochs: int = 8,
    batch_size: int = 128,
) -> None:
    torch.manual_seed(42)
    encoder = SharedScalarSpectralProjection(spectral_dim=640, surface_dim=640)
    translator = CrossModalSpectralTranslator(surface_dim=640, num_heads=8, num_layers=2)
    decoder = PhysicalSpectralDecoder(surface_dim=640, spectral_dim=640)

    params = list(encoder.parameters()) + list(translator.parameters()) + list(decoder.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)

    n_train = train_d["waves"].shape[0]
    t0 = time.perf_counter()
    for _ in range(epochs):
        perm = torch.randperm(n_train)
        for i in range(0, n_train, batch_size):
            idx = perm[i : i + batch_size]
            b_codes = train_d["byte_codes"][idx]   # [B, 4, 640]
            s_codes = train_d["sig_codes"][idx]    # [B, 1, 640]
            waves = train_d["waves"][idx].unsqueeze(1)      # [B, 1, 640]
            spec_gt = train_d["spec_gt"][idx].unsqueeze(1)  # [B, 1, 640]
            mean = train_d["mean"][idx]
            scale = train_d["scale"][idx]

            opt.zero_grad()
            h_bytes = encoder(b_codes, transform_id=2)        # [B, 4, 640]
            z_b2s = translator(h_bytes, tgt_frames=1)         # [B, 1, 640]
            spec_hat, phys_hat = decoder(z_b2s, norm_mean=mean, norm_scale=scale)

            l_phys = F.mse_loss(phys_hat, waves)
            l_spec = torch.sum((spec_hat - spec_gt) ** 2) / (torch.sum(spec_gt ** 2) + 1e-8)
            loss = l_phys + 0.5 * l_spec

            if w_contrast > 0 or w_var > 0:
                h_sig = encoder(s_codes, transform_id=0)      # [B, 1, 640]
                zb_flat = z_b2s.squeeze(1)
                zs_flat = h_sig.squeeze(1)
                if w_contrast > 0:
                    loss = loss + w_contrast * info_nce_loss(zb_flat, zs_flat)
                if w_var > 0:
                    loss = loss + w_var * 0.5 * (vicreg_variance_loss(zb_flat) + vicreg_variance_loss(zs_flat))

            loss.backward()
            opt.step()
    train_sec = time.perf_counter() - t0

    def eval_split(d):
        with torch.no_grad():
            h_b = encoder(d["byte_codes"], transform_id=2)
            z_b = translator(h_b, tgt_frames=1)
            _, phys_hat = decoder(z_b, norm_mean=d["mean"], norm_scale=d["scale"])
            rmse = float(torch.sqrt(F.mse_loss(phys_hat.squeeze(1), d["waves"])).item())

            z_sub = z_b[:128].squeeze(1)
            h_s = encoder(d["sig_codes"][:128], transform_id=0).squeeze(1)
            diag = compute_collapse_diagnostics(z_sub)
            top1 = cross_modal_retrieval_top1(z_sub, h_s)
        return rmse, diag["effective_rank"], diag["dead_dim_frac"], top1

    rmse_id, r_eff, dead, top1_id = eval_split(test_id)
    rmse_ood, _, _, top1_ood = eval_split(test_ood)
    print(
        f"[{label:22s}] time={train_sec:4.1f}s | ID_RMSE={rmse_id:.4f} | OOD_RMSE={rmse_ood:.4f} | "
        f"r_eff={r_eff:5.1f} | dead={dead*100:4.1f}% | Top1(ID/OOD)={top1_id:.2f}/{top1_ood:.2f}"
    )


def main() -> None:
    print("Generating 10,000 synthetic waveforms (8K train, 1K in-dist, 1K held-out freq)...")
    t0 = time.perf_counter()
    train_d = generate_split(8000, (0.5, 3.0), (3.5, 8.0), seed=1)
    test_id = generate_split(1000, (0.5, 3.0), (3.5, 8.0), seed=2)
    test_ood = generate_split(1000, (3.0, 4.5), (8.0, 11.0), seed=3)
    print(f"Dataset ready in {time.perf_counter() - t0:.2f}s\n")

    mean_wave = train_d["waves"].mean(dim=0, keepdim=True)
    mean_rmse_id = float(torch.sqrt(F.mse_loss(mean_wave.expand_as(test_id["waves"]), test_id["waves"])).item())
    mean_rmse_ood = float(torch.sqrt(F.mse_loss(mean_wave.expand_as(test_ood["waves"]), test_ood["waves"])).item())
    print(f"=== MEAN-SIGNAL BASELINE: ID_RMSE = {mean_rmse_id:.4f} | OOD_RMSE = {mean_rmse_ood:.4f} ===\n")

    train_and_eval("1. Phys + Spec",       train_d, test_id, test_ood, w_contrast=0.0, w_var=0.0)
    train_and_eval("2. Joint AntiCollapse", train_d, test_id, test_ood, w_contrast=0.1, w_var=0.2)


if __name__ == "__main__":
    main()
