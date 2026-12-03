"""
Milestone 4 Benchmark: Anti-Collapse Representation Learning
==========================================================

Implements M4-A through M4-G:
  M4-A: Latent covariance effective rank, dead dims, variance, pairwise distance
  M4-B: InfoNCE contrastive alignment (paired positives vs distinct sample negatives)
  M4-C: VICReg variance & covariance preservation
  M4-D: Joint alignment + cross-modal reconstruction (Signal + Bytes decoders)
  M4-E: Held-out sample reconstruction vs Mean-Signal Baseline
  M4-F: Unseen physical encoding (float64 big-endian bytes) & modality-hint ablation
  M4-G: Cross-modal retrieval Top-1 & linear probe R^2 on physical parameters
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
    Signal1DAdapter,
    SpectralModelDecoder,
    SpectralModelEncoder,
    StructuredJSONAdapter,
)
from spectral_translator.model_interface.objectives import (
    info_nce_loss,
    vicreg_covariance_loss,
    vicreg_variance_loss,
)
from spectral_translator.validation import (
    compute_collapse_diagnostics,
    cross_modal_retrieval_top1,
    linear_probe_r2,
)


def make_dataset(n_samples: int, seed: int):
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 4.0 * np.pi, 640, dtype=np.float32)
    sig_ad = Signal1DAdapter()
    byt_ad = BytesAdapter()
    jsn_ad = StructuredJSONAdapter()

    items = []
    for _ in range(n_samples):
        f1 = float(rng.uniform(0.5, 3.0))
        f2 = float(rng.uniform(3.5, 8.0))
        amp = float(rng.uniform(0.5, 1.5))
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        w = np.round(amp * (np.sin(f1 * t + phase) + 0.3 * np.cos(f2 * t)), 3).astype(np.float32)
        # Unseen encoding for M4-F: big-endian float64 bytes
        w_f64_be = w.astype(">f8").tobytes()
        items.append({
            "wave": w,
            "params": np.array([f1, f2, amp], dtype=np.float32),
            "signal_1d": sig_ad.encode(w),
            "bytes": byt_ad.encode(w.tobytes()),
            "json": jsn_ad.encode(w.tolist()),
            "bytes_f64_be": byt_ad.encode(w_f64_be),
        })
    return items


def run_ablation(
    name: str,
    train_data,
    test_data,
    w_align: float,
    w_contrastive: float,
    w_var: float,
    w_cov: float,
    w_recon: float,
    epochs: int = 35,
) -> None:
    torch.manual_seed(42)
    encoder = SpectralModelEncoder(spectral_dim=640, surface_dim=640)
    dec_sig = SpectralModelDecoder(surface_dim=640, spectral_dim=640)
    model_mid = nn.Sequential(
        nn.Linear(640, 256),
        nn.GELU(),
        nn.Linear(256, 640),
    )

    opt = torch.optim.Adam(
        list(encoder.parameters()) + list(dec_sig.parameters()) + list(model_mid.parameters()),
        lr=1e-3,
    )

    for _ in range(epochs):
        opt.zero_grad()
        zs_list, zb_list, zj_list, target_sig_list = [], [], [], []
        for item in train_data:
            zs_list.append(model_mid(encoder(item["signal_1d"])).mean(dim=1))
            zb_list.append(model_mid(encoder(item["bytes"])).mean(dim=1))
            zj_list.append(model_mid(encoder(item["json"])).mean(dim=1))
            target_sig_list.append(torch.from_numpy(item["signal_1d"].codes).squeeze(0).float())

        zs = torch.cat(zs_list, dim=0)  # [N, 640]
        zb = torch.cat(zb_list, dim=0)
        zj = torch.cat(zj_list, dim=0)
        targets = torch.stack(target_sig_list, dim=0)  # [N, 640]

        loss = torch.tensor(0.0)
        if w_align > 0:
            centroid = (zs + zb + zj) / 3.0
            loss = loss + w_align * (F.mse_loss(zs, centroid) + F.mse_loss(zb, centroid) + F.mse_loss(zj, centroid))
        if w_contrastive > 0:
            loss = loss + w_contrastive * (info_nce_loss(zs, zb) + info_nce_loss(zs, zj) + info_nce_loss(zb, zj)) / 3.0
        if w_var > 0:
            loss = loss + w_var * (vicreg_variance_loss(zs) + vicreg_variance_loss(zb) + vicreg_variance_loss(zj)) / 3.0
        if w_cov > 0:
            loss = loss + w_cov * (vicreg_covariance_loss(zs) + vicreg_covariance_loss(zb) + vicreg_covariance_loss(zj)) / 3.0
        if w_recon > 0:
            # Normalize MSE by FSQ code scale (255^2) so recon_loss is O(1) like InfoNCE/VICReg
            scale_sq = 255.0 ** 2
            loss = loss + w_recon * (
                F.mse_loss(dec_sig(zs), targets)
                + F.mse_loss(dec_sig(zb), targets)
                + F.mse_loss(dec_sig(zj), targets)
            ) / (3.0 * scale_sq)

        loss.backward()
        opt.step()

    # Evaluate on held-out test_data
    sig_ad = Signal1DAdapter()
    with torch.no_grad():
        tzs, tzb, tzj, tzu, tparams = [], [], [], [], []
        rmse_s2s, rmse_b2s, rmse_j2s = [], [], []
        for item in test_data:
            hs = model_mid(encoder(item["signal_1d"])).mean(dim=1)
            hb = model_mid(encoder(item["bytes"])).mean(dim=1)
            hj = model_mid(encoder(item["json"])).mean(dim=1)
            hu = model_mid(encoder(item["bytes_f64_be"])).mean(dim=1)
            tzs.append(hs); tzb.append(hb); tzj.append(hj); tzu.append(hu)
            tparams.append(torch.from_numpy(item["params"]))

            rs = sig_ad.decode(dec_sig.to_packet(hs.unsqueeze(1), item["signal_1d"]))
            rb = sig_ad.decode(dec_sig.to_packet(hb.unsqueeze(1), item["signal_1d"]))
            rj = sig_ad.decode(dec_sig.to_packet(hj.unsqueeze(1), item["signal_1d"]))
            rmse_s2s.append(float(np.sqrt(np.mean((item["wave"] - rs) ** 2))))
            rmse_b2s.append(float(np.sqrt(np.mean((item["wave"] - rb) ** 2))))
            rmse_j2s.append(float(np.sqrt(np.mean((item["wave"] - rj) ** 2))))

        Z_s = torch.cat(tzs, dim=0)
        Z_b = torch.cat(tzb, dim=0)
        Z_j = torch.cat(tzj, dim=0)
        Z_u = torch.cat(tzu, dim=0)
        P = torch.stack(tparams, dim=0)

        diag_s = compute_collapse_diagnostics(Z_s)
        top1_sb = cross_modal_retrieval_top1(Z_s, Z_b)
        top1_js = cross_modal_retrieval_top1(Z_j, Z_s)
        top1_us = cross_modal_retrieval_top1(Z_u, Z_s)
        r2_s = linear_probe_r2(Z_s, P)
        r2_b = linear_probe_r2(Z_b, P)

    print(
        f"[{name:24s}] r_eff={diag_s['effective_rank']:5.1f} | dead={diag_s['dead_dim_frac']*100:4.1f}% | "
        f"pdist={diag_s['mean_pairwise_dist']:5.2f} | R2(s/b)={r2_s:+.2f}/{r2_b:+.2f} | "
        f"Top1(s->b/j->s/unseen)={top1_sb:.2f}/{top1_js:.2f}/{top1_us:.2f} | "
        f"RMSE(s2s/b2s/j2s)={np.mean(rmse_s2s):.3f}/{np.mean(rmse_b2s):.3f}/{np.mean(rmse_j2s):.3f}"
    )


def main() -> None:
    train_data = make_dataset(n_samples=32, seed=101)
    test_data = make_dataset(n_samples=16, seed=202)

    # Mean-signal baseline
    mean_wave = np.mean([x["wave"] for x in train_data], axis=0)
    mean_baseline_rmse = float(np.mean([np.sqrt(np.mean((x["wave"] - mean_wave) ** 2)) for x in test_data]))
    test_std = float(np.mean([np.std(x["wave"]) for x in test_data]))
    print(f"=== BASELINE: Mean-Signal RMSE = {mean_baseline_rmse:.4f} | Test Signal Std = {test_std:.4f} ===\n")

    run_ablation("1. M3 Collapsed",       train_data, test_data, w_align=1.0, w_contrastive=0.0, w_var=0.0, w_cov=0.0, w_recon=0.01)
    run_ablation("2. Contrastive Only",   train_data, test_data, w_align=0.0, w_contrastive=1.0, w_var=0.0, w_cov=0.0, w_recon=0.0)
    run_ablation("3. Contrastive+VICReg", train_data, test_data, w_align=0.0, w_contrastive=1.0, w_var=2.0, w_cov=0.1, w_recon=0.0)
    run_ablation("4. Joint AntiCollapse", train_data, test_data, w_align=0.0, w_contrastive=1.0, w_var=2.0, w_cov=0.1, w_recon=1.0, epochs=60)


if __name__ == "__main__":
    main()
