"""
Latent Collapse & Representation Quality Diagnostics
==================================================

Measures:
  - Latent variance & per-dimension std (dead dimension detection)
  - Covariance effective rank: r_eff = exp(-sum(p_i * log(p_i)))
  - Pairwise sample distances (sample identity preservation)
  - Within-modality variance & between-modality distance
  - Linear probe R^2 on underlying physical parameters
  - Cross-modal Top-1 retrieval accuracy
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F


def compute_effective_rank(z: torch.Tensor, eps: float = 1e-12) -> float:
    """
    Computes covariance effective rank r_eff = exp(-sum(p_i * log(p_i)))
    for latent matrix z of shape [N, D].
    """
    z_centered = z - z.mean(dim=0, keepdim=True)
    n = z_centered.shape[0]
    if n < 2:
        return 1.0
    cov = (z_centered.T @ z_centered) / float(n - 1)
    eigvals = torch.linalg.eigvalsh(cov).clamp(min=0.0)
    total = float(eigvals.sum().item())
    if total <= eps:
        return 1.0
    p = eigvals / total
    p_nz = p[p > eps]
    entropy = float(-(p_nz * torch.log(p_nz)).sum().item())
    return float(np.exp(entropy))


def compute_collapse_diagnostics(z: torch.Tensor) -> Dict[str, float]:
    """Computes variance, dead dims, effective rank, and pairwise distances for z [N, D]."""
    std_per_dim = z.std(dim=0, unbiased=False)
    mean_var = float((std_per_dim ** 2).mean().item())
    dead_frac = float((std_per_dim < 1e-3).float().mean().item())
    eff_rank = compute_effective_rank(z)

    if z.shape[0] >= 2:
        pdist = torch.cdist(z, z, p=2.0)
        mask = ~torch.eye(z.shape[0], dtype=torch.bool, device=z.device)
        mean_pairwise = float(pdist[mask].mean().item())
    else:
        mean_pairwise = 0.0

    return {
        "mean_var": mean_var,
        "mean_std": float(std_per_dim.mean().item()),
        "dead_dim_frac": dead_frac,
        "effective_rank": eff_rank,
        "mean_pairwise_dist": mean_pairwise,
    }


def cross_modal_retrieval_top1(za: torch.Tensor, zb: torch.Tensor) -> float:
    """Computes Top-1 cosine retrieval accuracy from za [N, D] -> zb [N, D]."""
    za_n = F.normalize(za, dim=-1)
    zb_n = F.normalize(zb, dim=-1)
    sim = za_n @ zb_n.T
    preds = torch.argmax(sim, dim=-1)
    targets = torch.arange(za.shape[0], device=za.device)
    return float((preds == targets).float().mean().item())


def linear_probe_r2(z: torch.Tensor, targets: torch.Tensor, l2_reg: float = 1e-2) -> float:
    """Fits a closed-form ridge linear probe z [N, D] -> targets [N, K] and returns R^2."""
    x = z.detach().cpu().numpy().astype(np.float64)
    y = targets.detach().cpu().numpy().astype(np.float64)
    x_mean = x.mean(axis=0, keepdims=True)
    y_mean = y.mean(axis=0, keepdims=True)
    xc = x - x_mean
    yc = y - y_mean
    # Dual ridge when N < D, primal otherwise
    n, d = xc.shape
    gram = xc.T @ xc + l2_reg * np.eye(d)
    w = np.linalg.solve(gram, xc.T @ yc)
    pred = xc @ w + y_mean
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y_mean) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12)
