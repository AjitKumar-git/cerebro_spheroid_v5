"""
Anti-Collapse Representation Learning Objectives
================================================

Implements:
  - InfoNCE contrastive alignment loss (paired positives vs batch negatives)
  - VICReg variance preservation loss: (1/d) * sum(max(0, gamma - std(z_j))^2)
  - VICReg covariance regularization loss: (1/d) * sum_{i != j} C_{ij}^2
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def info_nce_loss(za: torch.Tensor, zb: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """Symmetric InfoNCE contrastive loss between paired batches za [N, D] and zb [N, D]."""
    za_n = F.normalize(za, dim=-1)
    zb_n = F.normalize(zb, dim=-1)
    logits = (za_n @ zb_n.T) / temperature
    labels = torch.arange(za.shape[0], device=za.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def vicreg_variance_loss(z: torch.Tensor, gamma: float = 1.0, eps: float = 1e-4) -> torch.Tensor:
    """Penalizes dimensions whose std across batch falls below `gamma`."""
    std = torch.sqrt(z.var(dim=0, unbiased=False) + eps)
    return torch.mean(F.relu(gamma - std) ** 2)


def vicreg_covariance_loss(z: torch.Tensor) -> torch.Tensor:
    """Penalizes off-diagonal covariance entries to prevent dimensional redundancy."""
    n, d = z.shape
    if n < 2:
        return torch.tensor(0.0, device=z.device, dtype=z.dtype)
    zc = z - z.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / float(n - 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    return (off_diag ** 2).sum() / float(d)
