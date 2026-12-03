"""Unit tests for collapse diagnostics, VICReg/InfoNCE losses, and int32 boundary encoding."""

import torch

from spectral_translator.model_interface.objectives import (
    info_nce_loss,
    vicreg_covariance_loss,
    vicreg_variance_loss,
)
from spectral_translator.model_interface.surface_projection import SharedScalarSpectralProjection
from spectral_translator.transforms.integer_lifting import INT32_MAX, INT32_MIN
from spectral_translator.validation import (
    compute_collapse_diagnostics,
    compute_effective_rank,
    cross_modal_retrieval_top1,
)


def test_collapse_diagnostics_and_effective_rank() -> None:
    # Constant matrix -> collapsed rank ~ 1.0, dead_dim_frac = 1.0
    collapsed = torch.ones(16, 64) * 3.14
    d_col = compute_collapse_diagnostics(collapsed)
    assert d_col["effective_rank"] <= 1.05
    assert d_col["dead_dim_frac"] == 1.0

    # Isotropic random matrix -> high effective rank, 0 dead dims
    torch.manual_seed(0)
    iso = torch.randn(128, 64)
    d_iso = compute_collapse_diagnostics(iso)
    assert d_iso["effective_rank"] > 30.0
    assert d_iso["dead_dim_frac"] == 0.0


def test_vicreg_and_infonce_losses() -> None:
    torch.manual_seed(1)
    collapsed = torch.ones(16, 32)
    assert vicreg_variance_loss(collapsed, gamma=1.0).item() > 0.9

    spread = torch.randn(64, 32) * 2.0
    assert vicreg_variance_loss(spread, gamma=1.0).item() < 0.05
    assert vicreg_covariance_loss(spread).item() >= 0.0

    za = torch.randn(16, 32)
    zb_aligned = za + 0.05 * torch.randn(16, 32)
    zb_random = torch.randn(16, 32)
    assert info_nce_loss(za, zb_aligned).item() < info_nce_loss(za, zb_random).item()
    assert cross_modal_retrieval_top1(za, zb_aligned) > 0.8


def test_scalar_encoding_at_int32_boundaries() -> None:
    proj = SharedScalarSpectralProjection(spectral_dim=640, surface_dim=640)
    vals = [INT32_MIN, -10000, -1, 0, 1, 10000, INT32_MAX]
    embeddings = []
    for v in vals:
        codes = torch.full((1, 1, 640), v, dtype=torch.long)
        e = proj.encode_scalar(codes)[0, 0, 0]
        assert torch.isfinite(e).all()
        embeddings.append(e)

    # Every boundary value must map to a distinct embedding
    for i in range(len(embeddings)):
        for j in range(i + 1, len(embeddings)):
            assert not torch.allclose(embeddings[i], embeddings[j])
