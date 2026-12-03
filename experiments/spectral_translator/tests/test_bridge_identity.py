"""Tests for bridge determinism, sign-aware extreme-int encoding, and identity recovery."""

import torch
import torch.nn as nn

from spectral_translator.model_interface import SpectralModelDecoder, SpectralModelEncoder
from spectral_translator.model_interface.surface_projection import SharedScalarSpectralProjection


def test_sign_aware_extreme_ints_and_sensitivity() -> None:
    proj = SharedScalarSpectralProjection(spectral_dim=640, surface_dim=640)
    proj.eval()

    # Deterministic inference
    rng = torch.Generator().manual_seed(42)
    base = torch.randint(-500, 500, (1, 1, 640), generator=rng)
    h1 = proj(base, transform_id=0)
    h2 = proj(base, transform_id=0)
    assert torch.allclose(h1, h2, atol=1e-6)

    # Extreme integer coefficients (must NOT silently clamp above 512!)
    c_1k = torch.full((1, 1, 640), 1000, dtype=torch.long)
    c_10k = torch.full((1, 1, 640), 10000, dtype=torch.long)
    c_neg10k = torch.full((1, 1, 640), -10000, dtype=torch.long)
    assert not torch.allclose(proj(c_1k), proj(c_10k))
    assert not torch.allclose(proj(c_10k), proj(c_neg10k))

    # Single-coefficient perturbation & permutation sensitivity
    perturbed = base.clone()
    perturbed[0, 0, 17] += 1
    assert not torch.allclose(proj(base), proj(perturbed))

    permuted = base[..., torch.randperm(640, generator=rng)]
    assert not torch.allclose(proj(base), proj(permuted))

    # Transform-family descriptor sensitivity
    assert not torch.allclose(proj(base, transform_id=0), proj(base, transform_id=2))


def test_bridge_identity_reconstruction_without_model() -> None:
    """Verifies encoder -> decoder can learn identity code recovery without a model in between."""
    torch.manual_seed(7)
    enc = SharedScalarSpectralProjection(spectral_dim=640, surface_dim=640)
    dec = SpectralModelDecoder(surface_dim=640, spectral_dim=640)
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=1e-2)

    # Train on random bounded spectral codes in [0, 60]
    train_codes = torch.randint(0, 60, (32, 1, 640))
    for _ in range(250):
        opt.zero_grad()
        h = enc(train_codes, transform_id=0)
        pred = dec(h)
        loss = nn.functional.mse_loss(pred, train_codes.float())
        loss.backward()
        opt.step()

    with torch.no_grad():
        pred_codes = torch.round(dec(enc(train_codes, transform_id=0))).long()
        acc = float((pred_codes == train_codes).float().mean().item())
        assert acc > 0.85
