"""Unit tests for Milestone 5 CrossModalSpectralTranslator and PhysicalSpectralDecoder."""

import numpy as np
import torch

from spectral_translator.model_interface import (
    CrossModalSpectralTranslator,
    PhysicalSpectralDecoder,
)
from spectral_translator.transforms import forward_dct, inverse_dct


def test_differentiable_idct_matches_scipy() -> None:
    dec = PhysicalSpectralDecoder(surface_dim=640, spectral_dim=640)
    rng = np.random.default_rng(12)
    x = rng.normal(size=(2, 1, 640)).astype(np.float64)
    spec = forward_dct(x, axis=-1)
    scipy_recon = inverse_dct(spec, axis=-1)

    torch_spec = torch.from_numpy(spec).to(torch.float32)
    torch_recon = (torch_spec @ dec.dct_basis).detach().numpy()
    assert np.allclose(scipy_recon, torch_recon, atol=1e-5, rtol=1e-5)


def test_cross_attention_translator_and_gradient_flow() -> None:
    torch.manual_seed(0)
    translator = CrossModalSpectralTranslator(surface_dim=640, num_heads=8, num_layers=2)
    decoder = PhysicalSpectralDecoder(surface_dim=640, spectral_dim=640)

    h_src = torch.randn(4, 4, 640, requires_grad=True)  # e.g., 4 frames from BytesAdapter
    z_tgt = translator(h_src, tgt_frames=1)
    assert z_tgt.shape == (4, 1, 640)

    mean = torch.zeros(4, 1, 1)
    scale = torch.ones(4, 1, 1)
    spec_hat, phys_hat = decoder(z_tgt, norm_mean=mean, norm_scale=scale)
    assert spec_hat.shape == (4, 1, 640)
    assert phys_hat.shape == (4, 1, 640)

    loss = phys_hat.pow(2).mean()
    loss.backward()
    assert h_src.grad is not None and torch.isfinite(h_src.grad).all()
