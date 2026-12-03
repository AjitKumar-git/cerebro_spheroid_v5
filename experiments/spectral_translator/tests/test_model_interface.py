"""Tests for Approach B 640-dim model interface (zero BPE dependencies)."""

import numpy as np
import torch
import torch.nn as nn

from spectral_translator import (
    Signal1DAdapter,
    SpectralModelDecoder,
    SpectralModelEncoder,
    TextUTF8Adapter,
)


def test_model_interface_surface_dim_640() -> None:
    encoder = SpectralModelEncoder(spectral_dim=640, surface_dim=640)
    decoder = SpectralModelDecoder(surface_dim=640, spectral_dim=640)
    model_in_between = nn.Sequential(
        nn.Linear(640, 640),
        nn.GELU(),
        nn.Linear(640, 640),
    )

    # Continuous modality
    sig_adapter = Signal1DAdapter(frame_dim=640)
    sig_pkt = sig_adapter.encode(np.sin(np.linspace(0, 6.28, 1000, dtype=np.float32)))
    h_sig = encoder(sig_pkt)
    assert h_sig.shape == (1, sig_pkt.num_frames, 640)
    out_sig_pkt = decoder.to_packet(model_in_between(h_sig), template_packet=sig_pkt)
    assert out_sig_pkt.codes.shape == sig_pkt.codes.shape

    # Symbolic modality
    txt_adapter = TextUTF8Adapter(frame_dim=640)
    txt_pkt = txt_adapter.encode("Spectral model interface test without BPE.")
    h_txt = encoder(txt_pkt)
    assert h_txt.shape == (1, txt_pkt.num_frames, 640)
    out_txt_pkt = decoder.to_packet(model_in_between(h_txt), template_packet=txt_pkt)
    assert out_txt_pkt.codes.shape == txt_pkt.codes.shape

    # Milestone 2 parameter budget (< 2M, target < 1M) & SpectralDescriptor check
    total_params = sum(p.numel() for p in encoder.parameters()) + sum(p.numel() for p in decoder.parameters())
    assert total_params < 1_000_000
    desc = sig_pkt.coefficient_descriptor(0)
    assert desc.frequency_band == 0 and desc.coefficient_domain == "dct_fsq"
    assert txt_pkt.transform_family_id == 2
