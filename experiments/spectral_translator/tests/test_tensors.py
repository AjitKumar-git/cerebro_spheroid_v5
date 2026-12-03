"""Tests for TensorAdapter (Mode A & Mode B) and JSON/NPZ packet serialization."""

from pathlib import Path
import numpy as np

from spectral_translator import (
    TensorAdapter,
    load_packet_npz,
    packet_from_json,
    packet_to_json,
    save_packet_npz,
)
from spectral_translator.validation import measure_roundtrip


def test_tensor_lossless_and_bounded_loss(tmp_path: Path) -> None:
    arr = np.linspace(-2.0, 2.0, 2 * 4 * 100, dtype=np.float32).reshape(2, 4, 100)

    # Mode A: lossless symbolic
    adapter_exact = TensorAdapter(encoding_mode="lossless_symbolic", frame_dim=640)
    pkt_exact = adapter_exact.encode(arr)
    assert np.array_equal(adapter_exact.decode(pkt_exact), arr)

    # Mode B: bounded-loss spectral
    adapter_spec = TensorAdapter(encoding_mode="bounded_loss_spectral", frame_dim=640)
    metrics = measure_roundtrip(adapter_spec, arr)
    assert metrics["rmse"] < 0.05

    # Serialization round-trip (JSON & NPZ)
    pkt_from_json = packet_from_json(packet_to_json(pkt_exact))
    assert np.array_equal(adapter_exact.decode(pkt_from_json), arr)

    npz_path = tmp_path / "tensor_pkt.npz"
    save_packet_npz(pkt_exact, npz_path)
    pkt_from_npz = load_packet_npz(npz_path)
    assert np.array_equal(adapter_exact.decode(pkt_from_npz), arr)
