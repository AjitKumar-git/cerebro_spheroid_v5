"""Tests for Mode A exact BytesAdapter round-trip."""

import pytest

from spectral_translator import BytesAdapter


def test_bytes_exact_roundtrip_multi_frame() -> None:
    adapter = BytesAdapter(frame_dim=640)
    raw = bytes(range(256)) * 5 + b"\x00\xff\x7f"
    packet = adapter.encode(raw)
    assert packet.encoding_mode == "lossless_symbolic"
    assert packet.num_frames == 3  # 1283 bytes -> 3 frames of 640
    assert adapter.decode(packet) == raw


def test_bytes_checksum_tamper_detection() -> None:
    adapter = BytesAdapter(frame_dim=640)
    packet = adapter.encode(b"exact payload")
    packet.codes[0, 0] += 1
    with pytest.raises(ValueError, match="Checksum mismatch"):
        adapter.decode(packet)
