"""Tests for Mode A exact TextUTF8Adapter round-trip (no BPE)."""

from spectral_translator import TextUTF8Adapter


def test_utf8_exact_roundtrip_multilingual() -> None:
    adapter = TextUTF8Adapter(frame_dim=640)
    text = (
        "Universal DSR without BPE! "
        "Ελληνικά, 日本語, हिन्दी, and symbols: ∑ ∫ α_k ∈ ℝ^640."
    ) * 10
    packet = adapter.encode(text)
    assert packet.encoding_mode == "lossless_symbolic"
    assert packet.num_frames >= 2
    assert adapter.decode(packet) == text
