"""Tests for Mode A exact StructuredJSONAdapter."""

from spectral_translator import StructuredJSONAdapter


def test_structured_json_exact_roundtrip() -> None:
    adapter = StructuredJSONAdapter(frame_dim=640)
    record = {
        "z_key": [1, 2, 3],
        "a_key": {"nested": True, "score": 0.98765, "unicode": "αβγ"},
        "empty": None,
    }
    packet = adapter.encode(record)
    assert packet.encoding_mode == "lossless_symbolic"
    assert adapter.decode(packet) == record
