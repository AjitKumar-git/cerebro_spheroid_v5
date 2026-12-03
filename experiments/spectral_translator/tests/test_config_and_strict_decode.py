"""Tests for YAML config loader, early frame validation, and strict vs permissive decode."""

import numpy as np
import pytest

from spectral_translator import (
    BytesAdapter,
    StructuredJSONAdapter,
    TextUTF8Adapter,
    load_spectral_config,
)


def test_yaml_config_loader() -> None:
    cfg = load_spectral_config()
    assert cfg.frame_dim == 640
    assert cfg.bands.frame_dim == 640
    assert cfg.fsq.levels["dc"] == 255
    assert "text_utf8" in cfg.modalities


def test_early_frame_validation() -> None:
    with pytest.raises(ValueError, match="positive"):
        BytesAdapter(frame_dim=0)
    with pytest.raises(ValueError, match="nonnegative"):
        BytesAdapter(frame_dim=640, lifting_levels=-1)
    with pytest.raises(ValueError, match="divisible"):
        BytesAdapter(frame_dim=642, lifting_levels=3)


def test_strict_vs_permissive_decode() -> None:
    txt_adapter = TextUTF8Adapter(frame_dim=640)
    # Encode invalid UTF-8 bytes via BytesAdapter, then try decoding as text_utf8
    bad_utf8_pkt = BytesAdapter(frame_dim=640).encode(b"\xff\xfe\xfd")
    bad_utf8_pkt.modality = "text_utf8"
    bad_utf8_pkt.checksum = None

    with pytest.raises(UnicodeDecodeError):
        txt_adapter.decode(bad_utf8_pkt, strict=True)

    diag_txt = txt_adapter.decode(bad_utf8_pkt, strict=False)
    assert isinstance(diag_txt, dict)
    assert diag_txt["ok"] is False
    assert "replacement_text" in diag_txt

    json_adapter = StructuredJSONAdapter(frame_dim=640)
    bad_json_pkt = BytesAdapter(frame_dim=640).encode(b"{invalid json")
    bad_json_pkt.modality = "structured_json"
    bad_json_pkt.checksum = None

    with pytest.raises(Exception):
        json_adapter.decode(bad_json_pkt, strict=True)

    diag_json = json_adapter.decode(bad_json_pkt, strict=False)
    assert isinstance(diag_json, dict)
    assert diag_json["ok"] is False
