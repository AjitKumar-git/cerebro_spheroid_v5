"""TextUTF8Adapter: Mode A exact UTF-8 text <-> reversible integer spectral codes (no BPE)."""

from __future__ import annotations

from typing import Any, Dict, Union

from .base import BaseAdapter
from ..packet import SpectralPacket


class TextUTF8Adapter(BaseAdapter):
    modality = "text_utf8"

    def encode(self, data: str) -> SpectralPacket:
        if not isinstance(data, str):
            raise TypeError(f"TextUTF8Adapter expects str, got {type(data).__name__}")
        raw = data.encode("utf-8")
        return self._encode_symbolic_bytes(
            raw=raw,
            modality=self.modality,
            original_shape=(len(raw),),
            original_dtype="utf-8",
        )

    def decode(self, packet: SpectralPacket, strict: bool = True) -> Union[str, Dict[str, Any]]:
        """
        Decodes UTF-8 text.
        - strict=True: Rejects checksum mismatches and invalid UTF-8 sequences.
        - strict=False: Returns replacement-decoded text or diagnostic dict if UTF-8 fails.
        """
        raw = self._decode_symbolic_bytes(packet, strict=strict)
        if strict:
            return raw.decode("utf-8", errors="strict")
        try:
            return raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            return {
                "ok": False,
                "error": str(exc),
                "replacement_text": raw.decode("utf-8", errors="replace"),
                "raw_bytes": raw,
            }
