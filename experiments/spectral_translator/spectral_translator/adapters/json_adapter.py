"""StructuredJSONAdapter: Mode A exact canonical JSON <-> reversible integer spectral codes."""

from __future__ import annotations

import json
from typing import Any

from .base import BaseAdapter
from ..packet import SpectralPacket


class StructuredJSONAdapter(BaseAdapter):
    modality = "structured_json"

    def encode(self, data: Any) -> SpectralPacket:
        canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        raw = canonical.encode("utf-8")
        return self._encode_symbolic_bytes(
            raw=raw,
            modality=self.modality,
            original_shape=(len(raw),),
            original_dtype="utf-8-json",
        )

    def decode(self, packet: SpectralPacket, strict: bool = True) -> Any:
        """
        Decodes canonical JSON.
        - strict=True: Rejects checksum mismatches, invalid UTF-8, and invalid JSON.
        - strict=False: Returns structured diagnostic dict if UTF-8 or JSON parsing fails.
        """
        raw = self._decode_symbolic_bytes(packet, strict=strict)
        if strict:
            return json.loads(raw.decode("utf-8", errors="strict"))
        try:
            return json.loads(raw.decode("utf-8", errors="strict"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return {
                "ok": False,
                "error": str(exc),
                "replacement_text": raw.decode("utf-8", errors="replace"),
                "raw_bytes": raw,
            }
