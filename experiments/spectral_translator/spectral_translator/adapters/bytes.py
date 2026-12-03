"""BytesAdapter: Mode A exact byte sequence <-> reversible integer spectral codes."""

from __future__ import annotations

from .base import BaseAdapter
from ..packet import SpectralPacket


class BytesAdapter(BaseAdapter):
    modality = "bytes"

    def encode(self, data: bytes) -> SpectralPacket:
        raw = bytes(data)
        return self._encode_symbolic_bytes(
            raw=raw,
            modality=self.modality,
            original_shape=(len(raw),),
            original_dtype="uint8",
        )

    def decode(self, packet: SpectralPacket, strict: bool = True) -> bytes:
        return self._decode_symbolic_bytes(packet, strict=strict)
