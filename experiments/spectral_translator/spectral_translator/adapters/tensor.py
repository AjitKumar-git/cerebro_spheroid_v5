"""TensorAdapter: Supports Mode A (exact raw bytes) or Mode B (bounded-loss spectral)."""

from __future__ import annotations

import numpy as np

from .base import BaseAdapter
from ..packet import EncodingMode, SpectralPacket


class TensorAdapter(BaseAdapter):
    modality = "tensor"

    def __init__(
        self,
        encoding_mode: EncodingMode = "bounded_loss_spectral",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.default_mode: EncodingMode = encoding_mode

    def encode(self, data: np.ndarray, encoding_mode: EncodingMode | None = None) -> SpectralPacket:
        arr = np.asarray(data)
        mode = encoding_mode or self.default_mode
        bo = arr.dtype.byteorder if arr.dtype.byteorder in ("<", ">") else SpectralPacket.system_byte_order()

        if mode == "lossless_symbolic":
            # Canonical little-endian byte representation for exact recovery
            raw = arr.astype(arr.dtype.newbyteorder("<"), copy=False).tobytes(order="C")
            return self._encode_symbolic_bytes(
                raw=raw,
                modality=self.modality,
                original_shape=arr.shape,
                original_dtype=str(arr.dtype),
                byte_order="<",
            )

        return self._encode_continuous_1d(
            vec=arr,
            modality=self.modality,
            original_shape=arr.shape,
            original_dtype=str(arr.dtype),
            byte_order=bo,
        )

    def decode(self, packet: SpectralPacket, strict: bool = True) -> np.ndarray:
        if packet.encoding_mode == "lossless_symbolic":
            raw = self._decode_symbolic_bytes(packet, strict=strict)
            dt = np.dtype(packet.original_dtype).newbyteorder(packet.byte_order)
            return np.frombuffer(raw, dtype=dt).reshape(packet.original_shape).copy()

        vec = self._decode_continuous_1d(packet)
        return vec.reshape(packet.original_shape).astype(np.dtype(packet.original_dtype))
