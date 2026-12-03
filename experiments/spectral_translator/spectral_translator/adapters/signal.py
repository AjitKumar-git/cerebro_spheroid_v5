"""Signal1DAdapter: Mode B bounded-loss 1D floating-point signal <-> DCT-II + FSQ."""

from __future__ import annotations

import numpy as np

from .base import BaseAdapter
from ..packet import SpectralPacket


class Signal1DAdapter(BaseAdapter):
    modality = "signal_1d"

    def encode(self, data: np.ndarray) -> SpectralPacket:
        arr = np.asarray(data)
        if arr.ndim != 1:
            raise ValueError(f"Signal1DAdapter expects 1D array, got shape {arr.shape}")
        return self._encode_continuous_1d(
            vec=arr,
            modality=self.modality,
            original_shape=arr.shape,
            original_dtype=str(arr.dtype),
            byte_order=arr.dtype.byteorder if arr.dtype.byteorder in ("<", ">") else SpectralPacket.system_byte_order(),
        )

    def decode(self, packet: SpectralPacket, strict: bool = True) -> np.ndarray:
        vec = self._decode_continuous_1d(packet)
        return vec.astype(np.dtype(packet.original_dtype))
