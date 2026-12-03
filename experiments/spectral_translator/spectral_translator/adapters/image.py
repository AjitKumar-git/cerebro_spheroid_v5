"""
Patch2DAdapter: Mode B separable 2D orthonormal DCT (X = C_H x C_W^T) + FSQ.
Normalizes the 2D patch in the spatial domain before separable 2D DCT-II so a
large DC offset never pollutes AC quantization scales, then orders 2D frequency
coefficients by radial/diagonal frequency (u + v, u).
"""

from __future__ import annotations

from functools import lru_cache
import numpy as np

from .base import BaseAdapter, SCHEMA_VERSION
from ..packet import SpectralPacket
from ..quantization import BandSpec, FSQConfig, dequantize_fsq, quantize_fsq
from ..transforms import PaddingMetadata, forward_dct2d, frame_1d, inverse_dct2d, unframe_1d


@lru_cache(maxsize=128)
def _diagonal_order_indices(h: int, w: int) -> np.ndarray:
    """Returns immutable cached flat indices ordering (h, w) 2D DCT grid by (u + v, u)."""
    u = np.repeat(np.arange(h, dtype=np.int64), w)
    v = np.tile(np.arange(w, dtype=np.int64), h)
    order = np.lexsort((u, u + v))
    order.setflags(write=False)
    return order


class Patch2DAdapter(BaseAdapter):
    modality = "patch_2d"

    def encode(self, data: np.ndarray) -> SpectralPacket:
        arr = np.asarray(data)
        if arr.ndim != 2:
            raise ValueError(f"Patch2DAdapter expects 2D array (H, W), got shape {arr.shape}")
        h, w = arr.shape
        arr_f64 = arr.astype(np.float64)
        spatial_mean = float(np.mean(arr_f64))
        centered = arr_f64 - spatial_mean
        spatial_scale = float(np.std(centered))
        if spatial_scale < 1e-12:
            spatial_scale = 1.0
        norm_spatial = centered / spatial_scale

        spec2d = forward_dct2d(norm_spatial)
        order = _diagonal_order_indices(h, w)
        ordered = spec2d.reshape(-1)[order]

        frames, pad_meta = frame_1d(ordered, frame_dim=self.frame_dim, pad_value=0.0)
        codes, _ = quantize_fsq(frames, self.bands, self.fsq_config)
        n_frames = codes.shape[0]

        return SpectralPacket(
            version=SCHEMA_VERSION,
            modality=self.modality,
            original_shape=(h, w),
            original_dtype=str(arr.dtype),
            original_length=int(arr.size),
            byte_order=arr.dtype.byteorder if arr.dtype.byteorder in ("<", ">") else SpectralPacket.system_byte_order(),
            transform="dct2d_separable_ortho",
            transform_shape=codes.shape,
            frequency_bands=self.bands.as_dict(),
            codes=codes,
            quantization_levels=self.fsq_config.levels,
            quantization_scales=self.fsq_config.scales,
            normalization_mean=np.full((n_frames, 1), spatial_mean, dtype=np.float64),
            normalization_scale=np.full((n_frames, 1), spatial_scale, dtype=np.float64),
            padding=pad_meta.to_dict(),
            encoding_mode="bounded_loss_spectral",
            checksum=None,
        )

    def decode(self, packet: SpectralPacket, strict: bool = True) -> np.ndarray:
        if packet.encoding_mode != "bounded_loss_spectral":
            raise ValueError(f"Expected bounded_loss_spectral mode, got {packet.encoding_mode!r}")
        if len(packet.original_shape) != 2:
            raise ValueError(f"Expected 2D original_shape, got {packet.original_shape}")
        h, w = packet.original_shape

        bands = BandSpec.from_dict(packet.frequency_bands)
        fsq_cfg = FSQConfig.from_dict(packet.quantization_levels, packet.quantization_scales)
        frames_hat = dequantize_fsq(packet.codes, bands, fsq_cfg)
        pad_meta = PaddingMetadata.from_dict(packet.padding)
        ordered_hat = unframe_1d(frames_hat, pad_meta)

        order = _diagonal_order_indices(h, w)
        spec2d_flat = np.empty(h * w, dtype=np.float64)
        spec2d_flat[order] = ordered_hat
        norm_spatial_hat = inverse_dct2d(spec2d_flat.reshape(h, w))

        spatial_mean = float(packet.normalization_mean[0, 0])
        spatial_scale = float(packet.normalization_scale[0, 0])
        spatial_hat = norm_spatial_hat * spatial_scale + spatial_mean
        return spatial_hat.astype(np.dtype(packet.original_dtype))
