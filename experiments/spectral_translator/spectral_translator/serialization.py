"""Deterministic JSON and compressed NPZ serialization for SpectralPacket."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Union

import numpy as np

from .packet import SpectralPacket


def packet_to_dict(packet: SpectralPacket) -> Dict[str, Any]:
    return {
        "version": packet.version,
        "modality": packet.modality,
        "original_shape": list(packet.original_shape),
        "original_dtype": packet.original_dtype,
        "original_length": int(packet.original_length),
        "byte_order": packet.byte_order,
        "transform": packet.transform,
        "transform_shape": list(packet.transform_shape),
        "frequency_bands": {k: [int(v[0]), int(v[1])] for k, v in packet.frequency_bands.items()},
        "codes_dtype": str(packet.codes.dtype),
        "codes": packet.codes.tolist(),
        "quantization_levels": {k: int(v) for k, v in packet.quantization_levels.items()},
        "quantization_scales": {k: float(v) for k, v in packet.quantization_scales.items()},
        "normalization_mean": packet.normalization_mean.tolist(),
        "normalization_scale": packet.normalization_scale.tolist(),
        "padding": packet.padding,
        "encoding_mode": packet.encoding_mode,
        "checksum": packet.checksum,
    }


def packet_from_dict(data: Dict[str, Any]) -> SpectralPacket:
    return SpectralPacket(
        version=str(data["version"]),
        modality=str(data["modality"]),
        original_shape=tuple(int(x) for x in data["original_shape"]),
        original_dtype=str(data["original_dtype"]),
        original_length=int(data["original_length"]),
        byte_order=str(data["byte_order"]),
        transform=str(data["transform"]),
        transform_shape=tuple(int(x) for x in data["transform_shape"]),
        frequency_bands={
            str(k): (int(v[0]), int(v[1])) for k, v in data["frequency_bands"].items()
        },
        codes=np.asarray(data["codes"], dtype=np.int32),
        quantization_levels={str(k): int(v) for k, v in data["quantization_levels"].items()},
        quantization_scales={str(k): float(v) for k, v in data["quantization_scales"].items()},
        normalization_mean=np.asarray(data["normalization_mean"], dtype=np.float64),
        normalization_scale=np.asarray(data["normalization_scale"], dtype=np.float64),
        padding=dict(data["padding"]),
        encoding_mode=data["encoding_mode"],
        checksum=data.get("checksum"),
    )


def packet_to_json(packet: SpectralPacket, indent: int | None = None) -> str:
    return json.dumps(packet_to_dict(packet), indent=indent)


def packet_from_json(raw_json: str) -> SpectralPacket:
    return packet_from_dict(json.loads(raw_json))


def save_packet_npz(packet: SpectralPacket, path: Union[str, Path]) -> None:
    header = packet_to_dict(packet)
    header.pop("codes")
    header.pop("normalization_mean")
    header.pop("normalization_scale")
    np.savez_compressed(
        str(path),
        header=np.array([json.dumps(header)], dtype=object),
        codes=packet.codes,
        normalization_mean=packet.normalization_mean,
        normalization_scale=packet.normalization_scale,
    )


def load_packet_npz(path: Union[str, Path]) -> SpectralPacket:
    with np.load(str(path), allow_pickle=True) as data:
        header = json.loads(str(data["header"][0]))
        header["codes"] = data["codes"]
        header["normalization_mean"] = data["normalization_mean"]
        header["normalization_scale"] = data["normalization_scale"]
        return packet_from_dict(header)
