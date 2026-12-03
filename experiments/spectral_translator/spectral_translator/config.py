"""
YAML Configuration Loader with Schema Validation
================================================

Loads versioned spectral, quantization, and modality configurations from
`configs/default.yaml`, `configs/quantization.yaml`, and `configs/modalities.yaml`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

import yaml

from .quantization.band_allocator import BandSpec
from .quantization.fsq import FSQConfig


@dataclass(frozen=True)
class SpectralTranslatorConfig:
    """Validated configuration loaded from YAML files."""

    version: str
    frame_dim: int
    transform: str
    dtype: str
    bands: BandSpec
    fsq: FSQConfig
    modalities: Dict[str, Dict[str, Any]]


def _default_configs_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "configs"


def load_spectral_config(configs_dir: Path | str | None = None) -> SpectralTranslatorConfig:
    """Loads and validates default.yaml, quantization.yaml, and modalities.yaml."""
    cdir = Path(configs_dir) if configs_dir is not None else _default_configs_dir()

    with open(cdir / "default.yaml", "r", encoding="utf-8") as f:
        default_cfg = yaml.safe_load(f)
    with open(cdir / "quantization.yaml", "r", encoding="utf-8") as f:
        quant_cfg = yaml.safe_load(f)
    with open(cdir / "modalities.yaml", "r", encoding="utf-8") as f:
        mod_cfg = yaml.safe_load(f)

    frame_dim = int(default_cfg["frame_dim"])
    if frame_dim <= 0:
        raise ValueError(f"frame_dim must be positive, got {frame_dim}")

    raw_bands = default_cfg["structural_bands"]
    bands = BandSpec(
        dc=(int(raw_bands["dc"][0]), int(raw_bands["dc"][1])),
        low=(int(raw_bands["low"][0]), int(raw_bands["low"][1])),
        mid=(int(raw_bands["mid"][0]), int(raw_bands["mid"][1])),
        high=(int(raw_bands["high"][0]), int(raw_bands["high"][1])),
    )
    if bands.frame_dim != frame_dim:
        raise ValueError(
            f"structural_bands end {bands.frame_dim} does not match frame_dim {frame_dim}"
        )

    fsq = FSQConfig(
        levels={str(k): int(v) for k, v in quant_cfg["levels"].items()},
        scales={str(k): float(v) for k, v in quant_cfg["scales"].items()},
    )
    for b in ("dc", "low", "mid", "high"):
        if b not in fsq.levels or b not in fsq.scales:
            raise ValueError(f"Missing FSQ config for band {b!r}")
        if fsq.levels[b] < 1 or fsq.scales[b] <= 0.0:
            raise ValueError(f"Invalid FSQ params for band {b!r}: L={fsq.levels[b]}, s={fsq.scales[b]}")

    return SpectralTranslatorConfig(
        version=str(default_cfg["version"]),
        frame_dim=frame_dim,
        transform=str(default_cfg["transform"]),
        dtype=str(default_cfg["dtype"]),
        bands=bands,
        fsq=fsq,
        modalities=dict(mod_cfg["modalities"]),
    )
