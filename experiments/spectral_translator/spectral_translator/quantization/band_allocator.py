"""Structural frequency band partitioning (DC, Low, Mid, High)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class BandSpec:
    """
    Defines non-overlapping structural frequency bands covering [0, frame_dim).
    Default for frame_dim=640:
      dc:   [0, 1)
      low:  [1, 80)
      mid:  [80, 320)
      high: [320, 640)
    """

    dc: Tuple[int, int] = (0, 1)
    low: Tuple[int, int] = (1, 80)
    mid: Tuple[int, int] = (80, 320)
    high: Tuple[int, int] = (320, 640)

    @property
    def frame_dim(self) -> int:
        return self.high[1]

    def as_dict(self) -> Dict[str, Tuple[int, int]]:
        return {"dc": self.dc, "low": self.low, "mid": self.mid, "high": self.high}

    def as_json_dict(self) -> Dict[str, list[int]]:
        return {k: [v[0], v[1]] for k, v in self.as_dict().items()}

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "BandSpec":
        return cls(
            dc=(int(data["dc"][0]), int(data["dc"][1])),       # type: ignore[index]
            low=(int(data["low"][0]), int(data["low"][1])),    # type: ignore[index]
            mid=(int(data["mid"][0]), int(data["mid"][1])),    # type: ignore[index]
            high=(int(data["high"][0]), int(data["high"][1])), # type: ignore[index]
        )

    def slices(self) -> Dict[str, slice]:
        return {name: slice(start, end) for name, (start, end) in self.as_dict().items()}


def default_structural_bands(frame_dim: int = 640) -> BandSpec:
    """Returns structural band boundaries for `frame_dim` (exact 640 table by default)."""
    if frame_dim == 640:
        return BandSpec()
    if frame_dim < 8:
        raise ValueError(f"frame_dim must be >= 8 for 4-band split, got {frame_dim}")
    low_end = max(2, frame_dim // 8)
    mid_end = max(low_end + 1, frame_dim // 2)
    return BandSpec(dc=(0, 1), low=(1, low_end), mid=(low_end, mid_end), high=(mid_end, frame_dim))
