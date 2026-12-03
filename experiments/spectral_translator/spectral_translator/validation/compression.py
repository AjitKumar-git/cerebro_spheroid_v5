"""
Strict Effective Compression Accounting & Standard Codec Baselines
==================================================================

Reports three packet storage measurements:
  1. Raw transformed coefficient storage (int32 / minimal-bitwidth codes)
  2. Compressed serialized NPZ packet storage (all metadata + checksum)
  3. Complete JSON packet storage
and compares against standard zlib (DEFLATE) on the exact same original payload bytes.
"""

from __future__ import annotations

import tempfile
import zlib
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from ..packet import SpectralPacket
from ..serialization import packet_to_json, save_packet_npz


def shannon_code_entropy(codes: np.ndarray) -> float:
    """Empirical Shannon entropy in bits per discrete code element."""
    _, counts = np.unique(codes, return_counts=True)
    probs = counts / np.sum(counts)
    return float(-np.sum(probs * np.log2(probs)))


def measure_effective_compression(
    packet: SpectralPacket,
    original_payload_bits: int,
    original_raw_bytes: Optional[bytes] = None,
) -> Dict[str, float | int | None]:
    """
    Measures raw coefficient bits, NPZ bits, JSON bits, and optional zlib baseline.
    """
    raw_coeff_bits = int(packet.codes.nbytes * 8)
    json_bytes = len(packet_to_json(packet).encode("utf-8"))
    with tempfile.TemporaryDirectory() as tmpdir:
        npz_path = Path(tmpdir) / "packet.npz"
        save_packet_npz(packet, npz_path)
        npz_bytes = npz_path.stat().st_size

    json_bits = json_bytes * 8
    npz_bits = npz_bytes * 8
    entropy_bpc = shannon_code_entropy(packet.codes)
    entropy_total_bits = entropy_bpc * packet.codes.size

    zlib_bits: Optional[int] = None
    r_zlib: Optional[float] = None
    if original_raw_bytes is not None:
        zlib_bits = len(zlib.compress(original_raw_bytes, level=6)) * 8
        r_zlib = original_payload_bits / max(zlib_bits, 1)

    return {
        "original_bits": int(original_payload_bits),
        "raw_coeff_bits": raw_coeff_bits,
        "npz_bits": int(npz_bits),
        "json_bits": int(json_bits),
        "zlib_bits": zlib_bits,
        "r_effective_npz": original_payload_bits / max(npz_bits, 1),
        "r_effective_json": original_payload_bits / max(json_bits, 1),
        "r_zlib_baseline": r_zlib,
        "code_entropy_bits_per_coeff": entropy_bpc,
        "entropy_lower_bound_bits": float(entropy_total_bits),
    }
