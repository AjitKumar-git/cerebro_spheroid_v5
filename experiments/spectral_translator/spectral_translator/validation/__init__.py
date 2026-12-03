"""Validation helpers and package root exports."""

from .collapse_diagnostics import (
    compute_collapse_diagnostics,
    compute_effective_rank,
    cross_modal_retrieval_top1,
    linear_probe_r2,
)
from .compression import measure_effective_compression, shannon_code_entropy
from .orthogonality import check_dct_orthogonality
from .parseval import check_parseval_1d, check_parseval_2d
from .quantization import measure_fsq_metrics
from .roundtrip import measure_roundtrip

__all__ = [
    "check_dct_orthogonality",
    "check_parseval_1d",
    "check_parseval_2d",
    "compute_collapse_diagnostics",
    "compute_effective_rank",
    "cross_modal_retrieval_top1",
    "linear_probe_r2",
    "measure_effective_compression",
    "measure_fsq_metrics",
    "measure_roundtrip",
    "shannon_code_entropy",
]
