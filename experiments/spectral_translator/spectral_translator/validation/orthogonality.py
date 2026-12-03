"""DCT orthogonality validation (relative error <= 1e-10 in float64)."""

from __future__ import annotations

import numpy as np

from ..transforms.dct import build_dct_matrix


def check_dct_orthogonality(n: int = 640, tol: float = 1e-10) -> dict[str, float | bool]:
    c = build_dct_matrix(n)
    eye = np.eye(n, dtype=np.float64)
    err_left = float(np.linalg.norm(c.T @ c - eye) / np.linalg.norm(eye))
    err_right = float(np.linalg.norm(c @ c.T - eye) / np.linalg.norm(eye))
    max_err = max(err_left, err_right)
    return {
        "n": float(n),
        "rel_error_ctc": err_left,
        "rel_error_cct": err_right,
        "max_rel_error": max_err,
        "passed": max_err <= tol,
    }
