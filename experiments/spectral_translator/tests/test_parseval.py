"""Tests for Parseval energy conservation in 1D and 2D DCT-II."""

import numpy as np

from spectral_translator.validation import check_parseval_1d, check_parseval_2d


def test_parseval_1d_conservation() -> None:
    rng = np.random.default_rng(10)
    x = rng.normal(size=(5, 640))
    res = check_parseval_1d(x, tol=1e-10)
    assert res["passed"] is True
    assert res["rel_error"] <= 1e-10


def test_parseval_2d_conservation() -> None:
    rng = np.random.default_rng(11)
    x = rng.normal(size=(24, 32))
    res = check_parseval_2d(x, tol=1e-10)
    assert res["passed"] is True
    assert res["rel_error"] <= 1e-10
