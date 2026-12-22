from __future__ import annotations

import numpy as np
import pytest

import acosolo
from acosolo.cmf import lawson_hanson


def test_public_api():
    assert isinstance(acosolo.__version__, str)
    for name in acosolo.__all__:
        assert hasattr(acosolo, name), name
    assert acosolo.freefield is acosolo.sourcemodels.freefield


def _dense_nnls(M, y):
    """prodA / solve callables for a dense min ||M x - y||, x >= 0."""
    A = M.T @ M

    def prodA(x, support):
        return A[:, support] @ x[support]

    def solve(b, support):
        Gram = A[np.ix_(support, support)]
        return np.linalg.solve(Gram, b[support]), Gram

    return prodA, solve, M.T @ y


def test_lawson_hanson_matches_scipy():
    from scipy.optimize import nnls

    rng = np.random.default_rng(3)
    M = rng.standard_normal((30, 12))
    y = rng.standard_normal(30)
    prodA, solve, b = _dense_nnls(M, y)
    x, obj, unique = lawson_hanson(prodA, solve, b, 12, verbose=False)
    assert unique
    assert np.allclose(x, nnls(M, y)[0], atol=1e-10)


def test_lawson_hanson_max_iter_warns():
    rng = np.random.default_rng(4)
    M = rng.standard_normal((30, 12))
    y = M @ np.abs(rng.standard_normal(12))      # all atoms active
    prodA, solve, b = _dense_nnls(M, y)
    with pytest.warns(RuntimeWarning):
        lawson_hanson(prodA, solve, b, 12, verbose=False, max_iter=2)
