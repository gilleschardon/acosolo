from __future__ import annotations

import numpy as np
import pytest

from acosolo.gridless import SIGMA2_MIN, gridless_cmf, gridless_cond

from conftest import exact_covariance

X_TRUE = np.array([[-0.17, 0.12, 1.5], [0.21, -0.08, 1.5]])
BOX = np.array([[-0.35, -0.35, 1.5], [0.35, 0.35, 1.5]])


def _match(X, X_ref):
    """Sort estimated positions to match the reference ones."""
    order = [int(np.argmin(np.linalg.norm(X - x, axis=1))) for x in X_ref]
    return X[order]


@pytest.mark.parametrize("mode", ["comet2", "cmf"])
def test_gridless_cmf_exact_covariance(setup, mode):
    g, Xg = setup["g"], setup["Xg"]
    p_true, s2 = np.array([1.0, 0.6]), 0.05
    Sigma = exact_covariance(g(X_TRUE), p_true, s2)
    X, p, sigma2 = gridless_cmf(Sigma, g, Xg, 2, BOX, mode=mode, verbose=False)
    assert X.shape == (2, 3) and p.shape == (2,)
    X = _match(X, X_TRUE)
    assert np.allclose(X, X_TRUE, atol=5e-3)
    assert sigma2 >= SIGMA2_MIN


def test_gridless_cond_noiseless(setup):
    g, Xg = setup["g"], setup["Xg"]
    S = np.random.randn(2, 5) + 1j * np.random.randn(2, 5)
    Sigs = g(X_TRUE) @ S
    Xs, Rs, Is = gridless_cond(Sigs, g, Xg, 2, BOX, verbose=False)
    assert Xs.shape == (2, 3) and Rs.shape == (2, 5) and Is.shape == (2, 5)
    assert np.allclose(_match(Xs, X_TRUE), X_TRUE, atol=1e-3)
    resid = np.linalg.norm(Sigs - g(Xs) @ (Rs + 1j * Is))
    assert resid < 1e-3 * np.linalg.norm(Sigs)
