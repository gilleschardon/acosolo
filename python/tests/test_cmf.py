from __future__ import annotations

import numpy as np
import pytest

from acosolo.cmf import CMF_OLS_correl, DAMAS_MI, cmf_nnls_lh

from conftest import exact_covariance

SRC = [10, 38]
P = np.array([1.0, 0.4])


@pytest.mark.parametrize("dr", [True, False])
@pytest.mark.parametrize("norm", [True, False])
def test_cmf_nnls_exact_recovery(setup, dr, norm):
    """Grid sources, exact covariance: powers recovered, zero elsewhere."""
    G = setup["G"]
    sigma2 = 0.2 if dr else 0.0      # without DR the noise must be absent
    Sigma = exact_covariance(G[:, SRC], P, sigma2)
    x = cmf_nnls_lh(Sigma, G, dr=dr, norm=norm)
    assert x.shape == (G.shape[1],)
    assert np.all(x >= 0)
    assert np.allclose(x[SRC], P, rtol=1e-6)
    rest = np.delete(x, SRC)
    assert np.allclose(rest, 0, atol=1e-8)


def test_cmf_nnls_noise_only_gives_zero(setup):
    """With diagonal removal, white noise alone gives the x = 0 solution."""
    G = setup["G"]
    x = cmf_nnls_lh(0.3 * np.eye(G.shape[0]), G, dr=True)
    assert np.allclose(x, 0)


def test_cmf_nnls_regularization_shrinks(setup):
    G = setup["G"]
    Sigma = exact_covariance(G[:, SRC], P, 0.2)
    x0 = cmf_nnls_lh(Sigma, G)
    x1 = cmf_nnls_lh(Sigma, G, lreg=1.0)
    assert x1.sum() < x0.sum()


def test_damas_mi_approaches_cmf(setup):
    G = setup["G"]
    Sigma = exact_covariance(G[:, SRC], P, 0.0)
    x = DAMAS_MI(Sigma, G, 2000)
    assert x.shape == (G.shape[1],)
    assert np.all(x >= 0)
    assert np.allclose(x[SRC], P, rtol=0.05)


@pytest.mark.parametrize("rho", [0.3, 0.6, 0.6j])
def test_cmf_ols_correl_selects_sources(setup, rho):
    """Correlated sources separated by more than the resolution (~0.5 m)."""
    G = setup["G"]
    src = [8, 40]                                    # 0.57 m apart
    S = np.array([[1.0, rho], [np.conj(rho), 0.8]])
    Gs = G[:, src]
    Sigma = Gs @ S @ Gs.conj().T
    S_est, sel = CMF_OLS_correl(Sigma, G, 2)
    assert sorted(sel) == src
    order = np.argsort(sel)
    assert np.allclose(S_est[np.ix_(order, order)], S)
