from __future__ import annotations

import numpy as np
import pytest

from acosolo.beamforming import (
    MVDR,
    bf_unc_crit,
    bmap_cond,
    bmap_unc,
    mle_cond,
    mle_unc,
    mle_unc_async_relax,
    mle_unc_async_strict,
    music,
)
from acosolo.sourcemodels import freefield
from acosolo.utils import square_array

from conftest import exact_covariance

SRC = 24          # index of the source on the 7 x 7 grid (center)
SRC2 = (10, 38)   # two well separated grid points


def test_bmap_unc_scale_invariant_and_nonnegative(setup):
    G = setup["G"]
    Sigma = exact_covariance(G[:, SRC], np.array([1.0]), 0.1)
    m = bmap_unc(Sigma, G)
    assert m.shape == (G.shape[1],)
    assert np.all(m >= 0)
    assert np.allclose(m, bmap_unc(Sigma, 7.3 * G))


def test_bmap_unc_peak_at_source(setup):
    G = setup["G"]
    Sigma = exact_covariance(G[:, SRC], np.array([1.0]), 0.1)
    assert np.argmax(bmap_unc(Sigma, G)) == SRC


def test_bf_unc_crit_matches_bmap_unc(setup):
    G, g, Xg = setup["G"], setup["g"], setup["Xg"]
    Sigma = exact_covariance(G[:, SRC], np.array([1.0]), 0.1)
    m = bmap_unc(Sigma, G)
    for j in (0, 17, SRC):
        assert np.isclose(bf_unc_crit(Sigma, g, Xg[j]), m[j])


def test_mle_unc_exact_covariance(setup):
    """On the exact covariance, position, power and noise are recovered."""
    g, Xg = setup["g"], setup["Xg"]
    X_true = np.array([0.04, -0.07, 1.5])
    p_true, s2_true = 2.0, 0.1
    Sigma = exact_covariance(g(X_true), np.array([p_true]), s2_true)
    X, p, sigma2 = mle_unc(Sigma, g, Xg)
    assert np.allclose(X, X_true, atol=1e-3)
    assert np.isclose(p, p_true, rtol=1e-3)
    assert np.isclose(sigma2, s2_true, rtol=1e-3)


def test_mle_unc_known_sigma2_returns_pair(setup):
    g, Xg = setup["g"], setup["Xg"]
    X_true = np.array([0.04, -0.07, 1.5])
    Sigma = exact_covariance(g(X_true), np.array([2.0]), 0.1)
    out = mle_unc(Sigma, g, Xg, sigma2=0.1)
    assert len(out) == 2
    assert np.isclose(out[1], 2.0, rtol=1e-3)


def test_mle_cond_noiseless(setup):
    g, Xg = setup["g"], setup["Xg"]
    X_true = np.array([-0.06, 0.02, 1.5])
    A_true = np.random.randn(20) + 1j * np.random.randn(20)
    Data = np.outer(g(X_true), A_true)
    X, A = mle_cond(Data, g, Xg)
    assert np.allclose(X, X_true, atol=1e-3)
    assert np.allclose(A, A_true, rtol=1e-2, atol=1e-2)


def test_mle_cond_uses_all_snapshots(setup):
    """Regression: the objective used to keep only the first snapshot.

    With two sources the refined estimate must not be worse (for the
    criterion over all snapshots) than the best grid point.
    """
    g, Xg, G = setup["g"], setup["Xg"], setup["G"]
    S = np.random.randn(2, 10) + 1j * np.random.randn(2, 10)
    Data = G[:, list(SRC2)] @ S
    X, _ = mle_cond(Data, g, Xg, G_init=G)
    crit = bmap_cond(Data, g(X[None, :]))[0]
    assert crit >= bmap_cond(Data, G).max() * (1 - 1e-9)


def test_mvdr_below_conventional_and_peak(setup):
    G = setup["G"]
    Sigma = exact_covariance(G[:, SRC], np.array([1.0]), 0.1)
    mv = MVDR(Sigma, G)
    assert np.argmax(mv) == SRC
    assert np.all(mv <= bmap_unc(Sigma, G) * (1 + 1e-9))


def test_music_peaks_and_validation(setup):
    G = setup["G"]
    Sigma = exact_covariance(G[:, list(SRC2)], np.array([1.0, 0.5]), 0.01)
    m = music(Sigma, G, 2)
    assert np.all(np.isfinite(m)) and np.all(m > 0)
    assert set(np.argsort(m)[-2:]) == set(SRC2)
    for bad in (0, G.shape[0]):
        with pytest.raises(ValueError):
            music(Sigma, G, bad)


@pytest.fixture
def async_setup(setup):
    """Two 4 x 4 arrays at different positions, same source."""
    k = setup["k"]
    PX1 = square_array(0.5, 4, center=[-0.5, 0.0, 0.0])
    PX2 = square_array(0.5, 4, center=[0.5, 0.2, 0.0])
    gs = [lambda x, P=P: freefield(P, x, k) for P in (PX1, PX2)]
    X_true = np.array([0.03, 0.05, 1.5])
    p_true, s2 = 1.0, 0.05
    Sigmas = [exact_covariance(gi(X_true), np.array([p_true]), s2) for gi in gs]
    return gs, Sigmas, X_true, p_true, s2


def test_mle_unc_async_relax(setup, async_setup):
    gs, Sigmas, X_true, p_true, s2 = async_setup
    X, p = mle_unc_async_relax(Sigmas, gs, setup["Xg"], s2, [100, 100])
    assert np.allclose(X, X_true, atol=1e-3)


def test_mle_unc_async_strict(setup, async_setup):
    gs, Sigmas, X_true, p_true, s2 = async_setup
    X, p = mle_unc_async_strict(Sigmas, gs, setup["Xg"], s2, [100, 100])
    assert np.allclose(X, X_true, atol=1e-3)
    assert np.isclose(p, p_true, rtol=1e-2)
    out = mle_unc_async_strict(Sigmas, gs, setup["Xg"], s2, [100, 100],
                               output_relaxed=True)
    assert len(out) == 4
