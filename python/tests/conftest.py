"""Shared fixtures: a small planar array, a wavenumber and a source grid."""

from __future__ import annotations

import numpy as np
import pytest

from acosolo.sourcemodels import freefield
from acosolo.utils import grid3D, square_array

C = 343.0


@pytest.fixture(autouse=True)
def _seed():
    """generate_* functions use the global NumPy RNG: seed it for every test."""
    np.random.seed(0)


@pytest.fixture
def setup():
    """6 x 6 planar array (1 m), 1 kHz, 7 x 7 grid at z = 1.5 m."""
    PX = square_array(1.0, 6)
    k = 2 * np.pi * 1000 / C
    Xg, dims = grid3D([-0.3, -0.3, 1.5], [0.3, 0.3, 1.5], 0.1)
    g = lambda x: freefield(PX, x, k)
    return {"PX": PX, "k": k, "Xg": Xg, "dims": dims, "g": g, "G": g(Xg)}


def exact_covariance(G, p, sigma2):
    """Sigma = G diag(p) G^H + sigma2 I."""
    G = np.atleast_2d(G.T).T
    return (G * p) @ G.conj().T + sigma2 * np.eye(G.shape[0])
