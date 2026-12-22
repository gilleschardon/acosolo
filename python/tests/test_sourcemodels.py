from __future__ import annotations

import numpy as np
import pytest

from acosolo.sourcemodels import (
    freefield,
    freefield2D,
    freefield_sh,
    freefield_sph_dictionary,
    pw_rigid_sphere,
)
from acosolo.utils import circular_array


@pytest.fixture
def geom():
    PX = circular_array(0.5, 12, center=[0.0, 0.0, 1.0])
    PS = np.array([[0.1, -0.2, 0.0], [-0.3, 0.1, 0.2], [0.0, 0.0, -0.1]])
    return PX, PS, 2 * np.pi / 0.343


def test_freefield_formula(geom):
    PX, PS, k = geom
    r = np.linalg.norm(PX - PS[0], axis=1)
    assert np.allclose(freefield(PX, PS[0], k), np.exp(-1j * k * r) / r)


def test_freefield_single_vs_batch(geom):
    PX, PS, k = geom
    D = freefield(PX, PS, k)
    assert D.shape == (PX.shape[0], PS.shape[0])
    for j in range(PS.shape[0]):
        assert np.allclose(D[:, j], freefield(PX, PS[j], k))


def test_freefield_normalized(geom):
    PX, PS, k = geom
    D = freefield(PX, PS, k, normalized=True)
    assert np.allclose(np.linalg.norm(D, axis=0), 1.0)


def test_freefield2D_matches_3D(geom):
    """freefield2D: mics in the z = 0 plane, sources at height Z."""
    _, PS, k = geom
    PX = circular_array(0.5, 12)
    Z = 0.3
    PS2 = PS[:, :2]
    D2 = freefield2D(PX, PS2, Z, k)
    D3 = freefield(PX, np.column_stack([PS2, np.full(len(PS2), Z)]), k)
    assert np.allclose(D2, D3)


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_freefield_sh_monopole_matches_freefield(geom, axis):
    PX, PS, k = geom
    coeffs = np.zeros((3, 5), dtype=complex)
    coeffs[0, 2] = -1j * k * np.sqrt(4 * np.pi)
    D = freefield_sh(PX, PS, k, coeffs, axis=axis)
    assert np.allclose(D, freefield(PX, PS, k))


def test_freefield_sh_order_checks(geom):
    PX, PS, k = geom
    with pytest.raises(ValueError):
        freefield_sh(PX, PS, k, np.zeros((3, 5)), max_order=1)
    with pytest.raises(ValueError):
        freefield_sh(PX, PS, k, np.zeros((3, 4)))


def test_freefield_sph_dictionary_normalized_orthonormal(geom):
    PX, PS, k = geom
    Dict = freefield_sph_dictionary(PX, PS, k, 1, normalized=True)
    Z = Dict.shape[2]
    assert Dict.shape[:2] == (PX.shape[0], PS.shape[0])
    for j in range(PS.shape[0]):
        B = Dict[:, j, :]
        assert np.allclose(B.conj().T @ B, np.eye(Z), atol=1e-10)


def test_freefield_sph_dictionary_m0_only(geom):
    PX, PS, k = geom
    Dict = freefield_sph_dictionary(PX, PS, k, 2, m0_only=True)
    assert Dict.shape[2] == 3


def test_freefield_sph_dictionary_too_few_mics(geom):
    PX, PS, k = geom
    with pytest.raises(ValueError):
        freefield_sph_dictionary(PX[:3], PS, k, 2, normalized=True)


def test_pw_rigid_sphere_small_sphere_is_plane_wave():
    """For ka -> 0 the scattered field vanishes: |p| -> 1 on the surface."""
    rng = np.random.default_rng(1)
    elev = np.arccos(rng.uniform(-1, 1, 10))
    az = rng.uniform(0, 2 * np.pi, 10)
    D = pw_rigid_sphere(1e-4, elev, az, 0.3, 1.2, 2 * np.pi / 0.343)
    assert np.allclose(np.abs(D).ravel(), 1.0, atol=1e-3)


def test_pw_rigid_sphere_truncation_converged():
    rng = np.random.default_rng(2)
    elev = np.arccos(rng.uniform(-1, 1, 8))
    az = rng.uniform(0, 2 * np.pi, 8)
    k = 2 * np.pi * 3000 / 343
    D = pw_rigid_sphere(0.1, elev, az, np.array([0.2, 2.0]),
                        np.array([0.0, 4.0]), k)
    D_ref = pw_rigid_sphere(0.1, elev, az, np.array([0.2, 2.0]),
                            np.array([0.0, 4.0]), k, N=60)
    assert D.shape == (8, 2)
    assert np.allclose(D, D_ref, rtol=1e-7, atol=1e-10)


def test_pw_rigid_sphere_normalized():
    elev = np.linspace(0.2, 2.9, 7)
    az = np.linspace(0, 5, 7)
    D = pw_rigid_sphere(0.1, elev, az, np.array([0.5, 1.5]),
                        np.array([0.0, 2.0]), 50.0, normalized=True)
    assert np.allclose(np.linalg.norm(D, axis=0), 1.0)
