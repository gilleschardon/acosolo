from __future__ import annotations

import numpy as np
import pytest

from acosolo.utils import (
    LS_powers,
    circular_array,
    generate_correlated_sources,
    generate_noise,
    generate_source,
    grid3D,
    normalize,
    scm,
    speed_of_sound,
    square_array,
    wavenumber,
)

from conftest import exact_covariance


@pytest.mark.parametrize("axis, normal", [("x", 0), ("y", 1), ("z", 2)])
def test_square_array_plane_and_center(axis, normal):
    center = [1.0, 2.0, 3.0]
    P = square_array(0.4, 5, center=center, axis=axis)
    assert P.shape == (25, 3)
    assert np.allclose(P[:, normal], center[normal])
    assert np.allclose(P.mean(axis=0), center)
    others = [i for i in range(3) if i != normal]
    for i in others:
        assert np.isclose(np.ptp(P[:, i]), 0.4)


def test_square_array_bad_axis():
    with pytest.raises(ValueError):
        square_array(1.0, 3, axis="w")


@pytest.mark.parametrize("axis, normal", [("x", 0), ("y", 1), ("z", 2)])
def test_circular_array(axis, normal):
    center = np.array([1.0, -2.0, 0.5])
    P = circular_array(0.7, 9, center=center, axis=axis)
    assert P.shape == (9, 3)
    assert np.allclose(np.linalg.norm(P - center, axis=1), 0.7)
    assert np.allclose(P[:, normal], center[normal])
    assert np.allclose(P.mean(axis=0), center)


def test_circular_array_first_sensor_and_bad_axis():
    assert np.allclose(circular_array(2.0, 4)[0], [2.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        circular_array(1.0, 4, axis="w")


def test_grid3D_includes_endpoints():
    Xg, dims = grid3D([0, -1, 2], [1, 1, 2], 0.1)
    assert dims == [11, 21, 1]
    assert Xg.shape == (11 * 21, 3)
    assert np.allclose(Xg.min(axis=0), [0, -1, 2])
    assert np.allclose(Xg.max(axis=0), [1, 1, 2])


def test_generate_noise_power():
    n = generate_noise(8, 20000, 0.5)
    assert n.shape == (8, 20000)
    assert np.iscomplexobj(n)
    assert np.isclose(np.mean(np.abs(n) ** 2), 0.5, rtol=0.02)


@pytest.mark.parametrize("shape", [(6,), (6, 1)])
def test_generate_source_rank_one(shape):
    g = (np.arange(6) + 1j).reshape(shape)
    s = generate_source(g, 50, 2.0)
    assert s.shape == (6, 50)
    assert np.linalg.matrix_rank(s) == 1


def test_generate_correlated_sources_covariance():
    G = np.eye(3)
    S = np.array([[2.0, 0.5, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 0.5]])
    sig = generate_correlated_sources(G, 100000, S)
    assert np.allclose(scm(sig), S, atol=0.03)


def test_scm_hermitian_psd():
    sig = generate_noise(5, 40, 1.0)
    Sigma = scm(sig)
    assert np.allclose(Sigma, Sigma.conj().T)
    assert np.all(np.linalg.eigvalsh(Sigma) > -1e-12)


def test_normalize_unit_columns(setup):
    Gn = normalize(3.0 * setup["G"])
    assert np.allclose(np.linalg.norm(Gn, axis=0), 1.0)


def test_LS_powers_exact(setup):
    G = setup["G"][:, [3, 20]]
    p = np.array([1.0, 0.3])
    Sigma = exact_covariance(G, p, 0.05)
    assert np.allclose(np.real(LS_powers(Sigma, G)), p)


def test_LS_powers_too_many_sources():
    G = np.ones((4, 4), dtype=complex)
    with pytest.raises(ValueError):
        LS_powers(np.eye(4), G)


def test_speed_of_sound():
    assert np.isclose(speed_of_sound(0), 331.3)
    assert np.isclose(speed_of_sound(20), 343.2, atol=0.1)
    assert np.isclose(speed_of_sound(), speed_of_sound(20))
    assert isinstance(speed_of_sound(15), float)
    c = speed_of_sound(np.array([0.0, 20.0, 40.0]))
    assert c.shape == (3,) and np.all(np.diff(c) > 0)
    with pytest.raises(ValueError):
        speed_of_sound(-300)


def test_wavenumber():
    assert np.isclose(wavenumber(1000), 2 * np.pi * 1000 / speed_of_sound(20))
    assert isinstance(wavenumber(1000), float)
    assert wavenumber(1000, temperature=30) < wavenumber(1000, temperature=10)
    k = wavenumber(np.array([500.0, 1000.0, 2000.0]))
    assert k.shape == (3,)
    assert np.allclose(k[1:] / k[:-1], 2.0)
