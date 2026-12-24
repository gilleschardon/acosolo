from __future__ import annotations

import numpy as np
import pytest

from acosolo.beamforming import mle_cond
from acosolo.sourcemodels import freefield
from acosolo.spectral import STFT, stft
from acosolo.utils import grid3D, speed_of_sound, square_array, wavenumber

FS = 16000.0
NFFT = 512


def _tone_recording(f0, X_src, PX, duration=0.5, amplitude=1.0):
    """Time-domain spherical wave A cos(2 pi f0 (t - r/c)) / r at each mic."""
    c = speed_of_sound(20)
    t = np.arange(int(duration * FS)) / FS
    r = np.linalg.norm(PX - X_src, axis=1)
    return amplitude * np.cos(2 * np.pi * f0 * (t[None, :] - r[:, None] / c)) / r[:, None]


@pytest.fixture
def scene():
    PX = square_array(1.0, 5)
    X_src = np.array([0.12, -0.08, 1.5])
    return PX, X_src


def test_stft_shapes_and_axes(scene):
    PX, X_src = scene
    sig = _tone_recording(1000.0, X_src, PX)
    S = stft(sig, FS, NFFT)
    assert isinstance(S, STFT)
    assert S.length == S.nfft == NFFT and S.hop == NFFT // 4
    assert S.X.shape == (25, NFFT // 2 + 1, S.nframes)
    assert S.nframes == (sig.shape[1] - NFFT) // S.hop + 1
    assert np.isclose(S.df, FS / NFFT)
    assert np.isclose(S.freqs[-1], FS / 2)
    # only complete frames: first starts at 0, last ends inside the signal
    assert np.isclose(S.times[0], NFFT / 2 / FS)
    assert S.times[-1] + NFFT / 2 / FS <= sig.shape[1] / FS


def test_stft_zero_padding(scene):
    PX, X_src = scene
    sig = _tone_recording(1000.0, X_src, PX)
    S = stft(sig, FS, NFFT, nfft=4 * NFFT, hop=100)
    assert S.length == NFFT and S.nfft == 4 * NFFT and S.hop == 100
    assert S.X.shape[1] == 2 * NFFT + 1
    assert np.isclose(S.df, FS / (4 * NFFT))
    Sigs, f = S.snapshots(1000.0)
    assert np.isclose(f, 1000.0)


def test_snapshots_match_freefield(scene):
    """On a bin, snapshots are proportional to freefield, with modulus A/(2r)."""
    PX, X_src = scene
    f0 = 32 * FS / NFFT                      # exactly on a bin (1000 Hz)
    S = stft(_tone_recording(f0, X_src, PX, amplitude=2.0), FS, NFFT)
    Sigs, f = S.snapshots(f0)
    assert f == f0
    assert Sigs.shape == (25, S.nframes)
    g = freefield(PX, X_src, wavenumber(f))
    r = np.linalg.norm(PX - X_src, axis=1)
    for s in Sigs.T:
        assert np.allclose(np.abs(s), 1.0 / r, rtol=1e-6)       # A/2 = 1
        coh = np.abs(np.vdot(g, s)) / (np.linalg.norm(g) * np.linalg.norm(s))
        assert coh > 1 - 1e-10


def test_snapshots_localize_source(scene):
    PX, X_src = scene
    f0 = 1003.0                              # off-bin: nearest bin is used
    S = stft(_tone_recording(f0, X_src, PX), FS, NFFT)
    Sigs, f = S.snapshots(f0)
    assert np.isclose(f, 1000.0)
    k = wavenumber(f0)                       # true frequency of the tone
    g = lambda x: freefield(PX, x, k)
    Xg, _ = grid3D([-0.3, -0.3, 1.5], [0.3, 0.3, 1.5], 0.05)
    X, _ = mle_cond(Sigs, g, Xg)
    assert np.allclose(X, X_src, atol=5e-3)


def test_csm_and_frames(scene):
    PX, X_src = scene
    S = stft(_tone_recording(1000.0, X_src, PX), FS, NFFT)
    Sigma, f = S.csm(1000.0)
    assert Sigma.shape == (25, 25)
    assert np.allclose(Sigma, Sigma.conj().T)
    Sigs, _ = S.snapshots(1000.0, frames=slice(0, 5))
    assert Sigs.shape == (25, 5)


def test_stft_input_checks(scene):
    PX, X_src = scene
    sig = _tone_recording(1000.0, X_src, PX)
    with pytest.raises(ValueError):
        stft(sig.T, FS, NFFT)                # (Nsamples, Nm): transposed
    with pytest.raises(ValueError):
        stft(sig[:, :100], FS, NFFT)    # shorter than one frame
    with pytest.raises(ValueError):
        stft(sig + 0j, FS, NFFT)             # complex
    with pytest.raises(ValueError):
        stft(sig, FS, NFFT, nfft=NFFT // 2)  # nfft < length
    S = stft(sig, FS, NFFT)
    with pytest.raises(ValueError):
        S.snapshots(FS)                      # above fs/2
