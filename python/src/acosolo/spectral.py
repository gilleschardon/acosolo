"""Short-time Fourier transform of array recordings and narrowband snapshots.

Two steps: ``stft`` computes the STFT of all channels once and returns an
``STFT`` object; its methods then extract the narrowband data at any
frequency, in the form expected by the localization methods:

    S = stft(signals, fs, 1024)        # window length 1024 samples
    Sigs, f = S.snapshots(1000.0)     # (Nm, Nframes), for the conditional model
    Sigma, f = S.csm(1000.0)          # (Nm, Nm), for beamforming / CMF / MLE
    k = wavenumber(f)                 # use the exact bin frequency

Key functions
-------------
stft : STFT of a multichannel signal
STFT : STFT data with snapshot / cross-spectral matrix extraction
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import ShortTimeFFT, get_window

from .utils import scm


@dataclass(frozen=True)
class STFT:
    """STFT of a multichannel recording.

    Attributes
    ----------
    X : ndarray (Nm, Nfreq, Nframes), complex
        STFT coefficients of each channel. A sinusoid of amplitude A at a
        bin frequency gives coefficients of modulus A / 2.
    freqs : ndarray (Nfreq,)
        Bin frequencies in Hz (0 to fs/2).
    times : ndarray (Nframes,)
        Time of the center of each frame, in seconds.
    fs : float
        Sampling frequency in Hz.
    length : int
        Window length in samples.
    nfft : int
        FFT size in samples (>= length; zero-padding if larger).
    hop : int
        Hop between frames in samples.

    Notes
    -----
    Snapshots from overlapping frames (hop < length) are correlated: the
    number of frames overstates the number of independent snapshots, which
    is of the order of ``Nframes * hop / length``.
    """

    X: np.ndarray
    freqs: np.ndarray
    times: np.ndarray
    fs: float
    length: int
    nfft: int
    hop: int

    @property
    def nchannels(self) -> int:
        return self.X.shape[0]

    @property
    def nframes(self) -> int:
        return self.X.shape[2]

    @property
    def df(self) -> float:
        """Bin spacing in Hz."""
        return self.fs / self.nfft

    def bin_index(self, f0: float) -> int:
        """Index of the bin closest to the frequency ``f0`` (Hz)."""
        if not 0 <= f0 <= self.fs / 2:
            raise ValueError(f"f0={f0} Hz is outside [0, fs/2 = {self.fs / 2}] Hz")
        return int(np.argmin(np.abs(self.freqs - f0)))

    def snapshots(self, f0: float, frames: slice | np.ndarray | None = None
                  ) -> tuple[np.ndarray, float]:
        """Narrowband snapshots at the bin closest to ``f0``.

        Parameters
        ----------
        f0 : float
            Frequency in Hz.
        frames : slice or index array, optional
            Frames to keep (default: all).

        Returns
        -------
        Sigs : ndarray (Nm, Nsnaps), complex
            One snapshot (column) per frame.
        f : float
            Exact frequency of the bin, in Hz: compute the wavenumber from
            it, not from ``f0``.
        """
        i = self.bin_index(f0)
        Sigs = self.X[:, i, :]
        if frames is not None:
            Sigs = Sigs[:, frames]
        return Sigs, float(self.freqs[i])

    def csm(self, f0: float, frames: slice | np.ndarray | None = None
            ) -> tuple[np.ndarray, float]:
        """Cross-spectral (sample covariance) matrix at the bin closest to ``f0``.

        Returns
        -------
        Sigma : ndarray (Nm, Nm), complex
            Average of the snapshot outer products, ``scm(Sigs)``.
        f : float
            Exact frequency of the bin, in Hz.
        """
        Sigs, f = self.snapshots(f0, frames)
        return scm(Sigs), f


def stft(signals: np.ndarray, fs: float, length: int, nfft: int | None = None,
         hop: int | None = None, window: str | tuple = "hann") -> STFT:
    """Short-time Fourier transform of a multichannel signal.

    Computed with ``scipy.signal.ShortTimeFFT``; only the frames lying
    entirely inside the signal are kept (no zero-padded border frames).

    Parameters
    ----------
    signals : ndarray (Nm, Nsamples), real
        One channel per row. WAV readers usually return (Nsamples, Nm):
        transpose first.
    fs : float
        Sampling frequency in Hz.
    length : int
        Window length in samples. It sets the frequency resolution
        (about fs / length): for the narrowband model to hold, this should
        be small compared with c / aperture.
    nfft : int, optional
        FFT size (default ``length``). A larger value zero-pads each frame,
        giving a finer bin grid without changing the resolution.
    hop : int, optional
        Hop between frames in samples (default ``length // 4``).
    window : str or tuple, optional
        Window, as accepted by ``scipy.signal.get_window`` (default 'hann').

    Returns
    -------
    STFT
        Scaled so that a sinusoid of amplitude A on a bin gives
        coefficients of modulus A / 2.
    """
    signals = np.asarray(signals)
    if signals.ndim != 2:
        raise ValueError(f"signals must be 2-D (Nm, Nsamples), got shape {signals.shape}")
    if np.iscomplexobj(signals):
        raise ValueError("signals must be real")
    nm, ns = signals.shape
    if nm > ns:
        raise ValueError(
            f"signals has shape {signals.shape}: more channels than samples. "
            "Expected (Nm, Nsamples); transpose WAV data first.")
    if nfft is None:
        nfft = length
    if hop is None:
        hop = max(length // 4, 1)
    if not 0 < length <= ns:
        raise ValueError(f"need 0 < length <= Nsamples={ns}, got length={length}")
    if nfft < length:
        raise ValueError(f"nfft={nfft} must be >= length={length}")
    if hop <= 0:
        raise ValueError(f"hop must be positive, got {hop}")

    sft = ShortTimeFFT(get_window(window, length), hop, fs,
                       fft_mode="onesided", mfft=nfft, scale_to="magnitude")
    p0 = sft.lower_border_end[1]          # first frame fully inside the signal
    p1 = sft.upper_border_begin(ns)[1]    # one past the last one
    X = sft.stft(signals, p0=p0, p1=p1, axis=-1)   # (Nm, Nfreq, Nframes)

    return STFT(X=X, freqs=sft.f, times=sft.t(ns, p0, p1), fs=float(fs),
                length=int(length), nfft=int(nfft), hop=int(hop))
