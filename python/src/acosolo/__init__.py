"""acosolo - ACOustical SOurce Localization with Optimization methods.

Implements beamforming, CMF (Covariance Matrix Fitting), gridless methods,
and MLE estimators for acoustical source localization.

Submodules
----------
beamforming : Beamforming maps, MVDR, MUSIC, MLE estimators for single sources
cmf : CMF-NNLS (Lawson-Hanson), correlated source OLS, DAMAS-MI
gridless : Off-grid CMF with iterative source pick + optimization
sourcemodels : Steering vector models (free field, spherical harmonics,
    rigid sphere)
spectral : STFT of recordings, narrowband snapshots and cross-spectral matrices
utils : Array geometries, grids, signal generation, SCM, normalization

The main functions are also available at the top level, e.g.
``acosolo.freefield`` or ``acosolo.cmf_nnls_lh``.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version as _version

from . import beamforming, cmf, gridless, sourcemodels, spectral, utils
from .beamforming import (
    MVDR,
    bf_unc_crit,
    bf_unc_crit_async,
    bmap_cond,
    bmap_cond_sph,
    bmap_unc,
    mle_cond,
    mle_unc,
    mle_unc_async_relax,
    mle_unc_async_strict,
    music,
)
from .cmf import CMF_OLS_correl, DAMAS_MI, cmf_nnls_lh, lawson_hanson
from .gridless import gridless_cmf, gridless_cond
from .spectral import STFT, stft
from .sourcemodels import (
    freefield,
    freefield2D,
    freefield_sh,
    freefield_sph_dictionary,
    pw_rigid_sphere,
)
from .utils import (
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

try:
    __version__ = _version("acosolo")
except PackageNotFoundError:  # running from a source tree without install
    __version__ = "0+unknown"

__all__ = [
    "__version__",
    # submodules
    "beamforming",
    "cmf",
    "gridless",
    "sourcemodels",
    "spectral",
    "utils",
    # beamforming
    "MVDR",
    "bf_unc_crit",
    "bf_unc_crit_async",
    "bmap_cond",
    "bmap_cond_sph",
    "bmap_unc",
    "mle_cond",
    "mle_unc",
    "mle_unc_async_relax",
    "mle_unc_async_strict",
    "music",
    # cmf
    "CMF_OLS_correl",
    "DAMAS_MI",
    "cmf_nnls_lh",
    "lawson_hanson",
    # gridless
    "gridless_cmf",
    "gridless_cond",
    # sourcemodels
    "freefield",
    "freefield2D",
    "freefield_sh",
    "freefield_sph_dictionary",
    "pw_rigid_sphere",
    # spectral
    "STFT",
    "stft",
    # utils
    "LS_powers",
    "circular_array",
    "generate_correlated_sources",
    "generate_noise",
    "generate_source",
    "grid3D",
    "normalize",
    "scm",
    "speed_of_sound",
    "square_array",
    "wavenumber",
]
