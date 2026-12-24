# acosolo
ACOustical SOurce Localization with Optimization methods

Implementations of some optimization (or sparsity) based methods for source localization:

* Beamforming, Maximum likelihood for one source [1]
* An optimized implementation of CMF [2]
* Gridless methods, for the conditional  [3] (estimation of the powers of random sources) of
unconditional [4] models (estimation of the amplitudes of deterministic sources)
* Greedy localization of correlated sources [5]
* Maximum likelihood for the localization of a source with asynhronous arrays [6]


What you will **not** find here:

* beamforming with formulations I, II, or any combination which is not IV for the position and III for the power, the only efficient one (in the statistical sense)
* DAMAS, which converges very slowly to the solution of CMF
* gridless versions of (HR)-CLEAN-SC, which are not as accurate as COMET2
* methods that assume a particular form of the source model (e.g. far-field sources, etc.)


## Installation

### Python

Requirements: Python ≥ 3.11, NumPy ≥ 1.23.2 and SciPy ≥ 1.12 (installed automatically).
The demos also need Matplotlib.

**To use the package**, install it directly from GitHub:

```bash
pip install git+https://github.com/gilleschardon/acosolo
```

**To modify the code**, clone the repository and install it in editable mode,
so that your changes are used without reinstalling:

```bash
git clone https://github.com/gilleschardon/acosolo.git
cd acosolo
python -m venv .venv                  # optional: a dedicated environment
source .venv/bin/activate             # on Windows: .venv\Scripts\activate
pip install -e ".[test,examples]"     # also installs pytest and matplotlib
```

Check the installation:

```bash
python -c "import acosolo; print(acosolo.__version__)"
python -m pytest                      # from the repository root
```

To uninstall: `pip uninstall acosolo`.

### MATLAB

No installation is needed: add the `matlab` folder (the one containing
`+acosolo`) to the MATLAB path,

```matlab
addpath('/path/to/acosolo/matlab')
```

and call the functions with their package prefix, e.g.
`acosolo.sourcemodels.freefield(...)`.

## Usage (Python)

```python
import acosolo
from acosolo import freefield, square_array, cmf_nnls_lh

PX = square_array(1.0, 8)                       # 8 x 8 planar array
k = 2 * 3.14159 * 1000 / 343                    # 1 kHz
Xg, dims = acosolo.grid3D([-1, -1, 2], [1, 1, 2], 0.05)
G = freefield(PX, Xg, k)                        # steering matrix
```

The main functions are available at the top level (`acosolo.freefield`,
`acosolo.cmf_nnls_lh`, ...) and in their submodules (`acosolo.beamforming`,
`acosolo.cmf`, `acosolo.gridless`, `acosolo.sourcemodels`, `acosolo.utils`).

Layout: the package is in `python/src/acosolo`, the tests in `python/tests`,
the demos in `python/examples`.

## Demo scripts

Python demos are in `python/examples/` (they need `matplotlib`), MATLAB demos in `matlab/`:

* `DEMO_BF.py/m`: demonstration of beamforming with synchronous or asynchronous arrays, using simulated data
* `DEMO_cmf_nnls.py/m`: demonstration of CMF, with experimental data
* `DEMO_gridless.py/m`: gridless source localization, with experimental data
* `DEMO_CMF_OLS.py/m`: localization of correlated sources, with simulated data


Author: G. Chardon

References :

* [1] G. Chardon, Theoretical analysis of beamforming steering vector formulations for acoustic source localization, Journal of Sound and Vibration, 2022
* [2] G. Chardon, J. Picheral, F. Ollivier, Theoretical analysis of the DAMAS algorithm and efficient implementation of the Covariance Matrix Fitting method for large-scale problems, Journal of Sound and Vibration, 2021
* [3] G. Chardon, Gridless covariance matrix fitting methods for three dimensional acoustical source localization, Journal of Sound and Vibration, 2023
* [4] G. Chardon, U. Boureau, Gridless three-dimensional compressive beamforming with the Sliding Frank-Wolfe algorithm, The Journal of the Acoustical Society of America, 2021
* [5] G. Chardon, F. Ollivier, J. Picheral, Localization of sparse and coherent sources by Orthogonal Least Squares, Journal of the Acoustical Society of America, 2019
* [6] G. Chardon, Maximum likelihood estimators and Cramér-Rao bounds for the localization of an acoustical source with asynchronous arrays, under review
