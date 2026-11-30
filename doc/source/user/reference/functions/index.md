# Model functions

Every function a model can use, with its kind and the page that describes it.

% Sources: alis/main.py (build_funcarray); alis/functions/ (each function's _parid,
% _defpar, _fixpar, _limited, _limits and _keywd, read by alisdoc.py's
% alis-function directive; base.py's shared keywords and line reader);
% alis/model_eval.py (continuum).

```{toctree}
:maxdepth: 1

absorption
emission
resolution
shifts
parameters
```

## Writing a function's line

A model line is the function's name, then its parameters in the order of its table,
each a value with its label ([Parameters](../../fitting/model-file.md#parameters)),
then its keywords, as `keyword=value`:

```alis
voigt ion=16O_I 14.0 0.0 5.0da 8000TA specid=0
```

A parameter may also be given by its name, as a keyword (`bturb=5.0da`); one that a
line leaves out takes its default. A function of the instrument's resolution or of a
shift is written on a data line instead, as `resolution=` or `shift=`, with its
parameters in brackets ([Resolution](resolution.md), [Shifts](shifts.md)).

Each function's table on its page gives its parameters, with their defaults, whether
each is fixed by default, and their limits, which `fix` and `lim` change
([Fixed and limited](../../fitting/model-file.md#fixed-and-limited)); then its
keywords, with their defaults.

## The functions

| Function | What it is | Page |
|---|---|---|
| `voigt` | An ion's absorption lines, as Voigt profiles | [Absorption](absorption.md) |
| `phionxs` | Photoionisation: absorption beyond an ion's edge | [Absorption](absorption.md) |
| `splineabs` | An ion's absorption, with an optical depth profile of knots | [Absorption](absorption.md) |
| `tophat` | A step of flux over a range of wavelengths | [Absorption](absorption.md) |
| `constant` | A constant | [Emission and continuum](emission.md) |
| `linear` | A straight line | [Emission and continuum](emission.md) |
| `polynomial` | A polynomial | [Emission and continuum](emission.md) |
| `legendre` | A series of Legendre polynomials | [Emission and continuum](emission.md) |
| `chebyshev` | A series of Chebyshev polynomials | [Emission and continuum](emission.md) |
| `spline` | A spline through knots | [Emission and continuum](emission.md) |
| `powerlaw` | A power law | [Emission and continuum](emission.md) |
| `brokenpowerlaw` | A broken power law | [Emission and continuum](emission.md) |
| `gaussian` | A Gaussian line at a rest wavelength | [Emission and continuum](emission.md) |
| `gaussianconst` | A Gaussian line on a constant | [Emission and continuum](emission.md) |
| `gaussianconsthelium` | Helium's lines, as Gaussians on a constant | [Emission and continuum](emission.md) |
| `lineemission` | An ion's emission line, with its line's natural and thermal widths | [Emission and continuum](emission.md) |
| `thar` | A Gaussian line at a wavelength, for an arc lamp | [Emission and continuum](emission.md) |
| `vfwhm` | A Gaussian, its FWHM in km/s | [Resolution](resolution.md) |
| `Afwhm` | A Gaussian, its FWHM in Å | [Resolution](resolution.md) |
| `vsigma` | A Gaussian, its σ in km/s | [Resolution](resolution.md) |
| `voigtconv` | A Voigt profile | [Resolution](resolution.md) |
| `multivfwhm` | A sum of Gaussians | [Resolution](resolution.md) |
| `lsf` | An instrument's line spread function, from linetools | [Resolution](resolution.md) |
| `lsffile` | A line spread function read from a file | [Resolution](resolution.md) |
| `lsfspline` | A line spread function drawn through knots | [Resolution](resolution.md) |
| `apod` | A Fourier-transform spectrometer's apodised line shape | [Resolution](resolution.md) |
| `vshift` | A shift in velocity | [Shifts](shifts.md) |
| `Ashift` | A shift in wavelength | [Shifts](shifts.md) |
| `vshiftscale` | A shift in velocity and a scale | [Shifts](shifts.md) |
| `polyshift` | A shift and a polynomial scale | [Shifts](shifts.md) |
| `variable` | A parameter that links use | [Parameters](parameters.md) |
| `random` | A parameter whose start is drawn at random | [Parameters](parameters.md) |

A function that ALIS does not have can be added to it: see
[Adding a model function](../../../developer/model-functions.md), in the Developer
guide.

## Keywords every function has

| Keyword | What it does |
|---|---|
| `specid` | The data the line applies to ([The model file](../../fitting/model-file.md#emission-absorption-and-the-zero-level)). |
| `continuum` | `True` adds the line to the model's continuum, which ALIS draws and writes in its outputs as the continuum. |
| `blind` | `True` hides the line's values: ALIS fits them, but neither prints nor writes them. |
| `blindrange` | `[lo,hi]`: a blinded value is written with a random offset drawn from this range. |
| `blindseed` | The seed of that offset, so that the same value is always offset the same way. |

With `sim repeat`, which loads the model again for each fit, give each line every
keyword it needs: from the second fit, a keyword that a line leaves out takes the value
that the last line of its function gave
([Synthetic data and simulations](../../fitting/simulations.md)).
