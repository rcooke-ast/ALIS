# Emission and continuum

The functions that emit light or model the continuum: their parameters, defaults, limits
and keywords.

% Sources: alis/functions/constant.py, linear.py, polynomial.py, legendre.py,
% chebyshev.py, spline.py, powerlaw.py, brokenpowerlaw.py, gaussian.py,
% lineemission.py and thar.py (their attributes, read by the alis-function
% directive; parin and call_CPU); examples/ (one for each, where there is one).

Lines under `emission` are added together; `constant` also serves as the zero level,
under `zerolevel`. x is the wavelength, in Å.

## constant

A constant: the continuum of a normalised spectrum, or the zero level.

```{alis-function} constant
```

```alis
emission
  constant 1.0 specid=0
zerolevel
  constant 0.0 specid=0
```

## linear

A straight line: `intercept` + `gradient` · x.

```{alis-function} linear
```

```alis
emission
  linear 1.0 0.0 specid=0
```

## polynomial, legendre and chebyshev

A polynomial, or a series of Legendre or Chebyshev polynomials, for a continuum. A line
gives one coefficient per order, from the constant up, as many as it needs:
`legendre 1.0 0.01 0.01` is of order 2. `scale=[1.0,1.0,1.0]` multiplies each
coefficient, so that they are of a size the fit handles well. The series run over the
snip's wavelengths; `legendre`'s `min=` and `max=` set that range instead, so that
several snips, or several spectra, can share one continuum.

```{alis-function} polynomial
```

```{alis-function} legendre
```

```{alis-function} chebyshev
```

```alis
emission
  legendre 1.0 0.01 0.01 scale=[1.0,1.0,1.0] specid=0
```

```alis
emission
  polynomial 1.0 0.0 specid=0
```

```alis
emission
  chebyshev 1.0 0.0 0.0 specid=0
```

## spline

A spline through knots: a line gives the flux at each knot, as many as it needs. The
knots' wavelengths are the keyword `locations` (Å), or, without it, evenly spaced
between `wavemin` and `wavemax` (by default, the snip's ends). `k` is the spline's
degree.

```{alis-function} spline
```

```alis
emission
  spline 1.0 1.0 1.0 1.0 1.0 specid=0
```

## powerlaw and brokenpowerlaw

A power law, `coefficient` · x<sup>`index`</sup>; and a broken power law, which goes
as x<sup>−`blueindex`</sup> below `location` (Å) and x<sup>−`redindex`</sup> above
it, `strength` setting how sharply it turns.

```{alis-function} powerlaw
```

```{alis-function} brokenpowerlaw
```

```alis
emission
  powerlaw 1.0 0.2 specid=0
```

```alis
emission
  brokenpowerlaw 1.0 0.0 0.0 1303.0LOC 10000.0STR specid=0
```

## gaussian, gaussianconst and gaussianconsthelium

An emission line as a Gaussian, at the rest wavelength `wave` (Å): its `amplitude`,
its `redshift`, and its `dispersion`, σ in km/s. `IntFlux=True` makes the amplitude
the line's integrated flux. `gaussianconst` adds a constant `offset`, and
`gaussianconsthelium` gives helium's lines together: the two strong lines near 10833
Å, with the weak one (`amplitude2`) and those at 3889 and 3188 Å as fractions of them.

```{alis-function} gaussian
```

```{alis-function} gaussianconst
```

```{alis-function} gaussianconsthelium
```

```alis
emission
  gaussian 10.0ha 0.0za 30.0ba wave=6563.0 specid=0
  gaussian 3.0nii 0.0za 30.0ba wave=6584.0 specid=0
```

```alis
emission
  gaussianconst 1.0 10.0 0.0 30.0 wave=6563.0 specid=0
  gaussianconsthelium 1.0 10.0 0.0 30.0 0.1 0.1 0.1 specid=0
```

## lineemission

An ion's emission line, with the widths a `voigt` line has: its integrated flux
(log₁₀, or linear with `logF=False`), z, the turbulent b, the temperature, and a
collision frequency, `ColFreq`, for its collisional width. `ion=` names the ion and
its line, as `1H_I_6563.0`.

```{alis-function} lineemission
```

```alis
emission
  lineemission ion=1H_I_6563.0 14.0 0.0ra 5.0da 8000.0TA 1.0E+12 specid=0
```

## thar

A Gaussian line at a wavelength, for a lamp's arc lines: its `amplitude`, its
`centre` (Å) and its `fwhm` (Å).

`thar` cannot be used yet: ALIS stops with an error when it works out the sub-pixels
of a model that has it.

```{alis-function} thar
```

```text
emission
  thar 100.0 1302.2 0.05 specid=0
```
