# Examples

The examples that come with ALIS: what each one shows, its model, and how to run it.

% Sources: examples/ (each example's models and data, and the READMEs of
% metal_line_abs and lls); doc/source/_ext/alisdoc_tables.py (examples_table, which
% reads the functions each example's models use); tests/manifest.py (the regression
% cases, whose models this page includes); doc/source/screenshots.py (the figure);
% runs of every example's models on a copy of examples/.

Each example fits a synthetic spectrum that ALIS made, so that you can see how a
model is written in a model file ([The model file](model-file.md)), and what ALIS
makes of it. Each one fits in seconds.

## Running an example

The examples are in ALIS's repository, in its folder `examples/`
([Installing](../start/installing.md) says how to get them). Each has a folder
`model/`, with its models, and a folder `data/`, with its spectra. Run a model in
`model/`:

```console
cd examples/metal_line_abs/model
run_alis fit_spectra.mod
```

ALIS writes the results beside the model, and the best fit beside the spectrum, in
`data/` ([Running from the command line](running.md#the-outputs)).

Most examples also have the model that made their spectrum, `generate_spectra.mod`
([Synthetic data](simulations.md#synthetic-data)). Run it before the fit to make the
spectrum again: it writes over the one in `data/`, with new noise, so the fit's
numbers then change a little.

## The examples

Each function is described on [Model functions](../reference/functions/index.md).

```{alis-examples}
metal_line_abs: Two absorption lines of one cloud, O I 1302 and Si II 1304; also a column density on a linear scale, and the temperature fitted.
CNabs: Lines of the CN molecule, whose levels are tied together by their excitation temperature.
lls: A Lyman limit system: H I's Lyman series and its absorption beyond the Lyman limit.
summed_coldens: Five components of H I, fitted for their total column density.
splineabs: Absorption lines whose profile is a spline, not a Voigt profile.
lineemission: An emission line of H I, Hα, with a Voigt profile.
emission_line_ratio: Two emission lines, Hα and [N II], and the ratio of their amplitudes.
polynomial: A continuum that is a polynomial.
chebyshev: A continuum of Chebyshev polynomials.
powerlaw: A continuum that is a power law.
brokenpowerlaw: A continuum that is a broken power law.
tophat: A continuum with a step.
spline: A continuum that is a spline, with absorption lines whose profile is a spline too.
vsigma: A resolution given by its σ, not its FWHM.
voigtconv: A resolution that is a Voigt profile.
lsf_multigauss: A resolution of two Gaussians.
lsf_spline: A resolution whose shape is fitted, as a spline.
lsf_file: A spectrum made with a line spread function read from a file, and fitted with a FWHM in Å.
lsf_hst: The line spread function of a spectrograph of the Hubble Space Telescope.
random: A parameter whose start is drawn at random on each run.
blind: Blinding: one line's values hidden, another's written with an offset.
generate: A synthetic spectrum with no noise.
```

## Absorption lines

### metal_line_abs

O I 1302 and Si II 1304, absorbed by one cloud at redshift 0, on a continuum: the
example of [Your first fit](../start/first-fit.md). Each line is a Voigt profile
(`voigt`) with its own log N and redshift. The two share their b (the label `da`)
and their temperature (`TA`), fixed at 8000 K.

```{literalinclude} ../../../../examples/metal_line_abs/model/fit_spectra.mod
:language: alis
:caption: fit_spectra.mod
```

The fit, drawn by the script that `plotscript format metals` writes
([Plots](running.md#plots)), with its residuals:

```{image} /_static/screenshots/example-metal-line-abs.png
:alt: The fit of metal_line_abs: O I 1302 and Si II 1304 against velocity, the data as steps and the model through them, with the residuals below each.
```

`fit_spectra_linear.mod` gives O I's column density as a number, in units of
10¹⁴ cm⁻² (`logN=False`, `ColDensScale=1.0E14`), not as its log. Its spectrum is
`OI_SiII_linear.dat`, and it has no generate model.

```{literalinclude} ../../../../examples/metal_line_abs/model/fit_spectra_linear.mod
:language: alis
:caption: fit_spectra_linear.mod
```

`fit_spectra_thermal.mod` fits the temperature too. O and Si have different masses,
so their two widths tell the thermal part of b from the turbulent part. Its
spectrum, `OI_SiII_thermal.dat`, is made by `generate_spectra_thermal.mod`, at a
resolution of 3 km/s.

```{literalinclude} ../../../../examples/metal_line_abs/model/fit_spectra_thermal.mod
:language: alis
:caption: fit_spectra_thermal.mod
```

### CNabs

Three lines of the CN molecule at 3875 Å, from its two lowest rotational levels.
The links give the levels the column densities of a gas at one excitation
temperature, the `variable` `t01`, which starts at 2.7 K, so that the fit measures
that temperature.

```{literalinclude} ../../../../examples/CNabs/model/fit_spectra.mod
:language: alis
:caption: fit_spectra.mod
```

### lls

A Lyman limit system: H I with a column density of 10¹⁷ cm⁻², fitted between 905
and 920 Å. Its Lyman series (`voigt`) and its absorption beyond the Lyman limit
(`phionxs`) share their column density (`cd`) and redshift (`rd`).

```{literalinclude} ../../../../examples/lls/model/fit_spectra.mod
:language: alis
:caption: fit_spectra.mod
```

### summed_coldens

Five components of H I Lyα, fitted for their total column density, the `variable`
`nf`. A link makes the first component's column density the total less the other
four's, and another keeps the second component at a fixed offset in redshift from
the first.

Its generate model is `generate_data.mod`. It does not write over the spectrum: it
takes the spectrum's wavelengths and errors, and writes the new one beside it, as
`summed_coldens_H_I_1215_model.dat`.

```{literalinclude} ../../../../examples/summed_coldens/model/fit_spectra.mod
:language: alis
:caption: fit_spectra.mod
```

### splineabs

O I and Si II, each with an optical depth that follows a spline through nine knots
(`splineabs`), in place of a Voigt profile. `fit_spectra_linear.mod` gives O I's
total column density as a number, in units of 10¹³ cm⁻² (`logN=False`), and fits
the spectrum `OI_SiII_linear.dat`, which has no generate model.

```{literalinclude} ../../../../examples/splineabs/model/fit_spectra.mod
:language: alis
:caption: fit_spectra.mod
```

```{literalinclude} ../../../../examples/splineabs/model/fit_spectra_linear.mod
:language: alis
:caption: fit_spectra_linear.mod
```

## Emission lines

### lineemission

An emission line of hydrogen, Hα, with the widths of a Voigt profile
(`lineemission`): its integrated flux, its redshift, its b, its temperature (fixed),
and a collision frequency.

```{literalinclude} ../../../../examples/lineemission/model/fit_spectra.mod
:language: alis
:caption: fit_spectra.mod
```

### emission_line_ratio

Hα and [N II] 6584, each a Gaussian (`gaussian`), sharing their redshift (`za`) and
width (`ba`). The spectrum has Hα alone: `lim gaussian amplitude None,None` lets
[N II]'s amplitude go below 0, so that the fit measures it about 0, with its error.

`fit_spectra_ratio.mod` fits the ratio of the two amplitudes instead: the `variable`
`ratio`, with a link that makes [N II]'s amplitude the ratio times Hα's. Its
spectrum, `HaNII_ratio.dat`, has no generate model, and the generate model of the
first makes Hα alone.

```{literalinclude} ../../../../examples/emission_line_ratio/model/fit_spectra.mod
:language: alis
:caption: fit_spectra.mod
```

```{literalinclude} ../../../../examples/emission_line_ratio/model/fit_spectra_ratio.mod
:language: alis
:caption: fit_spectra_ratio.mod
```

## The continuum

These examples fit O I and Si II, as `metal_line_abs` does, on a continuum of
another shape ([Emission and continuum](../reference/functions/emission.md)).

### polynomial

A polynomial with two coefficients (`polynomial`): a straight line.

```{literalinclude} ../../../../examples/polynomial/model/fit_spectra.mod
:language: alis
:caption: fit_spectra.mod
```

### chebyshev

Chebyshev polynomials, with three coefficients (`chebyshev`).

```{literalinclude} ../../../../examples/chebyshev/model/fit_spectra.mod
:language: alis
:caption: fit_spectra.mod
```

### powerlaw

A power law (`powerlaw`).

```{literalinclude} ../../../../examples/powerlaw/model/fit_spectra.mod
:language: alis
:caption: fit_spectra.mod
```

### brokenpowerlaw

A broken power law (`brokenpowerlaw`), which turns at 1303 Å. Where it turns, and
how sharply, are fixed (`LOC`, `STR`).

```{literalinclude} ../../../../examples/brokenpowerlaw/model/fit_spectra.mod
:language: alis
:caption: fit_spectra.mod
```

### tophat

A step (`tophat`, under `emission`): a level, and a height added to it over 3 Å
about 1303 Å. The step's centre and width are fixed (`CENT`, `WID`).

```{literalinclude} ../../../../examples/tophat/model/fit_spectra.mod
:language: alis
:caption: fit_spectra.mod
```

### spline

A spline through five knots (`spline`). `fit_spectra_splineContAbs.mod` gives the
lines a spline profile too (`splineabs`), and fits the spectrum
`OI_SiII_SplineAbs.dat`, which has no generate model.

```{literalinclude} ../../../../examples/spline/model/fit_spectra_splineCont.mod
:language: alis
:caption: fit_spectra_splineCont.mod
```

```{literalinclude} ../../../../examples/spline/model/fit_spectra_splineContAbs.mod
:language: alis
:caption: fit_spectra_splineContAbs.mod
```

## The instrument's resolution

These examples fit O I and Si II with another resolution, given on the data line
([Instrumental resolution](../reference/functions/resolution.md)).

### vsigma

A Gaussian given by its σ in km/s (`vsigma`), not its FWHM.

```{literalinclude} ../../../../examples/vsigma/model/fit_spectra.mod
:language: alis
:caption: fit_spectra.mod
```

### voigtconv

A Voigt profile (`voigtconv`): its σ fixed at 7 km/s, and its damping fitted.

```{literalinclude} ../../../../examples/voigtconv/model/fit_spectra.mod
:language: alis
:caption: fit_spectra.mod
```

### lsf_multigauss

Two Gaussians (`multivfwhm`): the main one, of FWHM 7 km/s, and one of half its
height, 7 km/s from it and 3 km/s wide.

```{literalinclude} ../../../../examples/lsf_multigauss/model/fit_spectra.mod
:language: alis
:caption: fit_spectra.mod
```

### lsf_spline

A line spread function through nine knots, whose heights are fitted with the lines
(`lsfspline`): those at the ends are fixed at 0, and the one at the centre at 1. Its
generate model also writes the kernel's shape, as the spectrum `lsf_shape.dat`.

```{literalinclude} ../../../../examples/lsf_spline/model/fit_spectra.mod
:language: alis
:caption: fit_spectra.mod
```

### lsf_file

The spectrum is made with a line spread function read from a file, `test_lsf.dat`
(`lsffile`, in `generate_spectra.mod`). The fit models it as a Gaussian whose FWHM
is given in Å (`Afwhm`), which needs pixels spaced in wavelength (`run bintype A`).
`make_lsf.py`, beside the models, writes the file.

```{literalinclude} ../../../../examples/lsf_file/model/fit_spectra.mod
:language: alis
:caption: fit_spectra.mod
```

### lsf_hst

The line spread function of STIS, a spectrograph of the Hubble Space Telescope, with
its grating E140H (`lsf`). It needs linetools (`pip install linetools`). Its
generate model also writes the kernel's shape, as the spectrum `lsf_shape.dat`.

```{literalinclude} ../../../../examples/lsf_hst/model/fit_spectra.mod
:language: alis
:caption: fit_spectra.mod
```

## Parameters, blinding and synthetic data

### random

Si II's column density, relative to O I's, starts each run from a value drawn at
random between −2 and 0 (`random`, with a link).

```{literalinclude} ../../../../examples/random/model/fit_spectra.mod
:language: alis
:caption: fit_spectra.mod
```

### blind

ALIS fits both lines, but writes no value of Si II's (`blind=True`), and writes O
I's with a random offset, the same on every run (`blindrange=`, `blindseed=`). It has
no generate model.

```{literalinclude} ../../../../examples/blind/model/fit_spectra.mod
:language: alis
:caption: fit_spectra.mod
```

### generate

A model that makes a spectrum without noise (`generate peaksnr -1`), in place of
fitting one ([Synthetic data](simulations.md#synthetic-data)). It is the one example
with no fit: `run_alis generate_spectra.mod` writes `data/OI_SiII.dat`.

```{literalinclude} ../../../../examples/generate/model/generate_spectra.mod
:language: alis
:caption: generate_spectra.mod
```
