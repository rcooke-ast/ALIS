# Synthetic data and simulations

How to make synthetic spectra from a model, and how to test a fit with simulations and
convergence checks.

% Sources: alis/save.py (save_modelfits, for generated data); alis/load.py
% (load_data, for generated data); alis/main.py (the convergence check, sim repeat,
% sim beginfrom); alis/simulate.py (perturb, sim_random, sim_systematics,
% syst_continuumpoly); alis/convergence.py; alis/config.py (the generate and sim
% settings); alis/functions/random.py; examples/generate, examples/random and runs
% of examples/metal_line_abs; WF §3 and §6, where the code agrees.

## Synthetic data

With `generate data True`, ALIS writes a spectrum of the model in place of fitting
it, at each data line's wavelengths. This is how the spectrum of
[Your first fit](../start/first-fit.md) was made, by
`examples/metal_line_abs/model/generate_spectra.mod`:

```alis
generate data True
generate overwrite True
generate pixelsize 2.5
generate peaksnr 20
generate skyfrac 0.02
out fits True
```

- `out fits True` writes the spectrum, to the file that the data line names.
- If that file does not exist, or `generate overwrite` is True, ALIS makes the
  wavelengths: from the data line's `loadrange`, or its `fitrange`, one pixel every
  `generate pixelsize` (km/s, or Å with `bintype=A`).
- If the file exists and `generate overwrite` is False, ALIS takes its wavelengths
  and its errors, and writes the spectrum beside it, as `<name>_model.dat`.
- `generate peaksnr` is the signal-to-noise ratio at the model's peak, and `generate
  skyfrac` the sky's noise as a fraction of the peak, which must be less than
  1/`peaksnr`. The noise is drawn from the error of each pixel.

The file has four columns: the wavelength, the flux, the error and the model without
noise. With `generate peaksnr` 0, there is no noise, and the model is in the fourth
column alone: [`examples/generate`](examples.md#generate) makes such a file.

## Is the fit the best one?

A fit can stop in a local minimum, near its start, rather than at the best fit
([Troubleshooting](troubleshooting.md)). ALIS has three ways to test it.

### The convergence check

With `run convergence True`, ALIS fits again from the best fit, with its tolerances
ten times tighter. The fit has converged if no parameter moves by more than `run
convcriteria` (0.2) of its 1σ error; the best fit is then the check's. If some do
move, ALIS says how many, and `run convnostop True` tightens the tolerances again,
until they do not.

`out convtest`, set to any name, also writes `<model>.convY` if the fit converged or
`<model>.convN` if not, both empty, and `<model>.mod.out.conv`, each parameter's
move, in units of its error.

### Restarts from the covariance

`sim perturb N` fits the model again N times, each from a start drawn from a fit's
covariance matrix. Each value moves by at most `sim maxperturb` (0.1) of itself.

- After the fit, in one run: `run_alis --set 'sim perturb 10' fit_spectra.mod`. The
  starts are drawn about the model's own starting values, with the fit's covariance.
- From a fit made earlier: `sim beginfrom` names the fit's model, and its covariance
  matrix must be beside it, under the same name with `.covar` added. Run that model
  itself, so that the starts are drawn about its best fit:

  ```console
  run_alis --set 'out covar fit_spectra.mod.out.covar' fit_spectra.mod
  run_alis --set 'sim beginfrom fit_spectra.mod.out' --set 'sim perturb 10' fit_spectra.mod.out
  ```

Each restart's best fit is written in the folder `sim dirname` (`sims`), as
`<model>.out.perturb0`, `perturb1`, and so on. `<model>.out.perturb_0-10` holds the
starts on its first line, then each restart's best fit, a line each.

The restarts are drawn about the starting values of the model that is run: run a
fit's `.mod.out` to draw them about its best fit.

### A start drawn at random

The `random` function draws a parameter's start afresh on each run, and a link gives
it to the model. In [`examples/random`](examples.md#random), the ratio of Si II to O I starts anywhere
between −2 and 0:

```alis
model read
  fix voigt temperature True
  emission
    legendre 1.0 0.01 0.01 scale=[1.0,1.0,1.0] specid=0
  absorption
    voigt ion=16O_I 14.0 0.0 1.0da 8000TA specid=0
    voigt ion=28Si_II/16O_I -1.0rat specid=0
    random -1.0ratrand command=uniform(-2.0,0.0) blind=False
model end
link read
  rat(ratrand) = ratrand
link end
```

Two runs of it started at χ² 539.7 and 534.6, and both ended at 406.3603.
`sim repeat N` runs the whole fit N times in one command, writing
`<model>.out.REPEAT000`, `REPEAT001`, and so on. With `sim repeat`, give each line
every keyword it needs: from the second fit on, a keyword that a line leaves out
takes the value that the last line of its function gave.

[Model functions](../reference/functions/index.md) describes `random`. The GUI's
**Convergence check…** and **Random restarts…** do the same from the
[Fit](../gui/fit.md) tab.

## Random realisations

`sim random N` fits N simulated spectra: the best fit, with noise drawn from each
pixel's error. It runs after the fit, or from the fit that `sim beginfrom` names.

```console
run_alis --set 'sim random 100' fit_spectra.mod
```

- Each realisation starts from values drawn about the model's starting values with
  the covariance (`sim newstart` True), or from those values themselves (False). As
  for restarts, run a fit's `.mod.out` to start about its best fit.
- `sim edgecut` (4) leaves this many σ of the resolution out at each snip's edges.
- Each realisation's best fit is written in `sims`, as `<model>.out.rand0`, `rand1`
  and so on, from `sim startid` (0). `<model>.out.rand_0-100` holds the starts on its
  first line, then each best fit, a line each.

ALIS then says whether the realisations agree with the best fit, and writes it to
`<model>.out.converge`: each free parameter agrees if it is within `sim
convergesig` (3) of its error, either in every realisation (`sim convergetest
maxdev`) or in their scatter (`scatter`). The spread includes the noise, as well as
the start.

## Systematics

With `sim random`, `sim systematics True` fits each realisation's continuum again
before the realisation is fitted, so that the spread includes the error of placing
the continuum. A data line says how, with `systematics=` and `systmodule=`:

```alis
OI_SiII_syst.dat specid=0 fitrange=[1301.0,1305.0] resolution=vfwhm(7.0VA) columns=[wave,flux,error,systematics] systematics=columns systmodule=continuumpoly
```

- `continuumpoly` (or `default`), the routine ALIS has, fits a polynomial to the
  pixels that the `systematics` column marks: −1 for a pixel left out, and the
  polynomial's order for a pixel of the continuum.
- `sim systmodule continuumpoly` gives it to the data lines that name none. A data
  line with neither is left as it is, and ALIS says so.

Each realisation is then written in `sims` as `<model>.out.syst0`, `syst1` and so
on, beside its `rand` file, and `<model>.out.syst_0-100` gathers them.
