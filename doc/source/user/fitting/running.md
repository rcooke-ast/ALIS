# Running from the command line

How to run a fit with `run_alis`, change its settings, and read the files it writes.

% Sources: alis/scripts/run_alis.py (its parser and console_entry); alis/load.py
% (apply_cli_settings, load_subpixels' warnings); alis/save.py, report.py,
% outputs.py, plot.py and plotscript.py; alis/bundle.py (unsupported, the defaults
% of --pack and --extract); alis/gpu.py; alis/shared_arrays.py; alis/config.py; runs
% of examples/metal_line_abs; WF §2.1, §4, §4.2 and §5, where the code agrees.

## A run

```console
cd examples/metal_line_abs/model
run_alis fit_spectra.mod
```

Run `run_alis` from the folder that the model's data paths start from: here, the
model's `run datadirc ../data/` takes ALIS to the example's spectrum. ALIS prints
the χ² of each iteration, with the model as it stands, then why the fit stopped,
then each file it writes:

```text
ITERATION       1    CHI-SQUARED =  476.0081133  DOF =  360  (REDUCED = 1.322245)
...
ITERATION       6    CHI-SQUARED =  357.8745949  DOF =  360  (REDUCED = 0.994096)
```

`-v 1` prints each iteration's χ² without the model, and `-q` only warnings and
errors.
`run_alis` exits with status 0 when the fit ends, and 1 when ALIS stops with an
error, so that a script can tell them apart.

## Changing a setting

`--set` takes a whole setting, as a model file writes it, and beats the model's:

```console
run_alis --set 'chisq atol 1.0E-04' --set 'run ncpus 4' fit_spectra.mod
```

The best-fit model records each setting that the command line changed. The short
options (`-c` for the CPUs, `-p` for the plots, `-q`, and others) are on
[Command line](../reference/command-line.md), and every setting on
[Settings](../reference/settings.md).

## Projects

A project (`.model`), the file that the GUI saves, runs as a model does:

```console
run_alis first_fit.model
```

Its run goes back into the project, in place of its latest one, with where and when
it ran. The project's own copy of the atomic table is used, so that the result does
not depend on the computer.

- `run_alis --pack fit_spectra.mod` makes a project, `fit_spectra.model`, from a
  model and the files it reads.
- `run_alis --extract first_fit.model` writes the project out as plain files, its
  model, snips and latest outputs, into a folder of its name (`first_fit/`), or
  the folder given after it.
- A blinded project keeps its blinded values hidden, and `run_alis` prints none of
  them. `--extract` writes each as `BLIND`, so the extracted model runs only once
  the project is unblinded.

A project cannot run simulations (`sim random`, `sim perturb`, `sim beginfrom`),
`generate data`, or a data line that reads another file (`lsffile`, a
`systematics=` file). ALIS then says why:

```alis-message
[ERROR]   :: This bundle cannot be run as it is, because:
             …
             Extract it first (run_alis --extract) and run the plain model.
```

Extract it, and run the plain model.

## The outputs

| File | Setting | What it holds |
|---|---|---|
| `fit_spectra.mod.out` | `out model` (True) | The best fit, as a model file: its settings, data lines and model, then each parameter's error, the χ², the degrees of freedom, the iterations and why the fit stopped. It can start the next fit. Each data line records its `bufferpix` and `nsubpixel`, so that the next fit reads the same pixels on the same sub-pixels. |
| `OI_SiII_fit.dat`, beside each data file | `out fits` | Four columns: the wavelength, the flux, the error and the best-fit model. A pixel read but not fitted has the model −9.999999999E+09. |
| the file it names | `out covar` | The covariance matrix of the free parameters, and a picture of it as a `.png`. |
| `fit_spectra.mod.report` | `out report` (True) | Each snip's χ², reduced χ² and runs test, flagging any beyond `out reportsig` σ (3). |
| the PDF it names | `out plots` | The plots. |
| `fit_spectra.mod.plot.py` | `plotscript format` | A script that draws the fit ([below](#plots)). |

`out modelname` names the best-fit model, and `out overwrite True` (or `-w`) writes
over earlier outputs without asking. The convergence check's file is on
[Synthetic data and simulations](simulations.md).

## Plots

- At the end of a run, ALIS shows the data and the best fit in a window, with
  `plot dims` panels (`-p 2x2`). `-p 0` shows none.
- `out plots fit.pdf` saves them to a PDF.
- `-j` plots the data and the starting model, without fitting.
- `plotscript format metals` (or `DH`) writes a matplotlib script,
  `<model>.mod.plot.py`, which draws the fit from the `_fit.dat` files: run the fit
  with `out fits True`, then the script, and edit it to make a figure. The other
  `plotscript` settings set its velocity range, size and fonts.

The GUI's [Figure](../gui/figure.md) tab makes such figures interactively.

## CPUs and GPUs

`run ncpus` sets the CPUs that compute the fit's derivatives: −1 (the default) is
all bar one.

A GPU needs the `gpu` extra and the CUDA toolkit ([Installing](../start/installing.md)).
`run ngpus N` asks for N GPUs, and `run backend` decides between them and the CPUs:

| `run backend` | What it does |
|---|---|
| `auto` (the default) | The CPUs, unless `run ngpus` is above 0: then ALIS times one step of the fit on each and keeps the faster. |
| `cpu` | The CPUs. |
| `gpu` | The GPUs: `run ngpus` of them, or all. |

A GPU is not always faster: it depends on the model, and on the GPUs against the
CPUs. Only `voigt` runs on a GPU, in groups of at least `run gputhresh` (10000)
sub-pixels × profiles. The GPU and the CPU agree to 10⁻¹², not to the last digit,
so keep one backend (`cpu` or `gpu`) for work that must repeat exactly. Where no
GPU is usable, ALIS warns, and fits on the CPUs:

```alis-message
[WARNING] :: … was requested but no GPU is usable: …
```

## Memory

With `run shmem True` (the default), the workers share ALIS's read-only arrays
through shared memory (`/dev/shm` on Linux), not a copy each. Where `/dev/shm` is
small, as in a container (64 MB by default), set `run shmem False`. If ALIS cannot
make the shared memory, it warns, and carries on without it:

```alis-message
[WARNING] :: Could not use shared memory for the derivative payload (…);
             falling back to sending it with each chunk. Set 'run shmem False' to silence this.
```

## The sub-pixels

ALIS computes each profile on sub-pixels, finer than the data's pixels, before it
convolves the model with the instrument's resolution. Two numbers set them, by one
convention: a name that counts sub-pixels per pixel begins `nsubpixel`, and one
that counts them across a profile's standard deviation σ begins `nsubsigma`.

- `run nsubsigma` (5) is how many sub-pixels each profile should have across its σ.
  From it, ALIS works out each snip's sub-pixels per pixel, its `nsubpixel`, from
  the narrowest profile at the start of the fit. A data line may give its own
  `nsubsigma=`.
- `run nsubpixel_min` (10) and `run nsubpixel_max` (21) bound each snip's
  `nsubpixel`.
- A data line's `nsubpixel=` is used as given. The best-fit model writes it on each
  data line, so that the next fit uses the same sub-pixels.

ALIS warns where a profile has fewer than its `nsubsigma` across its σ:

```alis-message
[WARNING] :: Too few sub-pixels are recorded for … snip… to give each profile … across its standard deviation.
             …
             Remove nsubpixel= from a data line to work its sub-pixels out again.
```

A data line records too few: remove its `nsubpixel=`, and ALIS works them out again.

```alis-message
[WARNING] :: nsubpixel_max (…) leaves … snip… with too few sub-pixels to give each profile … across its standard deviation.
             …
             Raise 'run nsubpixel_max' to … to give them.
```

`nsubpixel_max` caps them: raise it to the number the warning gives.

```alis-message
[WARNING] :: The best fit asks for more sub-pixels than the fit used for … snip…, to give each profile … across its standard deviation.
             …
             A fit started from this best fit, with its sub-pixels worked out again (nsubpixel= removed from the .mod.out's data lines), uses them.
```

The best fit is narrower than the start: fit again from the `.mod.out`, with
`nsubpixel=` removed from its data lines.
