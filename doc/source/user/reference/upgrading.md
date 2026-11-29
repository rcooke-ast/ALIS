# Upgrading from ALIS v1

What has changed for a user of ALIS v1: renamed and removed settings, new defaults and
behaviours, and the GUI.

% Sources: CHANGELOG.md; alis/config.py (RENAMED_SETTINGS, REMOVED_SETTINGS and
% RENAMED_DATA_KEYWORDS, read by the alis-renamed directive; ArgFlag's defaults);
% alis/load.py (load_settings, set_params, load_atomic, load_data); pyproject.toml;
% runs of examples/metal_line_abs.

A model file of ALIS v1 runs in ALIS v2 as it is, unless it uses a name below. ALIS
then stops, and says what to write instead.

## Renamed and removed

```{alis-renamed}
```

In the GUI, a model with one of these names is a problem of the model, and the GUI
offers to rename or remove the line.

## What works differently

- **No `settings.alis`.** ALIS's defaults live in ALIS itself:
  `run_alis --list-settings` prints them, and [Settings](settings.md) describes each.
  A model file's own settings are its settings file.
- **The command line beats the model file.** An option, or `--set`, wins over the
  model's line for the same setting, and the best-fit model records it
  ([Running from the command line](../fitting/running.md#changing-a-setting)).
- **Exit status 1 after an error,** so that a script can tell a failed run from a
  finished one.
- **The atomic table is `atomic.ecsv`,** a plain-text table. A table of your own in the
  old `.xml` form is still read, with a warning, and converts to the new one
  ([Atomic data](atomic-data.md#a-table-of-your-own)).
- **A label such as `1e4` is refused.** Write an exponent with its sign, `1.0E+04`
  ([Parameters](../fitting/model-file.md#parameters)).
- **`loadall=True` is the old form of `loadrange=all`,** and ALIS warns.
- **New defaults:** `run blind False` (a model that does not ask for blinding is not
  blinded); `run nsubpixel_min 10`; `chisq miniter 5`.
- **The sub-pixels** follow one convention of names, and a best-fit model records each
  data line's sub-pixels per pixel (`nsubpixel=`) and pixels read (`bufferpix=`), so
  that the next fit uses the same ([The sub-pixels](../fitting/running.md#the-sub-pixels)).
- **`lsfspline`'s first value** is the FWHM (km/s) of the Gaussian that smooths its
  knots; in ALIS v1 it was √2 σ. Multiply an old value by 1.665 to keep its kernel
  ([Resolution](functions/resolution.md#lsfspline)).
- **Python 3.13** or later.

## What is new

- **The GUI** (`alis`): prepare a fit from your spectra, cut its snips, build its
  components, run it and make its figures, in place of cutting snips and writing the
  model by hand ([The GUI at a glance](../gui/overview.md)).
- **Projects** (`.model`), which hold a fit, its data and its runs in one file, and run
  from the command line too ([Projects](../fitting/running.md#projects)).
- **A fit's report** (`.mod.report`), its χ² and runs test by snip.
- **GPUs**, for the derivatives of a fit with many `voigt` lines
  ([CPUs and GPUs](../fitting/running.md#cpus-and-gpus)).

## What was removed

- **onefits** (`out onefits`, and `run_alis file.fits`), an experimental single-file
  format that no longer worked.
- **`iterate model`** and **a systematics module of your own**, which could not run on
  Python 3. The built-in systematics routine, `continuumpoly`, remains
  ([Systematics](../fitting/simulations.md#systematics)).
