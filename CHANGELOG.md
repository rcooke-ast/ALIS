# Changelog

All notable changes to ALIS are documented in this file.

The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

<!-- The documentation's Changelog page includes this file from the next line. -->

## [Unreleased]

ALIS 2.0.0, the second version of ALIS. A fit is still a model file, run with
`run_alis`, and a model file of ALIS v1 runs as it is, unless it uses a setting
that was renamed or removed (the documentation's page Upgrading from ALIS v1). New
are a GUI that prepares, runs and inspects fits, projects that hold a fit in one
file, and the documentation's site.

### Added

- **The GUI**, opened with the command `alis` (the `gui` extra: PySide6, qtpy and
  pyqtgraph). It prepares a fit from your spectra, runs it and makes its figures,
  with the model file in view:
  - **projects:** New project… reads your spectra, with the role of each column; a
    project is saved in one file (below), with autosave and a recovery copy; Open a
    fit (.mod)… and Load snips… bring in an earlier fit, of one spectrum or several;
  - **the Data tab:** the systems, with Identify a feature…, and the datasets, with
    their reference, FWHM, shift and zero level, and the coverage of each
    transition;
  - **the Regions tab:** SNIP and CLEAR, the fit regions, the continuum with Auto
    first guess, pixels fitted twice, and a snip's own resolution, shift and zero
    level, with Set LSFSpline knots…;
  - **the Components tab:** a component added with a click and moved with a drag,
    each with its card (temperature modes, limits, Exclude, Blind…); interlopers,
    links, and Renumber labels…;
  - **the Fit tab:** Run, after a pre-flight check, with the fit drawn as it goes,
    and Stop; Inspect, Results (with Warnings and options to resolve… and the run
    history) and Compare; Continue from best fit…, Convergence check…, Random
    restarts…, Review clipped pixels… and Export…;
  - **the Figure tab:** publication figures, from presets or panel by panel, each
    written as a script of its own by Export figure…;
  - **the `.mod` panel:** the model, typed in or changed by the tabs, checked as it is
    typed, with one Undo and Redo for everything;
  - **blinding:** of the whole analysis or of chosen lines, whose values are hidden
    wherever they would show, until Unblind…, which is confirmed and recorded;
  - Help → ALIS documentation, which opens the page of the tab in view, and
    Keyboard shortcuts and Keys…, which list every key.
- **Projects** (`.model`): a fit in one file, with its model, its snips, the atomic
  table it uses, its runs' outputs and the GUI's state. `run_alis project.model` runs
  one in memory and stores the outputs in it. `run_alis --pack fit.mod` makes one
  from a model file and its snips, and `run_alis --extract project.model` writes one
  out as plain files.
- **The documentation**, at `alis-fitting.readthedocs.io`: getting started, the GUI,
  fitting with ALIS, the reference (whose tables are made from ALIS itself), and a
  guide for developers. `CITATION.cff` says how to cite ALIS, and GitHub offers it as
  "Cite this repository".
- **GPUs:** the derivatives of a fit computed on NVIDIA GPUs, with the `gpu` extra,
  and `voigt`'s profiles computed there (`run ngpus`, `run backend`,
  `run gputhresh`). `run backend auto` times both, and keeps the faster.
- **The command line:** `--set 'section key value'` sets any setting;
  `--list-settings` prints every setting, with its default and what it does; `-q`
  prints only warnings and errors.
- **A fit's report**, `<model>.mod.report`: each snip's χ², reduced χ² and runs test,
  flagging those beyond `out reportsig` σ.
- **A plot script:** `plotscript format metals` (or `DH`) writes a matplotlib script
  that draws the fit, to edit into a figure.
- **The sub-pixels:** a best-fit model records each data line's sub-pixels per pixel
  (`nsubpixel=N`), which the next fit uses. ALIS warns where a profile is left with
  too few, at load and after the fit, and where `run nsubpixel_max` caps a snip.
- A warning when two snips fit the same pixels of the same spectrum.
- A `badpix` column of a data file (`columns=[...,badpix:4]`): a pixel marked 1 is
  never fitted.
- `lsffile` reads a kernel whose offsets are in km/s, with `unit:kms`.
- Shared memory for the read-only arrays of the fit's workers (`run shmem`, on by
  default).
- For developers:
  - the model functions in `alis/functions/`, each a subclass of `Base`, with a GPU
    path that a function may add (`call_GPU`);
  - `ClassMain(iterhook=...)`, a function called after each iteration with its χ²
    and parameters, which can stop the fit;
  - a fit from data held in memory (`load_data`'s `data=`), with its outputs kept in
    memory (`alis/outputs.py`), and a project run in memory (`bundle.execute`);
  - `make_parser()` for each command, and each setting's description
    (`config.settings_help`);
  - the regression harness of the examples, the unit tests, CI on GitHub, and
    pre-commit's ruff, isort and black.

### Changed

- **Installing:** ALIS needs Python 3.13 or later, and installs with pip, as
  `pip install "alis-fitting[gui]"`. `alis-fitting` is its name on PyPI; it is
  imported as `alis`. Its extras are `gui` and `gpu`, and `dev`, `gui-test` and
  `docs` for changing ALIS. `run_alis` and `alis` are commands that pip installs.
- **No `settings.alis`:** ALIS's defaults are in ALIS itself, and a model file's
  settings are its own.
- **The command line beats the model file,** and the best-fit model records what
  it set.
- `-g N` gives the number of GPUs, 0 for the CPU; it was a switch.
- **Exit status 1 after an error,** so that a script can tell a failed run from a
  finished one.
- **The atomic table is `atomic.ecsv`,** a plain-text table. A table of your own in
  the old `.xml` form is still read, with a warning.
- **A label such as `1e4` is refused,** since ALIS would read it as the value 1 with
  the label `e4`: write `1.0E+04`.
- **New defaults:** `run blind False`, so a model that does not ask for blinding is
  not blinded; `chisq miniter 5` (it was 0); and `run nsubpixel_min 10` (it was 5),
  so a fit of broad lines can take up to twice as long.
- **The sub-pixels' settings** follow one convention of names: `run nsubpix` is now
  `run nsubsigma` (and a data line's `nsubpix=` is `nsubsigma=`), `run nsubmin` is
  `run nsubpixel_min`, `run nsubmax` is `run nsubpixel_max`, and `run renew_subpix`
  is `run nsubpixel_renew`. An old name is refused, with its new one.
- **`lsfspline`'s first value,** its smoothing, is the FWHM in km/s of the Gaussian
  that smooths its knots; it was σ√2. Multiply an old value by 1.665 to keep its
  kernel.
- `loadall=True` is the old form of `loadrange=all`, and ALIS warns.
- `plotscript`'s panels name a transition by its rest wavelength rounded down, as
  the field does (C II 1334 for 1334.5323).

### Fixed

- A parameter whose label holds its value's last digit keeps that digit:
  `11.2878481n1a` was read as `11.287848`.
- The model file is the one the command names, wherever the options are:
  `run_alis fit.mod -w` tried to fit a file called `-w`.
- `lsfspline`'s kernel is centred on its line: it was one sub-pixel to the red,
  which biased a fixed shift or redshift.
- `lsfspline` writes its `locations` in the best-fit model, which could not be read
  back without them.
- Each data line's `lsffile`, `apod` and `lsf` keeps its own keywords: a line took
  those of the line before it.
- `lsffile` reads its kernel's width in Å either side of the fit range, at any
  wavelength: it took a velocity at 1309 Å.
- `Afwhm` adds its width to the range of data it loads, rather than scaling the range
  by it. Fewer pixels outside the fit are loaded, so a Legendre continuum's
  coefficients differ, while the fit does not.
- A zero level can go below 0: a `constant` under `zerolevel` took a continuum's
  lower limit of 0.
- `run ncpus` that leaves no CPU (0, or −20 on a computer with 8) fits on one, with
  a warning, rather than stopping.
- `save_covar` writes over a FITS covariance file when told to.

### Removed

- `prepfit` and its example, with `alis/data/atomic.dat`, the atomic table only it
  read: the GUI prepares a fit now. The snips it saved still load, with Load
  snips….
- `iterate model` and `iterate data`, and a systematics module of your own
  (`systmodule=mysyst.py`), which imported `ihooks`, which Python 3 does not have.
  The built-in systematics, `continuumpoly`, remain.
- `run last_update`, `run logn` and `out reletter`, which ALIS never read, and
  `run warn_subpix`. A model that sets one is refused, with the reason.
- onefits (`out onefits`, and `run_alis file.fits`), an experimental single-file
  format that no longer worked.
- Python 2, the launcher `bin/run_alis` and `setup.py`.
- For developers: the argument `reletter` of `parout`, `save.print_model` and
  `save.modlines`, which nothing passed.
