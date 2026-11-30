# How ALIS is organised

The package's modules, and the path a fit takes through them.

% Sources: alis/ (each module's code and docstring); alis/scripts/run_alis.py
% (main); alis/main.py (build_funcarray, ClassMain); alis/load.py, model_eval.py,
% minimise.py, save.py, report.py, plotscript.py, plot.py and outputs.py;
% alis/bundle.py (run, execute); alis/dashboard/runner.py.

## The modules

ALIS is the package `alis/`. The fit itself needs only numpy, scipy, astropy and
matplotlib. The GUI, in `alis/dashboard/`, is described in
[The GUI's code](gui.md).

| Module | What it holds |
|---|---|
| `scripts/run_alis.py` | The `run_alis` command: its options, and a model file or project bundle handed to the fit. |
| `scripts/dashboard.py` | The `alis` command, which opens the GUI. |
| `main.py` | `ClassMain`, which runs a fit from start to end, and `build_funcarray`, the registry of model functions. |
| `config.py` | Every setting, by section (`ArgFlag`), with its default and help, and the names ALIS no longer reads. |
| `load.py` | Reading: the command line and the settings, the model file, the atomic table, the spectra, the model and links, the sub-pixels, and the parameters' limits for the minimiser. |
| `model_eval.py` | The model of every snip, evaluated on its sub-pixels and convolved with the resolution (`model_func`, `myfunct`), and `FitState`, what the minimiser's workers are handed. |
| `minimise.py` | The Levenberg–Marquardt minimiser (`alfit`, from MPFIT), with its derivatives on several CPUs or GPUs. |
| `functions/` | The model functions: `base.py`'s `Base`, which each one subclasses, its registry (`base.call`), one module per function, and `user.py`, for functions of your own ([Adding a model function](model-functions.md)). |
| `gpu.py`, `gpu_dispatch.py` | Finding the GPUs and choosing the backend, and sending batches of profiles to a GPU ([GPU kernels](gpu.md)). |
| `shared_arrays.py` | The read-only arrays the workers share through shared memory, not a copy each. |
| `save.py` | The outputs of a fit: the best-fit model (`.mod.out`), the `_fit.dat` files (or the spectrum of `generate`), and the covariance matrix. |
| `outputs.py` | Where the outputs go: to disk, or into memory when a project bundle is run. |
| `report.py` | The fit-quality report (`.mod.report`). |
| `plot.py`, `plotscript.py` | The plots of the fit, and the script that `plotscript format` writes. |
| `convergence.py` | The convergence check, and the comparison of restarts with the best fit. |
| `simulate.py` | `sim random` and `sim perturb`, and the systematics. |
| `bundle.py` | Project bundles (`.model`): packing, reading, writing, running and extracting them. |
| `logger.py` | ALIS's messages (`msgs`): information, warnings and errors, at the `out verbose` level. |
| `utils.py` | Small helpers that several modules use. |
| `data/` | The atomic table (`atomic.ecsv`), the other tables that functions read (photoionisation cross-sections, the GPU's coefficients), and the style of the GUI's figures. |

A module that prints a message does `from alis import logger`, then `msgs =
logger.msgs()`. `msgs.error` stops the fit with the message, and `msgs.warn` goes on.

## The path of a fit

`run_alis fit_spectra.mod`:

1. **The command** (`scripts/run_alis.py`). `make_parser` reads the options;
   `load.optarg` makes the settings (`ArgFlag`), with those the options set. A file
   ending in `.model` goes to `bundle.run`, below. Otherwise `main.ClassMain`
   runs the fit.
2. **Reading the model** (`ClassMain.__init__`, with `load.py`):
   - `load_input` splits the file into settings, data lines, model lines and
     links; `set_params` applies the settings, and the options given on the
     command line are applied again over them;
   - `load_atomic` reads the atomic table;
   - `build_funcarray` makes one instance of every model function;
   - `load_data` reads each data line's spectrum, its fit and load ranges, and
     its resolution and shift;
   - `load_model` reads the model lines into the model's parameters (`modpass`),
     each function reading its own line (`Base.load`);
   - `load_links` reads the links.
3. **Preparing the fit** (`ClassMain.main`): the parameters' limits and ties
   (`load_parinfo`), which pixels each parameter changes (`load_par_influence`),
   the sub-pixels of each snip (`load_subpixels`), and the χ² of the start.
4. **The fit** (`minimise.alfit`). Each iteration evaluates the model
   (`model_eval.myfunct`) on each snip's sub-pixels, shifted by the snip's shift.
   Each model function makes its parameters (`set_vars`) and its profile
   (`call_CPU`): the emission is added, and the absorption multiplies it. The
   result is convolved with the resolution, and the zero level applied. The
   derivatives, one column per free parameter, are computed by a pool of workers,
   on the CPUs or the GPUs (`run backend`).
5. **The outputs**, once the fit stops: the convergence check, if it is asked for
   (`convergence.py`); then `save.save_modelfits` (the `_fit.dat` files),
   `save.save_model` (the `.mod.out`, each function writing its line with
   `parout`), `save.save_covar`, `report.write_report`, the plot script and the
   plots. `sim random` and `sim perturb` then fit again (`simulate.py`).

Each output is opened through `outputs.of(...)`: on disk, or in memory.

- **A project bundle.** `bundle.run` reads the bundle, and `bundle.execute` runs
  `ClassMain` with the data and the atomic table in memory, and the outputs in
  memory (`outputs.MemoryOutputs`). It then stores them in the bundle, as the
  project's latest run.
- **The GUI's runs.** The GUI runs a fit in a process of its own
  (`alis/dashboard/runner.py`). It hands the project's bytes to `bundle.execute`,
  and reads each iteration's χ² through the hook that `ClassMain` passes to
  `alfit`.
- **Synthetic data.** With `generate data True`, step 4 is skipped:
  `save.save_modelfits` writes the model, with its noise, as the spectrum.
