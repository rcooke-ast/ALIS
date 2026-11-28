# Installing

How to install ALIS with pip, with the extras for the GUI, for GPUs and for `lsf`, and
how to check that it works.

## Install

ALIS needs Python 3.13 or newer. Clone its repository, and install it with pip,
with the GUI:

```
git clone https://github.com/rcooke-ast/ALIS.git
cd ALIS
pip install ".[gui]"
```

pip installs what ALIS needs (numpy, scipy, astropy and matplotlib) with it. The
clone also holds the examples, which [Your first fit](first-fit.md) uses.

ALIS is not on PyPI: the package called `alis` there is another project's, so do not
`pip install alis`.

## Extras

An extra adds what one part of ALIS needs. Name each extra you want inside the
brackets, separated by commas, as in `pip install ".[gui,gpu]"`.

| Extra | For | Installs |
|---|---|---|
| `gui` | the GUI, the `alis` command | PySide6, qtpy and pyqtgraph |
| `gpu` | computing the model on an NVIDIA GPU | numba |

The `gpu` extra does not install CUDA itself. CUDA comes with the computer's NVIDIA
driver and toolkit.

The `lsf` model function, which reads a spectrograph's line spread function, needs
linetools, which is installed on its own: `pip install linetools`.

The extras for changing ALIS (`dev`, `gui-test` and `docs`) are described in the
[Developer guide](../../developer/contributing.md).

## Check the install

`alis` opens the GUI's start page:

```
alis
```

`run_alis` fits the example of Your first fit, from the clone's folder:

```
cd examples/metal_line_abs/model
run_alis fit_spectra.mod
```

It prints χ² at each iteration, and the reason the fit stopped. It writes its results
beside the model file, among them `fit_spectra.mod.out`, the best-fitting model, and
`fit_spectra.pdf`, a plot of the fit. The fit takes a few seconds.

## Update

In the clone's folder, fetch the new version, and install it again:

```
git pull
pip install ".[gui]"
```

% Sources: pyproject.toml (Python, the dependencies and the extras);
% alis/scripts/dashboard.py and alis/scripts/run_alis.py (the commands);
% alis/gpu.py (CUDA); alis/functions/lsf.py (linetools); the run-example skill (the
% check). doc/installing.rst, which described v1, was removed.
