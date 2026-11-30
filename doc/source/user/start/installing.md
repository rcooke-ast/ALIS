# Installing

How to install ALIS with pip, with the extras for the GUI, for GPUs and for `lsf`, and
how to check that it works.

## Install

ALIS needs Python 3.13 or newer. Install it with pip, with the GUI:

```
pip install "alis-fitting[gui]"
```

pip installs what ALIS needs (numpy, scipy, astropy and matplotlib) with it.
`alis-fitting` is ALIS's name on PyPI; its commands are `alis` and `run_alis`. The
package called `alis` on PyPI is another project's, so do not `pip install alis`.

## The examples

The examples, which [Your first fit](first-fit.md) and [Examples](../fitting/examples.md)
use, are in ALIS's repository, in its folder `examples/`, not in what pip installs.
Clone the repository:

```
git clone https://github.com/rcooke-ast/ALIS.git
```

or, without git, press **Code**, then **Download ZIP**, on
[its page on GitHub](https://github.com/rcooke-ast/ALIS), and unzip it.

## Extras

An extra adds what one part of ALIS needs. Name each extra you want inside the
brackets, separated by commas, as in `pip install "alis-fitting[gui,gpu]"`.

| Extra | For | Installs |
|---|---|---|
| `gui` | the GUI, the `alis` command | PySide6, qtpy and pyqtgraph |
| `gpu` | computing the model on an NVIDIA GPU | numba |

The `gpu` extra does not install CUDA itself. CUDA comes with the computer's NVIDIA
driver and toolkit.

The `lsf` model function, which reads a spectrograph's line spread function, needs
linetools, which is installed on its own: `pip install linetools`.

Installing ALIS from its repository, to change it, and the extras for that (`dev`,
`gui-test` and `docs`), are described in the
[Developer guide](../../developer/contributing.md).

## Check the install

`alis` opens the GUI's start page:

```
alis
```

`run_alis` fits the example of Your first fit, from the folder of the repository you
cloned or downloaded:

```
cd examples/metal_line_abs/model
run_alis fit_spectra.mod
```

It prints χ² at each iteration, and the reason the fit stopped. It writes its results
beside the model file, among them `fit_spectra.mod.out`, the best-fitting model, and
`fit_spectra.pdf`, a plot of the fit. The fit takes a few seconds.

## Update

Install the new version over the old:

```
pip install --upgrade "alis-fitting[gui]"
```

In a clone of the repository, `git pull` brings its examples up to date too.

% Sources: pyproject.toml (Python, the package's name, the dependencies and the
% extras); alis/scripts/dashboard.py and alis/scripts/run_alis.py (the commands);
% alis/gpu.py (CUDA); alis/functions/lsf.py (linetools); the run-example skill (the
% check); the repository's examples/, which the wheel does not hold. doc/installing.rst,
% which described v1, was removed.
