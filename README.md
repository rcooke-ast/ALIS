# ALIS
Absorption (and emission) LIne Software

[![GitHub](https://img.shields.io/badge/GitHub-ALIS-brightgreen)](https://github.com/rcooke-ast/ALIS)
[![License: BSD-3](https://img.shields.io/badge/License-BSD%203--Clause-blue.svg)](https://github.com/rcooke-ast/ALIS/blob/master/LICENSE)
[![Python 3.13+](https://img.shields.io/badge/python-3.13+-blue.svg)](https://www.python.org/downloads/)
[![CI](https://github.com/rcooke-ast/ALIS/actions/workflows/ci.yml/badge.svg)](https://github.com/rcooke-ast/ALIS/actions/workflows/ci.yml)

ALIS fits models to spectra. A model combines emission, absorption and the
instrument's resolution, and ALIS finds the values of its parameters that best match
the data, by minimising χ². You can prepare, run and inspect a fit in ALIS's GUI, or
run it from the command line with `run_alis`.

## Installing

ALIS needs Python 3.13 or newer. Install it with pip, with the GUI:

```
pip install "alis-fitting[gui]"
```

Its commands are `alis`, which opens the GUI, and `run_alis`, which runs a fit. The
examples are in this repository, in its folder
[`examples/`](https://github.com/rcooke-ast/ALIS/tree/master/examples).

## Documentation

The documentation is at <https://alis-fitting.readthedocs.io>: installing ALIS, a
first fit, the GUI, the model file and its reference, and a guide for developers.

## Citing ALIS

If you use ALIS in your research, please cite
[Cooke et al. (2014), ApJ, 781, 31](https://doi.org/10.1088/0004-637X/781/1/31), and
give the repository's address, <https://github.com/rcooke-ast/ALIS>.

## Contributing

Questions, problems and suggestions are welcome as an
[issue on GitHub](https://github.com/rcooke-ast/ALIS/issues).
[`CONTRIBUTING.md`](https://github.com/rcooke-ast/ALIS/blob/master/CONTRIBUTING.md)
says how to change ALIS.

## Licence

ALIS is released under the
[BSD 3-Clause licence](https://github.com/rcooke-ast/ALIS/blob/master/LICENSE).
