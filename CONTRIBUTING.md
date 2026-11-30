# Contributing to ALIS

<!-- The documentation's Contributing page includes this file from the next line. -->

Reports of problems, and changes to ALIS, are welcome.

## Reporting a problem

Open an issue on GitHub, at <https://github.com/rcooke-ast/ALIS/issues>. Say what
you ran, and attach the model file, or the project, with its data where you can. Give
ALIS's version (`run_alis --help` prints it on its first line) and what ALIS printed.
A question about using ALIS is welcome there too.

## Installing from a clone

Changing ALIS needs a clone of its repository, installed with the extras for
changing it:

```console
git clone https://github.com/rcooke-ast/ALIS.git
cd ALIS
pip install -e ".[gui,gui-test,dev]"
```

| Extra | What it installs |
|---|---|
| `dev` | pytest, pytest-cov, hypothesis, ruff, black, isort and pre-commit |
| `gui-test` | pytest-qt, for the GUI's tests |
| `docs` | Sphinx, furo and myst-parser, for the documentation |

`-e` installs the clone itself, so that a change takes effect without installing
again. A clone installed before ALIS 2.0.0 is the package `alis`, and ALIS is now
`alis-fitting`: run `pip uninstall alis` once, then install the clone again as above.

## Branches and pull requests

`master` holds the released version. Make your changes on a branch of your own, and
open a pull request: into `alis_v2`, the branch of ALIS 2, until 2.0.0 is released,
and into `master` after. CI runs every test on each push to a pull request.

## Style

- Python 3.13, in PEP 8, with lines of 88 characters at most. Match the style of the
  file you change.
- black, isort and ruff check it, through pre-commit, at the versions that
  `.pre-commit-config.yaml` pins. Run `pre-commit install` once, or
  `pre-commit run --files <the Python files you changed>` before you commit. CI runs
  them on the files a push changes. The modules not yet formatted are listed in
  `pyproject.toml`, and skipped.
- Imports in three groups: the standard library, then other packages (numpy,
  astropy), then ALIS's own modules.
- Docstrings in the numpydoc form (Parameters, Returns), between triple double
  quotes.
- ALIS's messages go through its logger, not `print`: a module does
  `from alis import logger`, then `msgs = logger.msgs()`, and calls `msgs.info`,
  `msgs.warn` or `msgs.error`.
- A text that a user reads calls the GUI "the GUI", and names Ryan Cooke in full.

## Tests

- New code comes with its tests, each marked with its batch (`unit`, `gui`, …), and
  `pytest -m unit` passes before a pull request.
- A change to the GUI's windows runs `pytest -m gui`.
- A change to how ALIS fits runs the regression harness, `pytest -m fast`. A change
  that moves a fit on purpose says so in the pull request.

The batches, the harness and CI are described in the documentation's developer
guide, on the page Tests and the regression harness.

## The documentation

A change updates the pages of the documentation that it touches, in the same pull
request, and the site builds with no warning
(`sphinx-build -W --keep-going -b html doc/source doc/_build/html`).

- A function, setting, option or example has its table drawn from the code, and
  `tests/test_docs.py` fails until its page has the rest.
- A message that a user meets often, new or reworded, has its entry on the page
  Troubleshooting.
- A change to what the GUI shows updates its page, and its screenshots are made
  again (`python doc/source/screenshots.py`).

How the pages are made is on the developer guide's page Writing the documentation.

## The changelog

Add each change to `CHANGELOG.md`, under [Unreleased], for those who use ALIS: what
is new, what changed, what was fixed and what was removed, with the GUI by name.
