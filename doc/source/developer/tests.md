# Tests and the regression harness

How ALIS is tested: the batches, the regression harness and CI.

% Sources: tests/README.md; pytest.ini (the markers); tests/conftest.py (the
% options --run-slow, --skip-machine-dependent and --run-gpu, the skips, and the
% fixtures logmsgs and atomic_data); tests/manifest.py, alisrun.py, compare.py and
% test_regression.py (the harness); tests/dashboard_qt_helpers.py;
% .github/workflows/ci.yml (the jobs); .pre-commit-config.yaml.

The tests are in `tests/`, and run with pytest from the repository's root. Install
ALIS from a clone with the extras that changing it needs
([Contributing](contributing.md)): `pip install -e ".[gui,gui-test,dev]"`.

## The batches

Every test has a marker, which picks its batch (`pytest.ini`; a marker that is not
listed there is an error).

| Marker | The tests | Run them |
|---|---|---|
| `unit` | One function at a time: no fits, no other processes, no reference files. They take a few minutes in all, and include the site's checks, `tests/test_docs.py`. | `pytest -m unit` |
| `gui` | The GUI's windows, driven off-screen by pytest-qt. They need the `gui` and `gui-test` extras, and are skipped without them. | `pytest -m gui` |
| `fast`, `medium`, `slow` | The regression harness's cases, by how long their reference took: under a minute, under ten, and more. `slow` runs only with `--run-slow`, so a plain `pytest` runs `fast` and `medium`. | `pytest -m fast` |
| `examples` | The harness's cases in `examples/`. | `pytest -m examples` |
| `context` | The harness's cases from fits that are not shipped with ALIS. They run only where those fits are, never on CI. | `pytest -m context` |
| `gpu` | Tests that need a CUDA GPU, skipped where none can be used ([GPU kernels](gpu.md)). | `pytest --run-gpu -m gpu` |
| `linetools` | Tests of the `lsf` function, which needs linetools, skipped where it is not installed. | |
| `machine_dependent` | Refits whose reference comes out the same only on the kind of computer that made it. | skipped with `--skip-machine-dependent` |

Shared helpers: the fixture `logmsgs` collects what `msgs` prints, which pytest's
`capsys` does not see, and `atomic_data` reads the atomic table once.
`tests/dashboard_fits.py` and `dashboard_synthetic.py` make synthetic fits for the
GUI's tests, and `tests/dashboard_qt_helpers.make_window` a window whose questions
and dialogs the test answers.

## The regression harness

The harness runs ALIS on fits with known results, and compares its outputs with
their references. `tests/manifest.py` finds the cases: every model with a
`.mod.out.reference` beside it (`python tests/manifest.py` lists them), and
`examples/generate`, whose spectrum has a reference copy. Each case is run in a
temporary copy (`tests/alisrun.py`), on the CPU, so that the harness never changes a
file of the repository, and never writes over a reference. `tests/test_regression.py`
has these tests:

| Test | What it compares |
|---|---|
| `test_minimisation` | The whole fit again: each best-fit value within 10% of its error, each error within 10%, χ² within 1%, the model of each pixel within 1% of its error, and the covariance matrix, where it has a reference. |
| `test_fixed_param` | The reference's best fit evaluated with no iteration: χ² within 0.1%, the degrees of freedom exactly, and the model of each pixel within 15% of its error. A blind case has none. |
| `test_bundle` | Each `fast` example packed as a project bundle, run from an empty folder, and compared as `test_minimisation` compares it. |

`generate` compares the spectrum it writes with its reference copy. The examples
are the harness's cases, so a change to an example's model is a change to a test
([Examples](../user/fitting/examples.md)).

## CI

GitHub Actions runs `.github/workflows/ci.yml` on every push and pull request,
with Python 3.13. Each job has a time limit, so that a test that hangs fails it.

| Job | What it runs |
|---|---|
| `unit` | `pytest -m unit`, with the coverage, on Ubuntu and macOS. |
| `examples` | `pytest -m examples`, on Ubuntu and macOS. Ubuntu skips the `machine_dependent` refits. |
| `gui` | `pytest -m gui`, off-screen, on Ubuntu and macOS. |
| `docs` | The site, built as readthedocs builds it, failing on any warning ([Writing the documentation](documentation.md)). |
| `lint` | pre-commit (ruff, isort and black) on the Python files the push changes. |

**CI's versions.** CI installs the newest pytest, numpy and PySide6 from PyPI, and
no numba, so a test can pass on your computer and fail there. Read the versions from
the top of a job's log, and run the batch with them, in a virtual environment over
your own:

```console
python -m venv --system-site-packages ci-venv
ci-venv/bin/pip install "pytest==<CI's>" "numpy==<CI's>" "PySide6==<CI's>"
ci-venv/bin/python -m pytest -m unit
```

**Lint** as CI does with `pre-commit run --files <the Python files you changed>`,
which uses the versions pinned in `.pre-commit-config.yaml`, not the black or ruff
you have installed. The modules not yet formatted are listed in `pyproject.toml`,
and skipped.
