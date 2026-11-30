# Documentation Stage 5 — log

*The stage's document, `documentation_stage5.md`, was written at Documentation Stage
4's close (Task 4.9, its Prompt 3), logged in `documentation_stage4_log.md`. This
log starts with Stage 5's Prompt 1.*

## Prompt 1 (2026-11-29): RJC's responses to DQ5.1–DQ5.3 applied

**The responses:**
- DQ5.1 (b): ALIS goes on PyPI as `alis-fitting`, the readthedocs project's name. The
  import name stays `alis`, and Installing and the two messages that name the extras
  take the new name.
- DQ5.2: one figure, `metal_line_abs`'s. RJC: "The fake data examples are just so
  that users can see how the models are created and what they look like in the .mod
  format. They are also there to make sure that the tests continue to pass." RJC will
  provide complete, realistic examples later, recorded as deferred work.
- DQ5.3 (a): [Unreleased] is rewritten as 2.0.0's entry, for users.

**RJC's steps, checked:**
- `alis_v2_doc_stage5` is at 91c1696 ("stage 5 initialise", this document alone). Its
  parent is e41d8d5, Stage 4's close on `alis_v2_doc_stage4`, rather than `alis_v2`
  itself. That makes no difference: `alis_v2` is at 92f936d, the second merge of
  Stage 4, which brought in e41d8d5, and the two trees are the same (`git diff
  e41d8d5 92f936d` is empty).
- `alis_v2_backup` is at 92f936d, `alis_v2` as Stage 4 left it.
- `alis_v2`'s hidden version: readthedocs build 36246406, at 92f936d, succeeded (80 s).
  All 36 pages answer at `https://alis-fitting.readthedocs.io/en/alis_v2/`, and
  Emission draws its 26 tables, as at Stage 4's close.
- CI: see "CI on the merge" below.

**CI on the merge** (polled through GitHub's public API, whose job logs need a login):
- Run 46295485271, the push of 92f936d to `alis_v2`: seven of the eight jobs passed
  (`docs` 0.5 min, `lint` 0.2, `unit` 2.0 on Ubuntu and 2.7 on macOS, `examples` 4.3
  and 9.7, `gui` on Ubuntu 37.4). The macOS `gui` job failed in "Run the window
  tests" after 10.3 min, with "Process completed with exit code 138", a bus error
  (SIGBUS): the process crashed, rather than a test failing.
- Run 46295454525, the push of e41d8d5 to `alis_v2_doc_stage4`, the same tree: every
  job passed, the macOS `gui` job in 16.7 min and Ubuntu's in 29.5.
- At a4ca4e3 (run 46265203813), with the same `alis/`, `tests/` and `doc/`, every job
  passed. CI's versions are unchanged since: PySide6 6.12.0 (2026-10-08), pyqtgraph
  0.14.0, pytest 9.2.0, pytest-qt 4.5.0; numpy 2.5.5.
- So the crash is intermittent. It looks like dashboard Stage 8's Point 4 (Q8.12): a
  bus error in pyqtgraph's painting on macOS, not reproduced on this Mac, set aside
  by RJC to be looked into if it came back. Raised as DQ5.4, with the lean (a): RJC
  saves the job's log in `context/misc/` under a new name and re-runs the job, and
  the crash goes to dashboard Stage 15.
- Polling the API every minute used up its anonymous limit (60 an hour) before the
  `gui` jobs finished. The last results were read after the reset, polling every 5
  minutes.

**Read again, for the design:**
- `reletter`: nine `def parout` in `alis/functions/` (`base`, `voigt`, `polynomial`,
  `spline`, `splineabs`, `shift`, `phionxs`, `multivfwhm`, `lsfspline`), all with
  `reletter=False`, plus `save.print_model` and `save.modlines`. Every caller
  (`save.py` three times, `convergence.py`, `minimise.py`, `main.py`, the tests)
  leaves it out. DQ4.3 said "ten modules" but named nine; the design now says nine.
  `config.py`, `dashboard/settings.py` and `test_removed_settings.py` name
  `out reletter`, the removed setting, which stays refused.
- The package: `pyproject.toml`'s `name` is `alis`, version `2.0.0.dev0` (from
  `alis.__version__`). No code reads the distribution's name (no
  `importlib.metadata`), so renaming it changes no behaviour. The two messages are
  `scripts/dashboard.py`'s `INSTALL` (`pip install "alis[gui]"`, checked by
  `test_dashboard_qt_foundation.py:140`) and `gpu.py`'s probe (`pip install
  'alis[gpu]'`, also in its module docstring).
- PyPI: `alis-fitting` is free (404 on 2026-11-29); `alis` is another project's
  (0.0.5, "ALIS API Python Client").
- readthedocs: `latest` is active but not built (`master` has no site yet),
  `alis_v2` and `alis_v2_doc_stage1` are hidden. So no public page will show the
  PyPI line before the release, when RJC uploads the package and `latest` is first
  built.
- The wheel holds `alis*` and `alis/data/*` alone (`[tool.setuptools.packages.find]`,
  `package-data`), not `examples/`. Installing and Your first fit, which now take the
  examples from "the clone's folder", must say where a PyPI user gets them.
- `MANIFEST.in` is v1's: it names `setup.cfg`, `cextern`, `licenses` and `scripts`,
  none of which exist, so building the sdist warns.
- The CHANGELOG: [Unreleased] is lines 9–454 (Added, Fixed, Changed, Removed); then
  `[2.0.0.dev0] - 2026-07-22`. The repository's one tag is `Release` (6cf795f,
  2026-03-12, `setup.py` version 0.1.dev0). No `v2.0.0.dev0` tag exists, so the
  CHANGELOG's two links at its end point to nothing (linkcheck would fail on them).
- The examples: 22 folders, 27 shipped harness cases (26 fits, 1 generate).
  `metal_line_abs` has three fit models, and `emission_line_ratio`, `spline` and
  `splineabs` two each. `blind` has no generate model, and `summed_coldens`'s is
  `generate_data.mod`. A generate model writes the example's data again, over the
  copy in `data/` (`generate overwrite True`). `metal_line_abs`'s fit writes
  `fit_spectra.pdf` (`out plots`).
- The Introduction's figure (`introduction-figure.png`) is drawn from Your first fit's
  GUI project by the Figure tab's script, not from the example's own fit.

**Changed in `documentation_stage5.md`:**
- the header: the two changes to ALIS, both in Task 5.2, with the package's name no
  longer conditional;
- a Prompt 1 note: the responses, what was found, and DQ5.4;
- "RJC first": what was checked, with CI's result;
- "How the stage is built": the order. The package's rename joins the `reletter`
  change in Task 5.2, so that the batches and the harness run once for both;
- Examples: what the examples are for (RJC's words), the table drawn by a fifth
  directive (`alis-examples`), each fit model included (26), how each runs, and one
  figure, `metal_line_abs`'s, from the example's own fit;
- the Developer guide, part 1: the stage's two changes to ALIS. The `reletter` change
  covers nine modules. The rename covers `pyproject.toml`, the two messages, the
  message's test and `gpu.py`'s docstring, and how a developer installs again;
- Changelog: 2.0.0's entry, with `[2.0.0.dev0]` folded in and its broken links
  removed, and the heading kept until the tag;
- Task 5.5: the README and the install line, on Installing, Updating and Your first
  fit, with the examples from the repository and the clone for developers;
- the rules for later stages: a new example needs its entry, and the CHANGELOG is
  written for users;
- the release's checks: the package built (`python -m build`, `twine check`), and its
  wheel run in a clean venv; `MANIFEST.in` tidied;
- "What stays as it is": the import name, the commands, the version and the upload;
- the tasks' checks (5.1, 5.2, 5.4, 5.5, 5.7, 5.9) and the release after the close;
- Applied notes under DQ5.1–DQ5.3.

**Changed elsewhere:**
- `documentation_stage0.md`: a header note; Stage 5's item 7, as decided; "After the
  documentation" gains the release (the version, the CHANGELOG's date, the tag, the
  upload).
- `deferred_work.md`: §1.6, the complete, realistic examples (RJC, DQ5.2), and
  medium-priority item 29; §1.2's status.

**Raised:** DQ5.4, the macOS `gui` job's crash on the merge's push, with the lean (a).
Task 5.1 does not depend on it.

No code was changed.

## Prompt 2 (2026-11-29): DQ5.4's response, then the tasks

RJC: "I have re-run the job to see if it now passes. I don't think we need to look
into it now. Instead, if it fails again, we should resolve the issue in dashboard
Stage 15 ..." RJC committed Prompt 1's changes (c413b6e, "stage 5 initialise"; this
log was left untracked) and pushed the branch.

**CI, checked** (polled every 6 minutes):
- Run 46295485271 (the merge, 92f936d): the re-run of the macOS `gui` job (attempt 2,
  21:51–22:18 UTC) passed. Every job of the run has now passed.
- Run 46314805532 (c413b6e, `alis_v2_doc_stage5`): every job passed (`gui` 22 min on
  macOS, 25 on Ubuntu).
- So the crash was intermittent, and nothing goes to dashboard Stage 15 for now
  (DQ5.4's Applied note). No query is open.

### Task 5.1 — Examples

**Written:**
- `doc/source/_ext/alisdoc_tables.py`: `examples()` (each folder of `examples/` with a
  `model/`), `example_models(name)`, `example_functions(name)` (the functions of
  every model of the example, generate models too: the model lines' through
  `load.load_input`, and the data lines' `resolution=` and `shift=`), and
  `examples_table(lines)`. A line naming no example, an example with no line or two,
  or a line with no colon raises `KeyError`.
- `doc/source/_ext/alisdoc.py`: the directive `alis-examples`. Its content gives each
  example's line (`name: what it shows`); each name links to its section (MyST's
  anchor, `#metal_line_abs`); each model is a dependency of the page.
- `user/fitting/examples.md`: what the examples are for (RJC's words, DQ5.2); running
  an example (from the repository, the outputs, the generate model writing over the
  spectrum with new noise); the table; a section for each example, grouped as
  absorption lines, emission lines, the continuum, the resolution, and parameters,
  blinding and synthetic data. Each includes its fit models (`literalinclude`,
  `:language: alis`): 27, the harness's 26 fits and `generate`'s generate model.
- `doc/source/screenshots.py`: the screen `example_figure`, which runs
  `metal_line_abs`'s fit on a copy (`run_alis.py`, `-p 0`, `--set 'plotscript format
  metals'`, `numcol 2`, `residuals True`) and runs the script ALIS writes, at 150
  dpi, into `example-metal-line-abs.png` (a 39 kB image, in `SHOTS`).
- `tests/test_docs.py`: 7 tests (94 in all): every example has its line and its
  section; every harness model of `examples/` is included, in its example's section;
  the table reads each example's functions (`metal_line_abs`: `constant`,
  `legendre`, `vfwhm`, `voigt`; `lsf_file`'s `lsffile`, from its generate model
  alone); four faults the table refuses.

**Found while writing** (the page follows the models):
- In `metal_line_abs/fit_spectra.mod` the two lines share b (`da`) and T (`TA`, fixed),
  but not z; Your first fit's project shares z and b. The page says so.
- `emission_line_ratio`'s spectra hold Hα alone: [N II]'s amplitude fits to
  −0.078 ± 0.066, which `lim gaussian amplitude None,None` allows. Its generate model
  makes Hα alone.
- `summed_coldens/generate_data.mod` has no `generate overwrite True`, so it writes
  `summed_coldens_H_I_1215_model.dat` beside the spectrum rather than over it.
- Four spectra have no generate model: `metal_line_abs`'s and `splineabs`'s
  `OI_SiII_linear.dat`, `spline`'s `OI_SiII_SplineAbs.dat`, and
  `emission_line_ratio`'s `HaNII_ratio.dat`.
- The generate models draw their noise with no seed, so a spectrum made again differs
  each time.
- The figure's axis reads "Velocity relative to z = −0.000001": the script takes its
  redshift from the fit (−5 × 10⁻⁷). It is what ALIS writes, and is left as it is.

**Check:**
- Every example has its line and its section. On a copy of the tree with a new
  example, `examples/newexample/`, and no entry, two tests fail ("examples with no line
  in alis-examples: ['newexample']") and so does the build ("The example
  'newexample' has no line in the table"). The tests first held fixed counts (22, 27),
  which failed on the count rather than naming the example; they now name it, so a
  new example needs only its line and its section.
- Every harness model of `examples/` (27) is included, from the file the harness runs.
- Each command runs, on a copy of `examples/`: every fit model on the shipped
  spectrum (26), every generate model (21), then every fit again on the new spectra;
  all returned 0, each fit in 4–9 s (`lsf_hst` 22 s, with linetools).
- `example-metal-line-abs.png` is drawn by `screenshots.py` (its screen alone, 11 s),
  and is one of its `SHOTS`.
- The site builds with no warning; in the HTML, the table's 22 links reach their
  sections, and the 27 models are highlighted as `alis`, each with its caption.
- `tests/test_docs.py` passes (94); pre-commit passes on `alisdoc.py`,
  `alisdoc_tables.py`, `screenshots.py` and `test_docs.py`.

### Task 5.2 — The Developer guide, part 1, and the stage's changes to ALIS

**The `reletter` argument** (DQ4.3 (a)), removed by a script that drops each
`if reletter:` branch and keeps its `else:` body, one level less indented, with the
argument and its three docstring lines: `parout` in the nine modules (`base`,
`voigt`, `polynomial`, `spline`, `splineabs`, `shift`, `phionxs`, `multivfwhm`,
`lsfspline`; two branches each), and `save.print_model` and `save.modlines`, which
never used it (149 lines added, 378 removed). No caller passes it, by name or by
position: the only positional call past `params, mp` is `convergence.py`'s
`print_model(diff, mp, thresh, …)`, whose third is `errs`. `out reletter` stays
refused (`config.py`), and the v1.0 manual is left as it is.

**The package's name** (DQ5.1 (b)): `pyproject.toml`'s `name = "alis-fitting"`, with
a comment; `scripts/dashboard.py`'s `INSTALL`, `pip install "alis-fitting[gui]"`, and
its test (`test_dashboard_qt_foundation.py`); `gpu.py`'s probe,
`pip install 'alis-fitting[gpu]'`, and its module docstring. The probe keeps its
single quotes: only the name changes (DQ.15).

**Written:**
- `developer/organisation.md`: the modules (a table of 20 rows, from the code), and
  the path of a fit, from `run_alis` through `ClassMain`, `load.py`, `alfit` and
  `model_eval` to the outputs; a project bundle, the GUI's runs, and synthetic data.
- `developer/model-functions.md`: writing the module (the attributes, which the
  Model functions tables read, and the methods), registering it (`base.call`'s `fd`
  and `sendatomic`, or `user.py`), and testing it.
- `developer/gpu.md`: how a fit uses a GPU (the backend, the dispatcher, no numba at
  start-up), writing a kernel (the contract of `Base`, as `voigt.py` follows it), and
  testing it.
- `tests/test_docs.py`: How ALIS is organised names every module of `alis/` and
  `alis/scripts/` (a module added fails it).

**Found while writing** (the pages follow the code):
- The design said "`user.py` as the template". `user.py` is the hook that registers
  functions of one's own (`load_user_functions`); the template, by the code and the
  `new-alfunc` skill, is `gaussian.py`, with `voigt.py` as the full one. The page says
  so. `user.py`'s comment says `import myfunction`, which Python 3 reads as a
  top-level module; the page gives `from alis.functions import myfunction`.
- The model is shifted, summed and multiplied, convolved, and only then given its
  zero level (`model_eval.py`); the page gives that order.
- `molecule.dat`, in `alis/data/`, is read by no module.

**Check:**
- Adding a model function agrees with the `new-alfunc` skill: `gaussian.py` and
  `voigt.py`, the attributes and the input map, `fd` and `sendatomic`, the interface
  test first, then `tests/test_<name>.py` marked `unit` with the skill's list, then
  `pytest -m unit` and the `fast` batch; the GPU path's three requirements are on GPU
  kernels.
- The batches, on a snapshot (`unit` collecting 2734): `unit` 2615 passed, 119
  skipped (Stage 4's close 2608, plus Task 5.1's 7); `gui` 346 passed (13 min 9 s).
  Under CI's versions (pytest 9.2.0, numpy 2.5.5, PySide6 6.12.0, numba hidden):
  `unit` 2605 passed, 129 skipped; `gui` 346 passed (11 min 21 s).
- The harness's `fast` batch, from the repository: 101 passed, 7 deselected (12 min
  14 s). No case moved.
- No text in `alis/` or `tests/` names `alis[gui]` or `alis[gpu]` (only stale `.pyc`
  caches did).
- The site builds with no warning; `test_docs.py` passes; pre-commit passes on the
  nine function modules, `save.py`, `gpu.py`, `scripts/dashboard.py` and the test.

### Task 5.3 — The Developer guide, part 2

**Written:**
- `developer/gui.md`: the GUI's code is `alis/dashboard/` (said once); the logic
  (the layers `text`, `model`, `edit`, `project`; the services `history`, `validate`,
  `blinding`, `preflight`, `remove`, `modes`; the tabs' and the window's modules), the
  windows (`qt/`, a table), the rules (from the `gui-component` skill), and running
  and testing it (`ALIS_HOME`, `make_window`, the two skills).
- `developer/tests.md`: the batches (a table of `pytest.ini`'s ten markers), the
  shared helpers, the harness (its three tests, with their tolerances), CI's five
  jobs, running under CI's versions, and lint through pre-commit.
- `developer/documentation.md`: building the site, the pages (addresses, sources,
  the rules in brief), the five directives, models and messages, the screenshots,
  every check of `test_docs.py`, and keeping the pages in step.
- `tests/test_docs.py`: the Tests page names every marker of `pytest.ini` and every
  job of `ci.yml` (by the name each job shows: CI's `test` job is "examples").

**Found:** the site's test of what it leaves out failed on the GUI's code page, which
twice named the word it forbids, in quotes; the page now says the GUI's code is
`alis/dashboard/`, and that a text the window shows calls it "the GUI".

**Check:** each batch and job the Tests page names is `pytest.ini`'s and `ci.yml`'s
(the new test; a marker taken out of the table fails it). Writing the documentation
names each check of `test_docs.py`: read against its 42 test functions, two details
were added (the lexer's settings sections; the tables' every parameter, setting and
option). The site builds with no warning; `test_docs.py` passes (96).

### Task 5.4 — `CONTRIBUTING.md`, API and Changelog

**Written:**
- `CONTRIBUTING.md` (new): reporting a problem; installing from a clone, with the
  extras, and `pip uninstall alis` once for a clone installed before the rename;
  branches and pull requests (into `alis_v2` until 2.0.0, into `master` after);
  style; tests; the documentation; the changelog. `developer/contributing.md`
  includes it from its second line, and links Tests and Writing the documentation.
- `developer/api.md`: autodoc of `functions.base.Base` and `call`,
  `functions.user.load_user_functions`, `main.build_funcarray`, `config.ArgFlag`,
  `settings_help`, `renamed_setting` and `renamed_data_keyword`, and the documented
  members of `load`, `bundle`, `dashboard.project` and `dashboard.history` (266
  signatures).
- `doc/source/_ext/alisdoc.py`: two listeners of `autodoc-process-docstring`.
  `docstring_authors` (priority 400, before napoleon) drops each "Generated by …"
  line and shows "Ryan Cooke" for any other "RJC". `docstring_form` (priority 600,
  after napoleon) shows a docstring of the older form, with lines of dashes, as
  preformatted text, and escapes a field whose text is a divider.
- `CHANGELOG.md`: [Unreleased] rewritten as 2.0.0's entry, for users (DQ5.3 (a)), 482
  lines become 156: a paragraph; Added (the GUI, tab by tab; projects; the
  documentation; GPUs; the command line; the report; the plot script; the
  sub-pixels; four smaller ones; for developers); Changed (installing as
  `alis-fitting`, no `settings.alis`, the command line over the model, `-g N`, exit
  status 1, `atomic.ecsv`, `1e4`, the new defaults, the sub-pixels' names,
  `lsfspline`'s smoothing, `loadall`, `plotscript`'s labels); Fixed (ten bugs of v1);
  Removed (`prepfit`, `iterate`, the systematics module, four settings, onefits,
  Python 2 and `setup.py`, and `reletter`). `[2.0.0.dev0]` folds into it, and the two
  links to a tag that does not exist are gone. `developer/changelog.md` includes it
  from the heading [Unreleased].
- `tests/test_docs.py`: `CHANGELOG.md` and `CONTRIBUTING.md` name nothing the site
  leaves out (but `prepfit`, in the CHANGELOG's Removed), carry no design number
  (`Stage N`, `Q8.12`, `D148`), and are included by their pages.

**Found while writing:**
- The design's hook dropped the "Generated by …" lines after napoleon, which had made
  them part of a section (a Returns item, or a parameter named "Claude."): 29 were
  left on the page. Run ahead of napoleon, it drops them all.
- Seven of the documented docstrings are of the older form (six of `Base`'s, with
  dividers of dashes, and `load_par_influence`'s field `????`), which gave about
  twenty warnings; shown as written, they give none. The code
  keeps its docstrings (DQ1.4).
- The GUI's docstrings name "RJC" in three places besides the "Generated by …" lines
  ("RJC's Prompt 6 of Stage 10"); the page shows "Ryan Cooke".
- From `master`: v1 took the model file from the last word of the command line
  (`sys.argv[-1]`), so `run_alis fit.mod -w` tried to fit `-w`; and `-g` was a switch.
  Both are in the CHANGELOG. v1 had no `--set`, `--list-settings`, `-q`, `--pack` or
  `--extract`.

**Check:** the API pages build with no warning, and no page of the site shows "RJC"
(0 in the built HTML) or "Generated by"; the Changelog page shows [Unreleased] with
Added, Changed, Fixed and Removed, no stage or query number, and no "dashboard"
outside a code path (the new test). The site builds with no warning; `test_docs.py`
passes (98); `test_gui_by_name.py` passes; pre-commit passes on `alisdoc.py` and
`test_docs.py`.

### Task 5.5 — The README and the install line

**Written:**
- `README.md`: what ALIS is (the front page's words), installing
  (`pip install "alis-fitting[gui]"`, the two commands, the examples in the
  repository), the site's link, citing ALIS (as About ALIS does), contributing and
  the licence. It is the package's description on PyPI too, so its links are to
  GitHub's `master`, which holds them from the release, when the package is uploaded.
- `user/start/installing.md`: Install (`pip install "alis-fitting[gui]"`, the name on
  PyPI, and not `alis`); The examples (a clone, or GitHub's Download ZIP); Extras
  (`alis-fitting[gui,gpu]`); installing from the repository to change ALIS, in the
  Developer guide; Check the install, from the repository's folder; Update
  (`pip install --upgrade "alis-fitting[gui]"`, and `git pull` for the examples).
- `user/start/first-fit.md`: the examples from the repository
  (`installing.md#the-examples`), and the spectrum "in the repository's folder".
- `user/reference/atomic-data.md`: the converter run as a module,
  `python -m alis.data.convert_xmlFormat_to_ecsvFormat mine.xml mine.ecsv`, which
  works however ALIS was installed (it was run from "the clone of ALIS"). The
  warning, which names the script's path, is not changed (DQ.15).

**Check:** the README, Installing and Your first fit give `alis-fitting` as the name to
install. On the site, a clone is named only for the examples (Installing) and for
developers (Tests, Writing the documentation, and `CONTRIBUTING.md`); Atomic data's
was the one other, now the module. `python -m alis.data.convert_xmlFormat_to_ecsvFormat
--help` runs from outside the repository (`alis/data/` is a namespace package). The
site builds with no warning; `test_docs.py` passes (98).

### Task 5.6 — The rules for later stages

**Written:**
- `claude_prompts/dashboard_stageX.md`: "The documentation's rules", after the
  general description: the task just before the review updates the pages the stage
  touches, and the screenshots, with the build and `test_docs.py` after every task
  (RJC's DQ.10 response: "the penultimate task of each stage of development is always
  to update the site's pages that are affected by the changes made in that stage");
  "GUI" and "Ryan Cooke"; the tables from the code; a message a user meets often keeps
  its entry on Troubleshooting; the CHANGELOG for users (DQ5.3).
- `claude_prompts/dashboard_stage15.md`: the header's two rules become the same list,
  with Q15.3 kept open (whether each task also changes its pages as it goes), and a
  sixth: the pages' notes on items 12–14 and on `thar` go with their fixes, and
  `NOT_READ` loses each function its fix makes readable. The Tasks paragraph names the
  task before the review; a dated note under the header.

**Check:** the template and `dashboard_stage15.md` state the rules of the design (the
pages before the review and the build after every task; "GUI" and "Ryan Cooke"; the
tables from the code; the CHANGELOG; the notes on items 12–14 and `thar`).
`dashboard_stage15.md` is still untracked in git, as it was before this stage.

### Task 5.7 — The release's checks

**The package, as PyPI will have it** (DQ5.1 (b)), built from a copy of the tracked
files as they now are (RJC's three untracked atomic tables in `alis/data/` would
otherwise go into the wheel, whose `package-data` is `data/*`):
- `MANIFEST.in`, v1's, gave eight kinds of warning: the four missing paths
  (`setup.cfg`, `licenses`, `cextern`, `scripts`), a malformed line
  (`recursive-include *.pyx *.c *.pxd`, read as a folder `*.pyx`), and a
  `global-exclude *.pyc *.o` that matched nothing. It now holds `README.md`,
  `CHANGELOG.md`, `CONTRIBUTING.md` and `CITATION.cff`, the site's sources by their
  four kinds of file (`*.md *.py *.png *.json`, so that no `.pyc` goes in), and the
  two `prune` lines. `python -m build` makes `alis_fitting-2.0.0.dev0.tar.gz` and
  `alis_fitting-2.0.0.dev0-py3-none-any.whl` with no warning.
- `twine check` passes on both.
- The wheel holds `alis/data/` (nine files: the atomic tables, the converters, the
  coefficients, the cross-sections and the style).
- In a clean venv (no site packages), the wheel installs with numpy 2.5.5, scipy
  1.18.1, astropy 8.0.3 and matplotlib 3.11.2. Away from the clone, on a copy of
  `metal_line_abs`, its `run_alis fit_spectra.mod` returns 0, with χ² 357.874533 (the
  reference's) and the outputs; `alis`, without the `gui` extra, prints
  `pip install "alis-fitting[gui]"` and exits with 1; `python -m
  alis.data.convert_xmlFormat_to_ecsvFormat --help` runs (Atomic data's command);
  `run_alis --help` gives v2.0.0.dev0.

**linkcheck** (`sphinx-build -b linkcheck`): no broken link. Of 51 links, 48 are
within the site (the build checks them), two answer (GitHub's repository and its
issues), and one is redirected: the DOI of Cooke et al. (2014), to its publisher's
page, as a DOI is. The CHANGELOG's two links (Keep a Changelog, Semantic Versioning)
are above the line the site includes from, so are not on the site.

**The screenshots**, made again by `screenshots.py` (all 22 files, 87 s, none failed),
and compared with the committed ones: 20 images and `first_fit.json` are byte for byte
the same; `example-metal-line-abs.png` is its first draw's, byte for byte;
`first-fit-results.png` differs only in its run's date and time ("28 Nov 14:44" and
"30 Nov 08:11"), every number the same, so the committed image is kept.

**The pass of the 36 pages** against "How the pages are written":
- every page has its title and its sentence of purpose; no page names a design
  number (`Stage N`, `Q8.12`, `D148`), an American spelling of 22 checked
  (color, center, behavior, …), "dashboard" outside a code path, or "RJC";
- no page is longer than about 1,000 words of prose, tables and code left out, but
  API (from the code) and Changelog;
- no placeholder or future tense about the site is left;
- *fixed:* the design lets one user page link into the Developer guide, where a user
  might extend ALIS (Model functions), and that link was missing, its page now
  written: the Model functions index gains it. Installing's link to Contributing is
  Stage 2's, for the extras that change ALIS;
- *fixed:* Synthetic data and simulations names `examples/generate` and
  `examples/random`, which now link to their sections of Examples.

**Check:** linkcheck's report and the screenshots' comparison, above; the pass, each
finding fixed; the package built, checked and run from its wheel in a clean venv.
The site builds with no warning (from scratch); `test_docs.py`,
`test_gui_by_name.py`, and the tests of the changed code pass (405 passed, 31
skipped); pre-commit passes on every Python file the stage changed.

Task 5.8 waits for RJC to commit, merge the branch into `alis_v2` and push it.

## The close (2026-11-30): Tasks 5.8 and 5.9

RJC committed Tasks 5.1–5.7 (f2367e0, "stage 5 finalised"), merged the branch into
`alis_v2` (d860739) and pushed both, and installed the clone again, as
`alis-fitting`: "Please check that everything is in order, and if we can close the
stage." (Asked in the conversation, after Prompt 2.) `dashboard_stage15.md` is still
untracked.

### The merge, checked

- The merge's tree is the branch's (`git diff f2367e0 d860739` is empty).
- readthedocs build 36260959 of `alis_v2`, at d860739: success. On the hidden
  version all 36 pages answer (fetched with curl: readthedocs refuses Python's
  default client, 403). Examples draws its table's 22 links, its 27 models and its
  figure; API documents the same 252 objects as the local build, with no "RJC" and
  no "Generated by"; Changelog shows [Unreleased] with Added, Changed, Fixed and
  Removed; no page shows "RJC" or a `% Written in:` note.
- CI run 46401879375, the merge's push to `alis_v2`: every job passed at its first
  attempt (`docs` 0.7 min, `lint` 0.3, `unit` 2.6 on Ubuntu and 3.9 on macOS,
  `examples` 4.9 and 8.6, `gui` 37.8 on Ubuntu and 26.3 on macOS). The branch's run
  (46401799268, at f2367e0) passed every job too (`gui` 31.3 and 25.4 min). DQ5.4's
  crash did not come back.

### Task 5.8 — The review

Published, draft 1: https://claude.ai/artifact/DFYxwGdA23vjXbZprVaarW (private to RJC). Built by the session scratchpad's
`review5/build_doc5_review.py`, in Stage 4's style: the whole site, all 36 pages by
the sidebar's sections, each linked to the hidden version, the ten new pages and the
five changed ones marked with what to look for; three rows of Examples' table and
its figure; what changed in ALIS; what was found; no open question; the release's
steps after the close; the checks.

### Task 5.9 — The close

**The stage's checks**, at f2367e0 (the tree of d860739):
- **The site builds with no warning**, here (from a `git archive` of f2367e0) and on
  readthedocs (build 36260959).
- **No page has a `% Written in:` line**: all 36 are written.
- **`test_docs.py` passes** (98), and its new tests fail on their faults: a new
  example with no entry (Task 5.1, on a copy), a marker taken out of Tests (Task
  5.3), a design number or "dashboard" in the CHANGELOG (Task 5.4).
- **linkcheck passes** (on the archive): two links answer, the DOI redirects, and the
  48 others are the site's own.
- **No API page shows "RJC"**, here or on the hidden version.
- **The rule is in the template** (`dashboard_stageX.md`) and in
  `dashboard_stage15.md` (Task 5.6).
- **The batches**, on a snapshot of f2367e0 (`unit` collecting 2738): `unit` 2619
  passed, 119 skipped (Task 5.2's 2615, plus the four tests of Tasks 5.3 and 5.4);
  `gui` 346 passed (11 min 40 s).
- **`alis-fitting` builds, and its wheel runs**: from the archive, `python -m build`
  with no warning, `twine check` passes; in a clean venv, away from the repository,
  the wheel's `run_alis` fits a copy of `lsf_multigauss` to χ² 369.422271 (reference
  369.422270), and `alis` without the `gui` extra prints
  `pip install "alis-fitting[gui]"`.
- **CI passes on every job of the review point's push** (above).

**The stage's counts:**
- **Pages:** ten written in full, 16,911 words, 6,766 without API (Examples the
  longest of the guide's, at 1,245; API 10,145, from the docstrings): Examples, and the
  Developer guide's nine. Five pages changed: Installing, Your first fit, Synthetic
  data and simulations, the Model functions index, and Atomic data.
- **Made from the code:** a fifth directive, `alis-examples`, so 75 tables on the
  site; 27 models included on Examples, the harness's own; 252 objects on API.
- **Images:** one new, `example-metal-line-abs.png` (39 kB): `screenshots.py` makes
  22 files, 21 images and `first_fit.json` (1.8 MB).
- **ALIS:** the `reletter` argument removed (nine modules and `save.py`; 149 lines
  added, 378 removed); the package named `alis-fitting`, with its two messages.
- **Shipped documents:** `CHANGELOG.md` (482 lines to 156), `CONTRIBUTING.md` (new),
  `README.md`, `MANIFEST.in`.
- **Tests:** `test_docs.py` 98 (Stage 4's close: 87); one assertion of
  `test_dashboard_qt_foundation.py` follows the message.
- **Batches:** at Task 5.2, `unit` 2615 passed, 119 skipped, `gui` 346, under CI's
  versions 2605/129 and 346, and the harness's `fast` 101; at the close, `unit` 2619
  passed, 119 skipped, and `gui` 346.
- **CI:** every job passed on the merge's push (46401879375) and the branch's
  (46401799268), at the first attempt.

**The documentation's counts, Stages 1–5** (2026-11-26 to 2026-11-30):
- **Pages:** 36 at the addresses Stage 1 fixed, all written: 2 in Stage 1, 10 in
  Stage 2, 5 in Stage 3, 9 in Stage 4, 10 in Stage 5. 29,938 words on the built site,
  19,793 without API.
- **Made from the code:** five directives and 75 tables (32 functions × 2, 7
  settings sections, 2 commands, the old names, the examples); API from the
  docstrings.
- **Read by ALIS in every run of the tests:** 38 `alis` blocks, and 28 included
  models (Examples' 27 and The model file's); 31 quoted messages, each matched to a
  call of `msgs.error` or `msgs.warn`.
- **Images:** 21, and Your first fit's numbers, all made by `screenshots.py` from
  shipped and synthetic data.
- **Tests:** `test_docs.py` 98 (47, 56, 73, 87, 98 at each close), and
  `test_gui_by_name.py` 3.
- **ALIS:** `prepfit` and `atomic.dat` removed, and the GUI by name (Stage 1); Help →
  ALIS documentation (Stage 2); `iterate model`, a systematics module of one's own and
  three unread settings removed (Stage 3); `make_parser()` and two help texts
  (Stage 4); `reletter` removed and the package named `alis-fitting` (Stage 5).
- **Shipped:** `CITATION.cff`, `CONTRIBUTING.md`, the README and the CHANGELOG for
  users; readthedocs' project `alis-fitting`, whose `alis_v2` version is hidden until
  the release.

**Also changed:** `documentation_stage0.md` (a close note); `deferred_work.md` (§1.2,
and the Priorities' item 4, done); `dashboard_stage15.md` (a note: it is next); this
stage's document (a close note).

Documentation Stage 5 is closed, and with it the documentation's plan. RJC merges the
close into `alis_v2`; then come the release ("After the documentation") and dashboard
Stage 15.
