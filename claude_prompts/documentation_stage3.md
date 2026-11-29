# Prompt file for ALIS documentation -- STAGE 3

> **Fitting with ALIS.** After this stage, a modeller can write, run and check a
> `.mod` from the site alone, and the site, not the workflow guide, is where ALIS is
> described (DQ.10):
> - Fitting with ALIS: The model file, Running from the command line, Synthetic data
>   and simulations, and Troubleshooting;
> - Reference: Atomic data;
> - the tests that keep these pages in step with ALIS: every model file on a page is
>   read by ALIS's loader, every message Troubleshooting quotes is one ALIS prints,
>   and every data-line keyword is described;
> - `doc/ALIS_workflow.md` becomes a short page that points to the site.
>
> Its changes to ALIS:
> - `iterate model`, a systematics module of the user's own, and three settings that
>   ALIS never reads are removed. A model that still uses one is refused, with the
>   reason (DQ3.2–DQ3.4);
> - three comments in `alis/dashboard/` cite the site in place of the workflow guide.
>
> ALIS's other messages are not changed (DQ.15).
>
> The rules of `documentation_stage0.md` hold: "How the pages are written" for every
> page, and "How each stage runs" for the stage. Those include the GUI and Ryan Cooke
> by name. After every task:
> - the site builds with no warning;
> - `tests/test_docs.py` passes;
> - pre-commit passes on the task's Python files.
>
> A task that changes ALIS also runs the batches it touches. A question that comes up
> while a task is built pauses the work: it is asked in the Queries section, and its
> answer is logged there.
>
> "DQ.*n*" refers to `documentation_stage0.md`'s queries, "DQ1.*n*" and "DQ2.*n*" to
> Stages 1 and 2's, and "DQ3.*n*" to this document's. "WF" is `doc/ALIS_workflow.md`.
> "D*n*" refers to `claude_prompts/ALIS_v2_dashboard_prompts.md`.

*Written by Claude on 2026-11-28, at the close of Documentation Stage 2 (Task 2.11,
its Prompt 3), from the plan in `documentation_stage0.md`, Stage 2's log, and the
repository at 82fa342. The design gives each file and what it holds, and the tasks
give the order and each task's check. DQ3.1 and DQ3.2 ask what is Ryan Cooke's to
choose, each with Claude's lean. No code was changed.*

*Two changes to the plan's Stage 3, each for a reason found while drafting:*
- *The tests come first (Task 3.1, now 3.2), not sixth, so that each page is checked
  as it is written. Stage 2 did the same with `screenshots.py`.*
- *A third test: every keyword of a data line, and every column it can name, is
  described on The model file. ALIS keeps them in one list in `load.load_data`, and
  WF's table lacks three of the sixteen (`bufferpix`, `systematics`, `systmodule`).*

*Also found: `iterate model` cannot run on Python 3, because it imports `ihooks`, a
module of Python 2 (DQ3.2).*

*Prompt 1 (2026-11-28) applied RJC's responses, logged in
`logs/documentation_stage3_log.md`:*
- *DQ3.1 (a): The model file opens with `examples/metal_line_abs/model/fit_spectra.mod`,
  included from `examples/`.*
- *DQ3.2: `iterate model` is removed from ALIS and from the documentation. The
  removal is a new first task (3.1), so the tasks are now 3.1–3.10. It is the
  stage's one change to how ALIS runs ("The removal", below).*

*Reading the code again for the removal found two more cases of the same kind. Each
is asked, with a lean:*
- *DQ3.3: a systematics module of the user's own (`systmodule=mysyst.py`) cannot run
  either. `simulate.py` still imports it with `ihooks`. Stage 6.5 fixed only the
  check, made when the data are read, that the module exists.*
- *DQ3.4: three other settings that ALIS never reads: `run last_update`, `run logn`
  and `out reletter`.*

*Also corrected: `examples/random` is the example of the `random` model function,
which draws a start at random on each run. It does not use `sim random`. The page's
random realisations are run on a copy of `metal_line_abs`.*

*`alis_v2`'s hidden version built the merge of #19, and CI passed on every job of
it. The branch is made; its first commit, the push and the pull request are still
to come. No code was changed.*

*Prompt 2 (2026-11-28) applied RJC's responses, logged in
`logs/documentation_stage3_log.md`:*
- *DQ3.3 (a): a systematics module of the user's own is removed. `systmodule=` and
  `sim systmodule` take the built-in `continuumpoly` alone. `deferred_work.md` keeps
  it as possible dedicated development;*
- *DQ3.4 (a): `run last_update`, `run logn` and `out reletter` are removed. The
  GUI's Renumber labels… does what `out reletter` did;*
- *both join Task 3.1, "The removal".*

*RJC also changed how the stage reaches `alis_v2`: there is no pull request, and
the branch is merged straight into `alis_v2`. `alis_v2_backup` holds `alis_v2` as
Stage 2 left it. With no pull request there is no preview, so DQ3.5 asks where the
review reads the pages. The review (3.9) and the close (3.10) follow its lean. No
code was changed.*

*Prompt 3 (2026-11-28): RJC answered DQ3.5 (a). The review point is merged into
`alis_v2` and pushed when Claude asks, at the end of Task 3.8, and the review reads
the pages on `alis_v2`'s hidden version. No query is open, and no code was
changed. The stage is ready for Task 3.1.*

*Prompt 4 (2026-11-28 to 29) built Tasks 3.1–3.8, logged in
`logs/documentation_stage3_log.md`:*
- *the removal, with `tests/test_removed_settings.py`; its batches pass, here and under
  CI's versions, and the harness's `fast` batch moves no case;*
- *the four tests of `test_docs.py`, and their own cases;*
- *the five pages: 5,607 words, 12 `alis` blocks and 31 quoted messages, each read or
  raised for its check;*
- *WF as a pointer, and the three comments.*

*Changes from the design, each logged:*
- *the tests complete a part of a model with a constant continuum where it has no
  `emission`, since ALIS refuses absorption alone;*
- *the local minimum is shown with T fixed at 0: with the example's 8000 K, a start of
  b = 0.5 km/s finds the right answer;*
- *the Fit page (Stage 2) links Synthetic data and simulations, the sub-pixels and the
  convergence check;*
- *the `reletter` argument of the functions' `parout`, `out reletter`'s unused code, is
  left as it is.*

*Found, for Stage 4 and dashboard Stage 15 (in the log): `resolution=columns` crashes;
`run datadirc`'s and `out convtest`'s help texts are wrong; a run prints development
notes and a `[BUG]` line; `generate peaksnr` 0 writes a flux of 0; the `atomic-data`
skill is out of date.*

*Task 3.9 waits for RJC to commit, merge the branch into `alis_v2` and push it.*

*Prompt 5 (2026-11-29) closed the stage (Tasks 3.9 and 3.10), logged in
`logs/documentation_stage3_log.md`. RJC had merged the branch into `alis_v2`
(5a23288) and pushed it, and read the pages there. At 9b12ae0:*
- *the review page, https://claude.ai/artifact/Qesm4irHfzdvjeVd3Q8HJ9, with two open
  questions carried into Stage 4's document (DQ4.3, DQ4.4);*
- *the site builds with no warning, here and on readthedocs, and every check of the
  close passes;*
- *the batches give `unit` 2590 passed, 119 skipped, and `gui` 346;*
- *CI passes on every job of the merge's push.*

*Documentation Stage 4's document, `documentation_stage4.md`, is written, with
DQ4.1–DQ4.4.*

## RJC first

Stage 2 closes with the merge of pull request #19 into `alis_v2`. Then, before Task
3.1:
1. Make the branch `alis_v2_doc_stage3` from `alis_v2`. Its first commit holds this
   document and the changes made with it, which are not yet committed.
2. ~~Push the branch, and open a pull request from it into `alis_v2`.~~ *Changed by
   RJC at Prompt 2: there is no pull request. The branch is merged straight into
   `alis_v2`, and `alis_v2_backup` holds `alis_v2` as Stage 2 left it (3c09e57).
   The review reads the pages on `alis_v2`'s hidden version, after RJC merges the
   review point (DQ3.5 (a)).*

Prompt 1 checks that `alis_v2`'s hidden version built the merge of #19, and that CI
passed on it.

*(Checked at Prompt 1:*
- *readthedocs build 36234743 of `alis_v2`, at the merge (3c09e57), succeeded. On
  the hidden version, all 36 pages answer, and the ten of Stage 2 show their 20
  images;*
- *CI run 46186134567, the push of the merge to `alis_v2`: every job passed
  (`docs`, `lint`, and `unit`, `examples` and `gui` on Ubuntu and macOS);*
- *the branch `alis_v2_doc_stage3` is made, at 32e389f, Stage 2's last commit. The
  merge has the same tree, so the pull request will show this stage's commits
  alone. Its first commit, the push and the pull request are still to come.)*

*(At Prompt 2: `alis_v2_backup` is at 3c09e57, on this computer; it is not pushed.
The branch's first commit is still to come.)*

## Design

### How the stage is built

- **The order.**
  - The removal comes first (3.1): `iterate model`, a systematics module of the
    user's own, and three settings that ALIS never reads (DQ3.2–DQ3.4). It is the
    stage's one change to how ALIS runs. Its batches then run
    once, on code that the later tasks do not change, and every page after it
    describes ALIS without what it removes.
  - The tests come next (3.2), with their scratch faults, so that every page after
    them is checked as it is written.
  - Next come the pages, in the order a modeller needs them: The model file (3.3),
    Running from the command line (3.4), Synthetic data and simulations (3.5), Atomic
    data (3.6), and Troubleshooting (3.7), which links to all of them.
  - One source (3.8): WF becomes a pointer, the three comments cite the site, and
    the log gets the table of where each section of WF and chapter of the v1.0
    manual went.
  - The review (3.9) and the close (3.10) end the stage.
- **The code is the authority.** Each page is written from the code, with WF and
  the v1.0 manual (DQ.3) as guides to what to cover. Where WF and the code differ,
  the page follows the code, and the difference is logged. Those found while
  drafting:
  - WF §2.2's table of data-line keywords lacks `bufferpix`, `systematics` and
    `systmodule`, and its columns lack `loadrange`, `systematics`, `resolution` and
    `badpix`.
  - WF §6.2 says that `sim newstart True` enables restarts drawn from the
    covariance. In the code, `sim newstart` is on by default, and the restarts are
    `sim perturb N`, from the fit that `sim beginfrom` names.
  - WF §6's subsections are numbered 5.1 and 5.2.
  - WF §10 calls `atomic.ecsv` a VOTable with an `nrows` attribute. It is an ECSV
    table, plain text, with no row count.
- **Every command and setting a page describes is run once,** in a scratch folder,
  from the shipped examples. Each task logs what it ran.
- **A page written in this stage loses its `% Written in:` line.** Its `% Sources:`
  stays, brought up to date with what the page was written from.
- **No page is written ahead of its stage.** The pages link to the Reference (Model
  functions, Settings, Command line), which exist from Stage 1 as skeletons and are
  written in Stage 4. Each link goes to the page, not to an anchor that Stage 4 may
  not make.
- **Nothing from `context/`** (DQ.7). WF's examples of large fits (§0.2's snips, the
  GPU timings of §2.1) come from `context/` fits, so the pages give the rule without
  them. The test of what the site leaves out learns those fits' names (below).

### The removal (Task 3.1; DQ3.2–DQ3.4)

Three things go from ALIS, each because it cannot run or is never read, and none is
used by an example, a test or a user's fit:
- **`iterate model`** (DQ3.2) named a Python module that changed the model between
  fits. It imports `ihooks`, which Python 3 does not have. Its section, `iterate`,
  goes, and with it `iterate data`, which ALIS never read.
- **A systematics module of the user's own** (DQ3.3). `simulate.sim_systematics`
  imports it with `ihooks` too. `systmodule=` and `sim systmodule` keep the built-in
  routine alone: `continuumpoly` (or `default`, its other name) or `none`.
- **Three settings that ALIS never reads** (DQ3.4): `run last_update`, `run logn`
  and `out reletter`. The GUI's Renumber labels… (the Components tab) does what
  `out reletter` did in ALIS v1.

**What goes:**
- In `alis/config.py`: `IterateConfig` and `ArgFlag`'s `iterate`; `RunConfig`'s
  `last_update` and `logn`; `OutConfig`'s `reletter`. `settings_help`, and so
  `run_alis --list-settings`, lose them. `sim systmodule`'s description names the
  built-in routine.
- In `main.py`: the branch that iterates the model, with its `ihooks` import, its
  loop, and its two messages.
- In `simulate.py`: `sim_systematics`' branch for a module of the user's own, with
  its `ihooks` import and its two messages.
- In `load.py`:
  - `import_user_module`, and `load_data`'s import of a module through it;
  - `check_argflag`'s `__import__` of `sim systmodule`, in its bare `except:`;
  - the commented-out line that named `run last_update`.
- In `bundle.unsupported`: the reasons for `iterate model` and for `systmodule=`,
  which now reads no file.
- In the GUI (`alis/dashboard/settings.py`): `iterate model` in `COMMAND_LINE_ONLY`;
  `LEFT_OUT`'s entries but `run modname`; the module docstring's mention.
- In the site's lexer: `iterate` from `alis_lexers.SECTIONS`.
- The comments that name the iterate path: two in `model_eval.py`, one in
  `tests/test_model_plan.py`.

**What uses one is refused, with the reason**, as dashboard Stage 14 refused the
sub-pixels' old names:
- `config.REMOVED_SETTINGS` gains the five settings (`iterate model`, `iterate
  data`, `run last_update`, `run logn`, `out reletter`), each `None` in
  `RENAMED_SETTINGS`. `renamed_setting` then gives "'iterate model' was removed: ….
  Remove the line." The reasons, settled in the task, are of this kind:
  - `iterate model`: ALIS no longer changes a model between fits with a module of
    your own;
  - `iterate data`, `run last_update`, `run logn`: ALIS never used it;
  - `out reletter`: ALIS never used it; the GUI's Renumber labels… renames the
    labels.

  The comment above the two tables, which speaks of the sub-pixels alone, is
  widened.
- `load.set_params` checks the removed names before the section. It checks them
  after, now, so a line whose section no longer exists would stop with "Settings
  contains bad line (arg 1)" and no reason. `--set` already checks them first.
- A data line's `systmodule=` that names anything but `continuumpoly`, `default` or
  `none` is refused when the data are read, and so is such a `sim systmodule` in
  `check_argflag`, each with the reason: ALIS no longer runs a systematics module of
  your own, and `continuumpoly` is the routine it has.
- The GUI needs no change for the settings. Its model check (`model.py`) and
  `settings.old_names` read `renamed_setting` whatever the section, so the line is a
  problem of the model, with the reason, and Remove the line is offered for it
  (`settings.rename_step`), as for `run warn_subpix`. A data line's `systmodule=` of
  a module is a problem of the model through ALIS's own refusal, as any other
  refused data line is.

**Tests** (`unit`):
- in `tests/test_removed_settings.py`:
  - each of the five settings in a model file stops ALIS with its reason, and so
    does `--set 'iterate model itermod.py'`;
  - `settings_help` has none of them;
  - `systmodule=mysyst.py` on a data line, and `sim systmodule mysyst.py`, stop ALIS
    with the reason; `continuumpoly`, `default` and `none` are read;
  - the GUI's `old_names` finds a removed setting's line, and `rename_step` removes
    it in one step;
- in `tests/test_docs.py`: the lexer's sections are `ArgFlag`'s, so that a section
  removed or added cannot leave the lexer behind.

**Tests that change:**
- `test_load_files.py`'s three tests of `import_user_module` go;
- `test_bundle.py`'s `test_unsupported_names_each_reason` drops `systmodule`;
- `test_dashboard_settings.py` counts every setting through `LEFT_OUT`, which
  follows.

**The records:**
- `CHANGELOG.md`, under Removed;
- Upgrading from ALIS v1 (Stage 4) lists the five settings, from
  `REMOVED_SETTINGS`, and Settings has none of them;
- `dashboard_stage15.md` (item 14, Q15.6) and `deferred_work.md` (the model loaded
  again) name `sim repeat` alone;
- `deferred_work.md`: §2.3 and item 18 are closed as removed. A low-priority item
  takes their place: a systematics module of the user's own, as dedicated
  development if a user needs one (RJC, DQ3.3's response). §5's note on its unit
  test goes.

### The pages

Five pages, each at the address Stage 1 fixed, with the title and sentence of
purpose that RJC reviewed in Stage 1. Each section below gives what the page holds,
in the order the page gives it. No page has a screenshot: the GUI's pages have them.

A model file, or part of one, is fenced as `alis`, and a message ALIS prints as
`alis-message`. Both lexers exist from Stage 1 (`doc/source/_ext/alis_lexers.py`).

**`user/fitting/model-file.md` — The model file.** How to write a model file by hand.
- **A whole model first** (DQ3.1 (a)): `examples/metal_line_abs/model/fit_spectra.mod`,
  included from `examples/` (`{literalinclude}`), so that it cannot drift. One line
  on each of its parts, each with a link to its section below. The harness runs that
  model in every `examples` job.
- **The four blocks**, in order: the settings, `data read`, `model read` and `link
  read`. Comments (`#`, and `#--> … <--#` across lines).
- **Settings:** the form `section key value`; `--set` on the command line beats the
  model file (with a link to Running); the settings a modeller meets first (`run
  ncpus`, `run datadirc`, `run atomic`, `chisq atol`, `chisq maxiter`, `out fits`,
  `out covar`, `out plots`); and `run_alis --list-settings`, with a link to Settings.
- **Data lines:**
  - one line per file; ASCII or FITS (`run datatype` for the FITS layouts that are
    not the default);
  - the columns a file can have, as a table: `wave`, `flux` and `error`, then
    `fitrange`, `loadrange`, `continuum`, `zerolevel`, `resolution`, `systematics`
    and `badpix`;
  - every keyword, as a table: `specid`, `fitrange`, `loadrange` (and its old form
    `loadall`), `bufferpix`, `resolution`, `shift`, `columns`, `bintype`,
    `nsubsigma`, `nsubpixel`, `plotone`, `label`, `yrange`, `systematics` and
    `systmodule` (`continuumpoly` or `none`, DQ3.3), each linked to the page that says
    more where one does;
  - a snip (the GUI's file of one transition), as a data line with `fitrange=columns`,
    with a link to Earlier fits for its file name.
- **Parameters:** a value and its label with no space between them; lower case free,
  upper case fixed, the same label tied (the first value is the start of all); no
  label free on its own; the signed exponent (`1.0E+04`, never `1e4`), with the
  refused form as a block that ALIS refuses (below). `fix` and `lim` for a function's
  parameter or one label (`param`), and that each applies to the lines after it.
- **Emission, absorption and zero level:**
  - emission adds, absorption multiplies, and the zero level is added last;
  - `specid` decides which data a model line applies to;
  - the `voigt` line: its four parameters (log N, z, b, T), `b` as the turbulent part
    with the thermal part from T and the ion's mass, `0.0ZEROT`, an ion's column as an
    offset from another's (`ion=28Si_II/16O_I`), and `logN=False` with
    `ColDensScale`;
  - the Lyα forest's pseudo-ions, with a link to Atomic data;
  - every function's parameters and keywords are on Model functions, linked once.
- **Variables and links:** `variable`, and the `link` block's form (`dha(hia,dhrand)
  = hia + dhrand`): what a link may use (its arguments, numbers, `+ - * / **`,
  `numpy`), and that a linked value is computed, never fitted.
- *Sources:* WF §1, §2 and §9; `load.load_input`, `load_data`, `load_model` and
  `load_links`; `config.py`; the GUI's validator (`alis/dashboard/validate.py`), for
  what it says of tied labels.

**`user/fitting/running.md` — Running from the command line.**
- **A run:** `run_alis model.mod`, from the folder the paths are relative to (or
  with `run datadirc`). What it prints (χ² at each iteration, the reason it stopped)
  and its exit status (1 after an error).
- **Changing a setting:** `--set 'section key value'`, which beats the model file;
  the short options (`-c`, `-g`, `-v`, `-q`, …) are on Command line, linked once.
- **Projects:** `run_alis project.model`, which puts its run back into the project;
  `--pack` and `--extract`; blinded projects; what a project cannot run (simulations,
  `sim beginfrom`, `generate data`, and data lines that read other files), with what
  to do (extract it first).
- **The outputs,** as a table, each with its setting: the `.mod.out` (the best fit,
  its errors and the fit's statistics, which can start the next fit, and which
  records each data line's `bufferpix` and `nsubpixel`), `_fit.dat` (its four columns
  and the value of a pixel outside the fit range), the covariance, the report
  (`out report`, each snip's χ² and runs test), and the plots.
- **Plots:** the window at the end of a run (`-p`, `plot dims`), `out plots` for a
  PDF, `-j` to plot the data and the model without fitting, and `plotscript`, which
  writes a script that draws the figure again. The GUI's Figure tab is linked once.
- **CPUs and GPUs:** `run ncpus`; `run ngpus` and `run backend` (`auto` times one
  Jacobian on each and keeps the faster); `run gputhresh`; that the GPU is not always
  faster; and that the two agree to 10⁻¹², not bit for bit. The `gpu` extra and the
  CUDA toolkit, with a link to Installing.
- **Memory:** `run shmem`, and a small `/dev/shm`.
- **The sub-pixels:** what `nsubsigma` and `nsubpixel` count, the names' convention,
  and the three warnings of too few sub-pixels, each quoted, with what to do.
- *Sources:* WF §2.1, §4, §4.2 and §5; `scripts/run_alis.py`; `outputs.py`,
  `save.py`, `report.py`, `bundle.py`, `plot.py`, `plotscript.py` and `gpu.py`.

**`user/fitting/simulations.md` — Synthetic data and simulations.**
- **Synthetic data:** `generate data True` and the `generate` settings, with
  `examples/generate` and Your first fit's spectrum, which `generate_spectra.mod`
  made. What the file holds (its four columns), and that a grid is read from an
  existing file or made.
- **Is the fit the best one?**
  - `run convergence` and `run convcriteria`, and `out convtest`;
  - restarts from the covariance: `sim beginfrom`, `sim perturb N`, `sim newstart`
    and `sim maxperturb`, with `sim convergetest` and `sim convergesig`, which judge
    whether the restarts agree;
  - a start drawn at random on each run: the `random` function, with links, as
    `examples/random` does (`command=uniform(-2.0,0.0)`), with a link to Model
    functions;
  - the GUI's Convergence check… and Random restarts…, linked once.

  `sim perturb N` in a fit's own model draws about that fit's start, and `sim
  beginfrom` about the best fit it names. The page describes what ALIS does now, with
  a note, until dashboard Stage 15 decides each route's centre (its candidate 2).
- **Random realisations:** `sim random N` (the best fit plus noise), after the fit
  or from the fit that `sim beginfrom` names; `sim repeat`, `sim startid` and `sim
  dirname`, and `sim edgecut`. Run on a scratch copy of `metal_line_abs`.
- **Systematics:** `sim systematics`, with `sim random`; a data line's
  `systematics=` (the column: −1 for a pixel left out, the polynomial's order for a
  pixel of the continuum) and `systmodule=` (or `sim systmodule`, for the lines that
  name none); and `continuumpoly`, the one routine ALIS has (DQ3.3).
- A note where `sim repeat` reloads the model, until dashboard Stage 15's item 14
  (a model loaded again starts each line from the last line's keywords).
- *Sources:* WF §3 and §6; `simulate.py` and `convergence.py`; `config.py` (`sim`,
  `generate`); `main.py`.

**`user/reference/atomic-data.md` — Atomic data.**
- **What ALIS reads for each transition:** its rest wavelength (vacuum, Å), f-value
  and Γ, and the ion's mass, from `alis/data/atomic.ecsv`, a plain-text table. Its
  columns, as a table.
- **How ions are named:** the mass number, the element and the ion stage
  (`16O_I`, `2H_I`), as a model file writes them, and as the GUI shows them (O I,
  D I).
- **The pseudo-ions:** `1H_IB` and `1Ly_a`, for lines of the Lyα forest, and the
  telluric lines (`TL`), each as the table has them.
- **Another table:** `run atomic` (a project keeps its own copy, so that its result
  does not depend on the computer); the old `atomic.xml` form, still read with a
  warning, and the converter (`convert_xmlFormat_to_ecsvFormat.py`).
- **Adding transitions:** an issue on GitHub, so that every user gets them.
- `to_be_completed.txt`'s note on the atomic table (its Section 3.2) is done here.
  The Help menu's Atomic data dialog joins this page when dashboard Stage 15 builds
  it (its item 17).
- *Sources:* WF §10, corrected; `alis/data/atomic.ecsv` and `atomic_README`;
  `load.load_atomic`; the `atomic-data` skill.

**`user/fitting/troubleshooting.md` — Troubleshooting.** (DQ.15, DQ.18.)
- **The questions,** each with what to do and a link to the page that says more:
  - the fit found a local minimum: a small starting b, with the example's own case
    (WF §4.1.2, run again from `examples/metal_line_abs` with b 0.5 km/s); the GUI's
    pre-flight finding and Random restarts…;
  - pixels fitted twice, with a link to Regions;
  - a χ² that is not a number;
  - a fit stopped at `chisq maxiter`;
  - too few sub-pixels, with a link to Running;
  - no GPU found, and a small `/dev/shm`.
- **The messages a user meets most,** each in an `alis-message` block, with what it
  means and what to do. They are chosen from the code, by WF's questions and these
  kinds:
  - the model file's syntax, labels, limits and links;
  - data files and their columns (the first data line without `columns=`, which
    dashboard Stage 15's candidate 10 changes, among them);
  - the sub-pixels' warnings;
  - a fit that stops at `maxiter`, or whose χ² is not a number;
  - GPUs and shared memory.

  About 25 messages, of ALIS's 456 at 82fa342 (335 errors and 121 warnings, in 39
  modules), fewer by those the removal takes. The review lists them, so that RJC can
  add those users ask about.
- **The GUI's own suggestions:** the pre-flight check and Warnings and options to
  resolve…, on the Fit page, linked once each.
- *Sources:* WF §4.1.2 and §4.4; the messages' modules (`load.py`, `minimise.py`,
  `model_eval.py`, `gpu.py`, `shared_arrays.py`, …); `alis/dashboard/preflight.py`.

### The tests (Task 3.2)

In `tests/test_docs.py`, Qt-free, so that they run in the `unit` batch.

**Every model file on a page is read by ALIS's loader.**
- Each block fenced as `alis` on any page is run through ALIS's loaders, as the
  GUI's full check runs them (`validate.full`: the settings, the data, the model,
  the links, the parameters and the sub-pixel grid), with the data in memory.
- A whole model (with `data read` or `model read`) is read as it is. A part of one
  is read inside a minimal model, by what it holds: settings alone; data lines
  alone; or model lines alone.
- A data file a block names is read from `examples/` where it is there, and is
  otherwise a synthetic spectrum that covers the ranges its line gives.
- A block that shows what ALIS refuses (the `1e4` label) is preceded by the comment
  `% ALIS refuses this:`, and the test checks that ALIS refuses it.
- The `{literalinclude}` of `fit_spectra.mod` is ALIS's own example. The harness
  runs it, so this test does not.

**Every message Troubleshooting quotes is one ALIS prints.**
- In each `alis-message` block, the parts filled in when the message is raised are
  written as `…`. The fixed parts, the text between them and between the lines,
  must all be among the string literals of one `msgs.error` or `msgs.warn` call in
  `alis/`. Its arguments are read with `ast`, through concatenations and
  `.format`, whose fields count as `…`.
- A message built by a function of its own (`config.renamed_setting`, for example)
  is found in that function. The test lists those functions.
- The test runs over every page, so a message quoted on Running (the sub-pixels'
  warnings) is checked too.

**Every data-line keyword and column is described.** The `keywords` and `colallow`
lists of `load.load_data`, read with `ast`, are each named in a table of The model
file.

**No page names a `context/` fit.** `LEFT_OUT` gains a pattern for the names of those
fits (the quasars' names, such as `J1358p6522`, and `DH_orders`), since a fit's name
needs no `context/` before it.

**Check** (each on a scratch copy): a block with an unknown keyword, and one with a
`1e4` label not marked as refused, fail the first test; a message reworded in
`alis/` fails the second; a keyword added to `load_data`'s list fails the third; a
page that names `J1358p6522` fails the fourth.

### One source (Task 3.8)

**WF becomes a pointer** (DQ.10 (a)). `doc/ALIS_workflow.md` keeps its address, and
holds:
- one paragraph: that ALIS's documentation is the site, at
  `https://alis-fitting.readthedocs.io/`, and its sources are `doc/source/`;
- a table from each section of the old WF to the page that now holds it;
- that the old guide is in the repository's history, at the commit before this one.

WF's sections that no page holds, each for a reason given in the table: §0.2's
examples and the GPU timings (`context/` fits), §4.1.2's history of the example's
bug fix (the page gives the lesson, not the history), and §7 (the v1 code, out of
date; Stage 5's How ALIS is organised is written from the code). The design
documents in `claude_prompts/` and `logs/` that cite WF's sections are history, and
are left as they are.

**The three comments** that cite WF cite the site's page, by its source in the
repository, so that the citation does not depend on a version of the site:
- `alis/dashboard/validate.py`, twice (tied labels given different starting values):
  `doc/source/user/fitting/model-file.md`, "Parameters";
- `alis/dashboard/preflight.py`, once (a free b starting below the threshold):
  `doc/source/user/fitting/troubleshooting.md`.

They are comments, so no batch is run for them. pre-commit passes on the two files.

**The log's table:** every section of the old WF (§0–§10) and every chapter of the
v1.0 manual (`doc/tex_files/`, as a checklist, DQ.3), with the page that holds it,
or why it was dropped. `to_be_completed.txt`'s items are ticked where a page now
does them: the first fit (Stage 2), the atomic table's note (3.6). Its lists of
errors and warnings are not made (DQ.15, DQ.18), and its other items wait for Stages
4 and 5.

### What stays as it is

- ALIS's messages (DQ.15), but for the refusal of what the removal takes (3.1). A
  message that a page finds unclear is logged, for dashboard Stage 15, not reworded.
- The GUI's pages and their images. A Stage 2 page gains a link to a Stage 3 page
  where it names what that page describes, with no other change.
- The v1.0 manual (DQ.11), and WF's history in git.

## Tasks

> Complete in order; log each in `ALIS/claude_prompts/logs/documentation_stage3_log.md`.
> After every task:
> - the site builds with no warning (`build-docs`, in a scratch venv with the `docs`
>   extra);
> - `tests/test_docs.py` passes;
> - pre-commit passes on the task's Python files (never on untracked `context/`).
>
> Task 3.1 changes ALIS, so it runs its batches (below). No other task changes ALIS's
> code (3.8 changes three comments), so the `unit` and `gui` batches run again at the
> close alone.
>
> Each page task (3.3–3.7) also reads its page against "How the pages are written":
> one question per page; tasks before detail; only what a user meets; ALIS's own
> words.

**3.1 — The removal (`alis/config.py`, `load.py`, `main.py`, `simulate.py`,
`bundle.py`, `alis/dashboard/settings.py`; DQ3.2–DQ3.4).**
- What "The removal" above gives: the code, the refusals, the tests and the records.
- **Check:**
  - on a scratch copy of `metal_line_abs`, each of the five settings stops ALIS with
    its reason, from the model file and from `--set`. In the GUI, the line is a
    problem of the model, and Remove the line removes it;
  - on the copy that Prompt 1 made with a systematics column, `systmodule=mysyst.py`
    stops ALIS with the reason when the data are read, before any fit. With
    `continuumpoly`, `sim random 2` and `sim systematics True` run as before, and
    write each realisation's `.rand` and `.syst` files;
  - `git grep -i "iterate model\|ihooks\|import_user_module\|reletter\|last_update"`
    outside the history (`claude_prompts/`, `logs/`, `doc/tex_files/`, the review
    scripts of `doc/dashboard/`) finds the refusals, their tests and the CHANGELOG,
    and WF until Task 3.8;
  - the batches, on a snapshot of the tree: `unit` and `gui`, and both under CI's
    versions. The regression harness's `fast` batch, from the repository: no case
    moves, since none uses what is removed;
  - pre-commit passes on the task's Python files.

**3.2 — The tests (`tests/test_docs.py`).**
- The four tests of "The tests" above, with the minimal models they read parts in.
- **Check:** they pass on the site as it is (it has no `alis` block yet); each
  scratch fault of their design fails them.

**3.3 — The model file (`doc/source/user/fitting/model-file.md`; DQ3.1).**
- The page of "The pages" above.
- **Check:**
  - every block on it is read by ALIS's loader, and the refused one is refused;
  - every keyword and column of a data line is in its tables;
  - the page and WF §1–§2 differ only where the code says so, each difference
    logged.

**3.4 — Running from the command line (`running.md`).**
- **Check:**
  - every command on it is run on a scratch copy of an example, and gives the files
    and the output the page says;
  - its three sub-pixel warnings are quoted as ALIS prints them, made with the
    tests' cases for them;
  - every option it names is one of `run_alis`'s parser's.

**3.5 — Synthetic data and simulations (`simulations.md`).**
- **Check:** each in a scratch folder, with a few restarts or realisations:
  - `examples/generate` and `examples/random` run as the page says;
  - on a copy of `metal_line_abs`: a convergence check, `sim perturb` (after the fit
    and from `sim beginfrom`), `sim random` with `sim repeat` and `sim startid`, and
    `sim systematics` with `continuumpoly` and a systematics column.

**3.6 — Atomic data (`doc/source/user/reference/atomic-data.md`).**
- **Check:** the columns and pseudo-ions are the table's (`atomic-data` skill); a
  model with `run atomic` naming a copy of the table runs; the `.xml` form warns as
  the page says.

**3.7 — Troubleshooting (`troubleshooting.md`).**
- **Check:**
  - every message quoted is found by the test, and each was seen, raised by a model
    or a run made for it;
  - the local minimum of `metal_line_abs` from b 0.5 km/s is found again, with the
    numbers the page gives;
  - each question links to the page that says more, and the Fit page's two
    sections are linked.

**3.8 — One source (`doc/ALIS_workflow.md`, `alis/dashboard/validate.py`,
`preflight.py`; DQ.10).**
- WF as a pointer, the three comments, and the log's table, as "One source" above.
- **Check:**
  - `git grep ALIS_workflow` outside `claude_prompts/` and `logs/` finds WF alone;
  - every section of the old WF is in the table;
  - pre-commit passes on the two files.

**3.9 — The review.** At the end of Task 3.8, Claude asks RJC to commit, merge the
branch into `alis_v2` and push it (DQ3.5 (a)). readthedocs builds `alis_v2`'s
hidden version, and CI runs on the push. Then a claude.ai page, built with the
`artifact-design` skill, in Stage 2's style, gives:
- the five pages on `alis_v2`'s hidden version, each with its link;
- what to look for on each: its tasks, and whether a modeller could write and run a
  `.mod` from it;
- what the removal took from ALIS, and the refusal a model that sets it meets;
- Troubleshooting's messages, so that RJC can add those users ask about;
- the differences from WF that the code decided;
- the stage's open questions, if any.

RJC's comments arrive as threads on it, and each is answered or applied before the
close.

**3.10 — The close.**
- The stage's checks:
  - the site builds with no warning, here and on `alis_v2`'s hidden version (its
    build of the review point);
  - the five pages have no `% Written in:` line, and the other 19 keep theirs;
  - every `alis` block is read by ALIS's loader, and every quoted message is
    ALIS's: the tests pass, and their scratch faults fail them;
  - the log's table holds every section of the old WF and every chapter of the v1.0
    manual;
  - no page names a `context/` fit;
  - no text a user sees says "dashboard" or "RJC";
  - the `unit` and `gui` batches pass.
- CI passes on every job of the review point's push.
- The log has the stage's counts (pages written, what the removal took, blocks and
  messages tested, tests, batches).
- Documentation Stage 4's document (`documentation_stage4.md`), drafted from the
  plan and this stage's log, with its queries.

RJC then merges the close into `alis_v2` and pushes it. Stage 4's first prompt
checks that `alis_v2`'s hidden version built that merge, and that CI passed on it.

## Skills to use for this stage

- `build-docs`: each task's build.
- `run-tests`: `tests/test_docs.py` after each task, the batches of 3.1, and the
  batches at the close.
- `gen-tests`: the tests of 3.1 and 3.2.
- `gui-dev`: the GUI's handling of a removed setting (3.1), headless.
- `run-example`: every command of Running, and the examples of Synthetic data and
  simulations.
- `convergence-check`: the convergence check and the restarts (3.5), and the local
  minimum (3.7).
- `check-fit`: the outputs Running describes (`.mod.out`, `_fit.dat`).
- `atomic-data`: the Atomic data page (3.6).
- Claude Code's `artifact-design` skill: the review page (3.9).

## Context

- `claude_prompts/documentation_stage0.md`: the outline (pages 11–15 and 19), "How
  the pages are written", "Errors and warnings", and DQ.10, DQ.15 and DQ.18.
- `claude_prompts/documentation_stage2.md` and its log: how a page is written and
  checked, and the GUI's pages these link to.
- `doc/ALIS_workflow.md` §1–§6, §9 and §10; `doc/tex_files/` and
  `to_be_completed.txt`, as a checklist (DQ.3).
- `alis/load.py` (the model file, the data, `set_params`, `check_argflag`,
  `import_user_module`), `config.py` (the settings, `RENAMED_SETTINGS`,
  `REMOVED_SETTINGS`), `main.py`, `simulate.py`, `convergence.py`, `outputs.py`,
  `save.py`, `report.py`, `bundle.py` (`unsupported`), `plot.py`, `plotscript.py`,
  `gpu.py`, `shared_arrays.py`, `logger.py` (`msgs`), and `scripts/run_alis.py`.
- `alis/data/atomic.ecsv` and `atomic_README`.
- `alis/dashboard/validate.py` (the full check the first test uses),
  `preflight.py`, `settings.py` and `model.py` (a removed setting in the GUI;
  dashboard Stage 14, Q14.8), and `actions.py` (Renumber labels…, for `out
  reletter`'s reason).
- `examples/` (`metal_line_abs`, `generate`, `random`), and `tests/` for the cases
  that raise the messages Troubleshooting quotes, and `test_subpixel_names.py` for
  how a removed setting is tested.
- `claude_prompts/dashboard_stage15.md`: candidate 2, items 10 and 14, and item 17,
  which the pages' notes name.
- `claude_prompts/deferred_work.md` §2.3 (`systmodule=`, on probation since Q6.17)
  and its item 18, for DQ3.3.

## Queries

*Raised by Claude with this draft (2026-11-28, Documentation Stage 2's Task 2.11).
Each gives Claude's lean.*

**DQ3.1 — The model file's whole model.** The page opens with a whole model, and then
explains its parts. Three choices:
- **(a)** `examples/metal_line_abs/model/fit_spectra.mod`, included from `examples/`.
  It is written by hand, in 26 lines: one data line, a Legendre continuum, and O I
  and Si II with their b tied by a label. The harness runs it in every `examples`
  job, so the page's model always runs. The Examples page (Stage 5) includes it too,
  from the same file.
- **(b)** Your first fit's model, as `run_alis --extract` writes it from the project
  the GUI saved. It connects the two pages, but it is written by the GUI (two snips
  merged, `nsubpixel=` on its data line, the GUI's labels), not as a modeller would
  write one.
- **(c)** A model written for the page, fenced as `alis`, which the first test reads.
  It can show more (a link, a zero level), but it is one more model to keep, and no
  fit runs it.

My lean: (a). The page is for writing a model by hand, and this one is short,
readable, and checked by a fit on every push. The parts it does not have (a link, a
zero level, a variable) are shown as short blocks in their own sections, which the
first test reads.

**Response:** I agree with your lean.

*Applied (Prompt 1): The model file opens with `fit_spectra.mod`, included from
`examples/metal_line_abs/model/`, as "The pages" gives. A link, a zero level and a
variable are short blocks in their own sections, read by the first test.*

**DQ3.2 — `iterate model`.** The setting names a Python module that changes the model
between fits. ALIS imports it with `ihooks`, a module of Python 2 that Python 3 does
not have, so on Python 3.13 every run with it stops. Checked on a scratch copy of
`metal_line_abs`:
- `--set 'iterate model itermod.py,itermod'` stops with "Cannot iterate model
  without 'ihooks' module installed";
- the form with the module alone, `itermod.py`, stops sooner, with "You can only
  pass two arguments (separated by a comma) to iterate+model": the setting's value
  is then a string, not a list of one.

No test or example uses it, which is why nothing noticed.
`systmodule=` had the same fault (through `imp`), and the refactor's Stage 6.5 fixed it
with `load.import_user_module`.

A fix of the import alone would not be enough. When the model is loaded again, each
line starts from the last line's keywords (dashboard Stage 15's item 14), and
`iterate model` loads it again after every fit.
- **(a)** The page says, in one note, that `iterate model` cannot run yet. Dashboard
  Stage 15's item 14 gains it: the import through `import_user_module`, and a test
  that iterates a model twice, once item 14 is fixed. Settings (Stage 4) lists it as
  ALIS has it.
- **(b)** The import is fixed in this stage, with a test, and the page describes the
  setting, with item 14's note.
- **(c)** `iterate model` is removed from ALIS: `REMOVED_SETTINGS` refuses it with its
  reason, and the page does not name it.

My lean: (a). A fix in this stage would change how ALIS runs, which the documentation
stages leave to the GUI's stages. And a fix that let it run before item 14 is fixed
would give wrong fits for any model whose lines differ in their keywords. If no one
uses it, (c) is also clean, and is Ryan Cooke's call.

**Response:** Let's remove `iterate model` from ALIS. This functionality has never been included as an example, and is not used by any of the users. Let's remove it from the code base and the documentation.

*Applied (Prompt 1), option (c):*
- *a new first task, 3.1, removes the `iterate` section: `IterateConfig` (with
  `iterate data`, which ALIS never read), `main.py`'s loop and its `ihooks` import,
  the bundle's reason, the GUI's entries, and the lexer's section ("The removal");*
- *a model that still sets either is refused with the reason, through
  `REMOVED_SETTINGS`, as the sub-pixels' old names are. `load.set_params` checks the
  removed names before the section, so that the reason is given;*
- *no page names it but Upgrading from ALIS v1 (Stage 4), which lists the removed
  settings from the code. The Simulations page loses its note, and Running's list
  of what a project cannot run loses it;*
- *the tasks are now 3.1–3.10, and Task 3.1 runs the `unit` and `gui` batches, and
  the harness's `fast` batch;*
- *`dashboard_stage15.md`'s item 14 and `deferred_work.md` name `sim repeat` alone,
  once the task is done.*

*Two more of its kind were found while reading for it: DQ3.3 and DQ3.4. The query
above says that Stage 6.5 fixed `systmodule=`. It fixed only the check that the
module can be imported (DQ3.3).*

*Raised by Claude at Prompt 1 (2026-11-28), from RJC's response to DQ3.2. Each gives
Claude's lean.*

**DQ3.3 — A systematics module of the user's own.** With `sim random N`, `sim
systematics True` changes each realisation's continuum before it is fitted again. A
data line's `systmodule=` names how, and `sim systmodule` does so for the lines that
name none: `continuumpoly` (or `default`), built in, fits a polynomial again to the
pixels that the line's `systematics` column marks; or a Python file of the user's
own, whose `loader` does it.
- **The built-in one runs.** On a scratch copy of `metal_line_abs`, with a
  systematics column that marks the continuum on either side of the lines (order 1),
  `--set 'sim random 2' --set 'sim systematics True'` wrote both realisations'
  `.rand` and `.syst` files, and their summaries.
- **A module of the user's own cannot run.**
  - `load_data` checks that it can be imported, through `load.import_user_module`
    (refactor Stage 6.5). `simulate.sim_systematics` then imports it again with
    `ihooks`.
  - On the same copy, with `systmodule=mysyst.py` (a `loader` that returns the flux
    as it is), the fit and the first realisation ran, and then ALIS stopped:
    "Cannot call user-defined function without 'ihooks' module installed."
  - `check_argflag` checks `sim systmodule` with `__import__`, inside a bare
    `except:`, which reports any fault as "Could not import module …".
  - `bundle.unsupported` refuses every `systmodule=` but `none`, the built-in one
    too.
- **Who uses it.** No test or example. In RJC's fits in `context/`, five set `sim
  systematics True` (two with `sim systmodule default`), and one data line names a
  module of its own (`systematics_fluxcal.py,regDpow`, in Q0913p072). Each of those
  lines is commented out. `deferred_work.md` §2.3 has `systmodule=` "on probation"
  since Q6.17, and its item 18 is "Deciding whether to keep `systmodule=`, which
  nobody uses". §2.3 says that Stage 6.5 revived it, but only the check was.

The options:
- **(a)** Removed, as `iterate model` is. `systmodule=` and `sim systmodule` take
  `continuumpoly`, `default` or `none`. Any other value is refused when the model is
  read, with the reason. `import_user_module`, `check_argflag`'s import,
  `sim_systematics`' branch for a module, and the bundle's reason go. The page
  describes `continuumpoly`, and `deferred_work.md`'s item 18 is closed.
- **(b)** Fixed. `sim_systematics` takes the module through
  `load.import_user_module`, as `load_data` does, and so does `check_argflag`. A
  test runs a module of its own through `sim random` with `sim systematics`, and the
  bundle's reason spares the built-in one. The page says what a module's `loader`
  takes and returns.
- **(c)** The page says that a module of one's own cannot run yet, and it waits in
  `deferred_work.md` §2.3.

My lean: (a). It is DQ3.2's case: it has never run on Python 3, no example or
user's fit uses it, and it has been on probation since Q6.17. The built-in
polynomial covers the continuum, which is what the two of RJC's fits that name one
name (`sim systmodule default`). If a case like Q0913p072's flux calibration is one that Ryan
Cooke wants to keep, (b) is small: a few lines, and a test.

**Response:** We should remove it, as per your lean. If we find a need for this fucntionality in the future it will be part of dedicated development, but for now, it is not important or used often enough to be needed. I also do not currently have access to the Q0913p072 script, so I cannot test it. Let's remove it from the code base and the documentation. We can add it to deferred work if we want to revisit it in the future.

*Applied (Prompt 2), option (a):*
- *`systmodule=` and `sim systmodule` take `continuumpoly`, `default` or `none`.
  Anything else is refused with the reason: on a data line when the data are read,
  and in `sim systmodule` by `check_argflag`;*
- *`import_user_module`, `check_argflag`'s `__import__`, `sim_systematics`' branch
  for a module (with its `ihooks`), and the bundle's reason for `systmodule=` go,
  with `test_load_files.py`'s three tests of the import;*
- *the Simulations page names `continuumpoly` alone, and The model file gives
  `systmodule`'s two values;*
- *`deferred_work.md`: §2.3 and item 18 are closed, and a low-priority item keeps a
  module of the user's own as possible dedicated development.*

**DQ3.4 — Three settings that ALIS never reads.** `run last_update`, `run logn` and
`out reletter` are in `ArgFlag`, so `run_alis --list-settings` lists them, and the
Settings page (Stage 4) would too. Nothing in ALIS reads them: `run last_update` is
named only by a line of `load.py` that is commented out, and `out reletter` is v1's
"reletter the tied/fixed parameters starting from 'A'" (the v1.0 manual). The GUI
already leaves the three out, as "ALIS does not use it" (`settings.LEFT_OUT`), with
`iterate data`, which goes with its section. No model in `examples/` or `context/`
sets any of them.
- **(a)** Removed with `iterate model`, in Task 3.1. Each is refused with its
  reason, "ALIS does not use it", and the GUI offers Remove the line.
  `settings.LEFT_OUT` keeps `run modname` alone.
- **(b)** Kept. The Settings page lists each as a setting that ALIS does not use.

My lean: (a). They are the case of `iterate data`. A model from ALIS v1 that sets
one is told why, and what to do, as for the sub-pixels' old names.

**Response:** I agree with your lean to remove it. Note that the Components Tab has the functionality of relettering the tied/fixed parameters, so I think it is OK to remove `out reletter` from the code base and the documentation. The other two settings are not used anywhere, so they can be removed as well.

*Applied (Prompt 2), option (a): the three join `iterate model` and `iterate data`
in `REMOVED_SETTINGS`, five in all. `out reletter`'s reason names the GUI's
Renumber labels… (Components tab, `components.renumber`). The GUI's `LEFT_OUT`
keeps `run modname` alone.*

*Raised by Claude at Prompt 2 (2026-11-28), from RJC's change to how the stage
reaches `alis_v2`.*

**DQ3.5 — Where the review reads the pages.** The review (3.9) and the close (3.10)
were built on the pull request's preview, and readthedocs builds a preview for a
pull request alone. With no pull request, nothing builds the stage's pages on
readthedocs until `alis_v2` is pushed. The branch is on this computer alone, and CI
runs on a push.
- **(a)** The review point is merged into `alis_v2`. After Task 3.8, RJC merges the
  branch into `alis_v2` and pushes it. readthedocs builds the hidden version, CI runs
  on the push, and the review page links the pages at
  `https://alis-fitting.readthedocs.io/en/alis_v2/`. What the review changes is
  merged at the close. `alis_v2_backup` keeps Stage 2's `alis_v2` meanwhile.
- **(b)** The branch as a hidden version. RJC pushes `alis_v2_doc_stage3` and
  activates it on readthedocs, as Stage 1 did. The review links its pages, CI runs
  on each push of the branch, and the version is deactivated after the merge.
- **(c)** A local build. The review page carries the five pages as the site builds
  them here, with its theme, published with it. readthedocs and CI are checked only
  after the merge, at Stage 4's first prompt.

My lean: (a). It needs no change on readthedocs, the review reads the pages as
readthedocs builds them, and CI runs before the close. The backup is what makes an
unfinished `alis_v2` safe, and its version is hidden, so no user sees the review
point. Stage 2's review point was a commit and a push too; only where it goes
changes.
(b) is as good, at the cost of a version to activate and deactivate; (c) checks
readthedocs only after the stage is closed.

**Response:** I agree with option (a), that is the intention. I will merge the branch into `alis_v2` and push it when requested during the development.

*Applied (Prompt 3), option (a), as the review (3.9) and the close (3.10) already
give: at the end of Task 3.8, Claude asks RJC to commit, merge the branch into
`alis_v2` and push it; the review then links the pages on `alis_v2`'s hidden
version, and CI is checked on that push. The close is merged and pushed the same
way.*

## Prompts

> RJC will be responsible for writing this section.
1. Please read my responses to your queries, the ALIS code base, and the dashboard development (their design documents and logs) and the documentation prepared so far (their design documents and logs). If anything is unclear, ask in the Queries section, and I will respond; when everything is clear, please update this document to reflect any changes to the design document based on my responses. Please let me know when you are ready to proceed with the next steps of the documentation development in this stage.
2. I have responded to your queries. Please review these responses and update the design document if required. If you have any further questions or need clarification, please ask in the Queries section. Once everything is clear, please confirm that you are ready to proceed with the firs task of stage 3. Note that I will not be performing a Pull Request this time. I will instead merge straight into the `alis_v2` branch. I have instead created a new backup of the `alis_v2` branch (`alis_v2_backup`) that will store the state of the branch at the end of the preceding stage. Please let me know when you are ready to proceed with the first task of stage 3.
3. I have responded to your queries. Please review these responses and update the design document if required. If you have any further questions or need clarification, please ask in the Queries section. Once everything is clear, please confirm that you are ready to proceed with the first task of stage 3.
4. Please execute the tasks in order. There is no need to stop between tasks unless you encounter an issue that requires clarification (in which case, please ask the question in the Queries section) or if the context reaches 75% or more.
5. I've pushed all the changes, and everything looks good, so let's continue with the next tasks in this stage of development, or close the stage if everything is compelte and draw up the design document for the next stage. If anything is unclear, please ask in the Queries section and I will respond.