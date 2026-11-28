# Documentation Stage 2 — log

*The stage's document, `documentation_stage2.md`, was written at Documentation Stage
1's close (Task 1.9, its Prompt 4), and changed after it for the readthedocs builds
(both logged in `documentation_stage1_log.md`). This log starts with Stage 2's
Prompt 1.*

## Prompt 1 (2026-11-28): RJC's responses to DQ2.1–DQ2.3 applied

**The responses**, each the lean (a):
- DQ2.1: ALIS is installed from a clone of the repository, with `pip install
  ".[gui]"`. PyPI is settled at the release.
- DQ2.2: the Help link opens the installed version's pages, `latest` for a
  development version. The release tags take the form `v2.0.0`.
- DQ2.3: Your first fit's command-line half runs the project that the GUI saved.

**RJC's steps, checked:**
- the branch `alis_v2_doc_stage2` is at deb160c ("stage 2 initalised"), two commits
  ahead of `alis_v2` (7590f56): the notes made after Stage 1's close (c5c6799) and
  this document;
- the pull request is #19, `alis_v2_doc_stage2` into `alis_v2`;
- readthedocs build 36220354, the pull request's preview at deb160c, succeeded. The
  preview answers at `https://alis-fitting--19.org.readthedocs.build/en/19/`, and so
  does `user/gui/fit.html` on it.

**Read again, for this prompt:**
- the stage's design against the code: `actions.py` (68 actions, `TAB_GROUPS`), the
  dialogs of `alis/dashboard/qt/` (with their titles), the Help menu's handlers and
  `shown_tab` in `qt/window.py`, and the Fit tab's sub-tabs;
- `alis/bundle.py` and `results.py`, for the command-line run of a project. Its
  outputs replace the project's latest run, and the Fit tab lists the run as from
  the command line (`cmd`);
- `pyproject.toml`'s packages (`alis*`, `alis/data/*`), and CI's triggers (every
  push, and every pull request).

**A scratch build** (a two-page site with furo and MyST, in the scratch venv), to
test the plan's `html_static_path`:
- an `{image}` of `/_static/screenshots/assign.png`, with no static path, built
  with `-W` and no warning;
- the image was copied once, to `_images/assign.png`, and the page's `<img>` points
  there. A static path would have copied the whole folder again, to `_static/`;
- `## Results` gave the anchor `results`.

**Changed in `documentation_stage2.md`:**
- **DQ2.1:**
  - Installing gives `git clone`, `cd ALIS` and `pip install ".[gui]"` (with `gpu`
    as `".[gui,gpu]"`);
  - updating is `git pull`, then the same install;
  - the install's check is `run_alis fit_spectra.mod` in the clone's example;
  - one sentence says that the `alis` on PyPI is another project's.

  Your first fit reads its spectrum from the clone. Task 2.3's check clones the
  stage's branch from the local repository, since `master` holds v1 until the merge.
  The GUI's two messages that name the extras stay as they are.
- **DQ2.2:** `helpdocs.version_slug` gives `latest` for `.dev`, and `v` with the
  version otherwise. Task 2.1's check names both addresses.
- **DQ2.3:** Your first fit's second half is `run_alis first_fit.model` and
  `run_alis --extract first_fit.model`. Task 2.8's check runs both.
- **Beyond the responses:**
  - no `html_static_path` (the scratch build above). `conf.py`'s comment says why;
  - the completeness test looks for a tab's actions on that tab's page;
  - "RJC first" marks the branch, the pull request and its preview as done;
  - a header note, and Applied notes under DQ2.1–DQ2.3.

**Changed elsewhere:**
- `documentation_stage0.md`:
  - Stage 2's tasks 1, 7 and 8: the clone, the project run from the command line,
    and the tags;
  - Stage 5's "Before the release": RJC decides whether ALIS goes on PyPI, and
    under which name;
  - "After the documentation": the tags `v2.0.0`, and the automation rule that
    activates them;
  - a header note.
- `deferred_work.md` §1.2: Stage 2's queries are answered, and it is built on its
  branch, previewed through its pull request.

No query is open, and no code was changed. The stage is ready for Task 2.1.

## Prompt 2 (2026-11-28): the tasks, in order

### Task 2.1 — Help → ALIS documentation

**Written:**
- `alis/dashboard/helpdocs.py` (no Qt): `SITE`; `PAGES`, the start page (None) and
  the five tabs to their pages; `SECTIONS`, Inspect, Results and Compare to their
  anchors on the Fit page; `version_slug` (`latest` for a version with `dev` in its
  number, `v` and the version otherwise; DQ2.2 (a)); `url(tab, subtab, version)`.
  A name that is not a tab gives the start page's; a sub-tab counts only on the Fit
  tab.
- `actions.py`: `help.documentation`, "ALIS documentation", first in the Help menu,
  tooltip "Open the documentation's page for what is in view, in your web browser",
  no key (F1 stays Keyboard shortcuts). The actions are 69.
- `qt/window.py`: `do_help_documentation`, which takes the tab in view (none on the
  start page, from the stack) and the Fit tab's sub-tab, and opens the address with
  `open_url` (`QDesktopServices.openUrl`), which the tests replace. If the browser
  cannot be opened, `tell` gives the address.
- Tests:
  - `tests/test_dashboard_helpdocs.py` (`unit`, 10): every tab has its page; the
    version (`2.0.0.dev0`, `2.1.0.dev3` → `latest`; `2.0.0`, `2.0.1`, `2.1.0rc1` →
    their tags); the installed version by default; each tab and the start page; the
    sub-tabs' sections, and a sub-tab ignored elsewhere; the Help menu's order;
  - `tests/test_docs.py`: the Help link's pages are in `PAGES`;
  - `tests/test_dashboard_qt_helpdocs.py` (`gui`, 4): the Help menu; the start
    page; each tab and each sub-tab, triggered in the window; the browser that
    cannot be opened;
  - `test_dashboard_actions.py`: the Help menu's titles.
- `CHANGELOG.md`: under Added.

**Check:**
- The `gui` tests, headless, are `gui-dev`'s check: the Help menu lists ALIS
  documentation, Keyboard shortcuts and About ALIS; on each tab and sub-tab the
  action asks for its page's address (`open_url` replaced).
- `…/en/latest/user/gui/overview.html` for 2.0.0.dev0, `…/en/v2.0.0/…` for 2.0.0.
- `test_gui_by_name.py` passes (the new texts say neither word).
- pre-commit passes on the seven Python files (black re-wrapped two tests).
- Batches, on a snapshot of the tree (`snap_t21`):
  - `unit`: 2535 passed, 119 skipped (Stage 1's close: 2524, plus the 10 and the 1);
  - `gui`: 346 passed (342, plus the 4), 12 min 6 s;
  - under CI's versions, numba hidden: `unit` 2525 passed, 129 skipped; `gui` 346
    passed (11 min 36 s).

### Task 2.2 — `screenshots.py`

**Written:**
- `doc/source/screenshots.py`: `SHOTS` (every file it writes); `SCREENS`, filled by
  `@screen(...)`; the helpers of the review pages' scripts (`pump`, `shoot`,
  `shoot_dialog`, `done`), written again, not imported; `main`, which checks that
  `SHOTS` and the screens agree, runs the screens whose files are asked for (all by
  default), and reports each screen that fails.
- Your first fit's run (`first_fit_steps`), the steps of
  `tests/test_dashboard_qt_end_to_end.py`, which already make the example's fit from
  its spectrum in the window: New project… with `OI_SiII.dat` (its first three
  columns) and z = 0; SNIP O I 1302 and Si II 1304, each with the fit region
  1301–1305 Å; the two snips, which share pixels, merged; Auto first guess; one
  component (O I and Si II sharing z and b), T Fixed at… 8000 K; Run; Save. It took
  24 s with every image.
- `first_fit.json`: the Fit statistics (χ², degrees of freedom, χ²ν, iterations,
  why it stopped) and each row's value and error, as Results shows them.
- `introduction-figure.png`: Figure 1 of the fit, its grid made 2 × 1 and its size
  7 × 2.4 in, drawn by the figure's own script (`figscript.run`, 150 dpi, LaTeX).
- `conf.py`: a comment on why there is no `html_static_path`.
- `tests/test_docs.py`, 3 tests: `SHOTS` (read with `ast`) names each file once;
  every image a page uses (`{image}`, `{figure}`, `![…](…)`) is
  `/_static/screenshots/<name>`, exists and is in `SHOTS`; the folder holds nothing
  else.

**Found, and fixed:**
- **This computer's name was on screen and in the JSON.** Fit statistics' "Run from"
  read "the GUI on" this computer's name (`run.json`'s `host`, written by
  `platform.node()` in the run's process). The script now writes `my-computer` in
  the run's record before any image of the Fit tab. The JSON keeps only what does
  not depend on the computer or the clock.
- **The temporary folder's path was in the images**: the status bar, the New
  project dialog, the recent projects. Every label, line, list row and table cell
  under it now shows `/Users/me/fits` in an image, put back after. The spectrum is
  copied into that folder, so no path of the repository shows either.
- **The status bar's width moved from run to run**, with the temporary folder's
  random letters. The window is laid out again before each grab.
- The first figure was 3 × 3 cells for 2 panels, a third of its width empty.

**Check:**
- Run from a copy of the tracked files (no `context/` folder at all), the script
  wrote every file of `SHOTS`. Against the repository's run: `first_fit.json` the
  same, and each image the same pixel for pixel, apart from Results' run time and
  clock (740–1287 × 161–329). So nothing it reads is under `context/`.
- Planted in a scratch copy, each fault failed its test: a page with an image that
  does not exist; a file in the folder that `SHOTS` does not name.
- Two runs of the fit gave the same numbers: χ² 358.7442 (initial 366.5167), 363
  degrees of freedom, χ²ν 0.9883, 4 iterations; log N(O I) 13.984 ± 0.015, log
  N(Si II) 13.044 ± 0.049, b 5.09 ± 0.37 km/s.
- pre-commit passes on `screenshots.py`, `conf.py` and `test_docs.py`.

### Task 2.3 — Introduction and Installing

**Written:**
- `user/start/introduction.md`: what ALIS fits (emission, absorption, the
  instrument; χ²; fixed, limited and tied parameters; several spectra), the figure
  with its caption, the two ways to use ALIS and projects, where to go next, and
  citing.
- `user/start/installing.md`: the clone and `pip install ".[gui]"` (DQ2.1 (a)), the
  sentence on PyPI's `alis`, the extras' table (`gui`, `gpu`; CUDA from the driver;
  linetools on its own; the developers' extras named once), the check (`alis`, and
  `run_alis fit_spectra.mod` in the clone's example), and updating.
- `doc/installing.rst` removed (with `rm`; RJC's commit records it).
- Both pages lose `% Written in:`, and their `% Sources:` name what they were written
  from.

**Check:**
- In a fresh venv (Python 3.13.12), from a clone of the local repository at
  `alis_v2_doc_stage2` (deb160c; `master` holds v1 until the merge): `pip install
  ".[gui]"` installed ALIS 2.0.0.dev0 with numpy 2.5.5, scipy 1.18.1, astropy 8.0.3,
  matplotlib 3.11.2, PySide6 6.12.0, QtPy 2.4.3 and pyqtgraph 0.14.0; `alis --help`
  says "ALIS GUI v2.0.0.dev0: …"; `alis` kept its start page open for 20 s
  off-screen; `run_alis fit_spectra.mod` exited 0 and wrote `fit_spectra.mod.out`,
  `.pdf`, `.covar` and `.mod.report`.
- What the page said `run_alis` prints was corrected from that run: χ² at each
  iteration and the reason it stopped come before the files it writes.
- The extras' table matches `pyproject.toml`.
- `git grep installing.rst` outside the history: the Installing page's sources, and
  the v1.0 manual's `install.tex`, which is not edited (DQ.11).
- The site builds with `-W`; `test_docs.py` passes (51).

### Tasks 2.4–2.7 — The GUI's pages

**Written**, each from the code and WF §4.3, in the window's own words, with its
`% Written in:` line gone and its `% Sources:` brought up to date:

| Page | Words | Images |
|---|---|---|
| The GUI at a glance (`overview.md`) | 933 | `start-page.png`, `window.png` |
| Data | 814 | `first-fit-new-project.png`, `add-spectrum.png`, `data-tab.png` |
| Regions | 889 | `regions-tab.png`, `lsfspline-knots.png` |
| Components | 738 | `first-fit-components.png` |
| Fit | 1476 | `fit-inspect.png`, `first-fit-results.png`, `warnings-dialog.png`, `fit-compare.png`, `random-restarts.png`, `export-dialog.png` |
| Figure | 535 | `figure-tab.png`, `panel-options.png` |
| Earlier fits and several spectra | 686 | `snips-assign.png`, `two-spectra.png` |

The Fit page has the headings Inspect, Results and Compare, which the Help link
opens. Its two tables give each refusal and note of the pre-flight check
(`preflight.py`'s docstring) and each warning that Warnings and options to resolve…
offers a fix for (`results.py`: chisq maxiter, not converged, and the three of too
few sub-pixels), with what to do. The suggestions are `results.py`'s own words.

**Changed from the design:**
- Three images that the design named are not made, since the page uses one that is
  the same view: `new-project.png` (Data uses `first-fit-new-project.png`),
  `column-roles.png` (Column roles… is the Add a spectrum (ascii) dialog under
  another title, so `add-spectrum.png` stands for both), and `fit-results.png` and
  `components-tab.png` (Fit and Components use Your first fit's).
  `add-spectrum.png` is new.
- `window.png` shows Fit · Inspect with the `.mod` panel open, not the Data tab,
  which `data-tab.png` already shows.
- `regions-tab.png` is taken before the merge, so that it shows pixels fitted twice
  and the Snip box's three fixes.
- "More on this tab" is on Regions and Components alone. The other pages had nothing
  left to put there.

**Found while writing:**
- WF gives F10 for Keyboard shortcuts; the code has F1, which the page gives (noted
  in `documentation_stage0.md` already).
- Load snips… loads nothing if one file cannot be read or placed
  (`regions.do_load_snips`); the page says so.
- A fit's `.mod.out` beside its `.mod` comes in as its run
  (`test_an_imported_fit_with_its_mod_out_enables_it`); the page says so.
- The Add a spectrum (ascii) dialog's button reads Add for a new spectrum and Keep
  for a change; its image now shows Add.
- MyST reads a directive's option continued on the next line as content, and warns:
  each `:alt:` is on one line.

**Screens added to `screenshots.py`:** the start page and the window; Add a spectrum
(ascii) and the Data tab; the Regions tab before the merge, and Set LSFSpline
knots… (Delta Function at 7 km/s); Fit · Inspect, Random restarts… and Export…;
Compare, after the first run is committed and a second made with T free (it found
T = 33,422 ± 26,860 K, the degeneracy the page leaves to Compare); Warnings and
options to resolve…, for the example's reference outputs stored as a run stopped at
chisq maxiter (as Stage 13's review did); the Figure tab drawn, and Panel options;
Open a fit (.mod)… of two spectra (the tests' synthetic fit: O I cut from one, Si II
from a noisier copy), its Where the snips of … go, and the Data tab of the project
it made. Every screen draws from a copy of Your first fit's project, the shipped
example, or the tests' synthetic fits.

**Check:**
- Each image was looked at: it shows what its paragraph says, and no path but
  `/Users/me/fits` and no computer's name but `my-computer`. The Figure tab first
  showed its old grid and size beside the new preview; it is refreshed before
  drawing.
- Every action and dialog that the pages name has the name the window gives it: the
  completeness test of Task 2.9 checks them against `actions.py` and the dialogs'
  titles.
- The site builds with `-W`; `test_docs.py` passes.

### Task 2.8 — Your first fit

**Written:** `user/start/first-fit.md` (726 words, 4 images): the spectrum and how it
was made (log N(O I) 14.0, log N(Si II) 13.0, b 5 km/s, T 8000 K, 7 km/s, S/N 20,
from `generate_spectra.mod`); the five steps in the GUI (the fourth column set to
Ignore, which ALIS guesses is a continuum); the numbers as a table; and the
command-line half, `run_alis first_fit.model` and `run_alis --extract
first_fit.model` (DQ2.3 (a)).

`first_fit.json` now holds only what the page quotes: χ², the degrees of freedom,
χ²ν, and log N(O I), log N(Si II) and b with their errors. `test_docs.py`'s
`test_your_first_fit_quotes_the_numbers_of_its_run` checks that each is on the page.

**Check:**
- The steps are `screenshots.py`'s, made in the window from the shipped spectrum;
  the page's numbers are its run's.
- The command-line half, on the project those steps saved (made by a scratch script
  that calls `first_fit_steps`): `run_alis first_fit.model` exited 0 with χ²
  358.744163, χ²ν 0.988276, and the best fit log N(O I) 13.9843920 ± 0.0154789,
  log N(Si II) 13.0436219 ± 0.0492303, b 5.091444 ± 0.366810: the GUI's numbers to
  the places it shows them. `run_alis --extract first_fit.model` wrote
  `first_fit/model/first_fit.mod`, `.mod.out`, `.mod.report`, and the snip and its
  `_fit.dat` in `first_fit/data/`, as the page says.
- A scratch copy with 13.984 changed to 13.985 on the page fails the test.

### Task 2.6's test — the Help link's anchors

`test_the_help_links_sections_are_headings_of_the_fit_page`: each anchor of
`helpdocs.SECTIONS` is a heading of the Fit page, by MyST's rule (lower case,
punctuation dropped, spaces as hyphens). A scratch copy with `## Results` renamed
fails it.

### Task 2.9 — The completeness test

**Written** (`tests/test_docs.py`):
- `test_every_action_is_described_on_a_page_of_the_gui`: each action of `ACTIONS`
  but Cut, Copy, Paste and Select all, by its text, on its tab's page for a tab's
  action, or on any page of the GUI (and Your first fit) for the others. The pages'
  lines are joined first, so that a name may wrap.
- `test_every_dialog_is_listed_and_described`: `dialog_classes()` finds, with `ast`,
  every class of `alis/dashboard/qt/` that derives from QDialog, directly or through
  another (23, as `documentation_stage0.md` counted), with the start of the title
  it sets where that is a literal (a constant, a `+` or a `.format`). Each must be
  in `DIALOGS`, whose entries must still exist; a literal title must begin with its
  words; and each entry's words must be on a page of the GUI. `AskDialog`,
  `PlanDialog` and `NameDialog` are general, titled by what opens them, and exempt.
  `LsfFileDialog` ("Resolution of …") and the Column roles dialog are listed.
- `test_every_image_screenshots_py_makes_is_used`, beyond the design: no image is
  committed that no page uses.

Six dialogs were then named on their pages: Unblind the analysis, Keys and mouse ·
*tab* tab, Add an ion to *system*, Continue from the best fit, Restore the model of
*run*, Random restarts of *run*, and Resolution of *dataset*.

**Check:** each planted fault, in a scratch copy of `alis/`, `doc/source/` and the
test, failed it:
- an action added to `ACTIONS` ("A new thing": no page names it);
- a dialog class added (not in `DIALOGS`);
- Relink spectra retitled (its title differs from `DIALOGS`);
- Auto first guess named on Your first fit but not on Regions (a tab's action on
  another page alone).

**After Tasks 2.2–2.9:**
- `screenshots.py` makes 21 files (20 images and `first_fit.json`), 1.7 MB in all,
  in 82 s.
- The site builds with `-W`, and its `_images/` holds the 20 images once.
- `test_docs.py` has 56 tests (Stage 1's close: 47).
- The ten pages have no `% Written in:` line, and the other 24 keep theirs.
- pre-commit passes on `test_docs.py`, `screenshots.py` and `conf.py`.

### Task 2.10 — The review

Published, draft 1: https://claude.ai/artifact/K4Xi4mjwaqpMskFiMM7YSc (private to
RJC). Built by the session scratchpad's `build_doc2_review.py`, with Stage 1's
page's style, so that the two read as a series. It gives:
- the pull request's preview, `https://alis-fitting--19.org.readthedocs.build/en/19/`,
  which shows the pages once this stage's commits are pushed;
- what to look for, and the ten pages, each with its link on the preview, its
  sentence of purpose, its words and images, and what to look for on it;
- Your first fit's numbers, from `first_fit.json`, and the command line's check;
- the Help link's addresses, and that `latest` builds nothing until the merge;
- the 20 images, each with the page that uses it;
- the choices made beyond the design, and the checks.

No question is open.

**Also:** `CHANGELOG.md`, under Added, the pages and their images and tests; under
Removed, `doc/installing.rst`.

**The `unit` batch after Task 2.9** (snapshot `snap_t29`): 2543 passed, 119 skipped
(Task 2.1's 2535, plus `test_docs.py`'s 8 new tests). Nothing in `alis/` changed
after Task 2.1, so its `gui` batch (346) stands until the close runs it again.

Task 2.11 waits for RJC's comments on the review page, and for CI and the preview
after RJC's push.

## Prompt 3 (2026-11-28): Task 2.11, the close

RJC committed Tasks 2.1–2.10 (82fa342, "stage 2 review point") and pushed. Prompt 3:
"I've pushed all of the changes, and everything looks good, so let's continue with
the next tasks in this stage of development." The review page has no comment
threads.

### Task 2.11 — The close

**The stage's checks**, at 82fa342:
- **The site builds with no warning**, here (`sphinx-build -W --keep-going`, in the
  scratch venv with the `docs` extra, from a `git archive` of 82fa342) and on the
  pull request's preview (readthedocs build 36232542 of #19, at 82fa342,
  `-W --keep-going`: "build succeeded"). The build's `_images/` holds the 20 images
  once (1.7 MB).
- **On the preview**, the ten pages answer (HTTP 200), and between them they show all
  20 images.
- **The ten pages have no `% Written in:` line.** The other 26 pages: the front page
  and About ALIS were written in Stage 1, and the 24 others keep theirs (Stage 3: 5,
  Stage 4: 9, Stage 5: 10). Task 2.11's "the other 26 keep theirs" counted those
  two, which never had one.
- **Every tab and sub-tab has its page and its Help link:** the `gui` test walks
  `actions.TABS` and the Fit tab's own sub-tabs, and each opens its page's address.
- **The images are made by `screenshots.py` alone,** from `examples/metal_line_abs`
  and the tests' synthetic fits (`dashboard_fits`, `dashboard_qt_helpers`): it reads
  nothing under `context/`, and `test_docs.py`'s tests of the folder pass.
- **The completeness test passes**, and so does the test that Your first fit quotes
  `first_fit.json`'s numbers.
- **No text a user sees says "dashboard" or "RJC":** `test_docs.py`,
  `test_gui_by_name.py` and `test_dashboard_helpdocs.py` pass (69).
- **The batches**, on a snapshot of 82fa342: `unit` 2543 passed, 119 skipped (2 min
  7 s); `gui` 346 passed (11 min 40 s). These are Tasks 2.1 and 2.9's counts.

**Found, and fixed (in the check, not in ALIS):** the first run of the batches gave
`unit` 2161 passed and 224 skipped, and `gui` 302 passed and 44 skipped. The
snapshot was the cause: `git archive` writes `context/voigt_gpu/` (tracked) as a
real `context/` folder, so the link to the repository's `context/` landed inside it,
as `context/context`, and every test over the `context/` fits dropped out
(`test_bundle.py` collected 70 in place of 107, for example). With the folder
replaced by the link, `pytest -m unit --co` collects 2662, and the batches give the
counts above. The repository's own `context/` holds a link of the same kind,
`context/context` (untracked, made on 2026-11-25), which RJC may delete.

**CI**, at 82fa342: every job passed in both runs, the push's (46166715321) and the
pull request's (46166718935). `lint` and `docs` under a minute; `unit` 2–3 min;
`examples` 4–10 min; `gui` 23–27 min on macOS, and 27 min (push) and 50 min (pull
request) on Ubuntu.

**The stage's counts:**
- **Pages:** ten written in full (6,667 words; Fit the longest, at 1,248): the three
  of Getting started and the GUI's seven. With Stage 1's two, 12 of the 36 are
  written.
- **Images:** 20 PNGs and `first_fit.json`, 1.73 MB in all (1,728,631 bytes), made by
  `screenshots.py` in 82 s. The design planned 23 images and about 3 MB.
- **ALIS:** `alis/dashboard/helpdocs.py` (new, no Qt); the action
  `help.documentation` (the actions are now 69); `do_help_documentation` and
  `open_url` in `qt/window.py`. `doc/installing.rst` removed.
- **Tests:** `test_docs.py` 56 (Stage 1's close: 47); `test_dashboard_helpdocs.py`
  10 and `test_dashboard_qt_helpdocs.py` 4 are new; `test_dashboard_actions.py`
  reads the Help menu's three items.
- **Batches:** `unit` 2543 passed, 119 skipped (Stage 1's close: 2524); `gui` 346
  (342). Under CI's versions, at Task 2.1: `unit` 2525 passed, 129 skipped; `gui`
  346.

### Documentation Stage 3's document

`claude_prompts/documentation_stage3.md`, written from `documentation_stage0.md`'s
Stage 3, this log and 82fa342:
- **What it builds:**
  - The model file, Running from the command line, Synthetic data and simulations,
    Atomic data, and Troubleshooting;
  - four tests in `test_docs.py`: every `alis` block is read by ALIS's loaders (as
    the GUI's full check runs them, with the data in memory), every `alis-message`
    quote is in one `msgs.error` or `msgs.warn` call, every data-line keyword and
    column is on The model file, and no page names a `context/` fit;
  - WF as a pointer, and the three comments of `validate.py` and `preflight.py`
    citing the site's pages by their sources.
- **Two changes to the plan:** the tests come first (3.1), and the test of the
  data-line keywords is new.
- **Found while drafting:**
  - WF §2.2 lacks three of the sixteen data-line keywords (`bufferpix`,
    `systematics`, `systmodule`) and four of the ten columns;
  - WF §6.2's `sim newstart` is on by default, and the restarts are `sim perturb`;
  - WF §10 calls `atomic.ecsv` a VOTable with `nrows`;
  - **`iterate model` cannot run on Python 3.** It imports `ihooks`, a module of
    Python 2. On a scratch copy of `metal_line_abs`, `--set 'iterate model
    itermod.py,itermod'` stopped with "Cannot iterate model without 'ihooks' module
    installed", and the module alone stopped sooner, with "You can only pass two
    arguments …", since the value is then a string.
- **Its queries, each with a lean:**
  - DQ3.1, the whole model that opens The model file (lean:
    `metal_line_abs/model/fit_spectra.mod`, included from `examples/`);
  - DQ3.2, `iterate model` (lean: a note on the page, and the fix joins dashboard
    Stage 15's item 14, which it meets).

**Also changed:** `documentation_stage0.md` (a header note on Stage 2's close and
Stage 3's document), `deferred_work.md` §1.2 ("Planned"), and this stage's document
(a header note).

Documentation Stage 2 is closed. RJC merges pull request #19 into `alis_v2`; Stage 3
waits for RJC's answers to DQ3.1 and DQ3.2, and for its branch,
`alis_v2_doc_stage3`, with its pull request.
