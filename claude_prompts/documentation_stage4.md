# Prompt file for ALIS documentation -- STAGE 4

> **The reference, made from the code.** After this stage, every model function,
> setting and command-line option is on a page whose tables the code writes, so that
> one added without its page fails CI:
> - Reference: Model functions (an index and five pages by kind), Settings, Command
>   line, and Upgrading from ALIS v1;
> - `doc/source/_ext/alisdoc.py`'s four directives, which write those tables in every
>   build;
> - the completeness tests that fail when the code has something the pages do not.
>
> Its changes to ALIS (DQ4.1, DQ4.2): the two commands' parsers can be read without
> parsing a command line, and two settings' help texts say what the settings do.
> ALIS's messages are not changed (DQ.15).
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
> "DQ.*n*" refers to `documentation_stage0.md`'s queries, "DQ1.*n*" to "DQ3.*n*" to
> Stages 1–3's, and "DQ4.*n*" to this document's. "WF" is the workflow guide as it was
> (`git show 32e389f:doc/ALIS_workflow.md`). "D*n*" refers to
> `claude_prompts/ALIS_v2_dashboard_prompts.md`.

*Written by Claude on 2026-11-29, at the close of Documentation Stage 3 (Task 3.10,
its Prompt 5), from the plan in `documentation_stage0.md`, Stage 3's log, and the
repository at 9b12ae0 (merged into `alis_v2` at 5a23288). The design gives each file
and what it holds, and the tasks give the order and each task's check. DQ4.1–DQ4.4
ask what is Ryan Cooke's to choose, each with Claude's lean. No code was changed.*

*One change to the plan's Stage 4, found while drafting: its test that "every
function's example line parses" is Stage 3's test of every `alis` block, which
already reads them. Each example line is fenced as `alis`, and that test reads it.*

*Also found: neither command's parser can be read without parsing a command line
(`run_alis.parser` and `scripts/dashboard.parser` return the parsed arguments), so
the Command line directive needs them split (DQ4.1).*

*Prompt 1 (2026-11-29) applied RJC's responses, each the lean (a), logged in
`logs/documentation_stage4_log.md`:*
- *DQ4.1: each command's script gains `make_parser()`, which the Command line
  directive reads;*
- *DQ4.2: the help texts of `run datadirc` and `out convtest` are corrected in Task
  4.1. `out convtest`'s says what it writes: `<model>.convY` or `.convN`, so that a
  listing of the folder shows whether the fit converged, and `<model>.mod.out.conv`;*
- *DQ4.3: the `reletter` argument of `parout` goes in Documentation Stage 5, with the
  Developer guide's Adding a model function;*
- *DQ4.4: the `atomic-data` skill is rewritten (Task 4.7). RJC also asked for a note
  in `deferred_work.md` (§7.3): when the solar abundances are in the atomic table,
  the documentation gains a table of each element, its dominant isotope and the
  isotopes the table has, and the GUI shows it under Help, View atomic data… (with
  dashboard Stage 15's item 17).*

*No query is open, and no code was changed. The stage is ready for Task 4.1.*

*Prompt 2 (2026-11-29) built Tasks 4.1–4.7, logged in
`logs/documentation_stage4_log.md`: the four directives and `make_parser()`, with
their tests and batches; the nine pages, every table drawn from the code; the
completeness tests; the `atomic-data` skill. Changes from the design, each logged:*
- *`thar` cannot be loaded (`KeyError` in `set_vars`): its page says so, and it joins
  dashboard Stage 15's "Found by the documentation";*
- *`gaussian` is on Emission alone, since under `absorption` it multiplies by the
  Gaussian itself;*
- *three functions' examples are not read by the tests: `thar` and `apod`, which
  cannot run yet, and `lsf`, which needs linetools;*
- *`chisq maxiter` is not among Upgrading's new defaults: 2000 was v1's too.*

*Task 4.8 waits for RJC to commit, merge the branch into `alis_v2` and push it.*

*Prompt 3 (2026-11-29) closed the stage (Tasks 4.8 and 4.9), logged in
`logs/documentation_stage4_log.md`. RJC had merged the branch into `alis_v2`
(a4ca4e3), pushed it, and read the pages there. The review page has no open
question; every check of the close passes; Documentation Stage 5's document,
`documentation_stage5.md`, is written, with DQ5.1–DQ5.3.*

## RJC first

Stage 3 closes with its merge into `alis_v2` (5a23288, pushed). Then, before Task 4.1:
1. Make the branch `alis_v2_doc_stage4` from `alis_v2`. Its first commit holds this
   document and the changes made with it, which are not yet committed.
2. Update `alis_v2_backup` to `alis_v2` as Stage 3 left it, as for Stage 3 (no pull
   request; DQ3.5 (a)).

Prompt 1 checks that `alis_v2`'s hidden version built the merge of Stage 3, and that
CI passed on it.

*(Checked at Prompt 1:*
- *readthedocs build 36239688 of `alis_v2`, at the merge (5a23288), succeeded, and CI
  run 46239874420 passed on every job of its push (both checked at Stage 3's close;
  `alis_v2` has had no push since);*
- *`alis_v2_doc_stage4` is at 6d1d13d: Stage 3's close (fd6933c), then this document
  (7da9fbe, 6d1d13d). fd6933c, pushed to `alis_v2_doc_stage3` with CI passing, holds
  only Stage 3's close documents and is not in `alis_v2`: it reaches it with this
  stage's merge;*
- *`alis_v2_backup` is at 5a23288, `alis_v2` as Stage 3 left it.)*

## Design

### How the stage is built

- **The order.**
  - The directives come first (4.1), with the parsers' split (DQ4.1) and the help
    texts (DQ4.2), so that every page after them is written around tables the code
    makes. It is the stage's one change to ALIS, so its batches run once.
  - Next come the pages: Model functions (4.2), Settings (4.3), Command line (4.4)
    and Upgrading from ALIS v1 (4.5).
  - The completeness tests (4.6) come after the last page, since they fail until
    every page is written (as Stage 2's did).
  - The `atomic-data` skill (4.7, DQ4.4).
  - The review (4.8) and the close (4.9) end the stage.
- **The code is the authority.** The tables are made from the code in every build.
  The prose around them is written from the code too, with the v1.0 manual's
  `functions.tex` and WF as guides to what to cover; where they differ, the page
  follows the code, and the difference is logged.
- **Every example line is read by ALIS.** Each function's example is fenced as
  `alis`, so that Stage 3's test reads it inside a minimal model.
- **A page written in this stage loses its `% Written in:` line.** Its `% Sources:`
  stays, brought up to date.
- **No page is written ahead of its stage.** The Developer guide (Stage 5) is linked
  as a page, not an anchor.
- **Nothing from `context/`** (DQ.7), and the GUI and Ryan Cooke by name.

### The directives (`doc/source/_ext/alisdoc.py`; Task 4.1)

Each directive reads ALIS when the site is built, so that its table cannot drift.
None needs Qt.

- **`alis-function`** `name`: one function's table, from the registry
  (`alis.main.build_funcarray`, with ALIS's own atomic table):
  - its parameters (`_parid`), each with its default (`_defpar`), whether it is fixed
    by default (`_fixpar`), and its limits (`_limited`, `_limits`);
  - its keywords (`_keywd`, but `input`), each with its default;
  - for a function whose number of parameters a line sets (`legendre`, `chebyshev`,
    `polynomial`, `spline`), its parameter written once, with that said.
- **`alis-settings`** `section`: a section's settings, from `config.ArgFlag` and
  `settings_help()`: each setting's name, type, default and help, and the
  command-line option that sets it (`load.CLI_SETTING_MAP`), with whether the GUI's
  run sets it (`dashboard/settings.py`: the model, this computer, the GUI, or the
  command line only).
- **`alis-renamed`**: the settings and data-line keywords ALIS no longer reads, from
  `config.RENAMED_SETTINGS`, `REMOVED_SETTINGS` and `RENAMED_DATA_KEYWORDS`: each
  with its new name, or the reason it was removed.
- **`alis-cli`** `command`: every option of `run_alis` or `alis`, from its parser
  (DQ4.1): the option, its argument, and its help.

Each directive is a docutils table, so that the theme draws it as it draws the
pages' own. A name that ALIS does not have is an error of the build, which `-W`
turns into a failure.

**The parsers (DQ4.1 (a)):** `alis/scripts/run_alis.py` and `alis/scripts/dashboard.py` each
gain `make_parser()`, which builds and returns the `argparse.ArgumentParser`;
`parser(options)` becomes `make_parser().parse_args(options)`. Nothing else
changes: the tests that call `parser([...])` pass as they are.

**The help texts (DQ4.2 (a)):** two in `alis/config.py`, found wrong in Stage 3, to
be settled in the task within the line of `--list-settings`, of this kind:
- `run datadirc`: "The folder of the data files, from the folder run_alis runs in."
  (now "relative to the model");
- `out convtest`: "Any value: write <model>.convY if the convergence check converged,
  or .convN, and <model>.mod.out.conv." (now "Write the convergence check's results
  to this file", but the name is not used). The empty `.convY` or `.convN` lets a
  listing of the folder show whether the fit converged (RJC, DQ4.2's response); a
  better way is for later.

**Tests** (`unit`, in `tests/test_docs.py`), on the directives' own functions, with
no Sphinx: each table has a row for every parameter, keyword, setting and option the
code has; an unknown name is refused. In `test_cli.py`: `parser()`
parses as before.

### The pages

Each at the address Stage 1 fixed, with the title and sentence of purpose that RJC
reviewed in Stage 1.

**`user/reference/functions/index.md` — Model functions.** Every function, by kind,
as a table (name, kind, what it is, its page), made by hand around the registry's
names; how a function's line is written (its parameters in order, `name=value` for
a parameter given by name, its keywords), with a link to The model file; the
functions' shared keywords (`specid`, `blind`, `blindrange`, `blindseed`,
`continuum`).

**The five pages by kind**, each function with a description (from its code and
docstring, with `functions.tex` as a guide), its `alis-function` table, and an
example line fenced as `alis`:
- **`absorption.md`:** `voigt` (its seven parameters: the four of The model file,
  then `damping`, `DELTAa/a` and `DELTAmu/mu`, fixed by default, with the q and K of
  Atomic data; `logN`, `ColDensScale`, `freq`), `phionxs`, `splineabs`, `tophat`,
  and `gaussian` as absorption;
- **`emission.md`:** `constant` (also the zero level), `legendre` (with `scale=`,
  `min=` and `max=`), `chebyshev`, `polynomial`, `linear`, `powerlaw`,
  `brokenpowerlaw`, `spline`, `gaussian`, `gaussianconst`, `gaussianconsthelium`,
  `lineemission` and `thar`;
- **`resolution.md`:** `vfwhm`, `Afwhm`, `vsigma`, `voigtconv`, `multivfwhm`, `lsf`,
  `lsffile`, `lsfspline` and `apod`, each written as a data line's `resolution=`;
- **`shifts.md`:** `vshift`, `Ashift`, `vshiftscale` and `polyshift`, as a data
  line's `shift=`;
- **`parameters.md`:** `variable` and `random`.

The notes of DQ.10 for dashboard Stage 15's items 12–14, each on its function: `apod`
cannot be evaluated (item 12); `lsf`'s buffer is worked out for COS G130M at 1309 Å
(item 13); and a model loaded again by `sim repeat` starts a line from the last
line's keywords (item 14, on the index, beside the shared keywords). `to_be_completed.txt`'s
Section 8 (the proton-to-electron mass ratio in `voigt`) is done on Absorption.

**`user/reference/settings.md` — Settings.** One `alis-settings` table per section,
in `ArgFlag`'s order (run, chisq, plot, plotscript, out, sim, generate), each with a
sentence on the section; a note by hand under a setting that needs more than its
line, linked to the page that describes it (the sub-pixels and GPUs on Running, the
simulations on Synthetic data and simulations, `run atomic` on Atomic data);
`run_alis --list-settings` and `--set`, linked once. The settings removed in Stage
3 are on Upgrading, not here.

**`user/reference/command-line.md` — Command line.** `run_alis`'s `alis-cli` table,
then `alis`'s, each with a sentence; which option sets which setting (from
`CLI_SETTING_MAP`, in the `alis-settings` tables), and that an option beats the
model file, as `--set` does (Running, linked once).

**`user/reference/upgrading.md` — Upgrading from ALIS v1.** What a user of ALIS v1
meets, from `CHANGELOG.md` and the code:
- the renamed and removed settings and keywords (`alis-renamed`);
- defaults and behaviours that changed: `settings.alis` gone (the defaults live in
  ALIS, `run_alis --list-settings` prints them, and a model's own lines are the
  settings file); `atomic.ecsv` in place of `atomic.xml` (still read, with a
  warning); a label such as `1e4` refused; `loadall` deprecated; exit status 1 after
  an error; the command line beats the model file; `run blind False` by default;
  `nsubpixel_min` 10; the sub-pixels' names; `.mod.out` data lines with
  `bufferpix=` and `nsubpixel=`; Python 3.13;
- what is new: the GUI, in place of cutting snips by hand (and `prepfit`'s
  successor, without naming it: DQ.9), projects, the report, GPUs;
- what was removed: onefits (`out onefits`), `iterate model` and a systematics
  module of the user's own (Stage 3).

The page describes ALIS v1's settings and behaviour, not its manual (DQ.11).

### The completeness tests (Task 4.6)

In `tests/test_docs.py`, Qt-free:
- every function of `build_funcarray` has its `alis-function` directive on one of the
  five pages, and every directive names a function the registry has;
- every section of `ArgFlag` has its `alis-settings` directive on Settings;
- Command line has an `alis-cli` directive for `run_alis` and for `alis`;
- Upgrading has the `alis-renamed` directive;
- each function's page has at least one `alis` block that uses it (Stage 3's test
  reads each).

**Check** (each on a scratch copy): a function added to the registry with no
directive fails the first; a section added to `ArgFlag` fails the second; a
directive naming a function that does not exist fails the build.

### The `atomic-data` skill (Task 4.7; DQ4.4)

`.claude/skills/atomic-data/SKILL.md` is rewritten for `alis/data/atomic.ecsv`
(DQ4.4 (a)): its ten columns; how ions are named; adding a transition (a duplicate
checked by ion and wavelength, physical ranges, the row in its ion's group);
validating the table as `load.check_atomic_table` and the converter do; converting an
`.xml` with `convert_xmlFormat_to_ecsvFormat.py`. No `nrows`. It says that
`SolarAbundance` is not yet filled (`deferred_work.md` §7.3).

### What stays as it is

- ALIS's messages (DQ.15), and how ALIS runs: the stage changes only what DQ4.1 and
  DQ4.2 name.
- The pages of Stages 2 and 3, but for a link where they name what a Stage 4 page
  describes.
- The `reletter` argument of the functions' `parout`, which goes in Documentation
  Stage 5 (DQ4.3 (a)).
- The Atomic data page, but for links: the table of elements and their isotopes waits
  for the solar abundances (`deferred_work.md` §7.3; DQ4.4's response).
- The v1.0 manual (DQ.11).

## Tasks

> Complete in order; log each in `ALIS/claude_prompts/logs/documentation_stage4_log.md`.
> After every task:
> - the site builds with no warning (`build-docs`, in a scratch venv with the `docs`
>   extra);
> - `tests/test_docs.py` passes;
> - pre-commit passes on the task's Python files (never on untracked `context/`).
>
> Task 4.1 changes ALIS (DQ4.1, DQ4.2), so it runs the `unit` and `gui`
> batches, also under CI's versions. The `unit` and `gui` batches run again at the
> close.
>
> Each page task (4.2–4.5) also reads its page against "How the pages are written".

**4.1 — The directives (`doc/source/_ext/alisdoc.py`; `alis/scripts/run_alis.py`,
`dashboard.py` and `alis/config.py`, DQ4.1 and DQ4.2).**
- The four directives of "The directives", and their tests.
- **Check:**
  - each directive, on a scratch page, writes a table with every row the code has,
    and a name ALIS does not have fails the build;
  - `run_alis --help`, `alis --help` and `run_alis --list-settings` print as before
    (with the two help texts changed);
  - the batches: `unit` and `gui` on a snapshot, also under CI's versions.

**4.2 — Model functions (the index and five pages).**
- **Check:** every function has its table and an example that Stage 3's test reads;
  each note of dashboard Stage 15's items 12–14 is on its function.

**4.3 — Settings.**
- **Check:** the tables have every setting `run_alis --list-settings` prints, and
  nothing else.

**4.4 — Command line.**
- **Check:** every option `run_alis --help` and `alis --help` print is in a table.

**4.5 — Upgrading from ALIS v1.**
- **Check:** every renamed and removed setting is in the table; each behaviour the
  page names was seen on a scratch copy of an example, or is in `CHANGELOG.md` with
  its test.

**4.6 — The completeness tests.**
- **Check:** each scratch fault of "The completeness tests" fails its test.

**4.7 — The `atomic-data` skill (DQ4.4).**
- **Check:** what the skill says of the table is what `atomic.ecsv`'s header and
  `check_atomic_table` say.

**4.8 — The review.** At the end of Task 4.7, Claude asks RJC to commit, merge the
branch into `alis_v2` and push it (DQ3.5 (a)). Then a claude.ai page, built with the
`artifact-design` skill, in Stage 3's style, gives:
- the pages on `alis_v2`'s hidden version, each with its link;
- what to look for on each;
- a sample of each directive's table, beside the code it was made from;
- the stage's open questions, if any.

RJC's comments arrive as threads on it, and each is answered or applied before the
close.

**4.9 — The close.**
- The stage's checks:
  - the site builds with no warning, here and on `alis_v2`'s hidden version;
  - the nine pages have no `% Written in:` line, and the other ten keep theirs;
  - the completeness tests pass, and their scratch faults fail them;
  - no page names a `context/` fit, and no text a user sees says "dashboard" or
    "RJC";
  - the `unit` and `gui` batches pass.
- CI passes on every job of the review point's push.
- The log has the stage's counts (pages, functions, settings, options, tests,
  batches).
- Documentation Stage 5's document (`documentation_stage5.md`), drafted from the
  plan and this stage's log, with its queries.

RJC then merges the close into `alis_v2` and pushes it. Stage 5's first prompt checks
that `alis_v2`'s hidden version built that merge, and that CI passed on it.

## Skills to use for this stage

- `build-docs`: each task's build.
- `run-tests`: `tests/test_docs.py` after each task, the batches of 4.1 and of the
  close.
- `gen-tests`: the directives' tests (4.1) and the completeness tests (4.6).
- `run-example`: the behaviours Upgrading names (4.5).
- `atomic-data`: its own rewrite (4.7).
- Claude Code's `artifact-design` skill: the review page (4.8).

## Context

- `claude_prompts/documentation_stage0.md`: the outline (pages 16–20), "The reference
  pages" (Model functions, Settings), "The tools", DQ.9–DQ.11 and DQ.13.
- `claude_prompts/documentation_stage3.md` and its log: how a page is written and
  checked, Stage 3's tests, and what Stage 3 found for this stage.
- `alis/main.py` (`build_funcarray`), `alis/functions/` (each module's attributes and
  docstrings; `base.py` for the shared keywords), `alis/config.py` (the settings,
  `settings_help`, `RENAMED_SETTINGS`, `REMOVED_SETTINGS`, `RENAMED_DATA_KEYWORDS`),
  `alis/load.py` (`CLI_SETTING_MAP`), `alis/scripts/run_alis.py` and `dashboard.py`
  (the parsers), `alis/dashboard/settings.py` (who sets each setting), and
  `CHANGELOG.md`.
- `doc/source/_ext/alisdoc.py` and `alis_lexers.py`; `doc/source/conf.py`.
- `doc/tex_files/functions.tex` and `to_be_completed.txt`, as a checklist (DQ.3).
- `claude_prompts/dashboard_stage15.md`: items 12–14, whose notes go on Model
  functions.
- `.claude/skills/atomic-data/SKILL.md`, for DQ4.4.

## Queries

*Raised by Claude with this draft (2026-11-29, Documentation Stage 3's Task 3.10).
Each gives Claude's lean. DQ4.3 and DQ4.4 are the two open questions of Stage 3's
review.*

**DQ4.1 — Reading the commands' parsers.** The Command line page's tables are made
from `run_alis`'s and `alis`'s parsers. Both scripts build their parser inside
`parser(options)`, which returns the parsed arguments, so the parser itself cannot be
read.
- **(a)** Each script gains `make_parser()`, which returns the parser, and
  `parser(options)` becomes `make_parser().parse_args(options)`. Nothing else
  changes; the tests that call `parser([...])` show it.
- **(b)** The `sphinx-argparse` extension draws the tables. It is a new dependency
  of the `docs` extra, and it still needs (a)'s `make_parser()`.
- **(c)** The directive reads the `add_argument` calls with `ast`, without importing
  the scripts. No change to ALIS, but it misses whatever an option's help is built
  from at run time (the descriptions' version).

My lean: (a). Two small functions, behaviour unchanged, and the table is the parser's
own.

**Response:** I agree with (a).

*Applied (Prompt 1): `make_parser()` in both scripts, read by `alis-cli`, as "The
directives" gives (Task 4.1).*

**DQ4.2 — Two help texts that Stage 3 found wrong.** The Settings tables print each
setting's help from `config.py`, which `run_alis --list-settings` and the GUI's
settings show too.
- `run datadirc` says "relative to the model"; a data path is taken from the folder
  that `run_alis` runs in.
- `out convtest` says "Write the convergence check's results to this file", but its
  value is only a switch: ALIS writes `<model>.convY` or `.convN` and
  `<model>.mod.out.conv` whatever it is.

- **(a)** Both help texts corrected in Task 4.1: they are descriptions, not messages
  (DQ.15). Whether `out convtest` should use its value is left to dashboard Stage 15.
- **(b)** Left as they are; the Settings page adds a note under each.

My lean: (a). A table made from the code should not need a note that contradicts it.

**Response:** I agree with (a). The reason for outputting `.convY` and `.convN` is so that the user can see on the terminal if the model converged (convY) or not (convN). We can introduce a better way to do this in the future, but for now, the help text should reflect the current behavior.

*Applied (Prompt 1): both help texts are corrected in Task 4.1. `out convtest`'s says
what it writes, and why the empty `.convY` or `.convN` (a listing shows whether the
fit converged). Whether the setting should use its value stays with dashboard Stage
15 ("Found by the documentation").*

**DQ4.3 — The code behind `out reletter`.** Stage 3 removed the setting. The
`reletter` argument of `parout`, in ten function modules (`base`, `voigt`,
`polynomial`, `spline`, `splineabs`, `shift`, `phionxs`, `multivfwhm`, `lsfspline`),
and of `save.print_model` and `save.modlines`, is what it would have used. No caller
passes it, so its branches never run.
- **(a)** Removed in Documentation Stage 5, with the Developer guide's Adding a
  model function, which describes `parout`: the interface it documents then has no
  dead argument. The regression harness checks that no `.mod.out` changes.
- **(b)** Removed in this stage.
- **(c)** Left as it is.

My lean: (a). This stage's pages do not show `parout`; Stage 5's do, and it already
runs the harness.

**Response:** I agree with (a).

*Applied (Prompt 1): the `reletter` argument stays until Documentation Stage 5, whose
Developer guide task removes it, with the regression harness's check that no
`.mod.out` changes (`documentation_stage0.md`, Stage 5).*

**DQ4.4 — The `atomic-data` skill.** `.claude/skills/atomic-data/SKILL.md` still
describes `atomic.xml`, with an `nrows` attribute to keep in step, and names ions by
an atomic number. Stage 3 checked the table without it.
- **(a)** Rewritten for `atomic.ecsv` in this stage (Task 4.7), from the table's
  header, `load.check_atomic_table` and the converter.
- **(b)** Left until someone adds a transition.

My lean: (a). The skill is how a transition will be added, and the documentation
stages already keep the project's skills (`build-docs`) in step.

**Response:** I agree with (a). Please also add a note for deferred work to include the solar abundances in the atomic file, and when this is implemented, we should also provide a table in the documentation that lists the element, their dominant isotope, and the allowed isotopes for each element. This will help users understand the atomic data better. Note that this table should also be provided in the GUI as well under the `Help` menu, `View atomic data...`.

*Applied (Prompt 1), option (a): Task 4.7 rewrites the skill, which says that
`SolarAbundance` is not yet filled. `deferred_work.md` §7.3 gains RJC's note: with the
abundances in the table, the Atomic data page gains a table of each element, its
dominant isotope and the isotopes the table has, and the GUI shows the same table
under Help, View atomic data…. `dashboard_stage15.md`'s item 17, the GUI's dialog of
the atomic data, notes both.*

## Prompts

> RJC will be responsible for writing this section.
1. Please read my responses to your queries, the ALIS code base, and the dashboard development (their design documents and logs) and the documentation prepared so far (their design documents and logs). If anything is unclear, ask in the Queries section, and I will respond; when everything is clear, please update this document to reflect any changes to the design document based on my responses. Please let me know when you are ready to proceed with the next steps of the documentation development in this stage.
2. Please execute the tasks in order. There is no need to stop between tasks unless you encounter an issue that requires clarification (in which case, please ask the question in the Queries section) or if the context reaches 75% or more.
3. I've pushed all the changes, and everything looks good, so let's continue with the next tasks in this stage of development, or close the stage if everything is complete and draw up the design document for the next stage. If anything is unclear, please ask in the Queries section and I will respond.