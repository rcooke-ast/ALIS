# Documentation Stage 3 — log

*The stage's document, `documentation_stage3.md`, was written at Documentation Stage
2's close (Task 2.11, its Prompt 3), logged in `documentation_stage2_log.md`. This
log starts with Stage 3's Prompt 1.*

## Prompt 1 (2026-11-28): RJC's responses to DQ3.1 and DQ3.2 applied

**The responses:**
- DQ3.1 (a): The model file opens with `examples/metal_line_abs/model/fit_spectra.mod`,
  included from `examples/`.
- DQ3.2: "Let's remove `iterate model` from ALIS. This functionality has never been
  included as an example, and is not used by any of the users. Let's remove it from
  the code base and the documentation." That is option (c).

**The merge of #19, checked:**
- readthedocs build 36234743 of `alis_v2`, at the merge (3c09e57, 20:23 UTC),
  succeeded;
- on the hidden version (`https://alis-fitting.readthedocs.io/en/alis_v2/`), all 36
  addresses of `PAGES` answer (HTTP 200), and the ten pages of Stage 2 show their 20
  images between them;
- CI run 46186134567, the push of the merge to `alis_v2`: every job passed. `docs`
  34 s and `lint` 28 s; `unit` 2 min on each; `examples` 4.5 min on Ubuntu and
  10 min on macOS; `gui` 24 min on macOS and 38 min on Ubuntu.

**RJC's steps:**
- the branch `alis_v2_doc_stage3` is made, at 32e389f ("stage 2 closed"), Stage 2's
  last commit, not at the merge. The merge has the same tree (`git diff 32e389f
  3c09e57` is empty), and 32e389f is in `alis_v2`, so a pull request into `alis_v2`
  shows this stage's commits alone;
- `documentation_stage3.md` is staged, not committed. The first commit, the push and
  the pull request are still to come. Its preview is checked after the push.

**Read again, for the removal:**
- `iterate` in ALIS: `config.IterateConfig` (`model`, and `data`, "Not used"),
  `main.py`'s loop (lines 273–324, with `ihooks` and its two messages),
  `bundle.unsupported`, and the GUI's `settings.py` (`COMMAND_LINE_ONLY`, `LEFT_OUT`,
  the docstring). Comments name the iterate path in `model_eval.py` (two) and
  `tests/test_model_plan.py`. The site's lexer lists the section
  (`alis_lexers.SECTIONS`). No test, example or model in `context/` sets it.
- How a removed setting is refused (dashboard Stage 14): `RENAMED_SETTINGS` (`None`)
  with `REMOVED_SETTINGS`' reason, through `config.renamed_setting`.
  - `--set` checks it before the section.
  - `load.set_params` checks it after the section, in the branch for a known section,
    so a line of a section that is gone would stop with "Settings contains bad line
    (arg 1)" and no reason. The removal moves the check first.
  - The GUI's model check (`model.py`) and `settings.old_names` read it whatever the
    section, and the text parser takes any line outside the blocks as a setting, so
    the GUI shows the reason and offers Remove the line with no change.
- `config.py`, `load.py` and `bundle.py`: `config.py` and `bundle.py` are black-clean;
  `load.py`, `main.py`, `model_eval.py` and `simulate.py` are on black's
  `force-exclude` list, so pre-commit passes on the task's files either way.

**Found while reading:**
- **A systematics module of the user's own cannot run either** (DQ3.3).
  - `load_data` checks it through `load.import_user_module` (refactor Stage 6.5),
    but `simulate.sim_systematics` imports it again with `ihooks`.
  - On a scratch copy of `metal_line_abs`, with a fifth column of −1 and 1 (1 for the
    continuum, 1301.0–1301.6 Å and 1304.6–1305.0 Å, 92 pixels) as the `systematics`
    column, `run_alis --set 'sim random 2' --set 'sim systematics True' -p 0` with
    `systmodule=continuumpoly` exited 0 in 32 s. It wrote `sims/syst.mod.out.rand0`,
    `.rand1`, `.syst0`, `.syst1`, the summaries `syst.mod.out.rand_0-2` and
    `.syst_0-2`, and the convergence assessment ("CONVERGED -- all 8 free parameters
    agree within 3.0 sigma across restarts").
  - With `systmodule=mysyst.py` (a `loader` that returns the flux as it is), the fit
    and the first realisation ran, and then it stopped (exit 1): "Cannot call
    user-defined function without 'ihooks' module installed."
  - `check_argflag` imports `sim systmodule` with `__import__` in a bare `except:`.
  - `bundle.unsupported` refuses every `systmodule=` but `none`, `continuumpoly`
    too.
  - In `context/`, five of RJC's fits set `sim systematics True` (two with `sim
    systmodule default`), and one data line names a module of its own
    (`systematics_fluxcal.py,regDpow`, Q0913p072). All are commented out.
    `deferred_work.md` §2.3 has `systmodule=` "on probation" (Q6.17), and says that
    Stage 6.5 revived it: only its check was.
- **Three settings that ALIS never reads** (DQ3.4): `run last_update` (a commented-out
  line of `load.py`), `run logn` and `out reletter` (v1's relettering of tied
  parameters). The GUI leaves them out already (`settings.LEFT_OUT`). No model in
  `examples/` or `context/` sets them.
- **`examples/random` is not `sim random`.** It is the example of the `random` model
  function: `random -1.0ratrand command=uniform(-2.0,0.0)`, linked to Si II's column
  ratio, draws the start of that ratio on each run. The design had the page's random
  realisations run with it. `sim random N` runs after the fit, or from `sim
  beginfrom`. The page now runs them on a copy of `metal_line_abs`, and names
  `examples/random` under "Is the fit the best one?".
- `sim systmodule` is the default for the data lines that name no `systmodule=`.
  With `sim systematics True` and neither, each snip warns "Not applying any
  systematic corrections to file" and is left as it is. The page names `sim
  systmodule` for the lines that name none.

**Changed in `documentation_stage3.md`:**
- the header: the changes to ALIS (the removal, and the three comments), and that a
  task that changes ALIS runs its batches;
- a Prompt 1 note: the responses, DQ3.3 and DQ3.4, `examples/random`, and the
  checks of the merge;
- "RJC first": what was checked, and the steps still to come;
- the order: the removal first (3.1), then the tests (3.2), the pages (3.3–3.7), one
  source (3.8), the review (3.9) and the close (3.10);
- a new design section, "The removal (Task 3.1; DQ3.2)": what goes, how a model that
  still sets it is refused (with `load.set_params`' order), the tests (a new
  `tests/test_removed_settings.py`, and a test in `test_docs.py` that the lexer's
  sections are `ArgFlag`'s), and the records;
- the pages:
  - Running's list of what a project cannot run loses `iterate model`;
  - Synthetic data and simulations loses its `iterate model` note, names
    `examples/random` as a start drawn at random, runs its random realisations on
    `metal_line_abs`, and describes the systematics column and `sim systmodule`, with
    a user's module as DQ3.3 decides;
  - Troubleshooting's count of messages is dated (82fa342), fewer by those the
    removal takes;
- "What stays as it is": ALIS's messages, but for the removal's refusal;
  `iterate model`'s line is gone;
- the tasks, renumbered 3.1–3.10. Task 3.1's check, and its batches: `unit` and `gui`
  (also under CI's versions), and the harness's `fast` batch. Task 3.5's check names
  each mode it runs. The review shows what the removal took;
- the skills (`gui-dev` for 3.1) and the context (`set_params`, `check_argflag`,
  `import_user_module`, `bundle.unsupported`, the GUI's `settings.py` and `model.py`,
  `test_subpixel_names.py`, `deferred_work.md` §2.3);
- Applied notes under DQ3.1 and DQ3.2, and DQ3.3 and DQ3.4, each with a lean (a).

**Changed elsewhere:**
- `documentation_stage0.md`: a header note; the Settings list's `iterate` line (removed
  in Stage 3; DQ3.4 named); a note under Stage 3.
- `deferred_work.md`: §1.2 (Stage 3's queries), and §2.3 (only the check of
  `systmodule=` was revived; DQ3.3).

`dashboard_stage15.md` (item 14, Q15.6) and `deferred_work.md`'s note on a model loaded
again still name `iterate model`. They change with Task 3.1, when it is removed.

No code was changed. The stage waits for RJC's answers to DQ3.3 and DQ3.4, and for
the branch's first commit, its push and its pull request.

## Prompt 2 (2026-11-28): RJC's responses to DQ3.3 and DQ3.4 applied

**The responses:**
- DQ3.3 (a): a systematics module of the user's own is removed, from the code and
  the documentation. If it is needed again, it is dedicated development, and it can
  wait in `deferred_work.md`. RJC cannot test Q0913p072's script now.
- DQ3.4 (a): `run last_update`, `run logn` and `out reletter` are removed. The
  Components tab renumbers labels (Renumber labels…, `components.renumber`), which
  is what `out reletter` did.
- **No pull request this stage.** RJC merges the branch straight into `alis_v2`, and
  made `alis_v2_backup` to hold `alis_v2` as Stage 2 left it.

**Checked:** `alis_v2_backup` is at 3c09e57, `alis_v2`'s merge of #19, on this
computer (not pushed). `alis_v2_doc_stage3` is still at 32e389f, with this stage's
documents not committed.

**Read again, for the removal of the module and the three settings:**
- `config.py`: `RunConfig.last_update`, `RunConfig.logn` ("Not used."),
  `OutConfig.reletter` ("Not used."), `SimConfig.systmodule`.
- `load.py`: `import_user_module` (395–424), `check_argflag`'s `__import__` of `sim
  systmodule` (497–504), `load_data`'s two passes over `systmodule=` (991–1002 and
  1154–1158, where `sim systmodule` is the default for a line that names none), and
  the commented-out line naming `run last_update` (103).
- `simulate.sim_systematics` (305–324): the branch for a module of the user's own,
  with its two messages.
- `bundle.unsupported` (478–479): the reason for `systmodule=`.
- Tests: `test_load_files.py`'s three of `import_user_module` (598–624) and
  `test_bundle.py`'s `test_unsupported_names_each_reason` (162–173) name the module.
  No test names the three settings but `test_dashboard_settings.py`, through
  `LEFT_OUT`.
- `alis/dashboard/model.py`'s `DATA_KEYWORDS` keeps `systmodule`: the keyword stays,
  with two values.

**Changed in `documentation_stage3.md`:**
- the header: the three removals;
- a Prompt 2 note: the responses, the merge straight into `alis_v2`, and DQ3.5;
- "RJC first": step 2 is changed by RJC, and `alis_v2_backup` is noted;
- "The removal (Task 3.1; DQ3.2–DQ3.4)", rewritten for the three removals:
  - what goes, by module;
  - the five settings in `REMOVED_SETTINGS`, with their reasons (`out reletter`'s
    names Renumber labels…);
  - the refusal of `systmodule=` or `sim systmodule` naming anything but
    `continuumpoly`, `default` or `none`;
  - the tests, new and changed;
  - the records, with `deferred_work.md` §2.3 and item 18 closed and a low-priority
    item for a module of the user's own;
- the pages: The model file gives `systmodule`'s two values; Synthetic data and
  simulations names `continuumpoly` alone;
- Task 3.1: its title and its check (the five settings, the module refused before
  any fit, `continuumpoly` still running, a wider `git grep`);
- the review (3.9) and the close (3.10), on DQ3.5's lean: RJC merges the review point
  into `alis_v2` and pushes it, the review links the pages on `alis_v2`'s hidden
  version, and CI is checked on that push;
- the context: `actions.py` (Renumber labels…);
- Applied notes under DQ3.3 and DQ3.4, and DQ3.5, with a lean (a).

**Changed elsewhere:**
- `documentation_stage0.md`: a header note; a note under "How each stage runs" (no
  pull request for Stage 3); the Settings list's note (the three settings, and `sim
  systmodule`); the note under Stage 3.
- `deferred_work.md`: §1.2 (Stage 3's queries, and its merge), and §2.3 (RJC's
  answer; it closes with Task 3.1).

No code was changed. DQ3.5 decides only the review and the close, so Task 3.1 can
start before it is answered.

## Prompt 3 (2026-11-28): DQ3.5 answered

**The response:** DQ3.5 (a). RJC merges the branch into `alis_v2` and pushes it when
Claude asks: at the end of Task 3.8, for the review, and again at the close.

**Changed:**
- `documentation_stage3.md`: a Prompt 3 note; "RJC first" (step 2's note); Task 3.9
  says that Claude asks for the merge at the end of Task 3.8; an Applied note under
  DQ3.5. The design already followed the lean, so nothing else changed.
- `documentation_stage0.md`: the notes on Stage 3's merge (the header, "How each
  stage runs").
- `deferred_work.md` §1.2: DQ3.5 answered.

No query is open, and no code was changed. The stage is ready for Task 3.1.

## Prompt 4 (2026-11-28 to 29): Tasks 3.1–3.8

### Task 3.1 — The removal

**Removed from ALIS:**
- `alis/config.py`: `IterateConfig` and `ArgFlag`'s `iterate`; `RunConfig.last_update`
  and `logn`; `OutConfig.reletter`. `sim systmodule`'s help names the built-in
  routine.
- `alis/main.py`: the `iterate model` loop, with `ihooks` and its two messages (52
  lines).
- `alis/simulate.py`: `sim_systematics`' branch for a module of the user's own, with
  `ihooks`. `continuumpoly` (or `default`) is now the `else` of a line that names a
  routine.
- `alis/load.py`: `import_user_module`; `load_data`'s import of a module, and its
  `systload` list; `check_argflag`'s `__import__` in a bare `except:`; the
  commented-out line naming `run last_update`.
- `alis/bundle.py`: the reasons for `iterate model` and `systmodule=`.
- `alis/dashboard/settings.py`: `iterate model` in `COMMAND_LINE_ONLY`; `LEFT_OUT`
  keeps `run modname` alone; the docstrings.
- `doc/source/_ext/alis_lexers.py`: `iterate` from `SECTIONS`.
- Comments: `model_eval.py` (two) and `tests/test_model_plan.py` name `sim repeat`.

**The refusals:**
- `config.REMOVED_SETTINGS` gains the five settings, each `None` in
  `RENAMED_SETTINGS`, and the comment above them is widened. Their reasons: `iterate
  model`, "ALIS no longer changes a model between fits with a module of your own";
  the others, "ALIS never used it", with "(the GUI's Renumber labels…, on the
  Components tab, renames labels)" for `out reletter`.
- `config.SYSTEMATICS_ROUTINES` (`continuumpoly`, `default`) and `SYSTMODULE_REMOVED`,
  the reason that `load_data` (a data line's `systmodule=`) and `check_argflag` (`sim
  systmodule`) give.
- `load.set_params` checks a removed name before the section, so that the reason is
  given for `iterate`, whose section is gone.

**Tests:**
- `tests/test_removed_settings.py` (new, `unit`, 32): each setting is gone, refused
  from a model and from `--set`; the two reasons' words; `systmodule=` naming a module
  (three forms) refused, the built-in and `none` read; `sim systmodule` likewise; the
  GUI shows each removed setting as a problem and Remove the line removes it.
- `tests/test_docs.py`: the lexer's sections are `ArgFlag`'s.
- `test_load_files.py`: the three tests of `import_user_module` removed.
- `test_bundle.py`: `test_unsupported_names_each_reason` names `systematics=` in place
  of `systmodule=`; a new test, the built-in routine reads no file.
- `test_config.py`: `run.logn`'s assertion removed.

**Check:**
- On a scratch copy of `metal_line_abs`, each of the five settings stopped ALIS (exit
  1) with its reason, from the model file ("Model 'iterate model' was removed: …") and
  from `--set` ("--set: 'iterate model' was removed: …").
- On Prompt 1's copy with a systematics column, `systmodule=mysyst.py` stopped ALIS
  when the data were read, in 1.6 s with no iteration: "read data 'systmodule' cannot
  have the value: mysyst.py / ALIS no longer runs a systematics module of your own:
  'continuumpoly' (or 'default') is the routine it has, or 'none'." `sim systmodule
  mysyst.py` stopped with its own form of it. With `continuumpoly`, `sim random 2` and
  `sim systematics True` wrote `.rand0`, `.rand1`, `.syst0`, `.syst1` and their
  summaries, as before.
- `git grep -i "iterate model\|ihooks\|import_user_module\|reletter\|last_update"`
  outside the history: the refusals (`config.py`), the GUI's docstring, the
  CHANGELOG, and WF until Task 3.8; and the `reletter=False` argument of `parout` in
  ten function modules and of `save.print_model` and `modlines` (below).
- The batches, on a snapshot (`snap_t31`), `unit` collecting 2693 (82fa342's 2662,
  plus 34 new, less 3):
  - `unit` 2574 passed, 119 skipped (2 min 16 s); `gui` 346 passed (12 min 34 s);
  - under CI's versions (pytest 9.2.0, numpy 2.5.5, PySide6 6.12.0, numba hidden):
    `unit` 2564 passed, 129 skipped; `gui` 346 passed (11 min 36 s);
  - the harness's `fast` batch, from the repository: 161 passed (18 min 22 s). No case
    moved.
- pre-commit passes on the 14 Python files (black re-wrapped the new test).
- `CHANGELOG.md`: two entries under Removed.
- Records: `dashboard_stage15.md` (item 14 and Q15.6 name `sim repeat` alone; "Not
  offered here" names a systematics module of the user's own); `deferred_work.md`
  (§2.3 done, item 18 a low-priority item for a module of the user's own, §5's note,
  the note on a model loaded again).

**Left as it is:** the `reletter=False` argument of `parout` in ten function modules
(`base`, `voigt`, `polynomial`, `spline`, `splineabs`, `shift`, `phionxs`,
`multivfwhm`, `lsfspline`) and of `save.print_model` and `save.modlines`. No caller
passes it, so its branches never run: it was `out reletter`'s implementation, never
wired to the setting. Removing it changes the output code of twelve files, beyond the
design; it is noted for RJC.

### Task 3.2 — The tests

`tests/test_docs.py` gained, Qt-free (`unit`):
- **`test_every_model_file_on_a_page_is_read_by_alis`.** Each block fenced as `alis`
  (or `{code-block} alis`) is completed into a model and read by `validate.full`:
  - a whole model (with a `data read`, `model read` or `link read` block) as it is,
    with any block it lacks made minimal (a data line per `specid` its model lines
    give, or a constant continuum);
  - a part by its lines' kinds: settings (their section is ALIS's, or a removed
    setting's), model lines (a function's name, or `emission`, `absorption`,
    `zerolevel`, `fix`, `lim`), links (`label(…) =`), or data lines; with a minimal
    model or data line around it, and a constant continuum before model lines that
    have no `emission`;
  - each data file from `examples/` where one has its name, otherwise a flat spectrum
    with the columns its line names, covering its ranges.

  A block after `% ALIS refuses this:` must give an error that is ALIS's, not the
  GUI's unexpected error; any other block must give none.
- **`test_every_message_a_page_quotes_is_one_alis_prints`.** Each `alis-message`
  block, its `[ERROR] ::` or `[WARNING] ::` dropped and split at `…` and at its lines,
  must have every part, in order, in the text of one `msgs.error` or `msgs.warn` call
  of `alis/` (read with `ast`: literals, `+`, `%`, `.format` and f-strings, whose
  fields are filled in; `msgs.newline()`; module-level string constants, so that
  `config.SYSTMODULE_REMOVED` is read), or of a function listed in
  `MESSAGE_FUNCTIONS` (`config.renamed_setting`, `renamed_data_keyword`).
- **`test_every_data_line_keyword_and_column_is_described`.** `load_data`'s `keywords`
  (16) and `colallow` (10), read with `ast`, each in a table of The model file whose
  header begins "Keyword" or "Column". It was skipped until Task 3.3 wrote the page.
- **`LEFT_OUT`** gains "a fit of context/": the quasars' names (`J`, `Q` or `HS`, 4–6
  digits, `p` or `m`, 3–6 digits), `DH_orders`, `VMP_DLA`, `helium34`, and the stars
  of `helium34` (`HD319718`, `Her36`, `tet02OriA`).
- **The tests' own cases**, so that none passes because the pages are empty: six
  blocks ALIS reads (a whole model, settings, a data line from an example, a snip of
  its own, model lines, a model with a link), three it refuses (an unknown data-line
  keyword, `1e4`, a removed setting), each with the words of its message; a marked
  block that ALIS reads, and an unmarked one it refuses, are both reported; quotes
  through a literal, a constant of another module and `renamed_setting` are found,
  and a reworded one, a made-up one and one with a filled-in part written out are not;
  and the keyword table.

**Found while writing them:** a part with only `absorption` lines was refused for
"must specify emission before absorption", so a `1e4` block passed as refused for the
wrong reason. The minimal model now puts a constant continuum before it, and each
refused case names its message.

**Check**, each fault planted in a scratch copy of the tree (the base passing 9 of
the 10 tests asked for, the tenth skipped):
- a block with `colour=blue` on a data line, unmarked: the first test fails;
- `voigt … 1e4` unmarked: fails; the same marked: passes;
- the message `read data 'fitrange' cannot have the value: …` quoted: passes; reworded
  in `alis/load.py` ("may not have"): fails;
- The model file with both tables complete: passes; `colour` added to `load_data`'s
  `keywords`: fails;
- a page naming `J1358p6522`: the test of what the site leaves out fails.

### Task 3.3 — The model file

**Written:** `user/fitting/model-file.md` (1,735 words, 8 `alis` blocks): a whole
model (`fit_spectra.mod` by `{literalinclude}`, DQ3.1 (a)), with a line on each part;
the blocks and comments; settings (the eight first ones, from `settings_help`); data
lines (text or FITS by extension, `run datatype`), the columns table (10) and the
keywords table (16); a snip; parameters, the refused `1e4`, `fix` and `lim`; emission,
absorption and the zero level, `specid`; the Voigt profile; variables and links.

**Check:**
- Every block is read by ALIS, and the refused one is refused with the `1e4` message;
  every keyword and column is in its table (the test, now run).
- The site builds with no warning, every in-page link resolved.

**Where the page and WF §1–§2, §9 differ, by the code:**
- WF §2.2 lacks `bufferpix`, `systematics` and `systmodule`; its columns lack
  `loadrange`, `systematics`, `resolution` and `badpix` (`badpix` is in its keyword
  table only).
- WF: "If no specid is given in the model, it applies to all data". With several
  `specid`s in the data, each model line must give one ("specid must be set for -",
  `base.load`); with one, a line may leave it out.
- WF: `resolution=columns` reads the resolution from a column. It does not: the
  resolution that varies with wavelength was removed in refactor Stage 6.5, and
  `resolution=columns` now crashes with an `IndexError` after ALIS's own "I didn't
  understand 'resolution'", which a bare `except:` swallows (dashboard Stage 15,
  candidates 3 and 11). The page says the column is not read.
- WF §2.4 names `line_emission`; the function is `lineemission`.
- An ion's column as an offset (`ion=28Si_II/16O_I`) adds the ion to every `voigt`
  line of the other with the same `specid`, with its z, b and T (WF gives one line).
- Links must be given in the order their labels first appear (`load_links`), which WF
  does not say; a link's written value is not used.
- `run datadirc`'s help says "relative to the model"; a data path is taken from the
  folder that `run_alis` runs in. The page says so; Settings (Stage 4) should not
  repeat the help.
- `bintype` also takes `Hz`.

### Task 3.4 — Running from the command line

**Written:** `running.md` (1,225 words, 6 messages): a run, what it prints and its exit
status; `--set`; projects (`--pack`, `--extract`, blinding, what a project cannot
run); the outputs table; plots; CPUs and GPUs; memory; the sub-pixels, with their
three warnings.

**Check**, each on a scratch copy of `metal_line_abs`:
- `run_alis -p 0 fit_spectra.mod`: exit 0, χ² 476.0081133 → 357.8745949 in six
  iterations, then the reason and each file: `fit_spectra.mod.out` (with `bufferpix=[12,12]
  nsubpixel=10` on its data line and the errors block), `.mod.report`,
  `fit_spectra.covar` and `fit_spectra.png` (its picture), `fit_spectra.pdf`, and
  `../data/OI_SiII_fit.dat` (392 rows, 24 of them −9.999999999E+09).
- `--set 'chisq atol 1.0E-04' --set 'run ncpus 4'`: the `.mod.out` records the first
  as applied, the second as describing the run.
- `-v 1`: the six χ² lines, and the model once at the end.
- `--pack fit_spectra.mod` → `fit_spectra.model` (the model, its data, `atomic.ecsv`);
  `run_alis fit_spectra.model` put its run in `runs/latest/`; `--extract` wrote 8 files
  into `fit_spectra/` (no folder given) or the one given; `--set 'sim random 2'` on the
  project stopped with "This bundle cannot be run as it is, because: …".
- `--set 'run ngpus 1'` and `'run backend gpu'` (no GPU on this Mac): the warning, then
  the CPUs.
- `-j --set 'out plots j.pdf'` wrote the PDF without fitting; `plotscript format
  metals` wrote `fit_spectra.mod.plot.py`.
- The three sub-pixel warnings, as quoted: `nsubpixel=2` on the data line; `run
  nsubpixel_min 1` with `run nsubpixel_max 4`; and the best fit's, which the second
  also gave.
- The shared-memory warning, with the segment refused (`OSError` 28) in a scratch run:
  as quoted, and the fit completed.
- Every option the page names is `run_alis`'s (`-q`, `-v`, `--set`, `-c`, `-p`,
  `--pack`, `--extract`, `-w`, `-j`).

**Found:** with `out verbose 2`, every run starts with ALIS's own development notes
(`[WORK IN ] [PROGRESS] :: Read in resolution from column of data`, and four more).
The page does not show them (dashboard Stage 15).

### Task 3.5 — Synthetic data and simulations

**Written:** `simulations.md` (987 words, 3 blocks): synthetic data; the convergence
check; restarts from the covariance; a start drawn at random; random realisations;
systematics.

**Check**, each in a scratch folder:
- `examples/generate`: exit 0, its file identical to the reference (554 rows, 2.5
  km/s). With `peaksnr -1` the flux and error are 0 and the model is in the fourth
  column.
- `metal_line_abs/model/generate_spectra.mod`: with `generate overwrite True` the
  spectrum replaced `OI_SiII.dat` (S/N 20 at the continuum); with `overwrite False` it
  read the file's wavelengths and errors and wrote `OI_SiII_model.dat`.
- `run convergence True` with `out convtest`: "Solution has converged", the files
  `fit_spectra.convY` (empty) and `fit_spectra.mod.out.conv`.
- `sim perturb 3` after the fit: three restarts in `sims/`, and `.perturb_0-3`. From
  `sim beginfrom fit_spectra.mod.out` running `fit_spectra.mod`, the restarts started
  near χ² 476 (the model's start); running the `.mod.out` itself (and `best.mod`),
  near 360. So `perturb` draws about the starting values of the model run, with the
  fit's covariance (`simulate.perturb` uses `slf._modpass['p0']`), and `sim_random`
  likewise (`sim newstart`). The page says to run the `.mod.out` to draw about the
  best fit; how each route is centred stays dashboard Stage 15's candidate 2.
- `sim random 3` with `sim startid 10`: `rand10`–`rand12`, `.rand_10-13` and
  `.converge` ("CONVERGED"); `sim repeat 2`: `.REPEAT000`, `.REPEAT001` and their
  reports.
- `examples/random`, twice: χ² 539.674130 and 534.621625 at the start, both 406.360312
  at the end.
- `sim systematics` with `continuumpoly`: Task 3.1's run.

**Found:**
- `out convtest` is only a switch: whatever its value, ALIS writes `<model>.convY` or
  `.convN` and `<model>.mod.out.conv` (`main.py`, `convergence.save_convtest`). Its help
  ("Write the convergence check's results to this file") is wrong (Stage 4's Settings,
  and Stage 15).
- A run with `run convergence True` prints `[BUG] :: INCLUDE THE BEST-FIT FWHM HERE ---
  PLACE THE ERROR BELOW` (Stage 15).
- `generate peaksnr` 0 or less writes a flux and error of 0, not the model, in a new
  file (Stage 15).

### Task 3.6 — Atomic data

**Written:** `user/reference/atomic-data.md` (508 words): the table and its columns
(from its ECSV header); how ions are named, in a model and in the GUI; the
pseudo-ions; a table of one's own, the `.xml` warning and the converter; adding
transitions.

**Check:**
- The columns are the table's ten; 830 rows, 168 ions. The pseudo-ions are as the
  table has them: `1H_IB` (H I's 31 Lyman lines), `1Ly_a` (Lyα), and `1TL_a`–`c`
  (10834.60, 10835.08, 10836.95 Å, with Lyα's f and Γ). `SolarAbundance` is 0 or blank
  in every row: the v1.0 manual's "TBC" note (`to_be_completed.txt`, its Section
  3.2) is answered so.
- `--set 'run atomic my_atomic.ecsv'` (a copy of the table) ran, χ² 357.874533; `run
  atomic atomic.xml` warned as quoted; a missing table warned twice and used
  `atomic.ecsv`; `convert_xmlFormat_to_ecsvFormat.py mine.xml mine.ecsv` wrote it,
  listing the three isotope groups.

**Found:** the `atomic-data` skill (`.claude/skills/atomic-data/SKILL.md`) still
describes `atomic.xml`, with an `nrows` attribute, and names ions by their atomic
number. The table was checked directly; the skill is noted for RJC.

### Task 3.7 — Troubleshooting

**Written:** `troubleshooting.md` (1,152 words, 24 messages): the questions (a local
minimum, pixels fitted twice, χ² not a number, `chisq maxiter`, too few sub-pixels,
no GPU or a small `/dev/shm`); the messages of the model file (13) and of the data
(7); the GUI's suggestions.

**Check:**
- Every message quoted was raised by a model made for it, on a scratch copy of
  `metal_line_abs` (a script, the session scratchpad's `t37/raise.py`, 25 cases), and
  is found by the test. Written as `…`: what ALIS fills in, which in the exponent's
  message includes `1`, `4` and `e` from the value written, and in "… must be set"
  the keyword.
- **The local minimum.** From b = 0.5 km/s as the example now is (T fixed at 8000 K),
  the fit finds log N(O I) 13.985, b 5.09 km/s: O I's thermal b (2.9 km/s) widens the
  line. WF §4.1.2's minimum returns with T fixed at 0 (`0.0ZEROT`): log N(O I)
  16.4887, b 0.500 (error 0, at `voigt`'s lower limit), χ² 395.27, χ²ν 1.098; from b =
  1.0 km/s, log N(O I) 13.9853, b 5.84 km/s, χ²ν 0.996. The page gives these.
- Each question links to the page that says more, and the Fit page's two sections
  are linked (`#the-pre-flight-check`, `#warnings-and-options-to-resolve`).

**The Fit page** (a Stage 2 page) gained three links where it names what Stage 3's
pages describe: simulations, the sub-pixels, and the convergence check.

### Task 3.8 — One source

- **WF** is a pointer: the site's address and sources, `git show 32e389f:doc/ALIS_workflow.md`
  for the guide as it was, and a table from each of its sections to its page.
- **The three comments** cite `doc/source/user/fitting/model-file.md` ("Parameters",
  twice in `validate.py`) and `troubleshooting.md` (`preflight.py`).
- **Check:** `git grep ALIS_workflow` outside `claude_prompts/` and `logs/` finds WF
  alone; pre-commit passes on the two files.

**Where each section of the old WF went:**

| WF | Page | Left out |
|---|---|---|
| Overview | Introduction | |
| §0, §0.1 Snips | The model file (A snip); Earlier fits; Regions | |
| §0.2 From snips to a model file | The model file (A snip) | its `context/` examples |
| §1 Data preparation | The model file (Its columns) | |
| §2 The model file | The model file (The blocks) | |
| §2.1 Global settings | The model file (Settings); Settings (Stage 4) | |
| §2.1 GPUs, memory | Running (CPUs and GPUs; Memory) | DH_orders' timings |
| §2.2 Data block | The model file (Data lines) | |
| §2.3 Parameters | The model file (Parameters) | |
| §2.4–§2.6 | The model file (Emission, absorption and the zero level); Model functions (Stage 4) | |
| §2.7, §2.8 | The model file (Variables and links) | |
| §3 Synthetic data | Synthetic data and simulations | |
| §4 Running ALIS | Running (A run); How ALIS is organised (Stage 5), for its steps | |
| §4.1, §4.1.1 | Your first fit; Running (Plots) | |
| §4.1.2 Starting values | Troubleshooting (local minimum) | the example's history |
| §4.2 Project bundles | Running (Projects) | |
| §4.3 The GUI | the GUI's seven pages (Stage 2) | |
| §4.4 Pixels fitted twice | Troubleshooting | |
| §5, §5.1 Outputs | Running (The outputs) | |
| §6 Convergence testing | Synthetic data and simulations | |
| §7 Code structure | — | v1's code; How ALIS is organised (Stage 5) is written from the code |
| §9 Voigt parameters | The model file (The Voigt profile); Model functions (Stage 4) | |
| §10 Atomic data | Atomic data | |

**Where each chapter of the v1.0 manual went** (`doc/tex_files/`, as a checklist,
DQ.3):

| Chapter | Page |
|---|---|
| 1 Introduction (and its licence) | Introduction; About ALIS (Stage 1) |
| 2 Installing and updating | Installing (Stage 2) |
| 3 How ALIS works: `settings.alis` | The model file (Settings); Settings (Stage 4). The file itself was removed in refactor Stage 6.1. |
| 3 How ALIS works: `atomic.xml` | Atomic data |
| 3 How ALIS works: the `.mod` file | The model file |
| 4 The plotting environment | Running (Plots); the Figure tab (Stage 2) |
| 5 Examples | Your first fit (Stage 2); Examples (Stage 5) |
| 6 Generate fake data | Synthetic data and simulations |
| 7 Monte Carlo simulations (random, systematics) | Synthetic data and simulations |
| 8 Built-in functions | Model functions (Stage 4) |
| 9 Writing your own function | Adding a model function (Stage 5) |
| 10 Troubleshooting | Troubleshooting (the messages users meet most; DQ.15, DQ.18) |
| 11 Comments, questions | About ALIS (Stage 1) |
| (Your first fit, `fitting.tex`, not built) | Your first fit (Stage 2) |
| (Acknowledgements, not built) | About ALIS (Stage 1) |

**`to_be_completed.txt`:** done, Section 4 (Your first fit, Stage 2) and Section 3.2
(the atomic table's note, Task 3.6). Not made, Sections 10.1 and 10.2 (the lists of
errors and warnings; DQ.15, DQ.18). For Stages 4 and 5: Section 1 (About ALIS cites
the paper since Stage 1; the journal is Stage 5's), Section 5 (examples), Section 8
(the proton-to-electron mass ratio in `voigt`), Section 9 (one's own functions). The
grey boxes and Table 1 belong to the manual, which is not edited (DQ.11).

### After Tasks 3.1–3.8

- The site builds with no warning (in the scratch venv with the `docs` extra), and
  `tests/test_docs.py` passes (73; Stage 2's close: 56).
- The five pages have no `% Written in:` line, and the other 19 keep theirs (17
  without, 19 with, of 36). Between them: 5,607 words, 12 `alis` blocks (and the
  included model), and 31 quoted messages (24 on Troubleshooting, 6 on Running, 1 on
  Atomic data).
- pre-commit passes on every Python file of the stage.

Task 3.9 waits for RJC to commit Tasks 3.1–3.8, merge the branch into `alis_v2` and
push it (DQ3.5 (a)).

## Prompt 5 (2026-11-29): Tasks 3.9 and 3.10, the close

RJC committed Tasks 3.1–3.8 (bef4008 and 9b12ae0, "stage 3 closed"), merged the
branch into `alis_v2` (5a23288) and pushed both. Prompt 5: "I've pushed all the
changes, and everything looks good, so let's continue with the next tasks in this
stage of development, or close the stage if everything is complete and draw up the
design document for the next stage."

### The merge, checked

- readthedocs build 36239688 of `alis_v2`, at 5a23288: success. On the hidden
  version, all 36 pages answer; the five pages show their 13 `alis` blocks (the
  included model among them) and 31 quoted messages, and the site its 20 images.
- CI run 46239874420, the push of the merge to `alis_v2`: every job passed. `docs`
  35 s, `lint` 17 s, `unit` 2–3 min, `examples` 6–9 min, `gui` 20 min on macOS and 37
  min on Ubuntu.
- The branch's own push (9b12ae0) ran CI too; the run of bef4008 was cancelled by the
  next push, as CI's concurrency does.

### Task 3.9 — The review

Published, draft 1: https://claude.ai/artifact/Qesm4irHfzdvjeVd3Q8HJ9 (private to
RJC). Built by the session scratchpad's
`review3/build_doc3_review.py`, in Stage 2's style, from the pages themselves (their
sentences of purpose, words, blocks and quoted messages). It gives:
- the hidden version, with a link to each of the five pages, and what to look for on
  each;
- what the removal took, with what ALIS now says;
- the 31 messages the pages quote, so that RJC can add those users ask about;
- where the pages differ from WF, and what was found for later stages;
- two open questions, each with a lean, carried into Stage 4's document: the code
  behind `out reletter` (DQ4.3) and the `atomic-data` skill (DQ4.4);
- the checks.

RJC had read the pages on the hidden version ("everything looks good"), so the close
followed in the same prompt. Comments on the review page are answered at Stage 4's
Prompt 1.

### Task 3.10 — The close

**The stage's checks**, at 9b12ae0 (the same tree as 5a23288):
- **The site builds with no warning**, here (`sphinx-build -W --keep-going`, in the
  scratch venv with the `docs` extra, from a `git archive` of 9b12ae0) and on
  readthedocs (build 36239688).
- **The five pages have no `% Written in:` line, and the other 19 keep theirs** (17
  pages without, 19 with, of 36).
- **Every `alis` block is read by ALIS's loader, and every quoted message is ALIS's:**
  `test_docs.py` passes (73), and on a copy of 9b12ae0 each scratch fault fails its
  test (an unknown data-line keyword; an unmarked `1e4`; a quoted warning, "Too few
  sub-pixels are recorded for", reworded in `alis/load.py`; `colour` added to
  `load_data`'s keywords; a page naming `J1358p6522`).
- **The log's table** holds every section of the old WF and every chapter of the v1.0
  manual (Task 3.8).
- **No page names a `context/` fit**, and **no text a user sees says "dashboard" or
  "RJC":** `test_docs.py` and `test_gui_by_name.py` pass.
- **The batches**, on a snapshot of 9b12ae0 (`unit` collecting 2709): `unit` 2590
  passed, 119 skipped (2 min 11 s; Task 3.1's 2574, plus `test_docs.py`'s 16 new
  tests); `gui` 346 passed (11 min 39 s).

**The stage's counts:**
- **Pages:** five written in full, 5,607 words (The model file the longest, at
  1,735): The model file, Running from the command line, Synthetic data and
  simulations, Atomic data, and Troubleshooting. With Stages 1 and 2, 17 of the 36
  are written.
- **Blocks and messages:** 12 `alis` blocks and the included `fit_spectra.mod`, each
  read by ALIS in every run of the tests; 31 quoted messages (24, 6 and 1), each
  matched to ALIS's code and each raised by a run made for it.
- **ALIS:** the `iterate` section, a systematics module of the user's own
  (`import_user_module` and two `ihooks` imports), and `run last_update`, `run logn`
  and `out reletter` removed; five settings and a data-line value refused with their
  reasons; `load.set_params` checks a removed name before its section. 211 lines
  removed, 83 added in `alis/` and `tests/` at Task 3.1.
- **Tests:** `test_docs.py` 73 (Stage 2's close: 56); `test_removed_settings.py` 32
  (new); three of `test_load_files.py` removed; one of `test_bundle.py` added.
- **Batches:** at Task 3.1, `unit` 2574 passed, 119 skipped, `gui` 346, under CI's
  versions `unit` 2564/129 and `gui` 346, and the harness's `fast` 161; at the close,
  `unit` 2590 passed, 119 skipped, and `gui` 346.
- **CI:** every job passed on the merge's push (run 46239874420) and on the branch's
  (46239820574, at 9b12ae0).

### Documentation Stage 4's document

`claude_prompts/documentation_stage4.md`, written from `documentation_stage0.md`'s
Stage 4, this log and 9b12ae0:
- **What it builds:** `alisdoc.py`'s four directives (`alis-function`,
  `alis-settings`, `alis-renamed`, `alis-cli`); Model functions (an index and five
  pages by kind, 32 functions), Settings (seven sections), Command line (`run_alis`
  and `alis`) and Upgrading from ALIS v1; the completeness tests; the `atomic-data`
  skill rewritten (DQ4.4).
- **One change to the plan:** the test that every example line parses is Stage 3's
  test of every `alis` block.
- **Found while drafting:** neither command's parser can be read without parsing a
  command line (`parser(options)` returns the arguments).
- **Its queries, each with a lean (a):** DQ4.1, how the parsers are read
  (`make_parser()`); DQ4.2, the two help texts Stage 3 found wrong (corrected); DQ4.3,
  the code behind `out reletter` (removed in Stage 5, with the Developer guide); DQ4.4,
  the `atomic-data` skill (rewritten).

**Also changed:** `documentation_stage0.md` (a header note on Stage 3's close and
Stage 4's document), `deferred_work.md` §1.2, `dashboard_stage15.md` (a section,
"Found by the documentation", of six points from this stage, unnumbered, for RJC to
choose), and this stage's document (a Prompt 5 note).

Documentation Stage 3 is closed. Its merge into `alis_v2` (5a23288) is pushed;
Stage 4 waits for RJC's answers to DQ4.1–DQ4.4, and for its branch,
`alis_v2_doc_stage4`.
