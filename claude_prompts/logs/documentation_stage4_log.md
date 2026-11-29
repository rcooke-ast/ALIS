# Documentation Stage 4 — log

*The stage's document, `documentation_stage4.md`, was written at Documentation Stage
3's close (Task 3.10, its Prompt 5), logged in `documentation_stage3_log.md`. This
log starts with Stage 4's Prompt 1.*

## Prompt 1 (2026-11-29): RJC's responses to DQ4.1–DQ4.4 applied

**The responses**, each the lean (a):
- DQ4.1: the commands' parsers are read through `make_parser()`.
- DQ4.2: the two help texts are corrected. RJC: "The reason for outputting `.convY`
  and `.convN` is so that the user can see on the terminal if the model converged
  (convY) or not (convN). We can introduce a better way to do this in the future, but
  for now, the help text should reflect the current behavior."
- DQ4.3: the code behind `out reletter` goes in Documentation Stage 5.
- DQ4.4: the `atomic-data` skill is rewritten. RJC also asked for a note in deferred
  work: with the solar abundances in the atomic table, a table in the documentation of
  each element, its dominant isotope and its allowed isotopes, and the same table in
  the GUI, under the Help menu, View atomic data….

**RJC's steps, checked:**
- `alis_v2_doc_stage4` is at 6d1d13d: Stage 3's close (fd6933c, "stage 3 closed"),
  then two commits of this stage's document (7da9fbe, 6d1d13d). It is not pushed.
- fd6933c, pushed to `alis_v2_doc_stage3` (CI run 46244052035: success), holds only
  Stage 3's close documents (`claude_prompts/`, 137 lines added) and is not in
  `alis_v2`, which is at the merge 5a23288. It reaches `alis_v2` with this stage's
  merge. `doc/`, `alis/` and `tests/` are the same in both.
- `alis_v2_backup` is at 5a23288, `alis_v2` as Stage 3 left it.
- `alis_v2`'s hidden version: readthedocs build 36239688 at 5a23288 is the latest, and
  CI run 46239874420 passed on every job of its push (both checked at Stage 3's close;
  `alis_v2` has had no push since).

**Read again, for the design:**
- readthedocs (`.readthedocs.yaml`) and CI's `docs` job both install `".[docs]"`, so
  ALIS and its dependencies (numpy, scipy, astropy, matplotlib) are there when the
  directives import it. `conf.py` imports ALIS from the repository, ahead of any
  installed copy.
- Importing `alis.main` and `alis.dashboard.settings` loads no Qt, pyqtgraph or numba,
  so the directives can read the registry and the GUI's owners of the settings in the
  build.
- `dashboard/settings.py`'s `catalogue()` gives each setting its `owner` (the model,
  this computer, the GUI, the command line only); `load.CLI_SETTING_MAP` gives the
  option that sets each.
- `run_alis.parser(options)` and `scripts/dashboard.parser(options)` build their
  parser and return the parsed arguments; tests call `run_alis.parser([...])` in
  `test_bundle.py` and `test_dashboard_export.py`, which the split keeps working.
- `deferred_work.md` §7.3 (the solar abundances) and dashboard Stage 15's item 17
  (Help → Atomic data).

**Changed in `documentation_stage4.md`:**
- the header: the changes to ALIS, no longer conditional;
- a Prompt 1 note: the responses, and that no query is open;
- "RJC first": what was checked;
- "The directives": the parsers and the help texts as decided; `out convtest`'s text
  says what it writes and why (a listing shows whether the fit converged);
- "The `atomic-data` skill": as decided, and it says that `SolarAbundance` is not yet
  filled;
- "What stays as it is": the `reletter` argument goes in Stage 5; the Atomic data
  page's table of elements waits for the solar abundances;
- Task 4.1's title, and Applied notes under DQ4.1–DQ4.4.

**Changed elsewhere:**
- `documentation_stage0.md`: Stage 5's Developer guide task removes the `reletter`
  argument (DQ4.3 (a)); a header note.
- `deferred_work.md`: §7.3 gains RJC's table of elements and isotopes, for the
  Atomic data page and the GUI's Help → View atomic data…; its low-priority item 17
  says so; §1.2 (Stage 4's queries answered).
- `dashboard_stage15.md`: item 17 notes the table, once the abundances are filled,
  and the name RJC gives the item, View atomic data…, to be settled with its design.

No query is open, and no code was changed. The stage is ready for Task 4.1.

## Prompt 2 (2026-11-29): Tasks 4.1–4.7

### Task 4.1 — The directives

**Written:**
- `doc/source/_ext/alisdoc_tables.py` (new; no Sphinx, no Qt): `function_tables(name)`
  (parameters, with defaults, fixed or free, and limits; then keywords, with
  defaults), `settings_table(section)` (setting, value, default, option, who sets it
  in the GUI, help), `renamed_table()`, `cli_table(command)`, `option_strings`, and
  `registry()`, the functions as `build_funcarray` makes them, read quietly
  (`alis_quietly`) so that ALIS's notes stay out of the build's log. A name ALIS does
  not have raises `KeyError`.
- `doc/source/_ext/alisdoc.py`: `alis-function`, `alis-settings`, `alis-renamed` and
  `alis-cli`, each drawing docutils tables (a name between backticks as code); a
  `KeyError` becomes an error of the build.
- `alis/scripts/run_alis.py` and `dashboard.py`: `make_parser()`; `parser(options)` is
  `make_parser().parse_args(options)` (DQ4.1 (a)).
- `alis/config.py`: `run datadirc`'s help, "The folder of the data files, from the
  folder run_alis runs in."; `out convtest`'s, "Any value: write <model>.convY
  (converged) or .convN, and .mod.out.conv.", with a comment on RJC's reason (DQ4.2
  (a)).
- Tests: `test_docs.py` gains 10 (every function's parameters and keywords, voigt's
  defaults and limits, every section's settings, the option and the GUI's owner,
  every old name, every option of each command, an unknown name refused);
  `test_cli.py` gains 4 (`parser` is `make_parser`'s, for both commands).

**Found, and fixed:** the site's test of what it leaves out read "dashboard" as a word
in `alisdoc_tables.py` (an import and a dict key); the module now names
`alis.scripts.dashboard` by its path and the owners by `ST.DASHBOARD`.

**Check:**
- On a scratch page, each directive drew its tables (six, 69 rows), and
  `alis-function nosuchfunction` failed the build: "ALIS has no model function
  'nosuchfunction'".
- `run_alis --help`, `alis --help` and `run_alis --list-settings` print as before, with
  the two help texts changed.
- The batches, on a snapshot (`snap_t41`, `unit` collecting 2723): `unit` 2604 passed,
  119 skipped (2590, plus 14); `gui` 346 (11 min 40 s); under CI's versions, `unit`
  2594 passed, 129 skipped, and `gui` 346 (11 min 23 s).
- pre-commit passes on the seven Python files.

### Task 4.2 — Model functions

**Written:** the index (the line's form, by position or by name; a table of the 32
functions by kind and page; the five keywords every function has; the note of
dashboard Stage 15's item 14, for `sim repeat`) and the five pages: Absorption
(`voigt`, `phionxs`, `splineabs`, `tophat`), Emission and continuum (13 functions),
Resolution (9), Shifts (4), Parameters (2). Each function has a description written
from its code (`call_CPU`, `parin`), its `alis-function` tables, and an example
fenced as `alis`.

**Found while writing:**
- **`thar` cannot be loaded:** a model with a `thar` line stops with `KeyError: 'ap_2a'`
  in `thar.set_vars` (seen with `run_alis` on a copy of `metal_line_abs`, and in the
  test). Its page says so, its example is plain text, and it joins
  `dashboard_stage15.md`'s "Found by the documentation".
- Several functions' docstrings are another's (`brokenpowerlaw`, `powerlaw`, `thar`,
  `tophat` and `apod` describe a Gaussian); `thar`'s `fwhm` reaches its formula as σ
  (`parin`). The pages follow the code.
- `gaussian` under `absorption` multiplies by the Gaussian itself, not by 1 minus it,
  so it is on Emission alone (the design had it on Absorption too).
- `Afwhm` needs `bintype=A` ("bintype is set to 'km/s', when FWHM is specified in
  Angstroms."); the page says so.
- `lsf` needs linetools, which neither ALIS's extras nor CI install: its example is
  plain text. `lsffile` reads its file through the data held in memory, so the block
  test now gives it `examples/lsf_file/model/test_lsf.dat`.
- A parameter may be given by name (`bturb=5.0da`): read by ALIS, and the index says
  so.

The notes of items 12–14: `apod` cannot be used yet (Resolution); `lsf`'s buffer is
worked out for COS G130M at 1309 Å, so give `bufferpix=` (Resolution); a model loaded
again by `sim repeat` (the index).

**Check:** every function has its tables; every example but `thar`'s, `lsf`'s (plain
text) and `apod`'s (none) is read by ALIS: 26 `alis` blocks on the six pages, 38 on
the site.

### Tasks 4.3–4.5 — Settings, Command line, Upgrading

- **Settings:** a sentence per section, its `alis-settings` table, and links where a
  setting needs more (the sub-pixels, GPUs, simulations, `run atomic`).
- **Command line:** `run_alis`'s and `alis`'s `alis-cli` tables, the form of each
  command, and that an option beats the model's line.
- **Upgrading from ALIS v1:** the `alis-renamed` table; what works differently
  (`settings.alis` gone, the command line beats the model, exit status 1,
  `atomic.ecsv`, `1e4` refused, `loadall`, new defaults, the sub-pixels, `lsfspline`'s
  smoothing, Python 3.13); what is new (the GUI, projects, the report, GPUs); what was
  removed (onefits, `iterate model`, a systematics module of one's own). `prepfit` is
  not named (DQ.9).

**Check:**
- The Settings tables have every setting `--list-settings` prints (the test of each
  section); the Command line tables every option of `--help` (the test of each
  command); Upgrading every old name (the test of the renamed table).
- Upgrading's behaviours were seen in Stage 3's runs (exit status 1, the command line
  recorded in the `.mod.out`, `1e4` refused, the `.xml` warning) or here (`loadall=True`
  warns: "The command 'loadall' is deprecated / Please use loadrange=all"), or are in
  `CHANGELOG.md` (the defaults, `lsfspline`, onefits). `chisq maxiter` 2000 was left
  out: it was ALIS v1's default too, through `settings.alis` (Q6.21).

### Task 4.6 — The completeness tests

**Written** (`tests/test_docs.py`): every function has one `alis-function` directive
on the five pages, and each names a function of ALIS; Settings has an `alis-settings`
directive for each section, in `ArgFlag`'s order; Command line has `run_alis` and
`alis`, and Upgrading `alis-renamed`; every function is used in an `alis` block on its
page, but those of `NOT_READ` (`thar`, `apod`, `lsf`), whose pages must say why.

**Found:** the last test first failed for eight functions with no example of their
own (`polynomial`, `chebyshev`, `brokenpowerlaw`, `gaussianconst`,
`gaussianconsthelium`, `Afwhm`, `vsigma`, `polyshift`): each now has one.

**Check**, each fault planted on a copy of the tree: a function `voigtnew` added to the
registry (`base.call`) fails the first test; a section `extra` added to `ArgFlag`
fails the second; a directive naming no function fails the build (Task 4.1).

### Task 4.7 — The `atomic-data` skill

`.claude/skills/atomic-data/SKILL.md` rewritten for `atomic.ecsv`: the table and its
ten columns (types and units from its header), how ions are named, the pseudo-ions,
`check_atomic_table`; adding a transition (duplicates, physical ranges, the row's
place, reading it back, the tests and the harness); validating; converting an `.xml`.
It says that `SolarAbundance` is not yet filled, and RJC's table to come (DQ4.4).
**Check:** its columns, types and units are the header's; its snippet runs (34 lines
of `16O_I`).

### After Tasks 4.1–4.7

- The site builds with no warning; `tests/test_docs.py` passes (87; Stage 3's close:
  73); `test_cli.py` passes.
- The nine pages have no `% Written in:` line, and the other ten keep theirs (26 of 36
  written).
- `CHANGELOG.md`: the reference and `make_parser()` under Added, the help texts under
  Changed. `dashboard_stage15.md`: `thar`, under "Found by the documentation".

Task 4.8 waits for RJC to commit, merge the branch into `alis_v2` and push it.
