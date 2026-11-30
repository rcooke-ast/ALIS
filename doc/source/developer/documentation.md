# Writing the documentation

How the site is built, which of its pages are made from the code, and how to keep the
pages in step with ALIS.

% Sources: doc/source/conf.py; doc/source/_ext/ (alisdoc.py, alisdoc_tables.py,
% alis_lexers.py); doc/source/screenshots.py; tests/test_docs.py (PAGES, LEFT_OUT and
% each check); tests/test_gui_by_name.py; .readthedocs.yaml; the docs job of
% .github/workflows/ci.yml; the build-docs skill.

The site is `doc/source/`: pages in Markdown (MyST), built by Sphinx with the furo
theme (`conf.py`). readthedocs builds it at `alis-fitting.readthedocs.io`, from
`.readthedocs.yaml`, in HTML, and fails on any warning. So does CI's `docs` job.

## Building the site

With the `docs` extra (`pip install -e ".[docs]"`), from the repository's root:

```console
sphinx-build -W --keep-going -b html doc/source doc/_build/html
python -m pytest tests/test_docs.py -q
```

The first builds the site as readthedocs does, and stops on a warning; the second
runs its checks. `doc/_build/` is not committed. The `build-docs` skill runs both,
and linkcheck when asked:

```console
sphinx-build -b linkcheck doc/source doc/_build/linkcheck
```

Linkcheck is not in CI, because other sites' links fail at random: it runs before
each release.

## The pages

- **Where a page is.** Its address is fixed (`user/gui/fit.html`): the GUI's Help
  menu and other sites link to it. `PAGES`, in `tests/test_docs.py`, lists every
  page, in the order of the sidebar, which `index.md`'s tables of contents give. A
  new page needs both.
- **What a page holds.** Its title, then a sentence that says what it is for, then
  a comment that names its sources (`% Sources: …`), for whoever updates it.
- **How a page is written.** For one reader, and one question: how to do the thing
  first, then the detail, which the Reference holds. Users and developers apart:
  a user's page links into this guide once at most. Nothing of the design's
  history. The code is the authority, and each fact has one page, which the others
  link to. A picture only where the text cannot do it. Menus, buttons and dialogs
  are named as the window names them, in British spelling. The GUI is "the GUI",
  and its author is Ryan Cooke.

## Pages made from the code

`doc/source/_ext/alisdoc.py`, ALIS's own extension of Sphinx, draws these tables
from ALIS in every build, so that they cannot drift from the code. The tables
themselves are made by `alisdoc_tables.py`, which needs no Sphinx, so that the tests
read them too.

| Directive | Its table | On |
|---|---|---|
| `alis-function` *name* | A model function's parameters and keywords. | Model functions |
| `alis-settings` *section* | A section's settings, with the option and the GUI's owner of each. | Settings |
| `alis-renamed` | The old names that ALIS refuses, with the new ones. | Upgrading from ALIS v1 |
| `alis-cli` *command* | Every option of `run_alis` or `alis`. | Command line |
| `alis-examples` | The examples, with the line its content gives each, and their functions. | Examples |

A name that ALIS does not have stops the build, as does an example with no line.

**Models and messages.** A model, or a part of one, is fenced as `alis`, which the
lexer of `alis_lexers.py` highlights, and which the checks read with ALIS's loaders.
A block that ALIS must refuse follows the line `% ALIS refuses this:`. A message ALIS
prints is fenced as `alis-message`, and the checks find it in ALIS's code. The
Examples page includes each example's model from `examples/` (`literalinclude`), so
that it is the file the harness runs.

## The screenshots

`doc/source/screenshots.py` makes every image of the site, into
`doc/source/_static/screenshots/`, which the build only reads:

```console
python doc/source/screenshots.py              # every image
python doc/source/screenshots.py window.png   # one
```

It opens the GUI off-screen at 1440×900, and draws only from the shipped examples
and the tests' synthetic fits. It makes Your first fit step by step in the window,
and writes the numbers that page quotes to `first_fit.json`. It draws the Examples
page's figure from `metal_line_abs`'s own fit. `SHOTS` names every file it writes.
The images are committed: make them again before a release, and whenever a change
alters what a tab shows.

## The checks

`tests/test_docs.py`, in the `unit` batch, checks what a build cannot:

- every page of `PAGES` exists, with its title and its sources, and no page is
  missing from it;
- no file of the site names what the site leaves out (the test's `LEFT_OUT`), and
  each calls the GUI and Ryan Cooke by those names;
- About ALIS cites the paper `CITATION.cff` gives;
- the pages that the GUI's Help menu opens exist, and the Fit page has a heading for
  each sub-tab;
- every image a page uses is one that `screenshots.py` makes, every one it makes is
  used, and the folder holds nothing else; Your first fit quotes its run's numbers;
- every action of the GUI, and every dialog, is named on a page of the GUI;
- every `alis` block is read by ALIS, inside a minimal model where it is a part of
  one, or refused where it says so; every `alis-message` block quotes a message that
  ALIS prints;
- every keyword and column of a data line is in a table of The model file;
- every function, settings section and command has its table on its page, with
  every parameter, setting and option the code has, and every function an example
  that ALIS reads;
- every example has its line and its section on Examples, and every model of the
  harness in `examples/` is included there;
- How ALIS is organised names every module of `alis/`;
- the `alis` lexer knows ALIS's sections of settings, and reads every example's
  model.

`tests/test_gui_by_name.py` checks the same names in ALIS's own texts.

## Keeping the pages in step

A change to ALIS changes the pages it touches, in the same change, and the site
builds with no warning after it:

- a new function, setting, option or example has its table drawn from the code, and
  `test_docs.py` fails until it has its prose: the directive and an example line on
  its page, or its line and section on Examples;
- a message that a user often meets, new or reworded, has its entry on
  Troubleshooting, and a quoted message that changes fails the checks;
- a change to what a tab shows changes its page, and its screenshots are made again;
- the CHANGELOG's [Unreleased] section says what changed, for users: what is new,
  changed, fixed or removed, with the GUI by name ([Contributing](contributing.md)).
