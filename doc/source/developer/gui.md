# The GUI's code

How the GUI's code in `alis/dashboard/` is organised, and the rules it follows.

% Sources: alis/dashboard/ (the package's docstring, and each module's: text, model,
% edit, project, history, validate, blinding, preflight, modes, remove, session,
% actions, helpdocs, runs, runner); alis/dashboard/qt/ (its docstring, and each
% module's); tests/test_dashboard_no_qt.py, dashboard_qt_helpers.py and
% test_gui_by_name.py; the gui-component and gui-dev skills.

The GUI's code is the package `alis/dashboard/`. It has two layers. The logic, in plain Python, knows everything about a
project and is tested with pytest alone. The windows, in `alis/dashboard/qt/`, draw
it, and are the only part of ALIS that imports Qt.

## The logic

From the bottom up:

| Module | What it holds |
|---|---|
| `text.py` | The model's text as lines and words, each with its position, and the patches that change it. |
| `model.py` | The parsed model (settings, data lines, model lines, links and labels), read again after every edit; the registry of ALIS's functions. |
| `edit.py` | The edits that the windows make to the text. |
| `project.py` | `Project`: one project bundle in memory, and what the tabs show, built from its text: the datasets, snips, systems, components and continua. |

**The text is authoritative.** Every change to a project is a `Step`, which changes
the text, a file of the bundle, the project's own data (`ui/project.json`) or its
hidden lines, and can be undone exactly. After each step, the project is built
again from the text. While the text does not read, the project stays as it was.

The services that work on a project:

| Module | What it does |
|---|---|
| `history.py` | Undo and redo: one history for the tabs and the `.mod` panel. Typing is grouped into one step, and so is a drag. |
| `validate.py` | The problems of a model, each on its line: `quick` at every keystroke, and `full` after a pause, which runs ALIS's own loaders on a copy of the model, with the data in memory. |
| `blinding.py` | The blinding gate: every value bound for the screen passes through it, and a hidden one shows as `▒▒▒▒`. |
| `preflight.py` | The check that Run makes: what would stop the fit, and what is worth a look first. |
| `remove.py` | Removing a part of the model with what depends on it, as a plan of every line that changes. |
| `modes.py` | Modes as plug-ins: how a mode reads spectra, makes a new project, and turns regions into snips. QSO Abs Line mode is the one there is. |

Each tab's logic has its modules too: `datasets.py`, `lines.py`, `snips.py`,
`continuum.py`, `components.py`, `profile.py` (each snip's model, as ALIS computes
it), `results.py`, `compare.py`, `restarts.py`, `figure.py` and `figscript.py`,
among others. And the window's:

- `session.py`: a project open in the window, and its file: Save, autosave and
  recovery;
- `preferences.py`: the user's preferences and recent projects, in `~/.alis/`, or
  the folder `ALIS_HOME` names;
- `actions.py`: every action of the window, with its menu, shortcut and tooltip,
  from which the menus, the toolbar and Keyboard shortcuts are built;
- `helpdocs.py`: the page of this site that Help → ALIS documentation opens for each
  tab;
- `runs.py` and `runner.py`: a fit, run in a process of its own (`python -m
  alis.dashboard.runner`), which hands the project to `bundle.execute` in memory
  and reports each iteration ([How ALIS is organised](organisation.md)).

## The windows

`alis/dashboard/qt/` imports Qt through qtpy, as `from qtpy import QtCore, QtGui,
QtWidgets`, never PySide6 itself, so that PyQt6 works too (`QT_API=pyqt6`). The
spectra are drawn with pyqtgraph.

| Module | What it is |
|---|---|
| `app.py`, `window.py` | The application that `alis` starts; the main window, its menus, toolbar and status bar, and the start page. |
| `tabs.py` | The frames of the five tabs. |
| `data.py`, `regions.py`, `components.py`, `figure.py` | The Data, Regions, Components and Figure tabs. |
| `fit.py`, `fitresults.py`, `fitcompare.py`, `fittools.py` | The Fit tab: Inspect, Results, Compare, and Random restarts…. |
| `modpanel.py` | The `.mod` panel. |
| `plots.py` | The spectrum view, which every tab's panels use. |
| `dialogs.py`, `knots.py` | The dialogs. |
| `style.py`, `widgets.py` | Every colour, font and icon, and the small widgets the windows share. |

## The rules

- **Qt only in `qt/`.** `tests/test_dashboard_no_qt.py` fails if another module
  imports Qt or pyqtgraph.
- **A window never edits the text itself.** An action asks `edit.py`, the project or
  `remove.py` for a change, and gives it to the history, so that it can be undone. A
  drag is made inside `with history.group(...)`.
- **Every value goes through the blinding gate**, never formatted directly. A step
  that would show a hidden value is refused, and undo stops at a step that hides
  one.
- **Problems are shown on their lines**, from `validate.py`, through the gate.
- **Questions, files and dialogs** go through the window's `ask`, `choose` and
  `run_dialog`, never a bare message box, so that a test can answer them.
- **A new action** goes in `actions.py`, once; a shortcut used twice fails its test.
- **The look:** colours from `style.py` alone, and each coloured state has an icon
  too.
- **The words:** a text that the window shows, or a file it writes, calls it "the
  GUI", and names Ryan Cooke in full. `tests/test_gui_by_name.py` reads every
  string of `alis/` for that. The code's names, comments and docstrings keep their
  own words.

## Running and testing it

- `alis` opens the window; `ALIS_HOME=/tmp/alis-home alis` keeps your own
  preferences and recent projects out of the way.
- The logic's tests are in the `unit` batch. The windows' tests are marked `gui`,
  and run off-screen with pytest-qt (`QT_QPA_PLATFORM=offscreen`). In them,
  `tests/dashboard_qt_helpers.make_window` makes a window whose questions and
  dialogs the test answers ([Tests](tests.md)).
- The `gui-component` skill makes a new panel by these rules, and the `gui-dev`
  skill opens the window and drives it, on screen or off it.
- The screenshots of this site are made by `doc/source/screenshots.py`
  ([Writing the documentation](documentation.md)).
