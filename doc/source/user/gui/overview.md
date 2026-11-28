# The GUI at a glance

How to open the GUI and save a project, what each part of the window does, and what
every tab shares: Undo, blinding, preferences and keys.

## Open the GUI

```
alis                 # the start page
alis project.model   # a project
alis fit.mod         # a fit made outside the GUI, in a new project
```

The start page offers **New project…**, **Open…** and **Open a fit (.mod)…**, and
lists your recent projects: a double-click opens one. A new project is always made
in the GUI, from its spectra, as [Data](data.md) describes. A fit made outside the
GUI is opened as [Earlier fits and several spectra](earlier-fits.md) describes.

```{image} /_static/screenshots/start-page.png
:alt: The start page, with its buttons New project…, Open… and Open a fit (.mod)…, and the list of recent projects.
```

## Projects and saving

A project is one file, `<name>.model`, which holds the whole fit: its model, its
snips (the parts of the spectra it fits), its atomic data and its runs. `run_alis
project.model` fits it from the command line too.

- **Save** writes the project's file. Nothing else does: the file holds what you
  last saved, which is what `run_alis` fits.
- **Save as…** writes it to another file, and goes on with that one.
- **Save a copy with spectra…** writes a copy with every spectrum kept inside it,
  to share. The project you have open is unchanged.
- **Autosave** keeps your unsaved changes in a recovery copy, every minute. If the
  GUI closes without saving, it offers the copy when the project is next opened.
- **Close project** returns to the start page, and **Quit** closes the GUI. Each
  asks first whether to save changes.

A run made with `run_alis` while the project is open is kept when you save. If
another program changes the file, Save asks whether to overwrite it, reload it, or
save as another file.

## The window

```{image} /_static/screenshots/window.png
:alt: The window: the menus and the toolbar at the top, the five tabs, the Fit tab's Inspect sub-tab, the .mod panel at the right, and the status bar.
```

**The tabs** take a fit from its spectra to a figure: [Data](data.md),
[Regions](regions.md), [Components](components.md), [Fit](fit.md) and
[Figure](figure.md). Each tab's marker says where it stands, and its tooltip says
why:

| Marker | Meaning |
|---|---|
| ○ | not started |
| ! | needs attention: a missing spectrum, a snip with no fitted pixels, a run that failed |
| ↻ | out of date: the model changed after the step was made |
| ✓ | complete |

**The `.mod` panel** shows the model as the text ALIS reads. You can type in it:
the GUI reads it again after a short pause, and every tab follows. A problem is
marked beside its line and listed below the text. The tabs and the panel follow
each other: a component selected on a tab highlights its lines, and the cursor on a
line selects what it describes.

- **Show the .mod panel** shows or hides it; hidden, it is a strip at the right.
- **The .mod panel in its own window** moves it to a window of its own, and
  ↩ Back to the main window puts it back.
- **Align columns** lines up the model's values in columns.
- A right-click in the panel offers **Load a fit (.mod) into this project…** (see
  [Earlier fits](earlier-fits.md)).

**The status bar** shows the project's file, the run in progress, whether the model
reads, the project's mode, and the last autosave.

## Undo

Every change, made on a tab or typed in the `.mod` panel, is one step. **Undo**
takes the last step back, and **Redo** makes it again. The history is not saved
with the project. **Check the model now** reads the model and runs ALIS's own
check of it at once, rather than after the pause.

## Blinding

Blinding hides best-fit values until you choose to see them, so that what you
expect cannot steer the fit. A hidden value shows as ▒▒▒▒, everywhere: on the tabs,
in the `.mod` panel and in the files the GUI exports. Errors, χ² and the profiles
are still shown.

- **Blind the analysis…** hides every best-fit value (`run blind True`).
- **Blind lines…** hides the values of the lines you choose (`blind=True`).
- **Unblind…** shows every hidden value. Its dialog, Unblind the analysis, asks you
  to confirm; the unblinding is recorded in the project, and cannot be undone.

The Data tab's Blinding box offers the same, and the toolbar shows whether the
project is blinded.

## Preferences

**Preferences…** sets how the GUI works on this computer, for every project: the
autosave interval, the `.mod` panel's pauses, the settings and FWHM of a new
project, and the backend, CPUs and GPUs that runs use. They are kept in ALIS's own
folder, `~/.alis` (or the folder that the environment variable `ALIS_HOME` names),
which also holds the recent projects and the recovery copies.

## Keys and help

- **Keyboard shortcuts** (F1) lists every action with its key. Its second page,
  Keys and mouse in the views, lists the keys and gestures outside the menus: the
  drags, the wheel, and keys held during a drag.
- **Keys…**, at the right of the tabs, opens Keys and mouse · *tab* tab, the keys
  and gestures of the tab shown.
- **ALIS documentation** opens the page of this documentation for the tab you are
  on.
- **About ALIS** gives the version.

The keys are written here as Linux and Windows show them (Ctrl+S). On macOS, Ctrl
is ⌘.

% Sources: WF §4.2 and §4.3; alis/scripts/dashboard.py (the alis command);
% alis/dashboard/qt/window.py, tabs.py and modpanel.py; alis/dashboard/actions.py
% (the menus); alis/dashboard/markers.py (the markers); alis/bundle.py (projects);
% alis/dashboard/session.py, blinding.py and preferences.py.
