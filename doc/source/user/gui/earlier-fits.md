# Earlier fits and several spectra

How to open a fit made outside the GUI, load snips saved earlier, and fit several
spectra in one project.

## Open a fit made outside the GUI

**Open a fit (.mod)…** (File menu, or the start page; or `alis fit.mod`) opens a
model file and the snips it names in a new project. It asks first how:

- **Open with full spectra (recommended)…**: give the spectra the snips were cut
  from. Each snip is checked against its spectrum, and new snips can be cut from
  them. The New project dialog says what the model file names: add every spectrum
  the snips came from. Each takes the FWHM of the model's dataset whose snips it
  holds.
- **Open without a spectrum**: the snips are loaded as they are, each dataset's data
  kept from its snips. SNIP can still cut from those data.

The GUI reads the model as written, and its `.mod.out`, if there is one beside it, as
the fit's run: Results shows its best fit, and the Figure tab can draw it. It works
out the systems and the datasets from the model's labels and redshifts: check them
on the [Data](data.md) tab, then press Confirm.

## Where the snips go

Whenever a fit or snips are loaded with spectra, a dialog, **Where the snips of …
go**, shows where each snip goes:

```{image} /_static/screenshots/snips-assign.png
:alt: The dialog Where the snips of a fit go: the datasets at the top, the snips of the dataset chosen at the left, and the unassigned snips at the right.
```

- Each snip is listed under the dataset whose spectrum holds it.
- Move a snip to another dataset (drag it, or use → and ←) to cut it again from that
  spectrum. The GUI warns first: Cut again, or Unassign snip.
- A snip left under **Unassigned snips** is loaded as it is, with no spectrum. The
  unassigned snips go in One unassigned dataset, or Each snip is its own dataset.
- Untick a snip to leave it out.

No snip is refused. You are warned when snips that would share one dataset overlap.

## Load snips saved earlier

**Load snips…** (File menu) loads snips from an earlier analysis, or exported by the
GUI, into the open project. A snip is a text file of four columns, wavelength,
flux, error and fit range (1 for a fitted pixel, 0 for one left out), and its file
name gives its ion and rest wavelength, as in `J0133_1H_I_1215.7_reg.dat`.

Each snip is placed at the transition its name gives, and checked against the
spectrum it was cut from, as above. One that shares pixels with a snip of the
project replaces it, once you agree. If a file cannot be read or placed, nothing is
loaded, and the message says why.

**Load a fit (.mod) into this project…**, from a right-click in the `.mod` panel,
replaces the open project's model and snips with an earlier fit's, each snip
checked against the project's spectra, after a preview of what changes. It is one
step, which Undo takes back.

## A project of several spectra

A project can fit any number of spectra at once: one dataset for each.

```{image} /_static/screenshots/two-spectra.png
:alt: The Data tab of a project of two spectra: two datasets, specA the reference, and Coverage listing which transitions each covers.
```

- Each spectrum is one row of the Data tab's Datasets table. The reference's shift is
  fixed at 0, and the others are measured from it. Their resolutions and shifts can
  be free, fixed or tied to each other.
- **Coverage** lists the transitions each spectrum covers, and those with a snip.
- **SNIP** cuts a transition from every spectrum that covers it. Two snips of one
  transition in one dataset (two exposures, for example) each have their spectrum on
  the Regions tab, titled "dataset · file".
- The Components tab's panels show each dataset's snips, or all of them.
- **Relink spectra…** finds spectra that have moved, and Keep a copy in the project
  stores one in the project's file ([Data](data.md#spectra-kept-with-the-project)).

% Sources: WF §4.3 (an earlier fit, a fit of several spectra);
% alis/dashboard/loadfit.py and align.py; alis/dashboard/qt/window.py (Open a fit
% (.mod)…, Load snips…) and qt/dialogs.py (where the snips go).
