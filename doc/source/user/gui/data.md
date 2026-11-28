# Data

How to start a project from your spectra: their columns, the redshift and its systems,
and the settings of each dataset.

## Start a project

**New project…** (File menu, or the start page) makes a project in one dialog:

```{image} /_static/screenshots/first-fit-new-project.png
:alt: The New project dialog, with its name, its folder, its mode, one spectrum in its table, and the primary redshift.
```

- **Project Name** and **Project Folder**: the project is written to
  `<folder>/<name>.model` at once.
- **Mode**: what kind of spectra the project fits. QSO Abs Line, for absorption
  lines in a quasar's spectrum, is the one mode now.
- **Spectra**: **Add spectra (ascii)…** adds a text spectrum, in its own dialog
  (below). Each spectrum becomes one row of the Data tab, its dataset; the first is
  the reference. A double-click on a row changes its FWHM or its columns.
- **Primary z**: the redshift of the system you fit. It can also be set later on
  the Data tab.
- **Blinding**: Blind the whole fit hides every best-fit value until you unblind it
  (see [blinding](overview.md#blinding)).

**Add a spectrum (ascii)** reads a text file of columns. ALIS guesses each column's
role. Change any that is wrong: Wavelength, Flux and Error are needed; Continuum
(which multiplies the flux and error) and Mask (1 for a pixel to leave out) are
optional; a column set to Ignore is not loaded. FWHM is the spectrograph's
resolution, in km/s.

```{image} /_static/screenshots/add-spectrum.png
:alt: The Add a spectrum (ascii) dialog: the file, its FWHM, and its four columns, the first three set to Wavelength, Flux and Error and the fourth to Ignore.
```

## The redshift and its systems

```{image} /_static/screenshots/data-tab.png
:alt: The Data tab: Systems and Blinding at the left, the Datasets table and the selected dataset's spectrum at the right.
```

- **Type** the primary system's redshift in **Primary z =**, and press Enter.
- Or press **Identify a feature…**, click an absorption line in the spectrum, and
  choose its element, ion and transition. Each transition is offered with the
  redshift it implies. Then choose **Set as primary z**, or **Add as a new system**
  for another absorber along the line of sight.
- **Add system…** adds a system by its redshift. A right-click on a system offers
  Rename…, Make primary, Set z… and Remove….

A fit opened from a `.mod` file has its systems and datasets worked out from its
model. The Systems box says so: check them, then press **Confirm**.

## Each dataset's settings

The **Datasets** table has one row per spectrum:

- **Ref.**: ◉ marks the reference, whose shift is fixed at 0. The other datasets'
  shifts are measured from it.
- **Dataset (file)**, and its **Contents**: the columns used, the pixels, the
  wavelength range, and its snips.
- **Resolution**: the dataset's resolution, by default its FWHM in km/s.
- **Shift (km/s)**: a shift in velocity of the dataset against the reference.
- **Zero level**: Off, or On to fit a zero level.
- **Checksum**: ✓ while the spectrum is unchanged since it was added. If the file
  has moved, a click relinks it.

A value's badge shows its state: ● free, ■ fixed, ⛓ tied. A click on the badge
offers Free, Fixed and Tie to another row (for example two settings of one
instrument that share a resolution); a double-click on the value types a new one.
The Resolution badge also offers **Reset FWHM** (↺ shows while the FWHM differs
from the one given when the spectrum was added), and **Function**: any of ALIS's
resolution functions. Those of several parameters (`voigtconv`, `multivfwhm`) are
set in the `.mod` panel, and `lsfspline`'s knots with Set LSFSpline knots…, as
[Regions](regions.md#a-snips-own-resolution-shift-and-zero-level) describes. A
kernel read from a file (`lsffile`) is copied into the project: its dialog,
Resolution of *dataset*, asks whether the file's first column is in Å or in km/s,
and shows the kernel's FWHM in both.

**Add file…** adds another spectrum. A right-click on a row offers Make reference,
Reset FWHM, Rename…, Column roles… (the spectrum's dialog again), Keep a copy in the
project, and Remove….

The **Spectrum** box draws the selected dataset, in Flux or Log, with the
transitions of the primary system marked. With several spectra, **Coverage** lists
which transitions each covers: ■ a snip, □ covered with no snip yet, · not covered.
A double-click opens a transition on the [Regions](regions.md) tab.

## Spectra kept with the project

A project records where each spectrum is. To open it on another computer:

- **Keep a copy in the project** (a row's right-click menu) stores the spectrum in
  the project's file, so that it needs no relinking. Remove the copy takes it out.
- **Relink spectra…** (File menu) finds spectra that have moved: choose each file's
  new place.
- **Save a copy with spectra…** (File menu) writes a copy of the project with every
  spectrum kept in it, to share.

% Sources: WF §4.3 ("Preparing a fit: the Data and Regions tabs");
% alis/dashboard/qt/data.py (the Data tab) and qt/dialogs.py (New project, Add a
% spectrum (ascii), Relink spectra); alis/dashboard/datasets.py, resolution.py,
% lines.py (Identify a feature…) and sources.py.
