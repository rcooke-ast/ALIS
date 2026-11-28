# Regions

How to choose the parts of each spectrum that ALIS fits: snips, fit regions and the
continuum.

ALIS fits short pieces of the spectra, **snips**, each around one transition. In a
snip, the **fit regions** are the pixels that count in χ², and the **continuum** is
the emission that the absorption takes away from.

```{image} /_static/screenshots/regions-tab.png
:alt: The Regions tab: the Transitions list at the left, a snip of O I 1302 with its fit region and its edges, the Continuum box and the Snip box below.
```

## Choose a transition

At the left, choose the **System**, the **Element** and the **Ion**. The ion's
transitions on your spectra are listed, by wavelength or by strength (**Order:**),
each with its observed wavelength and strength. ● marks those with a snip, and
**Snips of this system:** lists every transition of the system that has one.

The keys, while the tab has the focus: ↑ and ↓ (Previous transition, Next
transition), and `[` and `]` (Previous element, Next element).

## Cut a snip

**SNIP** cuts the transition from every spectrum that covers it, ±300 km/s about
it, with a first guess of its continuum. Its edges are the orange handles: drag one
to move that edge (outwards, more pixels are cut from the spectrum), or drag the ▼ at
its top to move that edge in every dataset at once.

**CLEAR** removes the snip, after listing what changes in the model.

A spectrum's bad pixels (not a number, or an error of 0 or less) are kept in the snip
and never fitted. A dataset with fewer than 10 usable pixels at the transition is
passed over, and named.

## Choose the fit regions

The menu **Adjust fit regions:** sets what a drag does in the spectrum:

- **Adjust fit regions: all spectra**: a drag adds a fit region, and a right-drag
  leaves pixels out, in every spectrum of the transition;
- **Adjust fit regions: one spectrum**: the same, in the selected spectrum alone
  (for a cosmic ray or a bad pixel);
- **off**: a drag pans or zooms.

Fitted pixels are shaded green, to the edges of each pixel. **Remove region**
(Delete, or a right-click on it) removes a region. A region's edge shows when the
pointer is near it, and can be dragged.

## Set the continuum

The **Continuum** box sets the snip's continuum, a Legendre polynomial by default:

- **Lower order** and **Higher order** (− and +) change its order, fitted again each
  time. The table beside them gives χ², Δχ² and ΔBIC of the orders on either side.
- **Auto first guess** fits it again from a straight line, rejecting the absorption
  and the known lines, and chooses the order by the BIC.
- **Add knot** sets a point that the starting continuum passes through, and Clear
  knots removes them.
- **Normalised** shows the data divided by the continuum, and **Model** draws ALIS's
  model over the data.
- One transition in several datasets can share one continuum (Share with …).
- After a run, Use best fit takes the run's continuum as the starting one.

## A snip's own resolution, shift and zero level

The **Snip** box gives the snip's extent, its fitted pixels, and its buffer (the
pixels beyond the fit regions that the resolution needs). By default, a snip takes
its dataset's **Shift**, **Zero level** and **Resolution** (As the dataset). Choose
Its own for a value of its own: for example a zero level that differs in one part of
a spectrum.

A resolution of its own can be any of ALIS's resolution functions. For a kernel read
from a file (`lsffile`), choose the file and whether its first column is in Å or in
km/s: the kernel's FWHM is shown in both, so that a wrong unit shows.

**Set LSFSpline knots…** sets the knots of `lsfspline`, a line spread function made
of a spline. Drag a knot, add one, or delete one; the kernel that ALIS makes, and
its FWHM, are drawn as you go. **Delta Function** starts from five knots that give a
Gaussian of the smoothing's FWHM.

```{image} /_static/screenshots/lsfspline-knots.png
:alt: The Set LSFSpline knots dialog: a kernel drawn against velocity, with its knots, its FWHM of 7 km/s, the smoothing and the Delta Function button.
```

## Pixels fitted twice

If two snips of one dataset hold the same pixels in their fit regions, those pixels
would count twice in χ². They are hatched, and the Snip box offers the fixes:

- **Keep them in this snip only**;
- **Merge the snips…**, into one snip, after listing what changes;
- **Ignore warning**, for two snips that you know hold different data. Warn again,
  in the Snip box, takes it back.

## Line IDs

Every spectrum view marks the lines of the systems you know. **Line IDs:**, in the
Key, chooses which: this transition, this ion, the model's ions and strong lines,
or every line. The same choice holds on the Data tab.

## More on this tab

- The zoom bar, on every spectrum: ⌂ goes home, ↔ and ↕ take one axis home, and the
  wheel zooms (with ⇧ Shift held, the flux axis alone). Each spectrum keeps its zoom
  through every action.
- **Keys…**, at the right of the tabs, lists every key and gesture of the tab.

% Sources: WF §4.3 ("Preparing a fit: the Data and Regions tabs") and §4.4 (pixels
% fitted twice); alis/dashboard/qt/regions.py and knots.py; alis/dashboard/snips.py,
% continuum.py, lsfknots.py and resolution.py; alis/dashboard/actions.py (the tab's
% actions).
