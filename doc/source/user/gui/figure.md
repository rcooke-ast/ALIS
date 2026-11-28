# Figure

How to make a publication figure of a fit, and export it with its plotting script.

The Figure tab draws the best fit of the run that the Fit tab shows (the latest run,
unless you choose another in the run history). It is greyed until that run has a
best fit, and while anything is hidden, since a figure shows the hidden lines'
profiles: make figures after Unblind…. Its tooltip says why it is greyed.

```{image} /_static/screenshots/figure-tab.png
:alt: The Figure tab: the layout's controls at the left, the preview of a figure of two panels in the middle, and the panels to arrange at the right.
```

## Figures

A project holds any number of figures, saved with it. **Create new figure** makes
one: the first from the preset that suits the project, the next with the shown
figure's layout and every cell empty. **Rename…** and **Delete figure…** act on the
figure shown. Every change is one step, which Undo takes back.

## The layout

- **Preset**: metals, DH, blends or helium, or one of your own, with **Apply**.
  **Save as preset…** keeps the layout for every project.
- **Grid**, the columns and rows of panels, and **Size**, in inches.
- **Spacing** between the panels and **Margins**, each worked out from the panels
  (Automatic) or set.
- **Velocity**, the range, and **Zero**, the component it is measured from.
- **Residuals**: none, a strip below the data, or inside each panel.
- **Colours**: colour-blind safe, or the published ones; and the **Style** file.
- **Titles**, signed velocities (+100), and the components' numbers above their
  ticks.

## The panels

The transitions of the fit start under **Not shown**. Drag one onto a cell to show
it there. Drag a panel to another cell to swap the two (hold Ctrl, or ⌥ on macOS, to
copy it), and back to Not shown to take it off. A transition shown in two panels is
marked with a !.

⚙ on a panel opens its options: how many columns it spans, its label and corner, a
title above it, its x axis (velocity, observed or rest wavelength) and range, its
flux range and ticks, its numbers and titles, and the ions and components it ticks.
**Apply to all panels** sets an option on every panel.

```{image} /_static/screenshots/panel-options.png
:alt: The Panel options dialog of the O I 1302 panel: its span, label, axis, ranges, ticks, numbers and titles, and the ions and components it ticks.
```

## The preview

**Draw preview** runs the figure's own script and shows what it draws, so that the
preview is the figure, its text set with LaTeX where LaTeX is installed. Nothing
redraws by itself: after a change the preview is marked as out of date.

## Export a figure

**Export figure…** (or File → Export…, with the figure ticked) writes to a folder:

- `<project>_<figure>.py`, the figure's script;
- the snips' files it reads, and the style file `alis_publication.mplstyle`;
- `<project>_<figure>.pdf`, which the script draws.

The script needs only numpy and matplotlib. Every colour, size and range is a
variable at its top, so that you can change the figure without the GUI. Run it again
with:

```
python3 <project>_<figure>.py
```

% Sources: WF §4.3 (the Figure tab); alis/dashboard/qt/figure.py;
% alis/dashboard/figure.py, figpresets.py and figscript.py.
