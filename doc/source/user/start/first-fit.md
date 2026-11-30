# Your first fit

A fit of `examples/metal_line_abs`, from its spectrum to its result, first in the GUI
and then with `run_alis`.

The example's spectrum, `OI_SiII.dat`, holds two absorption lines at redshift 0: O I
1302 and Si II 1304. It was made by ALIS itself, with log N(O I) = 14.0, log N(Si II)
= 13.0, b = 5 km/s, T = 8000 K, a resolution of 7 km/s FWHM, and noise for a
signal-to-noise of 20. The fit should find those values again, within its errors.
You need ALIS with the GUI, and its examples, from its repository
([Installing](installing.md#the-examples)).

## In the GUI

### 1. A new project

Run `alis`, and press **New project…**. Give the project a name, `first_fit`, and a
folder. Press **Add spectra (ascii)…** and choose
`examples/metal_line_abs/data/OI_SiII.dat`, in the repository's folder. ALIS guesses
its columns: the first three are Wavelength, Flux and Error, but the fourth is the
model the spectrum was made from, not a continuum, so set it to Ignore. Set the FWHM
to 7 km/s, press **Add**, type 0 as the Primary z, and press **Create**.

```{image} /_static/screenshots/first-fit-new-project.png
:alt: The New project dialog, filled in: the name first_fit, its folder, the spectrum OI_SiII.dat at 7 km/s, and the primary redshift 0.
```

The project opens on the [Data](../gui/data.md) tab, which shows the spectrum and
its two lines.

### 2. Snips

On the [Regions](../gui/regions.md) tab, choose the element O and the ion I, then O I
1302 in the list, and press **SNIP**. Choose **Adjust fit regions: all spectra**,
and drag across the spectrum from 1301 Å to 1305 Å: the green fit region covers
both lines. Do the same for Si II 1304 (element Si, ion II).

The two snips now fit the same pixels, which are hatched. In the Snip box, press
**Merge the snips…**, and confirm. Then press **Auto first guess** for the
continuum.

```{image} /_static/screenshots/first-fit-regions.png
:alt: The Regions tab after the merge: one snip from 1300.9 to 1305.7 Å, fitted from 1301 to 1305 Å, with its first-guess continuum.
```

### 3. A component

On the [Components](../gui/components.md) tab, choose O I, press **+ Add
component**, and click at the line's centre, 0 km/s. The component has an O I and a
Si II line, which share their redshift, b and temperature. On its card, set T to
**Fixed at…** 8000 K, the temperature the spectrum was made with.

```{image} /_static/screenshots/first-fit-components.png
:alt: The Components tab: the panel of O I 1302 with the component's tick at 0 km/s, and its card.
```

### 4. Run

On the [Fit](../gui/fit.md) tab, press **Run**. The fit takes a few seconds, and
Inspect draws it as it goes. Then open **Results**:

```{image} /_static/screenshots/first-fit-results.png
:alt: Fit · Results of the first fit: the parameters with their values and errors, the run history, and the fit statistics.
```

| | |
|---|---|
| χ² | 358.7442 (initial 366.5167) |
| Degrees of freedom | 363 |
| χ²ν | 0.9883 |
| log N(O I) | 13.984 ± 0.015 |
| log N(Si II) | 13.044 ± 0.049 |
| b (km/s) | 5.09 ± 0.37 |

χ²ν is close to 1, so the model fits the data to within its noise, and each value is
within about one error of the one the spectrum was made with.

### 5. A figure, and Save

On the [Figure](../gui/figure.md) tab, press **Create new figure**, then **Draw
preview**. The figure at the top of the [Introduction](introduction.md) is this
fit's, with its Grid set to 2 × 1. Then **Save** (Ctrl+S) the project.

## From the command line

The project you saved, `first_fit.model`, holds the whole fit. `run_alis` fits it
again, from the folder that holds it:

```
run_alis first_fit.model
```

It prints χ² at each iteration, and the reason the fit stopped, and gives the same
best fit as the GUI. Its run goes back into the project, in place of the latest
run, and the Fit tab lists it as "cmd", a run made from the command line.

To see the project as plain files:

```
run_alis --extract first_fit.model
```

This writes a folder, `first_fit/`, with the model file
(`model/first_fit.mod`), the snip it fits (in `data/`) and the run's outputs, the
best-fitting model `first_fit.mod.out` among them. [The model
file](../fitting/model-file.md) describes what a model file holds, and [Running from
the command line](../fitting/running.md) what `run_alis` does with it.

% Sources: examples/metal_line_abs (its spectrum, and generate_spectra.mod, which
% made it); tests/test_dashboard_qt_end_to_end.py (the steps); the GUI's New
% project…, and its Data, Regions, Components, Fit and Figure tabs; alis/bundle.py
% (run_alis and --extract on a project). The numbers come from
% doc/source/screenshots.py's run of these steps (first_fit.json).
