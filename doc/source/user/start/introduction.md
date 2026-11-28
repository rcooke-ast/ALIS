# Introduction

What ALIS fits, how it fits it, and the two ways to use it: the GUI and the command
line.

## What ALIS fits

ALIS fits a model to one or more spectra. The model has three parts:

- **the emission**: the continuum, and any emission lines;
- **the absorption**: the lines of each ion along the line of sight. Each is a Voigt
  profile, worked out from the ion's atomic data and from three parameters: its
  column density, its redshift and its Doppler parameter;
- **the instrument**: the spectrograph's resolution, which blurs the model before
  it is compared with the data.

ALIS changes the model's parameters until χ² is smallest. χ² is the sum, over the
pixels it fits, of the squared difference between the data and the model, each
divided by the square of the pixel's error. It then reports each parameter's best
value and its error.

A parameter can be fixed, limited, or tied to another, so that two ions share a
redshift, for example. One model can fit several spectra at once.

```{figure} /_static/screenshots/introduction-figure.png
:alt: Two panels of a spectrum against velocity, O I 1302 on the left and Si II 1304 on the right, each an absorption line with the best-fitting model drawn over the data and the residuals below.

O I 1302 and Si II 1304, fitted in [Your first fit](first-fit.md): the data
(black), ALIS's best-fitting model (orange), and the residuals below each panel.
```

## Two ways to use ALIS

- **The GUI** (`alis`) prepares a fit from your spectra, runs it, and shows the
  result, in one window. See [The GUI at a glance](../gui/overview.md).
- **The command line** (`run_alis`) runs a model file, a text file that describes
  the data and the model. See [Running from the command line](../fitting/running.md)
  and [The model file](../fitting/model-file.md).

A **project** (a `.model` file) holds a whole fit in one file: its model, the parts
of the spectra it fits, its atomic data and its runs. The GUI saves and opens
projects, and `run_alis` runs them too. A fit prepared in the GUI can then be run
anywhere, on a cluster for example.

## Where to go next

- [Installing](installing.md) ALIS.
- [Your first fit](first-fit.md), in the GUI and from the command line.
- [The model file](../fitting/model-file.md), for writing your own.

If you use ALIS in your research, please cite it, as [About ALIS](../about.md) says.

% Sources: WF Overview; README.md; alis/bundle.py (projects); the figure, drawn by
% doc/source/screenshots.py from the fit of Your first fit (examples/metal_line_abs).
