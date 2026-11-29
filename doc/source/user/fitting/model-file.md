# The model file

How to write a model file by hand: its settings, its data lines and its model, and how
parameters are fixed, tied and limited.

% Sources: alis/load.py (load_input, set_params, load_data, load_model, load_links);
% alis/config.py (the settings, RENAMED_SETTINGS, REMOVED_SETTINGS);
% alis/functions/base.py (labels, specid, check_tie_label); alis/functions/voigt.py;
% alis/model_eval.py (how the model is built); alis/dashboard/validate.py (tied
% labels); examples/metal_line_abs/model/fit_spectra.mod; WF §1, §2 and §9, where the
% code agrees.

## A whole model

This is `examples/metal_line_abs/model/fit_spectra.mod`, the model of
[Your first fit](../start/first-fit.md), written by hand:

```{literalinclude} ../../../../examples/metal_line_abs/model/fit_spectra.mod
:language: alis
```

- The first lines are [settings](#settings): where the data are, when the fit stops,
  and what ALIS writes.
- `data read` … `data end` holds one [data line](#data-lines): the spectrum, the
  wavelengths fitted, and the instrument's resolution.
- `model read` … `model end` holds the model: a Legendre polynomial for the
  continuum under `emission`, and an O I and a Si II line under `absorption`
  ([Emission, absorption and the zero level](#emission-absorption-and-the-zero-level)).
  The two lines share their b, through the label `da`, and their temperature is fixed
  at 8000 K, through `TA` ([Parameters](#parameters)).

## The blocks

A model file is plain text, read line by line:

- **settings**, one per line, outside the blocks;
- **`data read`** … **`data end`**: the data, one line per file;
- **`model read`** … **`model end`**: the model;
- **`link read`** … **`link end`**, if the model has [links](#variables-and-links).

The data and the model are required; settings and links are not. A `#` starts a
comment, to the end of its line. `#-->` starts a comment that runs over several
lines, and `<--#` ends it: ALIS says which lines it ignored. A line may hold only one
of the two.

## Settings

A setting is three words: its section, its name and its value.

```alis
run datadirc ../data/
chisq atol 0.001
out covar fit_spectra.covar
```

These are the settings a model usually needs first:

| Setting | Default | What it does |
|---|---|---|
| `run ncpus` | −1 | CPUs to use: a number, −1 for all bar one, −2 all bar two. |
| `run datadirc` | (empty) | A folder put before each data file's name. |
| `run atomic` | `atomic.ecsv` | The atomic data file ([Atomic data](../reference/atomic-data.md)). |
| `chisq atol` | 1.0E-10 | Stop when an iteration reduces χ² by less than this fraction. |
| `chisq maxiter` | 2000 | The most iterations; the fit stops there. |
| `out fits` | False | Write the data and the best fit of each snip (`_fit.dat`). |
| `out covar` | (empty) | Write the covariance matrix to this file. |
| `out plots` | (empty) | Save the plots to this PDF. |

A data file's path is taken from the folder that `run_alis` runs in, after `run
datadirc`. `run_alis --list-settings` lists every setting, with
its default and what it does, and [Settings](../reference/settings.md) describes
each. A setting given on the command line with `--set` beats the model's
([Running from the command line](running.md)).

## Data lines

Each line between `data read` and `data end` is one file: its path, then its
keywords, as `keyword=value` with no spaces, all on one line.

```alis
OI_SiII.dat specid=0 fitrange=[1301.0,1305.0] resolution=vfwhm(7.0VA) columns=[wave,flux,error]
```

A file is read as text if its name ends `.dat`, `.ascii` or `.txt`, and as FITS if it
ends `.fits` or `.fit`. `run datatype` names a FITS layout other than the default
(`HIRESredux` or `UVESpopler`).

### Its columns

`columns=` names a text file's columns in order, or each with its place, counted
from 0 (`columns=[wave:0,flux:1,error:2,fitrange:4]`). `flux` and `error` are
required, and `wave` too for a text file. Give `columns=` on every data line.

| Column | What it holds |
|---|---|
| `wave` | The wavelength, in Å. |
| `flux` | The flux. |
| `error` | The flux's 1σ error. |
| `fitrange` | 1 for a pixel to fit, 0 for one to leave out, with `fitrange=columns`. |
| `loadrange` | 1 for a pixel to read, with `loadrange=columns`. |
| `continuum` | A continuum that the model is multiplied by. Without it, ALIS writes the continuum it fits in this column of its output. |
| `zerolevel` | A zero level that is added to the model. Without it, ALIS writes the zero level it fits in this column of its output. |
| `resolution` | Not read: a resolution that varies with wavelength is not supported. Give `resolution=` a function. |
| `systematics` | With `systematics=columns`: −1 for a pixel left out, and the polynomial's order for a pixel of the continuum ([Synthetic data and simulations](simulations.md)). |
| `badpix` | 1 for a bad pixel, which is never fitted, whatever its `fitrange`. |

### Its keywords

| Keyword | What it does |
|---|---|
| `specid` | A name for the data, which [model lines](#emission-absorption-and-the-zero-level) give to say which data they apply to. Files may share one. |
| `fitrange` | The wavelengths fitted: `[lo,hi]` in Å, `all`, or `columns` (the file's `fitrange` column). Required. |
| `loadrange` | The wavelengths read: `[lo,hi]`, `all` or `columns`. Without it, ALIS reads the fit range and as much either side as the resolution needs. `loadall=True` is its old form, `loadrange=all`, and ALIS warns. |
| `bufferpix` | The pixels read either side, in place of what the resolution needs: one number, or `[left,right]`. ALIS writes it in a `.mod.out`, so that the next fit reads the same pixels. |
| `resolution` | The instrument's resolution, as a function: `vfwhm(7.0)` (FWHM, km/s), `Afwhm(0.05)` (FWHM, Å), `vsigma(3.0)` (σ, km/s), and others ([Model functions](../reference/functions/index.md)). Its value takes a label, as a model's parameters do. Without it, there is none. |
| `shift` | A shift of the model against the data: `vshift(0.0)` (km/s), `Ashift(0.0)` (Å) or `vshiftscale(0.0,1.0)`. Without it, there is none. |
| `columns` | The file's columns ([above](#its-columns)). |
| `bintype` | How the pixels are spaced: `km/s` (in velocity), `A` (in wavelength) or `Hz`. Without it, `run bintype` (`km/s`). |
| `nsubsigma` | `run nsubsigma` for this file alone: the sub-pixels across one σ of its narrowest profile ([Running from the command line](running.md)). |
| `nsubpixel` | This file's sub-pixels per pixel, used as given. ALIS writes it in a `.mod.out`, so that the `.mod.out` is evaluated as the fit was. |
| `plotone` | `True` draws this file's panel on its own. |
| `label` | The label of its panel. |
| `yrange` | The y range of its panel: `[lo,hi]` (`None` at either end for ALIS's choice), or `all`. |
| `loadall` | The old form of `loadrange=all` (above). |
| `systematics` | Where the systematics of `sim systematics` are: `columns`, a file, or `none` ([Synthetic data and simulations](simulations.md)). |
| `systmodule` | How the systematics are made: `continuumpoly` (or `default`), or `none`. Without it, `sim systmodule`. |

### A snip

A snip, the GUI's file of one transition, is read by a data line with
`fitrange=columns`: its fourth column marks the pixels fitted.

```alis
OI_1302.dat specid=0 fitrange=columns resolution=vfwhm(7.0VA) columns=[wave,flux,error,fitrange] bufferpix=[4,4]
```

[Earlier fits and several spectra](../gui/earlier-fits.md) gives how the GUI names
the snips it writes.

## Parameters

A parameter is its value and, with no space between them, its label:

| Written | The parameter |
|---|---|
| `5.0` | Free, on its own. |
| `5.0da` | Free. A lower-case label ties it to every other `da`: they are one parameter. |
| `8000TA` | Fixed. An upper-case label fixes it, and every other `TA`. |

Parameters that share a label start from its first value: later values of the same
label are not read. The GUI warns where they differ.

A number with an exponent needs its sign, `1.0E+04` or `2.5e-3`. ALIS refuses `1e4`,
which it would read as the value 1 with the label `e4`:

% ALIS refuses this:

```alis
absorption
  voigt ion=16O_I 14.0 0.0 5.0da 1e4
```

### Fixed and limited

`fix` and `lim`, in the model block, fix or limit a parameter of every line of a
function that comes after them, or one label (`param`):

```alis
fix voigt temperature True
lim voigt bturb [0.5,None]
lim param da [1.0,20.0]
emission
  constant 1.0
absorption
  voigt ion=16O_I 14.0 0.0 5.0da 8000
```

- `fix voigt temperature True` fixes the temperature of every `voigt` line after it,
  and `fix voigt temperature None` frees those after that.
- `lim voigt bturb [0.5,None]` keeps b at 0.5 km/s or more; `None` is no limit.
- `lim param da [1.0,20.0]` limits the parameter labelled `da`, and `fix param da
  True` would fix it.

A function's parameters are named on [Model functions](../reference/functions/index.md).

## Emission, absorption and the zero level

The model block's lines come under three words:

- **`emission`**: the lines under it are added together, as the continuum or the
  emission;
- **`absorption`**: the lines under it multiply what comes before;
- **`zerolevel`**: the lines under it are added last, as an offset of the zero level.

Each spectrum's model must start with `emission`. A model line applies to the data
whose `specid` it gives, or several, separated by commas (`specid=0,1`). With one
`specid` in the data, a line may leave it out; with more, each line must give it.

```alis
emission
  legendre 1.0 0.0 0.0 specid=0
absorption
  voigt ion=16O_I 14.0 0.0 5.0da 8000TA specid=0
zerolevel
  constant 0.0 specid=0
```

### The Voigt profile

`voigt` takes the ion (`ion=16O_I`, [Atomic data](../reference/atomic-data.md)), then
four parameters:

| Parameter | What it is |
|---|---|
| `ColDens` | log₁₀ of the column density, in cm⁻² |
| `redshift` | z |
| `bturb` | The turbulent b, in km/s |
| `temperature` | The temperature, in K |

The line's b is √(b_turb² + 2kT/m), where m is the ion's mass, so lines of
different ions that share `bturb` and `temperature` have the widths those give.
`0.0ZEROT` fixes T at 0, so that b is all turbulent.

- **A column as an offset.** `ion=28Si_II/16O_I` takes one parameter, log N(Si II)
  − log N(O I). It adds Si II to every `voigt` line of O I with the same `specid`,
  with that line's redshift, b and temperature.
- **A linear column.** `logN=False` makes the column N / `ColDensScale`
  (`ColDensScale=1.0E+14`), not its logarithm: useful for a line that is not
  detected.
- **The Lyα forest.** `ion=1H_IB` and `ion=1Ly_a` are pseudo-ions for lines of the
  forest ([Atomic data](../reference/atomic-data.md)).

```alis
absorption
  voigt ion=16O_I 14.0 0.0 5.0da 8000TA
  voigt ion=28Si_II/16O_I -1.0
  voigt ion=1H_I 1.0 0.0 20.0 0.0ZEROT logN=False ColDensScale=1.0E+14
```

Every function's parameters and keywords are on
[Model functions](../reference/functions/index.md).

## Variables and links

A link computes a parameter from others. `variable` holds a parameter that only links
use. Here log N(D I) is log N(H I) plus log D/H, which is fitted as `dhrand`:

```alis
model read
  emission
    constant 1.0
  absorption
    voigt ion=1H_I 17.0hia 0.0z 10.0 1.0E+04TA
    voigt ion=2H_I 12.4dha 0.0z 10.0 1.0E+04TA
    variable -4.6dhrand
model end
link read
  dha(hia,dhrand) = hia + dhrand
link end
```

- A link is written `label(labels it uses) = expression`, with spaces around `=`.
- The expression may use those labels, numbers, `+ - * / **` and brackets, and
  `numpy`'s functions (`numpy.log10(hia)`). `numpy` and `np` cannot be labels.
- The linked parameter is computed from the others at every step: it is never
  fitted, and the value written for it is not used.
- Links are given in the order that their labels first appear in the model.
