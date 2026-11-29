# Troubleshooting

What to do when a fit goes wrong, and what the messages you are most likely to meet
mean.

% Sources: the messages of alis/load.py, main.py, model_eval.py,
% functions/base.py and functions/voigt.py (msgs.error and msgs.warn), each raised
% by a model made for it on a copy of examples/metal_line_abs; alis/utils.py
% (getreason); alis/functions/voigt.py (b's limit); alis/dashboard/preflight.py and
% results.py; WF §4.1.2 and §4.4, where the code agrees.

## When a fit goes wrong

### The fit found a local minimum

A fit can stop where every small step makes χ² worse, but far from the best fit. The
usual cause in absorption is a b that starts too small: a narrow, saturated line can
fit nearly as well as a broad, weaker one. In `examples/metal_line_abs`, with the
temperature fixed at 0 (`0.0ZEROT`), so that b is all turbulent:

| b starts at | log N(O I) | b (km/s) | χ²ν |
|---|---|---|---|
| 0.5 km/s | 16.49 | 0.50, with an error of 0 | 1.098 |
| 1.0 km/s | 13.99 | 5.84 | 0.996 |

From 0.5 km/s, `voigt`'s lower limit on b, the fit never leaves it: log N(O I) is
two orders of magnitude too high, though χ²ν looks acceptable. What to do:

- start b near the width you see, never at its limit;
- test the fit from other starts ([Synthetic data and simulations](simulations.md));
- in the GUI, the [pre-flight check](../gui/fit.md#the-pre-flight-check) notes a b
  that starts small, and **Random restarts…** fits again from other starts.

### Pixels are fitted twice

Two snips that fit the same pixels count them twice in χ². ALIS warns, and fits on:

```alis-message
[WARNING] :: … pixels… are fitted twice, by the snips -
             …
             …
             Each pixel should be fitted once: merge the two snips, or keep
             these pixels in only one of them.
```

Merge the two snips, or narrow one's fit range. On the GUI's
[Regions](../gui/regions.md) tab, the shared pixels are hatched, and **Merge the
snips…** joins them.

### χ² is not a number

```alis-message
[ERROR]   :: Initial chi-squared is not a number
```

A flux or an error in the fit range is not a number (`nan`), or the model is not one
at its start. Check the data file's columns ([The model file](model-file.md)), and
mark bad pixels with a `badpix` column.

```alis-message
[ERROR]   :: Input chi-squared is Infinite
             Perhaps the error spectrum is zero?
```

An error of 0 in the fit range: mark those pixels bad, or leave them out of the fit
range.

### The fit stopped at `chisq maxiter`

The best-fit model's header then says:

```text
#   Convergence Reason  = The maximum number of iterations has been reached
```

The fit had not converged: its values and errors are not yet the best fit's. Start
again from the `.mod.out`, or raise `chisq maxiter` (2000 by default). The
convergence check warns in the same way:

```alis-message
[WARNING] :: Solution has not converged for …/… free parameters
```

### Too few sub-pixels

ALIS warns where a profile has fewer sub-pixels across its σ than `nsubsigma` asks
for. [Running from the command line](running.md#the-sub-pixels) gives each warning
and what to do.

### No GPU is found, or `/dev/shm` is small

ALIS fits on the CPUs instead, and warns. Both are on
[Running from the command line](running.md#cpus-and-gpus): install the `gpu` extra
and the CUDA toolkit for a GPU, and set `run shmem False` where `/dev/shm` is small.

## The messages

Each message below is as ALIS prints it, with `…` for what it fills in. An error
stops ALIS; a warning does not.

### The model file

```alis-message
[ERROR]   :: You haven't specified any data!
```

The model file has no `data read` block. Add one ([The model file](model-file.md)).

```alis-message
[ERROR]   :: Missing 'model end' in …
```

A block is not closed: add its `end` line.

```alis-message
[ERROR]   :: … Settings contains bad line (arg 2):
             …
```

A setting's name is not one of its section's. `run_alis --list-settings` lists them.

```alis-message
[ERROR]   :: … '… …' was removed: …. Remove the line.
```

A setting that ALIS no longer has. Remove the line; the GUI offers to.

```alis-message
[ERROR]   :: Ambiguous parameter '…' …
             ALIS reads this as the value … tied to a parameter labelled '…',
             not as scientific notation. If you meant a number, give the exponent
             a sign (…E+… or …E-…); if you meant a tie label, rename it so
             it is not '…' followed only by digits.
```

For `1e4`, ALIS suggests `1E+4` or `1E-4`. Write the exponent with its sign, as
`1.0E+04` ([Parameters](model-file.md#parameters)).

```alis-message
[ERROR]   :: Keyword '…' is unknown for -
             …
```

A keyword that the function does not have, or one written with a space around `=`.
[Model functions](../reference/functions/index.md) lists each function's keywords.

```alis-message
[ERROR]   :: There is no data with specid: … for -
             …
```

A model line names a `specid` that no data line has.

```alis-message
[ERROR]   :: … must be set for -
             …
```

A keyword the line must give, here `specid`: the data have several `specid`s, so
each model line must give its own.

```alis-message
[ERROR]   :: Model for specid=… must specify emission before absorption
```

The spectrum's model has no `emission` before its `absorption`: add a continuum.

```alis-message
[ERROR]   :: Element … not found in atomic data file
```

An `ion=` that the atomic table does not have, or a name not written as `16O_I`
([Atomic data](../reference/atomic-data.md)).

```alis-message
[ERROR]   :: A parameter that = … is not within the specified limits on line -
             …
```

A starting value is outside its limits, from `lim` or the function's own: start it
inside them ([Fixed and limited](model-file.md#fixed-and-limited)).

```alis-message
[ERROR]   :: Could not find the link string '…' in the model
```

A link names a label that no parameter has.

```alis-message
[ERROR]   :: The links are not in the same order as the parameters in the model.
             Please check the following link: …
```

Give the links in the order their labels first appear in the model; the message
lists that order ([Variables and links](model-file.md#variables-and-links)).

### The data

```alis-message
[ERROR]   :: File does not exist -
             …
```

The data file is not where the data line says, from the folder `run_alis` runs in,
after `run datadirc`.

```alis-message
[ERROR]   :: Sorry, I don't know how to read in .… files.
```

A data file's name must end `.dat`, `.ascii` or `.txt` for text, or `.fits` or
`.fit`.

```alis-message
[ERROR]   :: Error reading in file -
             …
```

ALIS could not read the file with the data line's `columns=`: give `columns=` on
every data line, with as many columns as the file has, or fewer.

```alis-message
[ERROR]   :: read data has bad keyword … on data line: …
```

A data line's keyword is not one ALIS has ([Its keywords](model-file.md#its-keywords)).

```alis-message
[ERROR]   :: read data 'columns' must at least have keywords: 
             flux, error
             and also the keyword 'wave' if input is ascii-formatted.
```

`columns=` must name `wave`, `flux` and `error`.

```alis-message
[ERROR]   :: A fitted wavelength range has not been specified
```

Each data line needs a `fitrange=`.

```alis-message
[ERROR]   :: No data was found within the fitrange limits for the file -
             …
```

The fit range is outside the file's wavelengths: check its numbers, and that they are
in Å.

## The GUI's own suggestions

Before a run, the GUI's [pre-flight check](../gui/fit.md#the-pre-flight-check)
refuses a model that would fail, and notes what may go wrong, such as a b that
starts small. After a run, [Warnings and options to
resolve…](../gui/fit.md#warnings-and-options-to-resolve) lists each warning of the
run, with what to do and a button that does it.
