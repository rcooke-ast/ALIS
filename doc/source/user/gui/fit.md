# Fit

How to run a fit, inspect and compare its results, and check them with the Fit tab's
tools.

## Run a fit

- **Run** (Ctrl+R) fits the project as it stands, unsaved changes included. The fit
  runs in a process of its own, and its result goes into the project's file at once.
  The model file on disk changes only when you save.
- **Save and Run** (Ctrl+Shift+R) saves first, so that the model on disk is the one
  fitted.
- **Stop** ends the fit at its current iteration and keeps it, as "interrupted": its
  values, to inspect and continue from, but no errors. Pressed again, it ends the
  process and keeps nothing.

A run uses this computer's backend, CPUs and GPUs, from your preferences. A model
that sets `run ncpus` uses its own. Closing the project during a run asks whether
to stop it, cancel it, or keep it running: its result is then kept in the project's
file, and shown when the project is next opened.

### The pre-flight check

Before each run, the GUI checks the project. Run is refused, and greyed with the
reason as its tooltip, when the fit could not run:

| Run is refused when | What to do |
|---|---|
| the model does not read, or ALIS refuses it | correct the lines that the `.mod` panel marks |
| there is no snip, or no component | cut a snip on the Regions tab; add a component on the Components tab |
| a starting value is outside its limits | type a value inside them, or change the limits, on the card |
| no parameter is free, or more are free than there are fitted pixels | free a parameter, or fit more pixels |
| a setting or a data line runs from the command line only ([simulations](../fitting/simulations.md), or a file read from disk) | File → Export…, Everything run_alis needs, then run `run_alis` in that folder |

The check also notes what is worth a look, and Run goes ahead:

| Note | What to do |
|---|---|
| a free parameter reaches no fitted pixel, so the data cannot constrain it | fix it, or fit the pixels it affects |
| an ion is in no snip | cut a snip of one of its transitions, or remove its lines |
| a starting value is at one of its limits | move it inside |
| a b starts below 1 km/s | start it wider: a narrow start can fall into a wrong, saturated solution |
| a snip has no continuum | set one on the Regions tab |
| pixels are fitted twice | merge the snips, or keep the pixels in one ([Regions](regions.md#pixels-fitted-twice)) |
| the fit regions changed after the components were made | check the components |
| a fit opened from a `.mod` file keeps lines that should share a parameter | the notice on the Components tab offers the fix |
| a data line records too few [sub-pixels](../fitting/running.md#the-sub-pixels) for its lines (from a `.mod.out`) | a right-click on the note, Work them out again, removes the record |
| the CPUs leave none of this computer's | ALIS fits with one; change the CPUs in the Run box or your preferences |

## Inspect

**Inspect** shows the fit as it goes, and the run you choose afterwards.

```{image} /_static/screenshots/fit-inspect.png
:alt: Fit · Inspect: the Run box and the progress of χ² at the left, the snip with the best-fitting model and its residuals at the right.
```

- **The Run box**: this computer's backend, CPUs and GPUs, and the settings that
  the model changes from ALIS's defaults, each edited in place or cleared with ✕.
  **All settings…** lists every setting of ALIS with its default and what it does
  (see [Settings](../reference/settings.md)).
- **Progress**: χ² at each iteration.
- **View**: all snips, one ion, or one snip; against velocity or wavelength;
  Initial (the model as it stands) or Final (the run's best fit, or the fit in
  progress); **Normalised** by the continuum; and the residuals underneath.
  **Previous view** and **Next view** (`[` and `]`) step through the snips or ions.
- Each snip's χ²ν and runs test, over its fitted pixels: ✓ within 2σ, ! 2–3σ, ✕
  beyond.
- **Review clipped pixels…** marks the fitted pixels beyond 5σ of the best fit: lone
  ones and pairs ticked, three or more in a row not, since they may be absorption
  that the model misses. A click ticks or unticks one, and Apply leaves the ticked
  ones out of the fit.

## Results

**Results** gives the run's numbers.

```{image} /_static/screenshots/first-fit-results.png
:alt: Fit · Results: the parameters with their values and errors at the left, the run history in the middle, and the fit statistics and correlations at the right.
```

- **The parameters**: each one's value, error, state and flags: *at limit*,
  *unconstrained* (an error larger than 1 dex for log N, 10 km/s for z, or the value
  for b and T), *blinded*, and for a continuum *negative*. Copy as table copies them
  as text.
- **Fit statistics**: χ², the degrees of freedom, χ²ν, the iterations, the run time
  and why the fit stopped.
- **Correlations**: the correlation matrix of a system, an ion, the continua or
  everything.
- **The run history.** The next run replaces the latest one unless it is committed:
  **Commit run…** keeps it, with a short description (a double-click edits it).
  Choose a run to show it on Inspect and here. A run made with `run_alis` is listed
  as "cmd".
- **Continue from best fit…** copies the shown run's best fit into the model, so
  that the next run starts from it. Its dialog, Continue from the best fit, lists
  what it changes first; a parameter changed since the run keeps its value.

### Warnings and options to resolve…

A run that ended with a warning shows it in red in Fit statistics and the run
history. The red button **Warnings and options to resolve…** lists each warning with
a suggestion:

```{image} /_static/screenshots/warnings-dialog.png
:alt: The Warnings and options to resolve dialog: two warnings, a fit stopped at chisq maxiter and a convergence check that failed, each with its suggestion.
```

| Warning | What resolves it |
|---|---|
| the fit stopped at `chisq maxiter`, before it converged | Continue from best fit…, then Run, carries on from here; or raise `chisq maxiter` |
| the convergence check found parameters not converged | Continue from best fit…, then Run, carries on from here |
| too few sub-pixels are recorded on data lines | Work them out again, on the pre-flight check |
| the best fit asks for more sub-pixels than the fit used | Continue from best fit…, then Run |
| the sub-pixels were capped at `nsubpixel_max` | raise `nsubpixel_max` (All settings…) |

## Compare

**Compare** puts any two runs side by side: each ion's total log N, each isotope's
ratio, the components matched by velocity (v, b, T), the FWHM, χ²ν, the degrees of
freedom and the iterations, each with its difference Δ and |Δ|/σ. Both best fits
are drawn on the same data, with their difference below. Swap exchanges the two
runs, and **Restore the latest run's model…** (or another run's) opens Restore the
model of *run*, which puts its model and snips back, as one step.

```{image} /_static/screenshots/fit-compare.png
:alt: Fit · Compare: two runs' parameters side by side with their differences, and both best fits drawn on one snip.
```

## Check a fit

- **Convergence check…** runs the fit with ALIS's own
  [convergence check](../fitting/simulations.md#the-convergence-check). Fit
  statistics then says whether it converged.
- **Random restarts…** opens Random restarts of *run*, which fits the model again
  from starts drawn about the run's best fit, from its covariance. Set the number of
  restarts to run, then Go!. Each
  restart's χ² and status are listed, and the parameters that moved. **Export
  restarts…** writes them as a text file.

```{image} /_static/screenshots/random-restarts.png
:alt: The Random restarts dialog, before any restart: its table of parameters, its plot, and the number of restarts to run.
```

## Export

**Export…** (File menu) writes what you tick to a folder you choose: the snips, one
text file each, with the columns you choose; the starting model; the best-fitting
model of the run shown; or everything that `run_alis` needs. Hidden values are
written as `BLIND`.

```{image} /_static/screenshots/export-dialog.png
:alt: The Export dialog: what to write, the snips' columns in their order, the component the velocities are measured from, and the folder.
```

## Blinding on this tab

The best-fit values of hidden parameters are masked everywhere on the tab, and in
what it exports. Their profiles, χ², errors and correlations are shown. Compare gives
a hidden value's change only as |Δ|/σ.

% Sources: WF §4.3 ("Running and inspecting a fit: the Fit tab");
% alis/dashboard/qt/fit.py, fitresults.py, fitcompare.py and fittools.py;
% alis/dashboard/preflight.py, results.py, runs.py, compare.py, restarts.py and
% export.py; alis/dashboard/actions.py (the Fit menu).
