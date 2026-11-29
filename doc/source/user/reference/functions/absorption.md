# Absorption

The functions that absorb light: their parameters, defaults, limits and keywords.

% Sources: alis/functions/voigt.py, phionxs.py, splineabs.py and tophat.py (their
% attributes, read by the alis-function directive; parin and call_CPU);
% alis/data/atomic.ecsv (q and K); examples/splineabs, tophat and lls.

Each multiplies the model under `absorption`. An ion is named as the atomic table
names it ([Atomic data](../atomic-data.md)).

## voigt

An ion's absorption lines, each a Voigt profile: every line of the ion in the atomic
table that falls in the data. The first four parameters are those of
[The Voigt profile](../../fitting/model-file.md#the-voigt-profile): log N, z, the
turbulent b, and the temperature T, which with the ion's mass gives the thermal b.
The last three are fixed unless freed:

- `damping` is added to each line's Γ, as log₁₀ of the value;
- `DELTAa/a` is a change of the fine-structure constant, Δα/α, which moves each line
  by its `q` (Atomic data's column);
- `DELTAmu/mu` is a change of the proton-to-electron mass ratio, Δμ/μ, which moves
  each line by its `K`.

`logN=False` makes the column density N / `ColDensScale` in place of log N;
`ion=28Si_II/16O_I` makes the line's one parameter an offset of log N from another
ion's lines of the same `specid` (The model file). `freq=True` is for data in
frequency.

```{alis-function} voigt
```

```alis
absorption
  voigt ion=16O_I 14.0 0.0 5.0da 8000TA specid=0
  voigt ion=12C_II 14.0 0.0 5.0da 8000TA DELTAa/a=0.0da2 specid=0
```

## phionxs

Absorption by photoionisation beyond an ion's ionisation edge, from the ion's
cross-section: log N (or N, with `logN=False`) and z.

```{alis-function} phionxs
```

```alis
absorption
  phionxs ion=1H_I 17.0cd 0.0rd specid=0
```

## splineabs

An ion's absorption whose optical depth follows a spline through knots, in place of
a Voigt profile: the total log N, z, a b, then the profile's height at each knot,
whose velocities are the keyword `locations` (km/s). A line takes one height per knot
after the first three parameters. `ion=28Si_II/16O_I` gives another ion the same
profile, offset in log N.

```{alis-function} splineabs
```

```alis
absorption
  splineabs ion=16O_I 16.0 0.0ZABS 5.0 0.0FIXL 0.1 0.5 1.0FIXC 0.5 0.1 0.0FIXR locations=[-10.0,-5.0,-2.0,0.0,2.0,5.0,10.0] specid=0
  splineabs ion=28Si_II/16O_I -3.0 specid=0
```

## tophat

A step: the flux is `offset`, plus `height` between `centroid` − `width`/2 and
`centroid` + `width`/2 (Å). Under `absorption` it multiplies the model, so that
`offset` 1 and a negative `height` cut a flat trough.

```{alis-function} tophat
```

```alis
absorption
  tophat 1.0 -0.5 1303.0CENT 3.0WID specid=0
```
