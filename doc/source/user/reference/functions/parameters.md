# Parameters

The functions that hold a parameter rather than a spectrum: `variable` and `random`.

% Sources: alis/functions/variable.py and random.py (their attributes, read by the
% alis-function directive; parin); alis/load.py (load_links); examples/random,
% summed_coldens and CNabs.

Each holds one parameter, which makes no spectrum of its own: a link uses it
([Variables and links](../../fitting/model-file.md#variables-and-links)).

## variable

A parameter that links use, so that ALIS fits it and gives its error: a ratio of two
columns, or a total column density. `step` is the fit's step for it (0: ALIS's own).

```{alis-function} variable
```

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

## random

A parameter whose start is drawn afresh on each run: `command` names a function of
`numpy.random` and its arguments, as `uniform(-2.0,0.0)`. With `start=False`, the
written value is the start. A link gives it to the model
([Synthetic data and simulations](../../fitting/simulations.md)).

```{alis-function} random
```

```alis
model read
  emission
    constant 1.0
  absorption
    voigt ion=16O_I 14.0 0.0 1.0da 8000TA specid=0
    voigt ion=28Si_II/16O_I -1.0rat specid=0
    random -1.0ratrand command=uniform(-2.0,0.0)
model end
link read
  rat(ratrand) = ratrand
link end
```
