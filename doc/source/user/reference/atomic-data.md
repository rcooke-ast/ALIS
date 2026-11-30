# Atomic data

The atomic data ALIS uses for each transition, how ions are named, and how to use a
table of your own.

% Sources: alis/data/atomic.ecsv (its header and rows) and atomic_README;
% alis/load.py (atomic_table_path, read_atomic_table, check_atomic_table,
% load_atomic); alis/data/convert_xmlFormat_to_ecsvFormat.py; alis/bundle.py (the
% packed table); alis/functions/voigt.py (q and K); alis/dashboard/components.py
% (how the GUI names D I); runs of examples/metal_line_abs; WF §10, corrected.

## The table

ALIS reads its atomic data from `alis/data/atomic.ecsv`, a plain-text table in the
ECSV format, with one row for each transition. Its columns:

| Column | What it holds |
|---|---|
| `MassNumber` | The isotope's mass number. |
| `AtomicMass` | The isotope's mass, in atomic mass units, from which a line's thermal b follows. |
| `SolarAbundance` | The solar number abundance. Not yet filled: 0 or blank in every row. |
| `Element` | The element, or the molecule or pseudo-ion. |
| `Ion` | The ion stage: `I`, `II`, and so on, with `*` for each excited fine-structure level (`I*`, `I**`). |
| `RestWave` | The rest wavelength in vacuum, in Å. |
| `fval` | The oscillator strength. |
| `Gamma` | The damping constant, in s⁻¹. |
| `q` | The q-value, for a change of the fine-structure constant. |
| `K` | The K-value, for a change of the proton-to-electron mass ratio. |

## How ions are named

A model file names an ion by its mass number, its element and its stage, as `ion=`
of a `voigt` line ([The model file](../fitting/model-file.md)):

| Ion | In a model file | In the GUI |
|---|---|---|
| O I | `16O_I` | O I |
| Si II | `28Si_II` | Si II |
| D I | `2H_I` | D I |
| ³He I | `3He_I` | He I |
| C I, its first excited level | `12C_I*` | C I* |

Every line of the ion in the table is computed, wherever it falls in the data.

## The pseudo-ions

Three names in the table are not ions:

- `1H_IB` has every Lyman line of H I, with H I's data. Give it to lines of the
  Lyα forest, so that they are kept apart from the H I of the absorbers fitted.
- `1Ly_a` has Lyα alone, with H I's data.
- `1TL_a`, `1TL_b` and `1TL_c` are three lines at 10834.60, 10835.08 and 10836.95 Å,
  with Lyα's f and Γ, for telluric lines.

## A table of your own

`run atomic` names the table that a model uses: a path from the folder that
`run_alis` runs in, or the name of a table in `alis/data/`.

```alis
run atomic my_atomic.ecsv
```

If ALIS finds neither, it warns, and uses `atomic.ecsv`. A project keeps its own copy
of the table it was made with, and every run of it uses that copy, so that its result
does not depend on the computer.

ALIS still reads a table in the old VOTable form (`.xml`), with a warning:

```alis-message
[WARNING] :: Atomic data in the VOTable (.xml) format is deprecated -
             …
             Convert it with alis/data/convert_xmlFormat_to_ecsvFormat.py,
             or ask Ryan Cooke, through an issue on GitHub, to add the
             transitions to the shipped atomic.ecsv
```

To convert one, run the script that the warning names, which comes with ALIS:

```console
python -m alis.data.convert_xmlFormat_to_ecsvFormat mine.xml mine.ecsv
```

The converter checks the new table against the old one, value by value, and lists
any transition that appears under more than one mass number, so that you can check
that they are isotopes and not the same line twice.

## Adding transitions

To add transitions to the table that ALIS ships, so that every user has them, open
an [issue on GitHub](https://github.com/rcooke-ast/ALIS/issues) with their data and
its source.
