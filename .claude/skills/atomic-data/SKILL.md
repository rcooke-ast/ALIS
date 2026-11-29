---
name: atomic-data
description: Add, validate, or convert atomic data entries for the ALIS atomic database, checking for duplicates and verifying physical units.
---

Work with ALIS's atomic table, `alis/data/atomic.ecsv`: add a transition, validate the
table, or bring a table of the old `.xml` form forward. The documentation's page is
`doc/source/user/reference/atomic-data.md` (Atomic data), which says what a user
needs; this skill says how to change the table.

## The table (`alis/data/atomic.ecsv`)

An ECSV file: plain text, a self-describing header (`# %ECSV 1.0`, the columns with
their types, units and descriptions), then one row per transition, separated by
spaces. 830 rows at the time of writing (`alis/data/atomic_README` gives its history).
There is no row count to keep in step. Its ten columns:

| Column | Type | Unit | What it holds |
|---|---|---|---|
| `MassNumber` | int32 | | The isotope's mass number |
| `AtomicMass` | float64 | amu | The isotope's mass, from which a line's thermal b follows |
| `SolarAbundance` | float64 | % | The solar number abundance. Not yet filled: 0.0 or `nan` in every row (`claude_prompts/deferred_work.md` §7.3) |
| `Element` | string | | The element, or a molecule (`CN`) or pseudo-ion (`Ly`, `TL`) |
| `Ion` | string | | The ion stage (`I`, `II`, …), `*` for each excited fine-structure level (`I*`, `I**`); a pseudo-ion's letter (`IB`, `a`) |
| `RestWave` | float64 | Å | The rest wavelength in vacuum |
| `fval` | float64 | | The oscillator strength |
| `Gamma` | float64 | s⁻¹ | The damping constant |
| `q` | float64 | cm⁻¹ | The q-value, for a change of the fine-structure constant (`voigt`'s `DELTAa/a`); `nan` if unknown |
| `K` | float64 | | The K-value, for a change of the proton-to-electron mass ratio (`DELTAmu/mu`); `nan` if unknown |

**How ions are named.** ALIS names each row's ion `<MassNumber><Element>_<Ion>`
(`load.load_atomic`): `16O_I`, `28Si_II`, `2H_I` (which the GUI shows as D I), `12C_I*`.
A model file's `ion=` uses that name, and every row of the ion is one of its lines.
The pseudo-ions are `1H_IB` (H I's Lyman lines, for the Lyα forest), `1Ly_a` (Lyα
alone) and `1TL_a`, `1TL_b`, `1TL_c` (three lines near 10835 Å, for telluric lines).

`load.check_atomic_table` refuses a table that lacks one of `load.ATOMIC_COLUMNS`
(all but `SolarAbundance`).

## Steps

**To add a transition:**
1. Ask the user for its ion (element, stage, mass number), rest wavelength in vacuum
   (Å), f-value, Γ (s⁻¹) and the isotope's mass (amu), with their source (the NIST
   Atomic Spectra Database, or a paper), and q and K if known.
2. Check that it is not there already: the same `Element`, `Ion` and `MassNumber`
   with a `RestWave` within 0.01 Å. A line listed under another mass number is either
   an isotope (genuine: 6/7Li, 12/13C, 54/56/57/58Fe) or the same line entered twice;
   ask which (`load.duplicate_transitions` lists them).
3. Check that its values are physical: 100 Å < `RestWave` < 30000 Å; 0 < `fval` ≤ 2;
   `Gamma` > 0 (typically 10⁶–10¹⁰ s⁻¹); `AtomicMass` close to `MassNumber`, and the
   same in every row of the isotope.
4. Add the row beside the ion's other rows, in order of wavelength, keeping the
   columns aligned. Record the source in the commit message (the ECSV has no column
   for it).
5. Read the table back as ALIS does, and check the new line:
   ```bash
   python -c "from types import SimpleNamespace; from alis import load; from alis.config import ArgFlag
   s = SimpleNamespace(_argflag=ArgFlag()); a = load.load_atomic(s)
   import numpy as np; print(np.sum(a['Ion'] == '16O_I'))"
   ```
6. Run the tests that read the table: `pytest tests/test_atomic_mass.py
   tests/test_load_units.py -q`, then the `unit` batch. A changed wavelength or f-value
   moves fits: the regression harness's cases that use the ion must be checked, and
   their references regenerated only with RJC's agreement.

**To validate the table:**
1. Read it with `astropy.table.Table.read(path, format="ascii.ecsv")`, and check
   `load.check_atomic_table` passes.
2. Check each row's values as in step 3 above, and list `load.duplicate_transitions`.
3. Report each problem with its ion and wavelength. Change nothing without the user's
   instruction.

**To bring a table of the `.xml` form forward:** ALIS still reads one (`run atomic
mine.xml`), with a deprecation warning. Convert it with the converter, which checks
its output cell by cell against the source and lists the transitions under more than
one mass number:

```bash
python alis/data/convert_xmlFormat_to_ecsvFormat.py mine.xml mine.ecsv
```

## Notes

- New transitions that every user should have go into the shipped `atomic.ecsv`, as
  the Atomic data page asks users to request through an issue on GitHub.
- A project (`.model`) keeps its own copy of the table, so a change to the shipped one
  does not move a project's results.
- `alis/data/atomic.xml` is kept for reference only. Do not edit it, nor the other
  `.xml` tables in `alis/data/`, without explicit instruction.
- When `SolarAbundance` is filled (`deferred_work.md` §7.3), the documentation and the
  GUI's Help menu gain a table of each element, its dominant isotope and its isotopes
  (RJC, Documentation Stage 4).
