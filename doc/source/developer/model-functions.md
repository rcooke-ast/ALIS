# Adding a model function

How to write a model function of your own, register it and test it.

% Sources: alis/functions/base.py (Base, its CPU/GPU contract, set_vars' sampling,
% and call, the registry); alis/functions/gaussian.py and voigt.py; alis/functions/
% user.py; alis/main.py (build_funcarray); tests/test_function_interface.py; the
% new-alfunc skill, which this page agrees with.

A model function is a class that subclasses `Base` (`alis/functions/base.py`), in a
module of its own in `alis/functions/`. The registry, `base.call`, gives each
function's name its class, and `main.build_funcarray` makes one instance of each
for a fit. The model file then uses the function by its name.

## 1. Write the module

Copy `alis/functions/gaussian.py`, the smallest function, to
`alis/functions/<name>.py`. `voigt.py` is the full one, with keywords, atomic data
and a GPU path.

**The attributes**, set in `__init__`, describe the function. The tables of
[Model functions](../user/reference/functions/index.md) are read from them, so a
function documents its own parameters.

| Attribute | What it is |
|---|---|
| `_idstr` | The function's name: the name of its module, and its key in the registry. |
| `_pnumr` | The number of parameters (the least, for a function that takes more, such as `lsfspline`). |
| `_parid` | Each parameter's name, in the order a line gives them. |
| `_defpar` | Each parameter's default, for a line that leaves it out. |
| `_fixpar` | Whether each is fixed by default: `True`, or `None` for free. |
| `_limited`, `_limits` | Whether each has a lower and an upper limit, and their values, as pairs. |
| `_svfmt` | The format each is written in. |
| `_keywd`, `_keych`, `_keyfm` | The keywords, with their defaults; whether each must be given; and its format. The three describe the same keywords. |
| `_prekw` | The keywords written before the parameters, as `ion=`. |

After them, `__init__` builds the map of what a line gives, exactly as `Base` does,
then ends with `if getinst: return`:

```python
tempinput = self._parid + list(self._keych.keys())
self._keywd['input'] = dict(zip(tempinput, [0] * np.size(tempinput)))
```

**The methods.** A new function writes the first three; it inherits the others.

| Method | What it does |
|---|---|
| `call_CPU(x, p, ae, mkey, ncpus)` | The profile, on the sub-pixel wavelengths `x`. `p` holds a row of parameters for each line of the function, and `mkey` each line's keywords. With `ae='em'` the rows are added, and otherwise (`'ab'`) multiplied. It returns an array the length of `x`. |
| `parin(i, par, parb)` | A parameter as the line gives it, made the value `call_CPU` uses: a redshift made a wavelength, for example. |
| `set_vars(p, level, mp, ival, …, sampling=None)` | One line's parameters, with its ties and links applied. Given `sampling` (the snip's bin type, and `run nsubsigma` times its pixels' width), it also returns the sub-pixels per pixel that the line's narrowest profile needs. |
| `load` | Reads a line of the model file. |
| `parout` | Writes a line back, in the `.mod.out`. |
| `set_pinfo` | Gives the minimiser each parameter's limits, and whether it is fixed or tied. |
| `tick_info` | Where the plots mark the line: `Base` marks nowhere. |
| `call_GPU`, `gpu_warmup_args` | The profile on a GPU, which is optional ([GPU kernels](gpu.md)). |

A function of the resolution is written on a data line (`resolution=`), and its
`call_CPU(x, y, p, …)` convolves the model `y`, on the wavelengths `x`; `vfwhm.py`
is the smallest. A shift (`shift=`) returns the wavelengths moved, before the model
is made (`shift.py`).

## 2. Register it

In `alis/functions/base.py`:

- import the module, beside the others, just before `call`;
- add the function to `call`'s dictionary `fd`, as `'name': module.Class`;
- if it reads the atomic table, add its name to `sendatomic`. Otherwise its
  `self._atomic` is `None`, and a fit stops inside `set_vars`.

**A function of your own**, kept apart from ALIS's own, is registered in
`alis/functions/user.py` instead: import its module (`from alis.functions import
myfunction`), and `load_user_functions` returns it in `usrdict`, with its name in
`sendatomic` if it reads the atomic table. A name that ALIS already has is refused.

## 3. Test it

- **The interface:** `pytest tests/test_function_interface.py -q`. It checks every
  registered function, in seconds: that its name is its `_idstr`, that the
  attributes of the parameters run in parallel, that the three keyword dictionaries
  agree, that every module of `alis/functions/` is registered, and that a function
  that reads the atomic table is given it.
- **Its own tests,** in `tests/test_<name>.py`, marked `unit`: the shape of
  `call_CPU`'s result for one row and for several; `'em'` adding the rows and
  `'ab'` multiplying them; a value worked out by hand, and the behaviour at a limit;
  each keyword that changes the result; and a line that `load` reads and `parout`
  writes back the same.
- **The batches:** `pytest -m unit`, then the regression harness's `fast` batch
  ([Tests](tests.md)).
- **Its page:** `tests/test_docs.py` fails until the function has its
  `alis-function` table and an example on a page of Model functions
  ([Writing the documentation](documentation.md)).
