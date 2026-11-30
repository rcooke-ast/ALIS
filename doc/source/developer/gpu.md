# GPU kernels

How ALIS evaluates a model on a GPU, and how to write and test a kernel.

% Sources: alis/gpu.py (the probe, resolve_backend); alis/gpu_dispatch.py (the
% dispatcher, its threshold, warm_up); alis/minimise.py (the GPU pool, the probe of
% run backend auto); alis/functions/base.py (the CPU/GPU contract); alis/functions/
% voigt.py and voigt_gpu.py; tests/test_gpu_interface.py, test_gpu_dispatch.py,
% test_voigt_gpu.py and test_gpu_regression.py; tests/conftest.py (--run-gpu); the
% port-to-gpu and gpu-benchmark skills.

A GPU computes the profiles of a model function on NVIDIA hardware, through
`numba.cuda`, in float64. Only `voigt` has a kernel today. How a user asks for GPUs
is on [Running from the command line](../user/fitting/running.md#cpus-and-gpus).

## How a fit uses a GPU

- **The backend** (`gpu.resolve_backend`), chosen once per fit: the derivatives of
  the fit are computed by a pool of workers on the CPUs, or by one worker per GPU,
  never both. `run backend cpu` probes nothing. `run backend auto`, with `run
  ngpus` above 0, times one step of the fit on each and keeps the faster. A GPU
  that cannot be used gives a warning, and the fit goes on on the CPUs.
- **The dispatcher** (`gpu_dispatch.py`), one in each process, sends every line of
  one function in one snip to the GPU in a single launch, on the snip's sub-pixel
  wavelengths, which stay on the GPU while the snip's shift does not change. A
  group smaller than `run gputhresh` (10000 sub-pixels × lines) stays on the CPU,
  where it is faster. So does a function with no kernel.
- **No numba at start-up.** `gpu.py` and `gpu_dispatch.py` import numba only once a
  GPU is asked for, so that ALIS without the `gpu` extra never imports it.

## Writing a kernel

The contract is in `Base`'s docstring, and `voigt.py` follows it:

1. **The kernel goes in a module of its own**, `alis/functions/<name>_gpu.py`, as
   `voigt_gpu.py` does: `@cuda.jit` compiles when its module is imported, so a
   kernel beside `call_CPU` would import numba in every fit.
2. **`call_GPU(x, p, ae, mkey, ncpus)`** imports that module, then launches the
   kernel. It has `call_CPU`'s arguments, but `x` and `p` are already on the GPU,
   and it returns an array on the GPU: the dispatcher moves the data, not
   `call_GPU`. A batch of lines is added or multiplied inside the kernel, in the
   order `call_CPU`'s rows are.
3. **`_gpu_supported = True`**, as an attribute of the class. Overriding
   `call_GPU` alone does not opt in. `call_CPU` and `call_GPU` must be defined in
   the same class: `lineemission`, which subclasses `voigt` with a `call_CPU` of
   its own, sets it back to `False`.
4. **`gpu_warmup_args()`** returns a small `(x, p, kwargs)` for one launch, so that
   `run backend auto` compiles the kernel before it times anything.
5. **float64 throughout**, and the same result as `call_CPU` to 10⁻¹² absolute:
   the derivatives, and so the covariance matrix, are differences of these values.
   Small read-only tables go in constant memory (`cuda.const.array_like`), as the
   Faddeeva function's coefficients do in `voigt_gpu.py`.

`call_CPU` is not changed by a port: it stays the reference.

## Testing a kernel

- **Without a GPU,** `tests/test_gpu_interface.py` and
  `tests/test_function_interface.py` check the opt-in, the warm-up and the import
  boundary, and `tests/test_gpu_dispatch.py` the backend's choice and the
  dispatcher's threshold. They are in the `unit` batch.
- **With a GPU,** the tests marked `gpu` compare `call_GPU` with `call_CPU` to
  10⁻¹² (`tests/test_voigt_gpu.py`, `test_gpu_dispatch.py`), and
  `tests/test_gpu_regression.py` fits every example on one GPU and on four, with
  `run gputhresh 0` so that every group goes to the GPU, against the references
  made on the CPU. They are skipped where no GPU can be used;
  `pytest --run-gpu -m gpu` makes a missing GPU a failure.
- **Its speed:** the `gpu-benchmark` skill times `call_CPU` against `call_GPU`,
  and a fit on each backend. The `port-to-gpu` skill walks through a port.
- **In a fit:** `alfit` prints, at the end, how many kernels the dispatcher
  launched. A small model launches none, because of `run gputhresh`.
