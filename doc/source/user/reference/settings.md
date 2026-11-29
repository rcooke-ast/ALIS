# Settings

Every setting of a model file, by section: its type, its default and what it does.

% Sources: alis/config.py (ArgFlag and settings_help, read by the alis-settings
% directive); alis/load.py (CLI_SETTING_MAP, the option of each); alis/dashboard/settings.py
% (who sets each in the GUI); run_alis --list-settings.

A setting is a line of a model file, `section key value`, outside its blocks
([The model file](../fitting/model-file.md#settings)). `run_alis --list-settings`
prints each with its default, and `--set 'section key value'` gives one on the
command line, where it beats the model's
([Running from the command line](../fitting/running.md#changing-a-setting)).

In each table, **Option** is the short option of `run_alis` that sets it too
([Command line](command-line.md)), and **In the GUI** says who sets it when the GUI
runs a fit: the model's own lines, this computer's preferences, the GUI itself for
its runs, or the command line alone, for what a project cannot run.

## run

How ALIS runs: the CPUs and GPUs, the data's folder and format, the atomic table, the
sub-pixels and blinding.

```{alis-settings} run
```

- `ncpus`, `ngpus`, `backend`, `gputhresh` and `shmem`: [CPUs and GPUs](../fitting/running.md#cpus-and-gpus)
  and [Memory](../fitting/running.md#memory).
- `nsubsigma`, `nsubpixel_min`, `nsubpixel_max` and `nsubpixel_renew`:
  [The sub-pixels](../fitting/running.md#the-sub-pixels).
- `atomic`: [Atomic data](atomic-data.md#a-table-of-your-own).
- `convergence`, `convcriteria` and `convnostop`:
  [The convergence check](../fitting/simulations.md#the-convergence-check).

## chisq

When the fit stops. It stops when an iteration lowers χ² by less than `atol`, or at
`maxiter` iterations; `ftol`, `gtol` and `xtol` are the minimiser's own tests.

```{alis-settings} chisq
```

## plot

The windows of plots at the end of a run ([Plots](../fitting/running.md#plots)).

```{alis-settings} plot
```

## plotscript

The script that draws the fit again with matplotlib
([Plots](../fitting/running.md#plots)).

```{alis-settings} plotscript
```

## out

What ALIS writes and prints ([The outputs](../fitting/running.md#the-outputs)).

```{alis-settings} out
```

## sim

Simulations of the fit
([Synthetic data and simulations](../fitting/simulations.md)).

```{alis-settings} sim
```

## generate

Synthetic data, made from the model in place of a fit
([Synthetic data](../fitting/simulations.md#synthetic-data)).

```{alis-settings} generate
```

A setting that ALIS no longer has is refused, with its new name or why it was removed
([Upgrading from ALIS v1](upgrading.md)).
