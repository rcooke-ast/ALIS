# ALIS Workflow Guide

ALIS's documentation is its site, <https://alis-fitting.readthedocs.io/>, whose
sources are in `doc/source/`. This guide, which described how to fit with ALIS while
the site was written, now points to it: each of its sections is on the page that the
table gives. The guide as it was is in the repository's history:

```bash
git show 32e389f:doc/ALIS_workflow.md
```

| Section of the guide | Where it is now |
|---|---|
| Overview | [Introduction](source/user/start/introduction.md) |
| §0 Snips, §0.1 What a snip contains | [The model file](source/user/fitting/model-file.md) (A snip); [Earlier fits and several spectra](source/user/gui/earlier-fits.md) (how snips are named); [Regions](source/user/gui/regions.md) |
| §0.2 From snips to a model file | [The model file](source/user/fitting/model-file.md) (A snip). Its examples were fits that the documentation does not ship. |
| §1 Data preparation | [The model file](source/user/fitting/model-file.md) (Its columns) |
| §2 The model file | [The model file](source/user/fitting/model-file.md) (The blocks) |
| §2.1 Global settings | [The model file](source/user/fitting/model-file.md) (Settings); [Settings](source/user/reference/settings.md) |
| §2.1 Fitting on GPUs, Memory during a fit | [Running from the command line](source/user/fitting/running.md) (CPUs and GPUs; Memory). Its timings were of a fit that the documentation does not ship. |
| §2.2 Data block | [The model file](source/user/fitting/model-file.md) (Data lines) |
| §2.3 Fixing, tying and limiting | [The model file](source/user/fitting/model-file.md) (Parameters) |
| §2.4–§2.6 Emission, absorption, zero level | [The model file](source/user/fitting/model-file.md) (Emission, absorption and the zero level); [Model functions](source/user/reference/functions/index.md) |
| §2.7 Variable models, §2.8 Link block | [The model file](source/user/fitting/model-file.md) (Variables and links) |
| §3 Generating synthetic data | [Synthetic data and simulations](source/user/fitting/simulations.md) (Synthetic data) |
| §4 Running ALIS | [Running from the command line](source/user/fitting/running.md) (A run). Its list of ALIS's steps goes to the Developer guide's [How ALIS is organised](source/developer/organisation.md). |
| §4.1 Worked example, §4.1.1 The plot layout | [Your first fit](source/user/start/first-fit.md); [Running from the command line](source/user/fitting/running.md) (Plots) |
| §4.1.2 Importance of starting values | [Troubleshooting](source/user/fitting/troubleshooting.md) (The fit found a local minimum), with the lesson but not the history of the example |
| §4.2 Project bundles | [Running from the command line](source/user/fitting/running.md) (Projects) |
| §4.3 The GUI | [The GUI at a glance](source/user/gui/overview.md) and the GUI's other pages |
| §4.4 Pixels fitted twice | [Troubleshooting](source/user/fitting/troubleshooting.md) (Pixels are fitted twice) |
| §5 Output files, §5.1 Fit data file format | [Running from the command line](source/user/fitting/running.md) (The outputs) |
| §6 Monte Carlo convergence testing | [Synthetic data and simulations](source/user/fitting/simulations.md) (Is the fit the best one?) |
| §7 Current ALIS code structure | Not kept: it described the code of ALIS v1. [How ALIS is organised](source/developer/organisation.md) is written from the code. |
| §9 Voigt profile parameters | [The model file](source/user/fitting/model-file.md) (The Voigt profile); [Model functions](source/user/reference/functions/index.md) |
| §10 Atomic data file | [Atomic data](source/user/reference/atomic-data.md) |
