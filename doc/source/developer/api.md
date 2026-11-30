# API

The modules a developer extends or calls, documented from their docstrings.

% Sources: alis/functions/base.py and user.py; alis/config.py; alis/main.py
% (build_funcarray); alis/load.py; alis/bundle.py; alis/dashboard/project.py and
% history.py; each drawn by sphinx.ext.autodoc in every build, through
% doc/source/_ext/alisdoc.py's hook on the docstrings.

Each section below is drawn from the code's docstrings in every build. How the
modules fit together is on [How ALIS is organised](organisation.md), and how to write
a model function on [Adding a model function](model-functions.md).

## Model functions

`alis.functions.base`: `Base`, which every model function subclasses, and `call`,
the registry of the functions.

```{eval-rst}
.. autoclass:: alis.functions.base.Base
   :members:

.. autofunction:: alis.functions.base.call
```

`alis.functions.user`: the functions of your own, which `call` adds to ALIS's.

```{eval-rst}
.. autofunction:: alis.functions.user.load_user_functions
```

## The registry

```{eval-rst}
.. autofunction:: alis.main.build_funcarray
```

## Settings

`alis.config`: every setting, by section, with its default and its description.

```{eval-rst}
.. autoclass:: alis.config.ArgFlag

.. autofunction:: alis.config.settings_help

.. autofunction:: alis.config.renamed_setting

.. autofunction:: alis.config.renamed_data_keyword
```

## Reading a fit

`alis.load`: the settings, the model file, the atomic table and the data.

```{eval-rst}
.. automodule:: alis.load
   :members:
```

## Project bundles

`alis.bundle`: a fit in one file.

```{eval-rst}
.. automodule:: alis.bundle
   :members:
```

## The GUI's project

`alis.dashboard.project` and `alis.dashboard.history`: a project, as the GUI holds
it, and its undo and redo ([The GUI's code](gui.md)).

```{eval-rst}
.. automodule:: alis.dashboard.project
   :members:

.. automodule:: alis.dashboard.history
   :members:
```
