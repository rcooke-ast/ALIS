# Command line

Every option of the `run_alis` and `alis` commands.

% Sources: alis/scripts/run_alis.py and dashboard.py (their parsers, through
% make_parser, read by the alis-cli directive); alis/load.py (CLI_SETTING_MAP).

## run_alis

Runs a model file or a project ([Running from the command line](../fitting/running.md)).

```console
run_alis [options] model.mod
```

```{alis-cli} run_alis
```

An option that sets a setting beats the model's line, as `--set` does; each setting's
option is in its table on [Settings](settings.md). The best-fit model records the
settings an option changed. `-r` and `-s` set `sim random` and `sim startid`, which a
project cannot run.

## alis

Opens the GUI ([The GUI at a glance](../gui/overview.md)).

```console
alis [project.model | fit.mod]
```

```{alis-cli} alis
```
