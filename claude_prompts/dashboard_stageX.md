# Prompt file for ALIS software dashboard creation -- STAGE X

> General description of the tasks to be performed during this stage.

> **The documentation's rules** (written at Documentation Stage 5, from RJC's response
> to DQ.10 in `documentation_stage0.md`). The site at
> `https://alis-fitting.readthedocs.io` (`doc/source/`) describes ALIS, and every
> stage keeps it in step:
> - **The task just before the review** updates the site's pages that the stage's
>   changes touch, and its screenshots where a tab changed
>   (`doc/source/screenshots.py`). The site builds with no warning after every task
>   (`build-docs`), and `tests/test_docs.py` passes.
> - **Every text a user sees** (the window, ALIS's messages, the files ALIS and the GUI
>   write, the site, the CHANGELOG and the README) says "GUI", never "dashboard", and
>   "Ryan Cooke", never "RJC" (`documentation_stage1.md`, DQ1.2 and DQ1.3). The code
>   and its stored values keep "dashboard"; `tests/test_gui_by_name.py` and
>   `tests/test_docs.py` check the rest.
> - **The reference pages' tables come from the code** (`doc/source/_ext/alisdoc.py`:
>   each function's parameters, each section's settings, the command line's options,
>   the old names, and the examples), so a new function, setting, option or example
>   needs only its prose, and `tests/test_docs.py` fails until it has it.
> - **A message a user meets often**, new or reworded, keeps its entry on
>   Troubleshooting; a quoted message that changes fails `tests/test_docs.py`.
> - **The CHANGELOG's [Unreleased]** is written for users, as Documentation Stage 5's
>   DQ5.3 decided: what is new, changed, fixed or removed, with the GUI by name, and no
>   stage or query numbers. `tests/test_docs.py` checks it.

## Tasks

> A list of distinct subtasks to be performed during this stage. Each task should be completed in order, and the results logged in a log.
> The logs should be kept in `ALIS/claude_prompts/logs/dashboard_stageX_log.md` and should include the date, a description of the tasks performed.

## Skills to use for this stage

> Include a list of pre-defined skills that will be used for this stage of the development 

## Context

> Refer to any relevant context files that will be used for this stage of the development.

## Queries

> This section will be used by Claude and RJC and ask questions and clarify any ambiguities in the tasks to be performed.  RJC will answer these questions and provide clarifications.

## Prompts

> RJC will be responsible for writing this section.

