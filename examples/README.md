# Example scripts

The [lessons](../notebooks/README.md#lessons) teach the concepts. You can load and score models without any script in this folder. The scripts are in two groups: scripts that show a tool, and scripts that test the tools on real models.

## Scripts that show a tool

The linear probe, LEACE and contrastive steering are shown in [Lesson 12](../notebooks/lessons/12_read_and_change_information.ipynb).

| Script | What it shows | What it needs |
| --- | --- | --- |
| `attribution_patching.py` | Find which parts of GPT-2 matter for one answer | CPU, GPT-2 already on the machine |
| `partner_integration.py` | Connect your own robot environment and tool | CPU, no download |
| [`partner_tool/`](partner_tool/README.md), with `experiment_toolbox/` | Build a tool in a package of your own (`partner_tool.py`, `run.py`), and record the reasoning of a subject (`reasoning.py`) | CPU, no download |

## Scripts that test the tools on real models

| Script | What it tests |
| --- | --- |
| `interpretability_qualification.py`, with `interpretability_models.json` (the models to put on the machine first); run it with `RESULTCACHING_DISABLE=1` and `--model`, `--snapshot` and `--out` | The linear probe, LEACE and contrastive steering on real pretrained models |
| `coggym_toolbox.py`, `native_environment_toolbox.py`, with `example_qualification.py` (their shared checks and report) | Recording and changing a model while it does a task |
| [`external_environment_checks/`](external_environment_checks/README.md) | Long runs, tool effects and independent workers, with a fixed stand-in model |

`libero/` tests that a robot model gives the same actions through Brain-Score as through its own software. You do not need it to add or score a model.
