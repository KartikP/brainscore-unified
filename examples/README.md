# Example scripts

New to Brain-Score? Start with the [lessons](../notebooks/README.md#lessons). You can load and score models without any script in this folder.

## Learn a tool

| Script | What it shows | What it needs |
| --- | --- | --- |
| `linear_probe.py` | Train a linear probe on a small model, save it and use it in an experiment | CPU, no download |
| `leace.py` | Remove one kind of information from a model's activity with LEACE | CPU, no download |
| `contrastive_steering.py` | Push a model's activity in one direction, at two opposite strengths | CPU, no download |
| `attribution_patching.py` | Find which parts of GPT-2 matter for one answer | CPU, GPT-2 already on the machine |
| `partner_integration.py` | Connect your own robot environment and tool | CPU, no download |
| [`partner_tool/`](partner_tool/README.md), with `experiment_toolbox/` | Build a tool in a package of your own (`partner_tool.py`, `run.py`), and record the reasoning of a subject (`reasoning.py`) | CPU, no download |

## Test the tools on real models

| Script | What it tests |
| --- | --- |
| `interpretability_qualification.py`, with `interpretability_models.json` (the models to put on the machine first) | The linear probe, LEACE and contrastive steering on real pretrained models |
| `coggym_toolbox.py`, `native_environment_toolbox.py`, with `example_qualification.py` (their shared checks and report) | Recording and changing a model while it does a task |
| [`external_environment_checks/`](external_environment_checks/README.md) | Long runs, tool effects and independent workers, with a fixed stand-in model |

## Compare with the original software

| Folder | What it compares |
| --- | --- |
| [`libero/`](libero/README.md) | The actions of a robot model, through Brain-Score and through its own software |
| [`mirage_umi/`](mirage_umi/README.md) | The predictions of the MIRAGE model, through Brain-Score and through its own software |
