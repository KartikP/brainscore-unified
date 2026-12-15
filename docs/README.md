# Brain-Score UMI manual

The Unified Model Interface (UMI) is how Brain-Score runs experiments on models. Read the first three pages in order; use the rest when you need them.

## Start here

1. [What UMI is](01_what_is_umi.md): a common interface where experiments meet models.
2. [Core concepts](02_core_concepts.md): the words that every other page uses, what each one is responsible for and how they connect.
3. [Class map](03_class_map.md): which class to use, which method to call, and how the abstract ideas turn into concrete code.

Then work through the [lessons](../notebooks/README.md#lessons), one concept per notebook.

## Guides

Each guide answers one "how do I" question. They are grouped by task.

**Install and score**

- [Install](guides/install.md): install the four packages and check the install.
- [Score a model](guides/score_a_model.md): score a model on a benchmark.
- [Laptop](guides/laptop.md): the pairs that run on 16 GB with no GPU, with measured time and memory.
- [Existing models](guides/existing_models.md): use a model already in Brain-Score.

**Add a model**

- [Wrap your model](guides/wrap_your_model.md): add your own model, from one command to a score.
- [Behavior](guides/behavior.md): get choices or answers from a model.
- [Closed loop](guides/closed_loop.md): run a game, simulator or robot task.

**Add a benchmark**

- [Write a benchmark](guides/write_a_benchmark.md): add your own benchmark, from one command to a score.
- [External libraries](guides/external_libraries.md): run the experiments of your library on every model that fits.

**Add data**

- [Data](guides/data.md): load or add a dataset.

**Add a metric**: [the metric template](../templates/new_metric/README.md). Every kind of plugin is in one table in [EXTENDING](../EXTENDING.md#extension-points).

**Add a tool, a channel or a capability**

- [Extend UMI](guides/extend.md): add your own channel, tool or capability.
- [A new kind of output](guides/new_output.md): get a new kind of output from a subject (an action, a measurement).
- [Your own package](guides/your_own_package.md): extend Brain-Score from a package of your own.

**Run experiments on a model**

- [Experiments](guides/experiments.md): compare conditions, record activity, replay a run.
- [Perturb and select units](guides/perturb_and_select_units.md): silence or change units, or choose units by function.

## Reference

- [Glossary](04_glossary.md): the terms that Core concepts does not define, one line each.
- [Feature status](reference/features.md): what is core, what is advanced, and what is still experimental.
- [Activation caching](reference/caching.md): what the activation cache key holds, its limits, and how to turn it off.
- [Large model downloads](reference/model_downloads.md): the download check of the large checkpoints and how to allow the download.
- [Interpretability tools](reference/interpretability_tools.md): linear probe, LEACE, contrastive steering, and attribution and activation patching.
- [Experiments](../notebooks/README.md#experiments): worked studies that use the concepts.
