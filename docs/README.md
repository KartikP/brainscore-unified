# Brain-Score UMI manual

The Unified Model Interface (UMI) is how Brain-Score runs experiments on models. Read the first three pages in order; use the rest when you need them.

## Start here

1. [What UMI is](01_what_is_umi.md): a common interface where experiments meet models.
2. [Core concepts](02_core_concepts.md): the eight terms everything else is built from, each with a few lines of code.
3. [Class map](03_class_map.md): which class to use, which method to call, and how the abstract ideas turn into concrete code.

Then work through the [lessons](../notebooks/README.md#lessons), one concept per notebook.

## Guides

Each guide answers one "how do I" question.

| I want to... | Guide |
| --- | --- |
| Install UMI | [Install](guides/install.md) |
| Score a model on a benchmark | [Score a model](guides/score_a_model.md) |
| Connect my own network | [Wrap your model](guides/wrap_your_model.md) |
| Use a model already in Brain-Score | [Existing models](guides/existing_models.md) |
| Load or add a dataset | [Data](guides/data.md) |
| Write a benchmark | [Write a benchmark](guides/write_a_benchmark.md) |
| Run the experiments of my library on every model that fits | [External libraries](guides/external_libraries.md) |
| Get choices or answers from a model | [Behavior](guides/behavior.md) |
| Silence or change units, or choose units by function | [Perturb and select units](guides/perturb_and_select_units.md) |
| Run a game, simulator or robot task | [Closed loop](guides/closed_loop.md) |
| See how a task with keys and a pointer in one session could look (not built) | [Keys and pointer in one session](guides/keys_and_pointer.md) |
| Compare conditions, record activity, replay a run | [Experiments](guides/experiments.md) |
| Get a new kind of output from a subject (an action, a measurement) | [A new kind of output](guides/new_output.md) |
| Add my own channel, tool or capability | [Extend UMI](guides/extend.md) |
| Extend Brain-Score from a package of my own | [Your own package](guides/your_own_package.md) |

## Reference

- [Glossary](04_glossary.md): every term, one line each.
- [Feature status](reference/features.md): what is core, what is advanced, and what is still experimental; old names and their replacements.
- [Activation caching](reference/caching.md): what the activation cache key holds, its limits, and how to turn it off.
- [Large model downloads](reference/model_downloads.md): the download check of the large checkpoints and how to allow the download.
- [Ways to answer](reference/ways_to_answer.md): registered models, channels, regions, and behavioral answer routes, as of 2026-11-17 (not regenerated).
- [Numerical policy](reference/numerical_policy.md): precision policy and parity tolerances for GPT-2/Pereira regression checks.
- [Linear probe](reference/linear_probe.md), [LEACE](reference/leace.md), [contrastive steering](reference/contrastive_steering.md), and [attribution patching](reference/attribution_patching.md): interpretability and patching tools.
- [Experiments](../notebooks/README.md#experiments): worked studies that use the concepts.
