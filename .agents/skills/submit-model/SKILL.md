---
name: submit-model
description: Add a model to Brain-Score as a plugin and prepare its pull request. Use when a user asks to submit, add or wrap a model (a network, a checkpoint, an API model) so that benchmarks can score it.
---

# Submit a model

The guide is [Wrap your model](../../../docs/guides/wrap_your_model.md). Read it for each step; this page adds
what to ask, what to check and what to send.

## Before you start

Ask the user for these. Stop and ask again if one is missing; never guess one.

- The identifier (letters, digits and `. _ - + :`, a letter first).
- The network, and where its weights come from: a URL or a hub name, the version, and the licence.
- The inputs it takes (images, text, sound, video) and the outputs: regions, behavior or both.
- The layer for each region (`region_layer_map`), and the source of that choice (a paper, a layer selection).

Stop when the weights need an account, a token or a licence that the user did not accept themselves.

## Steps

1. Run `python -m brainscore.new model <identifier>`. It makes `brainscore/models/<name>/` and prints the
   `TODO` places ([The plain path](../../../docs/guides/wrap_your_model.md#the-plain-path)).
2. Fill in `model.py`: the network with its weights, the wrapper, `region_layer_map`. Keep the import of torch
   and of the wrapper inside `get_model`.
3. Weights that the plugin fetches itself: use `download` with a sha256 check
   ([A file to download](../../../docs/guides/extend.md#a-file-to-download)); a checkpoint of several gigabytes
   also needs [the download check](../../../docs/reference/model_downloads.md).
4. A model with several inputs, behind an API, or with no layers: see
   [Special cases](../../../docs/guides/wrap_your_model.md#special-cases).

## Requirements

- The identifier is the same on the registry line and in `IDENTIFIER` of `model.py`.
- A response keeps the `stimulus_id` of its stimulus
  ([What nothing checks for you](../../../docs/guides/wrap_your_model.md#what-nothing-checks-for-you)).
- No ability is found by `hasattr`, a private name or a class check ([rules](../../../docs/reference/rules.md)).
- No weights, data or large files in the repository.

## Tests to write

- Keep the tests of the template in `test.py`; add one test for each output that the model declares.
- Mark a test that needs the real weights with `pytest.mark.slow`.

## Checks to run

```bash
python -m brainscore.lint brainscore/models/<name>
pytest brainscore/models/<name>/test.py
pytest brainscore/model_helpers/generic_plugin_tests.py --plugin_directory brainscore/models/<name>
pytest tests/test_package/test_plugin_registrations.py
```

The last two need the `test` extra ([CONTRIBUTING.md](../../../CONTRIBUTING.md#before-a-pull-request)).
If you can, score one benchmark of the model's domain and give the number.

## Done when

- [ ] Each question of "Before you start" has an answer from the user.
- [ ] The lint prints `no finding`; each test command passes, or the pull request names the one that did not run.
- [ ] No weights, credential or home path is in the diff.

## Pull request

- Branch from `unified-model-interface-v2`; the pull request targets it.
- Title and commits: `feat(models): add <identifier>`; one change for each commit.
- Fill in `.github/pull_request_template.md`. Add: the source and licence of the weights, the region map and
  its source, the output of each check, and each check that you could not run.
