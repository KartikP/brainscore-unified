# Contributing

How to add a plugin is in [Extend UMI](docs/guides/extend.md#kinds-of-plugin). This page holds the commands that
check a plugin, and what a pull request must also keep. The rules that the linter and the code name by number are in
[Rules that the code cites](docs/reference/rules.md). How code in the package itself is written is in
[How code in this package is written](docs/reference/code_style.md).

## A pull request

- Make your branch from `unified-model-interface-v2`, the default branch of this repository, and open the pull
  request against it.
- Before you open it, run the two commands of [Before a pull request](#before-a-pull-request) on each
  plugin folder that you changed: `python -m brainscore.lint <folder>`, then the tests of that folder with `pytest`.
- Write each commit as `type(scope): subject` (types: `feat`, `fix`, `docs`, `refactor`, `test`, `chore`, `ci`): the
  subject in the imperative, 72 characters or fewer, with no period at the end. One commit holds one change.
- If the pull request changes a public name, a behavior, a score or an installed version, add one line for it under
  "Unreleased" in [CHANGELOG.md](CHANGELOG.md).

## Before a pull request

First read the source of your plugin folder with the linter. It loads no model, reads no data and takes seconds. It gives one line for each finding (file, line, rule, what is wrong, what to do) and exits with 1 when it finds something:

```bash
python -m brainscore.lint brainscore/models/<name>       # or brainscore/benchmarks/<name>, data, metrics, tools, ...
python -m brainscore.lint                                # every plugin folder
```

It finds what a read of the source can find, such as a private name of a subject read with `hasattr`, a private name imported from the library, a heavy import that the registration loads, a registry line that cannot be read, a missing `test.py`, a benchmark that builds its own `Score` or gives a constant ceiling of 1, or a `TODO` that is left. It does not find `hasattr` of a public name, which the same rule forbids. It cannot see what needs a run: that a declaration is true, or a score.

The `plugin lint` check of a pull request runs the linter on the plugin folders that the pull request changes, and `ruff check` on their changed Python files, with only the rules in `[tool.ruff.lint]` of `pyproject.toml` (undefined names, unused imports, syntax errors). To run the second one by hand, install the ruff version that `.github/workflows/plugin-lint.yml` names and run:

```bash
ruff check brainscore/models/<name>
```

Then run the tests of each plugin you changed, from the root of the checkout, with `RESULTCACHING_DISABLE=1`. They need the `test` extra (it adds `pytest-check`), which the new-machine install does not give; without it, the checks that every model gets and `test_plugin_registrations.py` are skipped, with a message that names the extra. Install the four checkouts with `"./unified[notebooks,test]"` as in [With the four repositories already side by side](docs/guides/install.md#with-the-four-repositories-already-side-by-side).

```bash
# A model: its own test, then the checks that every model gets (once for each identifier the folder registers)
pytest brainscore/models/<name>/test.py
pytest brainscore/model_helpers/generic_plugin_tests.py --plugin_directory brainscore/models/<name>

# A benchmark: the test.py files in its folder (add -m "not slow" to skip the tests that need real data)
pytest brainscore/benchmarks/<name>

# A data plugin, a metric or a tool: the test.py in its folder
pytest brainscore/data/<name>/test.py
pytest brainscore/metrics/<name>/test.py
pytest brainscore/tools/<name>/test.py

# Every plugin: the checks that import all plugins (registry lines, data packaging)
pytest tests/test_package/test_plugin_registrations.py tests/test_data/test_data_packaging.py
```

The checks that every model gets are four tests. The first reads the registration: one literal line for the identifier, and no heavy package imported. The other three load the model once: the identifier is the registered one and the declared inputs and outputs are not empty and fit each other, an input that the model does not declare never reaches it, and a second session on a busy model is refused. They send no input to the model, so put a test of each output in the plugin's own `test.py`.

## Scores

- Existing scores do not move. A change that moves the score of an existing pair of model and benchmark is a bug,
  unless it is a deliberate change of the science: that is a new version of the benchmark, not a change of the old one.
- A new benchmark first reproduces one figure of its paper from the packaged data. Say in the pull request which
  figure, and how close the result is ([how to do it](docs/guides/write_a_benchmark.md#reproduce-one-figure)).

## When a plugin folder has a README

- A data plugin always has one: where the data comes from, its licence, and how to build it. Its `## Rebuild` block
  is the text of its builder, and a test compares the two.
- A benchmark has one when it needs files that it does not download, or an access right.
- Other plugin folders (models, metrics, tools) need none: the docstring of the factory and the `test.py` say enough.
  When a folder has a README, link it from the page that lists its identifier.
