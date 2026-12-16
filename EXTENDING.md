# Extending the Unified Model Interface

[Build tools and integrations](docs/guides/extend.md) | [Your own package](docs/guides/your_own_package.md) | [Support matrix](docs/reference/features.md) | [Interactive contract map](https://brain-score.github.io/public/UMI/architecture.html)

## Extension points

Each kind of plugin is one folder with one registry line in its `__init__.py`. `python -m brainscore.new <kind> <identifier>` makes the folder from its template, writes the identifier on the registry line and in the class names, and prints the test command and the `TODO` places. `--package <folder>` writes into your own package. Nothing else registers a plugin.

| Kind | Folder | You write | Load with | Page |
|------|--------|-----------|-----------|------|
| **Model** | `brainscore/models/<name>/` | `get_model() -> BrainScoreModel`, or a `Subject` subclass with `participate(session)` | `load_model('id')` | [Wrap your model](docs/guides/wrap_your_model.md) |
| **Benchmark** | `brainscore/benchmarks/<name>/` | a `BenchmarkBase` subclass, `__call__(subject) -> Score` | `load_benchmark('id')` | [Write a benchmark](docs/guides/write_a_benchmark.md) |
| **Metric** | `brainscore/metrics/<name>/` | a `Metric` subclass, `__call__(assembly1, assembly2) -> Score` | `load_metric('id')` | [`templates/new_metric/`](templates/new_metric/README.md) |
| **Data / Stimulus set** | `brainscore/data/<name>/` | loaders that return a `StimulusSet` and a `DataAssembly` | `load_stimulus_set('id')` / `load_dataset('id')` | [Data](docs/guides/data.md), [`templates/new_data/`](templates/new_data/README.md) |
| **Tool** | `brainscore/tools/<name>/` | a `Tool` subclass with `on_event(event)` | `load_tool('id')` | [Extend UMI](docs/guides/extend.md#a-new-tool), [`templates/new_tool/`](templates/new_tool/README.md) |
| **Capability** | your own package (not a plugin folder; no registry) | a `Capability` subclass, the code that runs one kind of session by calling the model's parts; you give it to one model. Most models need only parts (`answer`, `reply`, `policy`, `intervention`) | `capabilities=[...]` on a model | [Extend UMI](docs/guides/extend.md#a-new-capability), [`templates/new_capability/`](templates/new_capability/README.md) |

How Brain-Score finds a plugin (the registries, the order of the search, plugins in other packages) is in [Extend UMI](docs/guides/extend.md#how-brain-score-finds-a-plugin). A benchmark reads registered data with `load_dataset` and `load_stimulus_set`.

The interface evaluates checkpoints; it does not train. For an analysis that produces no `Score`, run an [experiment](docs/guides/experiments.md) ([Lesson 10](notebooks/lessons/10_run_an_experiment.ipynb)).

## Try the templates

The folders in `templates/` are plugins. Started from the `templates/` folder, this runs as written. The score is a number near zero: the template model has random weights.

```python
import brainscore
import new_data, new_metric, new_benchmark, new_model, new_tool   # importing a template registers it

# Load each template by its identifier: model identifier, data identifier, and so on
stimuli   = brainscore.load_stimulus_set('your-stimuli')
data      = brainscore.load_dataset('your-measurements')
metric    = brainscore.load_metric('your-metric')
model     = brainscore.load_model('your-model')
benchmark = brainscore.load_benchmark('your-benchmark')
tool      = brainscore.load_tool('your-tool')
score     = brainscore.score('your-model', 'your-benchmark')
print(len(stimuli), data.shape)   # 32 (32, 16)
```

## Before a pull request

First read the source of your plugin folder with the linter. It loads no model, reads no data and takes seconds. It gives one line for each finding (file, line, rule, what is wrong, what to do) and exits with 1 when it finds something:

```bash
python -m brainscore.lint brainscore/models/<name>       # or brainscore/benchmarks/<name>, data, metrics, tools, ...
python -m brainscore.lint                                # every plugin folder
```

It finds what a read of the source can find, such as an ability found by `hasattr`, a private name imported from the library, a heavy import that the registration loads, a registry line that cannot be read, a missing `test.py`, or a benchmark that builds its own `Score`. It cannot see what needs a run: that a declaration is true, or a score.

The `plugin lint` check of a pull request runs the linter on the plugin folders that the pull request changes, and `ruff check` on their changed Python files, with only the rules in `[tool.ruff.lint]` of `pyproject.toml` (undefined names, unused imports, syntax errors). To run the second one by hand, install the ruff version that `.github/workflows/plugin-lint.yml` names and run:

```bash
ruff check brainscore/models/<name>
```

Then run the tests of each plugin you changed, from the root of the checkout, with `RESULTCACHING_DISABLE=1`. They need the `test` extra (it adds `pytest-check`), which the new-machine install does not give: install the four checkouts with `"./unified[notebooks,test]"` as in [With the four repositories already side by side](docs/guides/install.md#with-the-four-repositories-already-side-by-side).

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

The checks that every model gets load the model once and test three things: the identifier is the registered one, the input and output channels are not empty, and the declarations fit an experiment that sends the model's own inputs and asks for its own outputs. They send no input to the model, so put a test of each output in the plugin's own `test.py`.
