# Running tests

## Layout

A test file sits in `tests/test_<part>/`, where `<part>` is the part of the `brainscore` package that it tests (`models`, `model_helpers`, `benchmarks`, `data`, `metrics`, `harnesses`, `experiments`, `tools`, `validation`, `visualization`; `model` for the private `_model` part). A test of one benchmark plugin is in that plugin's folder: `brainscore/benchmarks/<name>/test.py`, and more files as `test_<topic>.py` beside it; `tests/test_benchmarks/` keeps the tests of shared benchmark code and of several benchmarks. A file that tests the package as a whole (discovery, install, documents, templates, architecture rules, top-level modules) is in `tests/test_package/`. `tests/brainscore_model/` holds the `BrainScoreModel` tests. Shared helpers (`*_stand_in.py`, `pseudo_benchmarks.py`, `conftest.py`, `markers.py`, `fixtures/`) stay in `tests/`; import them as `from tests.<helper> import ...`.

Use the environment of the [install page](../docs/guides/install.md).

## Four-repository offline checks

From the directory containing `core/`, `vision/`, `language/` and `unified/`:

```bash
UMI_TEST_CPU_ONLY=1 python -m brainscore.validation.workspace --root . --out qualification/source.json
```

The runner tests each repository in a separate process. It records revisions, local changes, selected tests, failures, skip reasons and unselected files. Unexpected skips, empty suites, missing reports and timeouts fail. The [selection](../brainscore/validation/workspace.py) includes shared UMI code and legacy helpers; it does not run every plugin. `UMI_TEST_CPU_ONLY=1` disables automatic CUDA/MPS selection in all four test suites; device-selection tests can override it. Runtime model selection is unchanged.

GitHub Actions builds the four pinned wheels, runs installed examples, and executes these source checks on Ubuntu/macOS CPU. Core, vision and language use explicit selections. Unified uses these markers:

| Marker | Purpose |
| --- | --- |
| `unit` | Offline checks; default for tests without a tier |
| `integration` | Offline component combinations, usually with fixture models |
| `slow` | Real models, datasets or expensive computation |
| `private_access` | Restricted resources, usually combined with `slow` |

For a quick unified-only run, from `unified/` (the same selection as the per-PR runner):

```bash
RESULTCACHING_DISABLE=1 pytest tests brainscore/benchmarks -m "(unit or integration) and not qualification"
```

With no path, pytest collects the same two folders (`testpaths` in `pyproject.toml`). It never collects a model plugin's `test.py`, because that file loads real weights; name the model folder to run it. A benchmark plugin folder can run alone from the checkout (`pytest brainscore/benchmarks/<name>`) with the same markers. A plugin folder collected from an installed wheel without the checkout is not supported, because its tests import helpers from `tests/`. This plain command permits skips. Use the coordinated runner for required-check accounting. Fixture tests and scientific qualification are separate evidence.

## OpenPI client checks

The separate Linux job needs only core and the client package. From the workspace root, in a fresh Python 3.14 environment:

```bash
python -m pip install -c unified/install/v2-constraints.txt \
    ./core -r unified/install/openpi-client-tests.txt
revision=$(sed -n "s/^OPENPI_REVISION = '\(.*\)'/\1/p" unified/brainscore/experiments/backends/openpi.py)
python -m pip install --no-deps \
    "openpi-client @ git+https://github.com/Physical-Intelligence/openpi.git@$revision#subdirectory=packages/openpi-client"
python -m pip check
cd unified
PYTHONPATH="$PWD:$PWD/../core" python -m pytest tests/test_experiments/test_openpi_remote.py \
    -q -ra -p brainscore.validation.required_checks \
    --umi-repository openpi-client --umi-check-report qualification/openpi.json \
    --timeout=30
```

The client installs without its declared dependencies, because it declares `numpy<2`; the list names what it needs. With numpy 2, `pip check` names that one line and nothing else.

These tests use real local WebSockets with fixture policies. Every selected case must run: no skips are allowed. No JAX, Torch, GPU, trained checkpoint or simulator is needed. The CPU flag has no effect when Torch is absent.

The main profile's 27 missing-client exemptions do not apply to this job. This job does not check JAX instrumentation on a machine or a comparison with a trained policy.

## Real models and data

Run the tests marked `slow` or `qualification` only after you put their data and checkpoints in place. `pytest -m slow` is not a complete release check. Scientific compatibility uses all six cases (four MajajHong2015 PLS, two Pereira2018 ridge) in `RESULTCACHING_DISABLE=1 python -m brainscore.validation.run_parity`.

Keep submission/database tests in isolated services without production credentials. Save failed runs alongside successful results.

## Install, pin and notebook checks

The peer packages are not on PyPI at the versions UMI needs: install all four checkouts in one pip step, or build the four wheels and install them together. `install/peer-revisions.json` names the core, vision and language commits that CI uses for this unified revision; a branch in work can need later peer commits. Record the unified commit with the peer commits of a run.

Check the installed packages (after the four wheels are built and installed; run outside the checkouts, with absolute paths):

```bash
python -I -m brainscore.validation.workspace --root /path/to/workspace --mode installed \
  --wheels /path/to/wheels --out /path/to/reports/installed.json
```

It runs the same required offline tests as the source profile on copies of the tests, fixtures and examples, checks the installed files against the wheels, and refuses imports from the checkouts. Each suite gets a temporary home and caches; result caching and model downloads are off.

Run the offline workflow on one set of four checkouts (Linux, Python 3.14). Give a local checkout or `[owner/repo@]ref` for each repository that changes; the others use the pins:

```bash
unified/install/run_candidate.sh --work /path/to/new-folder --venv /path/to/new-folder/venvs \
  --core /path/to/core --vision brain-score/vision@my-branch all
```

The script builds a copy of each local checkout, so local paths are only read; `--work` must be new or empty, and `--venv` must be inside it. A failed step skips the rest of its job, and any failure fails the run. On GitHub, start the offline workflow by hand with the `core_revision`, `vision_revision` and `language_revision` inputs (each a full SHA or a branch, with `owner/repo@` before it for a fork). Do this with the branch of a peer change before that change merges.

To run the same checks in another environment, put its constraints file (or full lock) in `install/` on a branch, and name it. That file also gives the `torch` and `torchvision` versions. Without a choice, the run uses Python 3.14 and `install/v2-constraints.txt`. The OpenPI local instrumentation job always uses Python 3.13, because jaxlib 0.5.3 has no wheel for a later one:

```bash
gh workflow run offline-tests.yml --ref my-branch -f constraints=install/my-constraints.txt -f python_version=3.13.9
unified/install/run_candidate.sh --work /path/to/new-folder --venv /path/to/new-folder/venvs \
  --constraints install/my-constraints.txt --python python3.13 all
```

The inputs `torch_index` and `setuptools_version` (`--torch-index`, `--setuptools`) change the index of the torch wheels and the setuptools that builds the packages. The bounds in the `pyproject.toml` of the four repositories still apply, so a branch can need wider bounds.

In the two OpenPI jobs, the packages of `install/v2-constraints.txt` take their version from the constraints file. The other pins of the two OpenPI lists (such as `pytest`, `pydantic` and `jax`) stay as they are, because the jobs were tested with those versions only. If the constraints file names another version of one of them, as the full lock does, the OpenPI jobs stop and name each such package: change these pins on the branch, or use a constraints file without these packages.

Check that the pins agree. `check_pins.py` fails when the pin sites name different core commits, or when the vision or language commit of `peer-revisions.json` has other code than the source it reads (`requirements-v2.txt` and `.github/` of the peer may differ):

```bash
python unified/install/check_pins.py --root /path/to/siblings
python unified/install/check_pins.py --core <sha> --vision my-branch --language ../language
```

Run every lesson and experiments 04 and 08 in a fresh kernel with the installed packages (the runner removes `PYTHONPATH`), without a change to the source. The other notebooks need a download or a GPU (`EXCLUDED` in `brainscore/validation/notebooks.py`):

```bash
python -m brainscore.validation.notebooks --source unified/notebooks --out /path/to/new-folder
```
