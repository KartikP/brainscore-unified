"""The model, benchmark, metric, data and tool templates, copied as EXTENDING.md says, pass
their own tests.

The five folders go into the kind folders of a made-up package laid out like ``brainscore``
(``models/``, ``benchmarks/``, ``metrics/``, ``data/``, ``tools/``). The registries of
``brainscore`` are swapped for registries of that package, so each plugin is found by its
registry line, as a folder in ``brainscore/<kind>/`` is. The tests then run in one pytest
process, as an author runs them: the model and benchmark tests in their plugin folders, the
metric, data and tool tests under ``tests/``.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from brainscore.model_helpers import generic_plugin_tests

pytestmark = pytest.mark.integration

TEMPLATES = Path(__file__).parents[2] / 'templates'
PACKAGE = 'umi_copied'

CONFTEST = f'''
import sys
sys.path.insert(0, {{root!r}})
import brainscore
for name, folder in (('model_registry', 'models'), ('benchmark_registry', 'benchmarks'),
                     ('metric_registry', 'metrics'), ('data_registry', 'data'),
                     ('stimulus_set_registry', 'data'), ('data_builder_registry', 'data'),
                     ('tool_registry', 'tools')):
    setattr(brainscore, name, brainscore._Registry(name, folder, package={PACKAGE!r}))
'''


def test_the_copied_templates_pass_their_own_tests(tmp_path):
    package = tmp_path / PACKAGE
    for kind, template in (('models', 'new_model'), ('benchmarks', 'new_benchmark'),
                           ('metrics', 'new_metric'), ('data', 'new_data'), ('tools', 'new_tool')):
        (package / kind).mkdir(parents=True)
        (package / kind / '__init__.py').touch()
        shutil.copytree(TEMPLATES / template, package / kind / f'your_{kind}',
                        ignore=shutil.ignore_patterns('__pycache__', 'README.md'))
    (package / '__init__.py').touch()
    # A data, metric, tool or capability plugin moves its test to tests/test_<part>/.
    for part, source in (('metrics', 'metrics/your_metrics/test_metric.py'),
                         ('data', 'data/your_data/test_data.py'),
                         ('tools', 'tools/your_tools/test_tool.py')):
        (tmp_path / 'tests' / f'test_{part}').mkdir(parents=True)
        shutil.move(package / source, tmp_path / 'tests' / f'test_{part}' / f'test_your_{part}.py')
    (tmp_path / 'conftest.py').write_text(CONFTEST.format(root=str(tmp_path)))
    environment = dict(os.environ, RESULTCACHING_DISABLE='1', BRAINSCORE_DATA_HOME=str(tmp_path / 'home'))
    result = subprocess.run(
        [sys.executable, '-m', 'pytest', '-q', '-rs', '-p', 'no:cacheprovider', '-m', 'not slow',
         f'{PACKAGE}/models/your_models/test.py', f'{PACKAGE}/benchmarks/your_benchmarks/test.py',
         'tests/test_metrics', 'tests/test_data', 'tests/test_tools',
         # the generic suite of a model plugin, as EXTENDING.md runs it
         str(Path(generic_plugin_tests.__file__)), '--plugin_directory', f'{PACKAGE}/models/your_models'],
        cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-2000:]
    assert 'model template is not installed' not in result.stdout     # the model scored on the benchmark
