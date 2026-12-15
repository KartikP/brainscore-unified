"""The templates of each kind, made by ``python -m brainscore.new <kind> <identifier> --package``, pass their
own tests with no edit.

The six folders go into the kind folders of a made-up package laid out like ``brainscore``
(``models/``, ``benchmarks/``, ``metrics/``, ``data/``, ``tools/``, ``capabilities/``). The registries of
``brainscore`` are swapped for registries of that package, so each plugin is found by its
registry line, as a folder in ``brainscore/<kind>/`` is. The tests then run in one pytest
process, as an author runs them: the ``test.py`` of each plugin folder. The model keeps the identifier
``your-model``, which the benchmark test scores; the others get new identifiers.
"""
import os
import re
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


MADE = (('model', 'your-model'), ('benchmark', 'copied-benchmark'), ('metric', 'copied-metric'),
        ('data', 'copied-data'), ('tool', 'copied-tool'), ('capability', 'copied-capability'))


def test_the_copied_templates_pass_their_own_tests(tmp_path):
    from brainscore.new import make
    package = tmp_path / PACKAGE
    package.mkdir()
    (package / '__init__.py').touch()
    folders = [make(kind, identifier, package=package, templates=TEMPLATES) for kind, identifier in MADE]
    for folder in folders[1:]:          # every name of its own template is replaced
        assert not [path for path in folder.rglob('*.py') if re.search(r'your[-_](benchmark|metric|tool|'
                    r'measurements|stimuli|choices|data|name|agent|package)|Your(Benchmark|Metric|Tool)',
                                                                         path.read_text())]
    (tmp_path / 'conftest.py').write_text(CONFTEST.format(root=str(tmp_path)))
    environment = dict(os.environ, RESULTCACHING_DISABLE='1', BRAINSCORE_DATA_HOME=str(tmp_path / 'home'))
    result = subprocess.run(
        [sys.executable, '-m', 'pytest', '-q', '-rs', '-p', 'no:cacheprovider', '-m', 'not slow',
         '--import-mode=importlib', *[str(folder / 'test.py') for folder in folders],
         # the generic suite of a model plugin, as EXTENDING.md runs it
         str(Path(generic_plugin_tests.__file__)), '--plugin_directory', str(folders[0])],
        cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-2000:]
    assert 'model template is not installed' not in result.stdout     # the model scored on the benchmark
