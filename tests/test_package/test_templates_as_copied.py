"""The templates of each kind, made by ``python -m brainscore.new <kind> <identifier> --package``, pass their
own tests with no edit.

The six folders go into the kind folders of a made-up package laid out like ``brainscore``
(``models/``, ``benchmarks/``, ``metrics/``, ``data/``, ``tools/``, ``capabilities/``). The registries of
``brainscore`` are swapped for registries of that package, so each plugin is found by its
registry line, as a folder in ``brainscore/<kind>/`` is. The tests then run in one pytest
process, as an author runs them: the ``test.py`` of each plugin folder. No made file keeps a ``your-`` name of
any template, except in the path of a page of ``docs/`` (``docs/guides/wrap_your_model.md`` is a page's name).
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
    setattr(brainscore, name, brainscore._registry._Registry(name, folder, package={PACKAGE!r}))
'''


MADE = (('model', 'copied-model'), ('benchmark', 'copied-benchmark'), ('metric', 'copied-metric'),
        ('data', 'copied-data'), ('tool', 'copied-tool'), ('capability', 'copied-capability'))


def test_the_copied_templates_pass_their_own_tests(tmp_path):
    from brainscore.new import INPUTS, make
    package = tmp_path / PACKAGE
    package.mkdir()
    (package / '__init__.py').touch()
    folders = [make(kind, identifier, package=package, templates=TEMPLATES) for kind, identifier in MADE]
    folders += [make('model', f'copied-{input}', package=package, templates=TEMPLATES, input=input) for input in INPUTS[1:]]
    for folder in folders:              # no name of a template stays, of its own kind or another
        assert not [path for path in folder.rglob('*') if path.suffix in ('.py', '.md')
                    and re.search(r'your[-_]|Your[A-Z]', re.sub(r'docs/[\w/.-]+\.md', '', path.read_text()))]
    (tmp_path / 'conftest.py').write_text(CONFTEST.format(root=str(tmp_path)))
    environment = dict(os.environ, RESULTCACHING_DISABLE='1', BRAINSCORE_DATA_HOME=str(tmp_path / 'home'))
    result = subprocess.run(
        [sys.executable, '-m', 'pytest', '-q', '-rs', '-p', 'no:cacheprovider', '-m', 'not slow',
         '--import-mode=importlib', *[str(folder / 'test.py') for folder in folders],
         # the generic suite of a model plugin, as CONTRIBUTING.md runs it
         str(Path(generic_plugin_tests.__file__)), '--plugin_directory', str(folders[0])],
        cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-2000:]
    assert 'model template is not installed' not in result.stdout     # the model scored on the benchmark


@pytest.mark.parametrize('kind, identifier', MADE)
def test_the_linter_finds_only_the_open_places_in_a_new_folder(tmp_path, kind, identifier, input='image'):
    """A new folder breaks no rule: what the linter names are the ``TODO`` places that its author fills in."""
    from brainscore.lint import lint
    from brainscore.new import make
    (tmp_path / PACKAGE).mkdir()
    (tmp_path / PACKAGE / '__init__.py').touch()
    folder = make(kind, identifier, package=tmp_path / PACKAGE, templates=TEMPLATES, input=input)
    if kind == 'capability':
        with pytest.raises(ValueError, match='not a plugin folder'):      # a capability is not a plugin kind
            lint([folder])
        return
    assert [line for line in lint([folder]) if ': TODO: ' not in line] == []


@pytest.mark.parametrize('input', ['text', 'audio', 'video'])
def test_the_linter_finds_only_the_open_places_in_a_model_of_another_input(tmp_path, input):
    test_the_linter_finds_only_the_open_places_in_a_new_folder(tmp_path, 'model', f'copied-{input}', input)
