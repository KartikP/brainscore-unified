"""A model plugin imports no harness (Contract Rules 3.8): the adapter of a library is on the other side of
the session, so a subject cannot tell which library runs it.

A static check of every file under ``brainscore/models/`` except a plugin's tests (a test may run its model
on a harness). ``ALLOWED`` lists the imports that the redesign of the act outputs removes. The owner permitted
the two Qwen entries (``qwen25_vl_3b``, ``qwen36_27b``) on 2026-12-04. Delete an entry when its import is gone;
add no further entry without the owner's word.
"""
import ast
from importlib.util import resolve_name
from pathlib import Path

import pytest

import brainscore

pytestmark = pytest.mark.unit

MODELS = Path(brainscore.__file__).resolve().parent / 'models'  # the installed package: a wheel run has no checkout

# (file under brainscore/models, module, name): the NodeKit act policy, until the act outputs are redesigned.
ALLOWED = {
    ('api_closed/model.py', 'brainscore.harnesses.nodekit.policy', 'act_policy'),
    ('qwen25_vl_3b/model.py', 'brainscore.harnesses.nodekit.policy', 'act_policy'),
    ('qwen36_27b/model.py', 'brainscore.harnesses.nodekit.policy', 'act_policy'),
    ('umi_dev_models/model.py', 'brainscore.harnesses.nodekit.policy', 'act_policy'),
}


def harness_imports(source, package='brainscore.models'):
    """(module, name) for each import of ``brainscore.harnesses`` in ``source``, a module of ``package``."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom):         # absolute or relative, the module or a name from its parent
            module = resolve_name('.' * node.level + (node.module or ''), package)
            found += [(module, alias.name) for alias in node.names
                      if f'{module}.{alias.name}.'.startswith('brainscore.harnesses.')]
        elif isinstance(node, ast.Import):
            found += [(alias.name, None) for alias in node.names
                      if (alias.name + '.').startswith('brainscore.harnesses.')]
    return found


def _plugin_files():
    return [path for path in sorted(MODELS.rglob('*.py'))
            if not path.name.startswith('test') and 'tests' not in path.relative_to(MODELS).parts]


def test_no_model_plugin_imports_a_harness():
    found = {(path.relative_to(MODELS).as_posix(), module, name) for path in _plugin_files()
             for module, name in harness_imports(
                 path.read_text(), '.'.join(('brainscore.models', *path.relative_to(MODELS).parts[:-1])))}
    assert not found - ALLOWED, (
        f'a model plugin imports a harness (Contract Rules 3.8): {sorted(found - ALLOWED)}; '
        'put what a model and a harness share in brainscore/model_helpers')
    assert not ALLOWED - found, (
        f'these allowed imports are gone: {sorted(ALLOWED - found)}; delete them from ALLOWED')


def test_the_check_finds_both_forms_of_import():
    source = 'import brainscore.harnesses.mario\nfrom brainscore.harnesses.nodekit import play\nimport brainscore\n'
    assert harness_imports(source) == [('brainscore.harnesses.mario', None), ('brainscore.harnesses.nodekit', 'play')]


@pytest.mark.parametrize('source, found', [
    ('from brainscore import harnesses\n', [('brainscore', 'harnesses')]),
    ('from ...harnesses.nodekit import play\n', [('brainscore.harnesses.nodekit', 'play')]),
])
def test_the_check_finds_an_import_from_the_parent_and_a_relative_import(source, found):
    assert harness_imports(source, 'brainscore.models.some_plugin') == found
