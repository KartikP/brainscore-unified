"""Release check G5: three lists frozen at their count of 2026-12-07; they may only shrink.

Each list is a file in ``frozen_lists/``, one entry a line. A new entry fails (repair it, do not add it); an
entry that is gone fails too, until its line is deleted, so the list only gets shorter.

1. ``plugin_private_imports.txt``: an import, in a plugin folder (``brainscore/<kind>/<plugin>/``, its tests
   not counted), of a private name from outside the folder, a private module of another plugin folder, or a
   private library module (``file | module | name``). The public names of a shared module of the plugins
   (``brainscore.benchmarks._score``) are its offer to them and do not count.
2. ``allow_list_sizes.txt``: the entry count of each allow-list of the tests (a module-level ``ALLOWED``,
   ``DISCOVERY_ALLOWED`` or ``STATED_EXCEPTIONS``), read from its file, not copied.
3. ``tests_importing_private_names.txt``: the test files that import a private name of a Brain-Score library
   module (a name from a test module or a test helper does not count).

Entries that a merge added after the freeze are on ``MERGED`` as expected failures: each is a fault to repair,
not a new line of the list; a repaired one must leave ``MERGED``.

Static: files are parsed, never imported. Cannot see: a private name read as an attribute of a module, an
import through ``importlib``, an allow-list under another name.
"""
import ast
from pathlib import Path

import pytest

from tests.architecture_support import imports, is_private, module_name, package_root

pytestmark = pytest.mark.unit

LISTS = Path(__file__).parent / 'frozen_lists'
ROOT = package_root('brainscore')
KINDS = ('benchmarks', 'models', 'data', 'metrics', 'experiments', 'harnesses', 'tools')
LIBRARIES = ('brainscore', 'brainscore_core', 'brainscore_vision', 'brainscore_language')
ALLOW_LISTS = {'ALLOWED', 'DISCOVERY_ALLOWED', 'STATED_EXCEPTIONS'}


def _test_module(parts):
    return any(part in ('tests', 'test', 'conftest') or part.startswith('test_') for part in parts)


def _private_reach(imported, names, own=None):
    """``module | name`` for each private name, private library module, or private module of another plugin
    folder reached outside the plugin folder ``own``. The public names of a shared module of the plugins
    (``brainscore.benchmarks._score``) are its offer to them and do not count."""
    parts = imported.split('.')
    if parts[0] not in LIBRARIES or _test_module(parts) or (own and tuple(parts[:3]) == own):
        return []
    private = [part for part in parts if is_private(part)]
    shared = parts[0] == 'brainscore' and len(parts) > 2 and parts[1] in KINDS and private == [parts[2]]
    if private and not shared:
        return [f'{imported} | {name}' for name in names or ['*']]
    return [f'{imported} | {name}' for name in names if is_private(name)]


def _plugin_private_imports():
    for kind in KINDS:
        for path in sorted((ROOT / kind).glob('*/**/*.py')):
            relative = path.relative_to(ROOT).as_posix()
            own = ('brainscore', kind, path.relative_to(ROOT / kind).parts[0])
            if is_private(own[2]) or _test_module([*path.parent.relative_to(ROOT).parts, path.stem]):
                continue
            for imported, names in imports(path.read_text(encoding='utf-8'), module_name('brainscore', relative)):
                yield from (f'{relative} | {reach}' for reach in _private_reach(imported, names, own))


def _test_files():
    tests = Path(__file__).resolve().parents[1]
    return sorted(tests.rglob('test*.py')) + sorted(ROOT.rglob('test*.py'))


def _allow_list_sizes():
    base = ROOT.parent
    for path in _test_files():
        for node in ast.parse(path.read_text(encoding='utf-8')).body:
            target = node.targets[0] if isinstance(node, ast.Assign) and len(node.targets) == 1 else None
            if isinstance(target, ast.Name) and target.id in ALLOW_LISTS:
                value = node.value
                size = len(value.keys) if isinstance(value, ast.Dict) else len(getattr(value, 'elts', ()))
                yield f'{path.relative_to(base).as_posix()} | {target.id} | {size}'


def _tests_importing_private_names():
    base = ROOT.parent
    for path in _test_files():
        relative = path.relative_to(base).as_posix()
        found = imports(path.read_text(encoding='utf-8'), relative[:-3].replace('/', '.'))
        if any(_private_reach(imported, names) for imported, names in found):
            yield relative


FINDERS = {'plugin_private_imports.txt': _plugin_private_imports, 'allow_list_sizes.txt': _allow_list_sizes,
           'tests_importing_private_names.txt': _tests_importing_private_names}


_FINITE = 'brainscore.benchmarks._voxel_benchmark | _check_finite'
MERGED = {'plugin_private_imports.txt': {    # unified#206 and #211, merged after the freeze; repair in unified
    f'benchmarks/algonauts2025/benchmark.py | {_FINITE}', f'benchmarks/lahner2024/_util.py | {_FINITE}',
    f'benchmarks/lebel2023/benchmark.py | {_FINITE}',
    'benchmarks/stlaurent2026/benchmark.py | brainscore.benchmarks._voxel_benchmark | _rows',
    'models/blip2_opt_2_7b/model.py | brainscore.models._shared | _one_layer_pca',
    'models/umi_dev_models/model.py | brainscore.models._shared | _one_layer_pca'}}


def _frozen(name):
    lines = (LISTS / name).read_text(encoding='utf-8').splitlines()
    return {line for line in lines if line and not line.startswith('#')}


@pytest.mark.parametrize('name', sorted(FINDERS))
def test_a_frozen_list_only_shrinks(name):
    found, frozen, merged = set(FINDERS[name]()), _frozen(name), MERGED.get(name, set())
    assert not merged - found, f'{name}: repaired entries; delete them from MERGED: {sorted(merged - found)}'
    assert not found - frozen - merged, (f'{name}: new entries; the list does not grow (repair the code; an '
                                         f'allow-list that shrank states its new count): '
                                         f'{sorted(found - frozen - merged)}')
    assert not frozen - found, f'{name}: entries that are gone; delete their lines: {sorted(frozen - found)}'
    if merged:
        pytest.xfail(f'{name}: {len(merged)} entries added by a merge after the freeze (MERGED)')
