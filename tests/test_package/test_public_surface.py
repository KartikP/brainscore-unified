"""The public surface, frozen: a change of it fails until a person reviews it and writes the snapshot again.

The surface is three parts, in one plain file (``public_surface.txt``, one entry a line):

1. ``brainscore``: the ``__all__`` of each public module of the library (no part of its path starts with ``_``;
   plugin folders, such as ``brainscore/models/<name>/``, and tests are not the library). A public module with no
   ``__all__`` fails.
2. ``brainscore_core`` as unified sees it: each core module that the library or a plugin of unified imports from,
   with its ``__all__``; for a module with no ``__all__``, the names unified imports from it.
3. The constructor arguments of ``BrainScoreModel``: name, kind and default.

This test is the one stated exception to "a new plugin or argument must not break a test": a new public name or
argument is a change of the surface, and the person who makes it reviews it here. A new plugin folder does not
change it. To write the snapshot again (from the root of the unified repository, with the core under test first
on the Python path)::

    python -m tests.test_package.test_public_surface --write

Static for part 2 (files are parsed); parts 1 and 3 import the library.
"""
import ast
import importlib
import inspect
import sys
from pathlib import Path

import pytest

from tests.architecture_support import imports, module_name, package_root

pytestmark = pytest.mark.unit

SNAPSHOT = Path(__file__).parent / 'public_surface.txt'
ROOT = package_root('brainscore')
PLUGIN_KINDS = ('benchmarks', 'models', 'data', 'metrics', 'experiments', 'harnesses', 'tools')


def _library_modules():
    """The dotted names of the public modules of the library."""
    for path in sorted(ROOT.rglob('*.py')):
        relative = path.relative_to(ROOT)
        parts = list(relative.parts[:-1]) + ([] if path.name == '__init__.py' else [path.stem])
        if (any(part.startswith('_') for part in parts) or path.name.startswith('test') or 'tests' in parts
                or path.name == 'conftest.py' or (len(relative.parts) > 2 and relative.parts[0] in PLUGIN_KINDS)):
            continue
        yield '.'.join(['brainscore', *parts])


def _core_imports():
    """{core module: names unified imports from it}, from the library and the plugins (tests not counted)."""
    found = {}
    for path in sorted(ROOT.rglob('*.py')):
        relative = path.relative_to(ROOT).as_posix()
        if any(part.startswith('test') or part == 'conftest.py' for part in path.relative_to(ROOT).parts):
            continue
        for imported, names in imports(path.read_text(encoding='utf-8'), module_name('brainscore', relative)):
            if imported.split('.')[0] == 'brainscore_core':
                found.setdefault(imported, set()).update(names)
    return found


def surface():
    lines = []
    for name in _library_modules():
        module = importlib.import_module(name)
        names = getattr(module, '__all__', None)
        lines += ([f'brainscore | {name} | {entry}' for entry in sorted(names)] if names
                  else [f'brainscore | {name} | (empty)' if names is not None else f'brainscore | {name} | NO __all__'])
    for name, names in sorted(_core_imports().items()):
        stated = getattr(importlib.import_module(name), '__all__', None)
        if stated is not None:
            lines += [f'brainscore_core | {name} | {entry}' for entry in sorted(stated)]
        else:
            lines += [f'brainscore_core | {name} (no __all__: the names unified imports) | {entry}'
                      for entry in sorted(names)]
    from brainscore import BrainScoreModel
    for parameter in list(inspect.signature(BrainScoreModel.__init__).parameters.values())[1:]:
        default = '' if parameter.default is inspect.Parameter.empty else f' = {parameter.default!r}'
        lines.append(f'BrainScoreModel | {parameter.kind.name} | {parameter.name}{default}')
    return lines


def test_each_public_module_of_the_library_states_its_names():
    missing = [name for name in _library_modules() if not hasattr(importlib.import_module(name), '__all__')]
    assert not missing, f'public modules with no __all__: {missing}'


def test_the_public_surface_equals_the_reviewed_snapshot():
    frozen = SNAPSHOT.read_text(encoding='utf-8').splitlines()
    now = surface()
    added, gone = sorted(set(now) - set(frozen)), sorted(set(frozen) - set(now))
    assert not added and not gone, (
        f'the public surface changed; review it, then write the snapshot again '
        f'(python -m tests.test_package.test_public_surface --write).\nadded: {added}\ngone: {gone}')


if __name__ == '__main__':
    if sys.argv[1:] != ['--write']:
        sys.exit('usage: python -m tests.test_package.test_public_surface --write')
    SNAPSHOT.write_text('\n'.join(surface()) + '\n', encoding='utf-8')
    print(f'wrote {SNAPSHOT}')
