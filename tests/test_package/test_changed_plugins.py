"""The map from changed files to plugin folders and files of the plugin lint workflow
(``tools/changed_plugins.py``), on a fake checkout: no git history is read."""
import importlib.util
import subprocess
import sys
from pathlib import Path

import brainscore.validation.source_checks as source_checks

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location('changed_plugins', ROOT / 'tools' / 'changed_plugins.py')
changed_plugins = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(changed_plugins)

STRANGE = 'odd name $(touch pwned) ;'


def _checkout(root):
    for folder in ('models/alexnet', 'models/alexnet/sub', 'benchmarks/majaj', 'models/_shared',
                   f'benchmarks/{STRANGE}'):
        (root / 'brainscore' / folder).mkdir(parents=True)
        (root / 'brainscore' / folder / '__init__.py').write_text('')
    (root / 'brainscore/models/alexnet/model.py').write_text('')
    (root / 'brainscore/models/alexnet/README.md').write_text('')
    (root / 'brainscore/benchmarks/majaj/test.py').write_text('')
    (root / 'brainscore/models/_shared/helpers.py').write_text('')
    (root / 'brainscore/models/loose.py').write_text('')
    return root


def test_the_kinds_are_the_kinds_of_the_linter():
    assert changed_plugins.KINDS == source_checks.KINDS


def test_one_folder(tmp_path):
    root = _checkout(tmp_path)
    paths = ['brainscore/models/alexnet/model.py', 'brainscore/models/alexnet/README.md',
             'brainscore/models/alexnet/sub/__init__.py']
    assert changed_plugins.changed(paths, root, 'folders') == ['brainscore/models/alexnet']
    assert changed_plugins.changed(paths, root, 'files') == ['brainscore/models/alexnet/model.py',
                                                              'brainscore/models/alexnet/sub/__init__.py']


def test_two_kinds(tmp_path):
    root = _checkout(tmp_path)
    paths = ['brainscore/models/alexnet/model.py', 'brainscore/benchmarks/majaj/test.py']
    assert changed_plugins.changed(paths, root, 'folders') == ['brainscore/benchmarks/majaj',
                                                                'brainscore/models/alexnet']


def test_a_deleted_plugin_a_file_outside_plugins_and_a_private_folder_are_not_read(tmp_path):
    root = _checkout(tmp_path)
    paths = ['brainscore/models/gone/model.py', 'brainscore/models/loose.py', 'brainscore/selection.py',
             'README.md', 'brainscore/models/_shared/helpers.py', 'brainscore/tests_of/x/y.py']
    for what in ('folders', 'files'):
        assert changed_plugins.changed(paths, root, what) == []


def test_a_deleted_test_in_a_folder_that_still_exists_gives_the_folder_and_no_file(tmp_path):
    root = _checkout(tmp_path)
    paths = ['brainscore/models/alexnet/test.py']
    assert changed_plugins.changed(paths, root, 'folders') == ['brainscore/models/alexnet']
    assert changed_plugins.changed(paths, root, 'files') == []


def test_a_strange_name_is_kept_as_it_is(tmp_path):
    root = _checkout(tmp_path)
    paths = [f'brainscore/benchmarks/{STRANGE}/__init__.py']
    assert changed_plugins.changed(paths, root, 'folders') == [f'brainscore/benchmarks/{STRANGE}']


def test_a_change_of_the_linter_or_the_pin_reads_every_plugin(tmp_path):
    root = _checkout(tmp_path)
    folders = ['brainscore/benchmarks/majaj', f'brainscore/benchmarks/{STRANGE}', 'brainscore/models/alexnet']
    for paths, everything in ((['install/peer-revisions.json'], False), (['brainscore/lint.py'], False),
                              ([], True)):
        assert sorted(changed_plugins.changed(paths, root, 'folders', everything)) == sorted(folders)
    assert 'brainscore/models/alexnet/sub/__init__.py' in changed_plugins.changed([], root, 'files', True)
    assert 'brainscore/models/_shared/helpers.py' not in changed_plugins.changed([], root, 'files', True)


def test_the_command_reads_and_writes_names_ended_by_nul():
    paths = b'brainscore/lint.py\0README.md\0'
    run = subprocess.run([sys.executable, '-I', str(ROOT / 'tools' / 'changed_plugins.py'), 'folders'],
                         input=paths, capture_output=True, check=True)
    assert run.stdout.split(b'\0') == [folder.encode() for folder in changed_plugins.all_folders(ROOT)] + [b'']
