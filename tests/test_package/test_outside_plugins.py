"""Plugins of an outside package that names itself in the entry point group ``brainscore.plugins``: found by the
same text search, imported only when one of its identifiers is asked for, listed with the package as source."""
import importlib.metadata
import re
import shlex
import subprocess
import sys
import textwrap

import pytest

import brainscore
from brainscore import LoadError, model_registry

OUTSIDE = ('my_lab', 'broken_lab')
REAL_MODELS = tuple(brainscore._plugins._registered('brainscore', 'models', 'model_registry'))    # read before any patch
READER = '''
from brainscore import model_registry


def _load():
    from brainscore import BrainScoreModel
    from tests.test_package.test_legacy_facade_scoring import _Extractor
    return BrainScoreModel({key!r}, region_layer_map={{'IT': 'layer'}}, extractor={{'vision': _Extractor()}},
                           visual_degrees=8)


model_registry[{key!r}] = _load
'''


def _package(root, name, plugins):
    """A package ``name`` under ``root`` with ``models/<plugin>/__init__.py`` of the given text."""
    (root / name / 'models').mkdir(parents=True)
    (root / name / '__init__.py').write_text('')
    (root / name / 'models' / '__init__.py').write_text('')
    for plugin, text in plugins.items():
        (root / name / 'models' / plugin).mkdir()
        (root / name / 'models' / plugin / '__init__.py').write_text(textwrap.dedent(text))


@pytest.fixture
def named(tmp_path, monkeypatch):
    """Names the given packages in the entry point group; a package under ``tmp_path`` can be imported."""
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(brainscore._plugins, '_outside_packages', None)
    monkeypatch.setattr(model_registry, '_complete', False)
    added = set(dict.keys(model_registry))

    def name(*packages):
        points = [importlib.metadata.EntryPoint(package, package, 'brainscore.plugins') for package in packages]
        monkeypatch.setattr(importlib.metadata, 'entry_points',
                            lambda group=None: [p for p in points if group in (None, p.group)])
    yield name
    for key in set(dict.keys(model_registry)) - added:       # only the entries of the made-up packages
        if model_registry._sources.get(key, '').startswith(OUTSIDE):
            dict.__delitem__(model_registry, key)
            model_registry._sources.pop(key, None)
    for module in [m for m in sys.modules if m.split('.')[0] in OUTSIDE]:
        del sys.modules[module]


def test_an_identifier_of_an_outside_package_loads_and_is_listed_without_an_import(tmp_path, named):
    _package(tmp_path, 'my_lab', {'reader': READER.format(key='my-lab-reader')})
    named('my_lab')
    listed = brainscore.list_models()
    assert listed[listed['identifier'] == 'my-lab-reader']['source'].tolist() == ['my_lab']
    assert 'my_lab' not in sys.modules
    assert brainscore.load_model('my-lab-reader').identifier == 'my-lab-reader'
    assert 'my_lab.models.reader' in sys.modules


@pytest.fixture
def own_models(tmp_path, monkeypatch):
    """A made-up models folder of brainscore (in place of the real one): ``own(plugin, keys)`` writes a plugin folder
    that registers ``keys``. No real identifier is used, so the tests do not depend on what other tests loaded."""
    import brainscore.models
    own = tmp_path / 'own' / 'models'
    own.mkdir(parents=True)
    monkeypatch.setattr(brainscore.models, '__path__', [*brainscore.models.__path__, str(own)])
    root = brainscore._plugins._plugin_root
    monkeypatch.setattr(brainscore._plugins, '_plugin_root', lambda package, folder: (
        own if (package, folder) == ('brainscore', 'models') else root(package, folder)))

    def write(plugin, keys):
        (own / plugin).mkdir()
        (own / plugin / '__init__.py').write_text(''.join(READER.format(key=key) for key in keys))
    return write


@pytest.fixture
def all_loaded():
    """Every identifier of the real models folder marked as loaded, as in the full run."""
    marked = [key for key in REAL_MODELS if not dict.__contains__(model_registry, key)]
    assert len(REAL_MODELS) > 50
    for key in marked:
        dict.__setitem__(model_registry, key, None)
    yield
    for key in marked:
        dict.__delitem__(model_registry, key)


def test_an_identifier_in_two_packages_is_an_error_that_names_both(tmp_path, named, own_models, all_loaded):
    own_models('lab_one', ['lab-shared'])
    _package(tmp_path, 'my_lab', {'copy': READER.format(key='lab-shared')})
    named('my_lab')
    with pytest.raises(LoadError, match="'lab-shared' is registered in more than one package: "
                                        'brainscore/models/lab_one, my_lab/models/copy'):
        brainscore.load_model('lab-shared')


def test_an_identifier_in_two_packages_gives_the_same_error_in_the_listings(tmp_path, named, own_models,
                                                                            all_loaded):
    own_models('lab_one', ['lab-shared'])
    _package(tmp_path, 'my_lab', {'copy': READER.format(key='lab-shared')})
    _package(tmp_path, 'broken_lab', {'other': READER.format(key='lab-reader')})
    (tmp_path / 'my_lab' / 'tools' / 'tool').mkdir(parents=True)
    (tmp_path / 'my_lab' / 'tools' / 'tool' / '__init__.py').write_text("tool_registry['lab-tool'] = None\n")
    (tmp_path / 'broken_lab' / 'tools' / 'tool').mkdir(parents=True)
    (tmp_path / 'broken_lab' / 'tools' / 'tool' / '__init__.py').write_text("tool_registry['lab-tool'] = None\n")
    named('my_lab', 'broken_lab')
    with pytest.raises(LoadError) as loaded:
        brainscore.load_model('lab-shared')
    with pytest.raises(LoadError) as listed:
        brainscore.list_models()
    assert str(listed.value) == str(loaded.value)
    with pytest.raises(LoadError, match="'lab-tool' is registered in more than one package: my_lab/tools/tool, "
                                        'broken_lab/tools/tool'):
        brainscore.list_tools()


def test_an_outside_identifier_of_a_vision_model_is_the_same_error_in_load_and_list(tmp_path, named):
    vision = brainscore._plugins._registered('brainscore_vision', 'models', 'model_registry')
    key = next(key for key in sorted(vision) if key not in REAL_MODELS)
    _package(tmp_path, 'my_lab', {'copy': READER.format(key=key)})
    named('my_lab')
    with pytest.raises(LoadError, match=re.escape(f"'{key}' is registered in more than one package: "
                                                  f'my_lab/models/copy, brainscore_vision/models/{vision[key][0]}')):
        brainscore.load_model(key)
    with pytest.raises(LoadError) as listed:
        brainscore.list_models()
    assert f"'{key}' is registered in more than one package: my_lab/models/copy, brainscore_vision" in str(listed.value)
    assert 'my_lab' not in sys.modules


def test_the_second_identifier_of_a_folder_loaded_before_is_still_the_error_that_names_both(
        tmp_path, named, own_models, all_loaded):
    """A brainscore folder registers 'pair-first' and 'pair-second'; an outside package also has 'pair-second'.
    Loading the first, then the second, never gives one of the two silently."""
    own_models('lab_pair', ['pair-first', 'pair-second'])
    _package(tmp_path, 'my_lab', {'copy': READER.format(key='pair-second')})
    named('my_lab')
    for key in ('pair-first', 'pair-second'):
        with pytest.raises(LoadError, match="'pair-second' is registered in more than one package: "
                                            'brainscore/models/lab_pair, my_lab/models/copy'):
            brainscore.load_model(key)
    assert not dict.__contains__(model_registry, 'pair-second')


def test_a_named_package_that_is_not_found_stops_only_a_whole_list(tmp_path, named):
    _package(tmp_path, 'my_lab', {'reader': READER.format(key='my-lab-reader')})
    named('no_such_lab', 'my_lab')
    assert brainscore.load_model('my-lab-reader').identifier == 'my-lab-reader'
    with pytest.raises(LoadError, match="the package 'no_such_lab' names itself in the entry point group"):
        brainscore.list_models()
    with pytest.raises(LoadError, match="no_such_lab"):
        list(model_registry)


@pytest.mark.parametrize('wrong', ['no_such_lab.plugins', '.relative'])
def test_an_entry_point_name_that_python_cannot_find_stops_only_a_whole_list(wrong, tmp_path, named):
    _package(tmp_path, 'my_lab', {'reader': READER.format(key='my-lab-reader')})
    named(wrong, 'my_lab')
    assert brainscore.load_model('my-lab-reader').identifier == 'my-lab-reader'
    assert 'chance-baseline' in model_registry          # a model of brainscore
    with pytest.raises(LoadError, match=f"the package '{wrong}' names itself"):
        brainscore.list_models()


def test_a_dotted_entry_point_name_runs_no_code_of_its_parent(tmp_path, named):
    (tmp_path / 'raising_lab').mkdir()
    (tmp_path / 'raising_lab' / '__init__.py').write_text("raise RuntimeError('the parent ran')\n")
    _package(tmp_path, 'my_lab', {'reader': READER.format(key='my-lab-reader')})
    named('raising_lab.plugins', 'my_lab')
    assert 'vjepa1-vitl' in model_registry
    assert brainscore.load_model('my-lab-reader').identifier == 'my-lab-reader'
    with pytest.raises(LoadError, match="a top-level package name"):
        brainscore.list_models()
    assert 'raising_lab' not in sys.modules

def test_a_plugin_that_fails_to_import_is_an_error_only_for_its_identifiers(tmp_path, named):
    _package(tmp_path, 'broken_lab', {'bad': "from brainscore import model_registry\n"
                                             "model_registry['broken-reader'] = lambda: None\n"
                                             "raise ImportError('a missing dependency')\n"})
    _package(tmp_path, 'my_lab', {'reader': READER.format(key='my-lab-reader')})
    named('broken_lab', 'my_lab')
    assert brainscore.load_model('my-lab-reader').identifier == 'my-lab-reader'
    with pytest.raises(LoadError, match='the plugin broken_lab.models.bad failed to import'):
        brainscore.load_model('broken-reader')


def test_import_brainscore_reads_no_entry_point_and_imports_no_outside_package():
    code = ('import importlib.metadata as m\n'
            'def refuse(*a, **k): raise AssertionError("entry points read at import")\n'
            'm.entry_points = refuse\n'
            'import sys, brainscore\n'
            'assert not [n for n in sys.modules if n.startswith("my_lab")]\n')
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_the_linter_checks_a_plugin_folder_of_an_outside_package(tmp_path):
    from brainscore.lint import lint
    _package(tmp_path, 'my_lab', {'reader': READER.format(key='my-lab-reader')})
    (tmp_path / 'my_lab' / 'models' / 'reader' / 'test.py').write_text('')
    assert lint([tmp_path / 'my_lab' / 'models' / 'reader']) == []
    (tmp_path / 'my_lab' / 'models' / 'reader' / '__init__.py').write_text(
        "from brainscore import model_registry\nfor key in ['a']:\n    model_registry[key] = None\n")
    assert any('11.4' in finding for finding in lint([tmp_path / 'my_lab' / 'models' / 'reader']))


MISSING = ("from brainscore import model_registry\n"
           "model_registry['{key}'] = lambda: None\n"
           "import a_package_that_is_not_installed\n")


def _old_text(name, error):
    return (f'the plugin {name} failed to import ({error}); nothing it registers is loaded. Repair its import: '
            f'run `python -c "import {name}"` to see the error.')


def test_a_plugin_of_brainscore_with_an_absent_package_names_its_requirements_file(tmp_path, own_models):
    own_models('lab_one', [])
    folder = tmp_path / 'own' / 'models' / 'lab_one'
    (folder / '__init__.py').write_text(MISSING.format(key='lab-absent'))
    (folder / 'requirements.txt').write_text('a_package_that_is_not_installed\n')
    with pytest.raises(LoadError) as raised:
        brainscore._plugins._import_plugin('brainscore', 'models', 'lab_one', (model_registry,))
    assert str(raised.value) == (
        "the plugin brainscore.models.lab_one failed to import: it needs the package "
        "'a_package_that_is_not_installed', which is not installed; nothing it registers is loaded. Install the "
        f"packages that the plugin lists: `pip install -r {shlex.quote(str(folder / 'requirements.txt'))}`.")
    assert isinstance(raised.value.__cause__, ModuleNotFoundError)
    assert not dict.__contains__(model_registry, 'lab-absent')


def test_an_outside_plugin_with_an_absent_package_gives_a_command_that_the_shell_reads(tmp_path, named, monkeypatch):
    root = tmp_path / 'a folder'
    root.mkdir()
    monkeypatch.syspath_prepend(str(root))
    _package(root, 'broken_lab', {'bad': MISSING.format(key='broken-absent')})
    requirements = root / 'broken_lab' / 'models' / 'bad' / 'requirements.txt'
    requirements.write_text('a_package_that_is_not_installed\n')
    named('broken_lab')
    with pytest.raises(LoadError, match='the plugin broken_lab.models.bad failed to import') as raised:
        brainscore.load_model('broken-absent')
    command = re.search(r'`(pip install -r .*)`', str(raised.value)).group(1)
    assert shlex.split(command) == ['pip', 'install', '-r', str(requirements)]


SECRET = 'https://someone:hunter2@host.example/x.whl?X-Amz-Signature=0123abcd'


@pytest.mark.parametrize('text, requirements, error', [
    (f"raise ImportError('get it from {SECRET}')\n", True, 'ImportError'),
    (f"raise ModuleNotFoundError('get it from {SECRET}')\n", False, 'ModuleNotFoundError'),
    (f"from brainscore import LoadError\nraise LoadError('get it from {SECRET}')\n", False, 'LoadError'),
    ("import a_package_that_is_not_installed\n", False,
     "ModuleNotFoundError: No module named 'a_package_that_is_not_installed'"),
])
def test_an_import_error_gives_its_class_and_the_absent_module_and_no_other_text(
        tmp_path, own_models, text, requirements, error):
    own_models('lab_one', [])
    folder = tmp_path / 'own' / 'models' / 'lab_one'
    (folder / '__init__.py').write_text(text)
    if requirements:
        (folder / 'requirements.txt').write_text('a_package\n')
    with pytest.raises(LoadError) as raised:
        brainscore._plugins._import_plugin('brainscore', 'models', 'lab_one', (model_registry,))
    assert str(raised.value) == _old_text('brainscore.models.lab_one', error)
    assert type(raised.value.__cause__).__name__ == error.partition(':')[0]


@pytest.mark.parametrize('kind', ['LoadError', 'ImportError'])
def test_a_load_and_a_whole_list_of_an_outside_plugin_that_fails_copy_no_text_of_its_error(tmp_path, named, kind):
    _package(tmp_path, 'broken_lab', {'bad': "from brainscore import LoadError, model_registry\n"
                                             "model_registry['broken-secret'] = lambda: None\n"
                                             f"raise {kind}('get it from {SECRET}')\n"})
    named('broken_lab')
    for ask in (lambda: brainscore.load_model('broken-secret'),
                lambda: brainscore._plugins._import_plugins('models', package='broken_lab', registries=(model_registry,))):
        with pytest.raises(LoadError) as raised:
            ask()
        assert f'the plugin broken_lab.models.bad failed to import ({kind}); nothing' in str(raised.value)
        for secret in ('someone', 'hunter2', 'host.example', 'X-Amz', '0123abcd'):
            assert secret not in str(raised.value)
        cause = raised.value.__cause__
        assert SECRET in str(cause) or SECRET in str(cause.__cause__)


LATE = '''
from brainscore import model_registry


def _load():
    import a_package_that_is_not_installed


model_registry[{key!r}] = {factory}
'''


@pytest.mark.parametrize('requirements', [True, False])
def test_a_factory_that_imports_an_absent_package_late_gives_a_load_error_with_the_next_step(
        tmp_path, own_models, requirements):
    own_models('lab_late', [])
    folder = tmp_path / 'own' / 'models' / 'lab_late'
    (folder / '__init__.py').write_text(LATE.format(key='lab-late', factory='_load'))
    if requirements:
        (folder / 'requirements.txt').write_text('a_package_that_is_not_installed\n')
    try:
        with pytest.raises(LoadError) as raised:
            brainscore.load_model('lab-late')
    finally:
        # Removed before the test ends: the installed-package run refuses a brainscore module outside the wheel.
        sys.modules.pop('brainscore.models.lab_late', None)
        if dict.__contains__(model_registry, 'lab-late'):
            dict.__delitem__(model_registry, 'lab-late')
        model_registry._sources.pop('lab-late', None)
    needs = "'lab-late' can't load: it needs the package 'a_package_that_is_not_installed', which is not installed. "
    listed = folder / 'requirements.txt'
    assert str(raised.value) == needs + (
        f'Install the packages that the plugin lists: `pip install -r {shlex.quote(str(listed))}`.' if requirements else
        f"Next step: install 'a_package_that_is_not_installed' in this environment, and list it in {listed} if the "
        f"plugin is yours.")
    assert isinstance(raised.value.__cause__, ModuleNotFoundError)


@pytest.mark.parametrize('error, expected, text', [
    (ModuleNotFoundError("No module named 'brainscore.no_such'", name='brainscore.no_such'), ModuleNotFoundError,
     "No module named 'brainscore.no_such'"),
    (ModuleNotFoundError(f'install it from {SECRET}', name='vonenet.vonenet'), LoadError,
     "'own-late' can't load: it needs the package 'vonenet.vonenet', which is not installed. Next step: install "
     "'vonenet' in this environment."),
    *((error, LoadError, "'own-late' can't load: it needs a package (the error above names it), which is not "
                         "installed. Next step: install it in this environment.")
      for error in (ModuleNotFoundError(f'install it from {SECRET}'), ModuleNotFoundError('absent', name=SECRET),
                    ModuleNotFoundError(f"No module named '{SECRET}'"), ModuleNotFoundError('absent', name='a b')))],
    ids=['of brainscore', 'a name', 'no name', 'an address as name', 'an address as module', 'no identifier'])
def test_an_absent_module_of_brainscore_stays_and_no_text_of_a_plugin_is_copied(error, expected, text):
    def late():
        raise error
    model_registry['own-late'] = late
    try:
        with pytest.raises(expected) as raised:
            brainscore.load_model('own-late')
    finally:
        del model_registry['own-late']
    assert str(raised.value) == text


def test_an_outside_factory_registered_as_a_lambda_gets_the_install_command(tmp_path, named, monkeypatch):
    root = tmp_path / 'a folder'
    root.mkdir()
    monkeypatch.syspath_prepend(str(root))
    _package(root, 'broken_lab', {'late': LATE.format(key='broken-late', factory='lambda: _load()')})
    requirements = root / 'broken_lab' / 'models' / 'late' / 'requirements.txt'
    requirements.write_text('a_package_that_is_not_installed\n')
    named('broken_lab')
    with pytest.raises(LoadError) as raised:
        brainscore.load_model('broken-late')
    assert re.search(r'__init__\.py:\d+$', model_registry._sources['broken-late'])     # the file:line form
    command = re.search(r'`(pip install -r .*)`', str(raised.value)).group(1)
    assert shlex.split(command) == ['pip', 'install', '-r', str(requirements)]
