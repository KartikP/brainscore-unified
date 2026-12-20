"""Plugins of an outside package that names itself in the entry point group ``brainscore.plugins``: found by the
same text search, imported only when one of its identifiers is asked for, listed with the package as source."""
import importlib.metadata
import re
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
