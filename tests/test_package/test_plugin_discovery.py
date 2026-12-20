"""A plugin folder registers on request: the folder whose ``__init__.py`` has the registry line of
an identifier is imported when that identifier is asked for, and no other.

A synthetic package in a temporary directory holds a kind folder ``models`` with a good plugin, a
broken one, a folder whose name starts with ``_`` and a plain helper module. The model registry
reads that package for the time of a test.
"""
import sys
from types import SimpleNamespace

import pytest

import brainscore

pytestmark = pytest.mark.unit

PACKAGE = 'pluginrequestfake'


@pytest.fixture
def fake_package(tmp_path, monkeypatch):
    def plugin(name, body):
        folder = tmp_path / PACKAGE / 'models' / name
        folder.mkdir(parents=True)
        (folder / '__init__.py').write_text(body)
    (tmp_path / PACKAGE).mkdir()
    (tmp_path / PACKAGE / '__init__.py').write_text('')
    plugin('good', "from brainscore import model_registry\n"
                   "model_registry['discovery-good'] = lambda: 'good'\n")
    plugin('broken', "from brainscore import model_registry\n"
                     "def build():\n    return 'partial'\n"
                     "model_registry['discovery-partial'] = build\n"
                     "model_registry['discovery-partial-lambda'] = lambda: 'partial'\n"
                     "import a_module_that_does_not_exist_here\n")
    plugin('_private', 'raise RuntimeError("a folder starting with _ is not a plugin")\n')
    (tmp_path / PACKAGE / 'models' / '__init__.py').write_text('')
    (tmp_path / PACKAGE / 'models' / 'helper.py').write_text('raise RuntimeError("a module is not a plugin")\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(brainscore.model_registry, '_package', PACKAGE)
    monkeypatch.setattr(brainscore.model_registry, '_complete', False)
    yield tmp_path / PACKAGE / 'models'
    for name in [name for name in sys.modules if name.startswith(PACKAGE)]:
        del sys.modules[name]
    for key in ('discovery-good', 'discovery-twice'):
        if dict.__contains__(brainscore.model_registry, key):
            del brainscore.model_registry[key]


def _imported():
    return sorted(name for name in sys.modules if name.startswith(f'{PACKAGE}.models.'))


def test_asking_for_an_identifier_imports_only_its_folder(fake_package):
    assert _imported() == []
    assert 'discovery-good' in brainscore.model_registry
    assert brainscore.model_registry['discovery-good']() == 'good'
    assert _imported() == [f'{PACKAGE}.models.good']
    assert 'discovery-absent' not in brainscore.model_registry      # on no line: nothing imported
    assert _imported() == [f'{PACKAGE}.models.good']


def test_a_broken_folder_raises_with_its_cause_when_asked_and_leaves_no_entry(fake_package):
    with pytest.raises(brainscore.LoadError, match=rf'{PACKAGE}\.models\.broken.*a_module_that_does_not_exist_here'):
        brainscore.model_registry['discovery-partial']
    assert not dict.__contains__(brainscore.model_registry, 'discovery-partial')          # a factory of the folder
    assert not dict.__contains__(brainscore.model_registry, 'discovery-partial-lambda')   # a statement in it
    assert 'discovery-good' in brainscore.model_registry                                 # other plugins still load


def test_a_listing_shows_the_identifiers_of_a_broken_folder(fake_package):
    listed = set(brainscore._listing(brainscore.model_registry).identifier)
    assert {'discovery-good', 'discovery-partial', 'discovery-partial-lambda'} <= listed
    assert _imported() == []                                         # a listing imports nothing


def test_importing_every_plugin_skips_private_folders_and_modules_and_names_a_broken_one(fake_package):
    with pytest.raises(brainscore.LoadError, match=rf'{PACKAGE}\.models\.broken'):
        brainscore._plugins._import_plugins('models', package=PACKAGE, registries=brainscore._REGISTRIES)
    assert f'{PACKAGE}.models.good' in sys.modules
    assert f'{PACKAGE}.models._private' not in sys.modules
    assert f'{PACKAGE}.models.helper' not in sys.modules


def test_an_identifier_on_lines_of_two_folders_is_refused(fake_package):
    for name in ('one', 'two'):
        (fake_package / name).mkdir()
        (fake_package / name / '__init__.py').write_text(
            "from brainscore import model_registry\nmodel_registry['discovery-twice'] = lambda: 1\n")
    with pytest.raises(brainscore.LoadError, match='more than one plugin folder.*one, two'):
        brainscore.model_registry['discovery-twice']


def test_a_line_that_its_import_does_not_register_is_refused(fake_package):
    (fake_package / 'hidden').mkdir()
    (fake_package / 'hidden' / '__init__.py').write_text(
        "from brainscore import model_registry\nif False:\n    model_registry['discovery-hidden'] = 1\n")
    with pytest.raises(brainscore.LoadError, match='registered no'):
        brainscore.model_registry['discovery-hidden']


def test_the_not_found_message_needs_no_parent_edit():
    message = str(brainscore._not_found('Model', 'x', 'unified', 'models'))
    assert 'registers the identifiers on the registry lines of its __init__.py' in message
    assert 'add' not in message.split('registries.')[1].split('A folder')[0]
    assert "from . import" not in message


@pytest.fixture
def old_registries(monkeypatch):
    """Stand-ins for the old registries: vision does not know the identifier, language does."""
    import brainscore_language
    import brainscore_vision
    from brainscore_core.plugin_management.import_plugin import PluginNotFoundError

    def unknown(identifier):
        raise PluginNotFoundError(identifier)
    monkeypatch.setattr(brainscore_vision, 'load_model', unknown)
    monkeypatch.setattr(brainscore_language, 'load_model', lambda identifier: f'old {identifier}')


def test_load_model_does_not_fall_back_past_a_broken_unified_folder(fake_package, old_registries):
    for identifier in ('discovery-partial', 'unified/discovery-partial'):
        with pytest.raises(brainscore.LoadError, match='a_module_that_does_not_exist_here'):
            brainscore.load_model(identifier)
    assert brainscore.load_model('legacy/discovery-partial') == 'old discovery-partial'
    assert brainscore.load_model('other-id') == 'old other-id'          # on no unified line: the fallback


def test_a_name_in_both_registries_loads_unified_unless_legacy_is_asked(monkeypatch, old_registries):
    unified = SimpleNamespace(identifier='overlap-id')
    monkeypatch.setitem(brainscore.model_registry, 'overlap-id', lambda: unified)
    assert brainscore.load_model('overlap-id') is unified
    assert brainscore.load_model('unified/overlap-id') is unified
    assert brainscore.load_model('legacy/overlap-id') == 'old overlap-id'
    with pytest.raises(KeyError, match="'other-id' not found in the unified"):
        brainscore.load_model('unified/other-id')          # no fallback to an old registry
    import brainscore_language
    import brainscore_vision
    monkeypatch.setattr(brainscore_language, 'load_model', brainscore_vision.load_model)    # neither knows it
    with pytest.raises(KeyError, match="'no-such-old-id' not found in vision or language registries"):
        brainscore.load_model('legacy/no-such-old-id')     # unified is not searched


def test_a_registration_from_another_package_loads(monkeypatch):
    theirs = SimpleNamespace(identifier='from-another-package')
    monkeypatch.setitem(brainscore.model_registry, 'from-another-package', lambda: theirs)
    assert brainscore.load_model('from-another-package') is theirs
    assert 'from-another-package' in set(brainscore.list_models().identifier)


def test_a_deleted_entry_of_an_imported_folder_stays_absent_and_can_be_replaced(fake_package, monkeypatch):
    assert 'discovery-good' in brainscore.model_registry                # imports the folder
    del brainscore.model_registry['discovery-good']
    assert 'discovery-good' not in brainscore.model_registry            # no import again, no error
    monkeypatch.setitem(brainscore.model_registry, 'discovery-good', lambda: 'replaced')
    assert brainscore.model_registry['discovery-good']() == 'replaced'


def test_reading_the_local_assets_imports_every_data_folder(monkeypatch):
    from brainscore.data import local
    calls = []
    monkeypatch.setattr(brainscore._plugins, '_import_plugins', lambda *folders, **kwargs: calls.append(folders))
    assert 'an-asset-no-folder-declares' not in local._Assets()
    assert calls == [('data',)]
    monkeypatch.undo()
    assert 'things-images' in local.REGISTRY      # declared by brainscore/data/cneuromod/__init__.py


def test_a_data_folder_that_fails_to_import_stops_only_what_needs_it(monkeypatch, caplog):
    from brainscore.data import local

    def fail(*folders, **kwargs):
        raise brainscore.LoadError('the plugin brainscore.data.broken failed to import')
    monkeypatch.setattr(brainscore._plugins, '_import_plugins', fail)
    monkeypatch.setattr(local, 'REGISTRY', local._Assets())
    local.check_benchmark_assets('another-benchmark')           # as score() does first: a warning only
    assert 'brainscore.data.broken' in caplog.text
    with pytest.raises(brainscore.LoadError, match='brainscore.data.broken'):
        local.path('an-asset-of-the-broken-folder')


class _Stated(brainscore.Subject):
    identifier = 'stated-model'
    in_channels = {'text'}
    out_channels = set()

    def participate(self, session):
        pass


class _Benchmark:
    identifier = 'stated-benchmark'
    required_input_channels = {'text'}
    requested_output_channels = set()

    def __call__(self, subject):
        from brainscore_core.metrics import Score
        return Score(0.5)


def test_a_score_states_the_plain_identifier_and_the_registry_however_the_model_is_given(monkeypatch):
    import brainscore_language
    import brainscore_vision
    from brainscore_core.plugin_management.import_plugin import PluginNotFoundError

    def unknown(identifier):
        raise PluginNotFoundError(identifier)
    monkeypatch.setattr(brainscore_vision, 'load_model', unknown)
    monkeypatch.setattr(brainscore_language, 'load_model', lambda identifier: _Stated())
    monkeypatch.setitem(brainscore.model_registry, 'stated-model', _Stated)
    monkeypatch.setattr(brainscore, 'load_benchmark', lambda identifier: _Benchmark())
    stated = {}
    for given in ('stated-model', 'unified/stated-model', 'legacy/stated-model'):
        for model in (given, brainscore.load_model(given)):
            result = brainscore.score(model, 'stated-benchmark', check_mem=False)
            stated.setdefault(given, set()).add((result.attrs['model_identifier'], result.attrs['subject_source']))
    assert stated == {'stated-model': {('stated-model', 'unified')},
                      'unified/stated-model': {('stated-model', 'unified')},
                      'legacy/stated-model': {('stated-model', 'language')}}
    assert brainscore.score(_Stated(), 'stated-benchmark', check_mem=False).attrs['subject_source'] is None
    # A legacy subject whose own identifier differs from the name it was loaded by states that name.
    other = type('Other', (_Stated,), {'identifier': 'its-own-name'})
    monkeypatch.setattr(brainscore_language, 'load_model', lambda identifier: other())
    for model in ('legacy/loaded-name', brainscore.load_model('legacy/loaded-name')):
        assert brainscore.score(model, 'stated-benchmark', check_mem=False).attrs['model_identifier'] == 'loaded-name'


def test_a_bare_registry_name_is_a_plain_identifier():
    """``'legacy'`` and ``'unified'`` without a slash name no registry: a score states them as they were given."""
    for name in ('legacy', 'unified'):
        assert brainscore._stamp_subject(None, _Stated(), name) == name
    assert brainscore._stamp_subject(None, _Stated(), 'legacy/stated-model') == 'stated-model'
    assert brainscore._stamp_subject(None, _Stated(), 'unified/stated-model') == 'stated-model'


def test_a_registry_line_in_a_comment_or_a_text_is_not_a_line():
    text = ("# model_registry['in-a-comment'] = 1\n'''model_registry[\"in-a-text\"] = 1'''\n"
            "my_model_registry['other-name'] = 1\nmodel_registry['real'] = lambda: 1\n")
    assert brainscore._plugins._registry_lines(text, 'model_registry') == ['real']
    assert brainscore._plugins._registry_lines('model_registry[ "broken" ] = (', 'model_registry') == ['broken']


def test_an_outside_registration_of_a_key_on_a_folder_line_is_refused_before_the_folder_was_asked(fake_package):
    assert _imported() == []
    with pytest.raises(ValueError, match='already registered'):
        brainscore.model_registry['discovery-good'] = lambda: 'shadow'
    assert brainscore.model_registry['discovery-good']() == 'good'


def test_a_whole_read_names_every_broken_folder(fake_package):
    (fake_package / 'broken_too').mkdir()
    (fake_package / 'broken_too' / '__init__.py').write_text('import another_module_that_does_not_exist\n')
    with pytest.raises(brainscore.LoadError) as failed:
        brainscore._plugins._import_plugins('models', package=PACKAGE, registries=brainscore._REGISTRIES)
    assert 'models.broken ' in str(failed.value) and 'models.broken_too ' in str(failed.value)


def test_a_failed_folder_leaves_no_local_asset(fake_package):
    from brainscore.data import local
    (fake_package / 'asset_then_error').mkdir()
    (fake_package / 'asset_then_error' / '__init__.py').write_text(
        "from brainscore.data import local\n"
        "local.register(local.LocalAsset(name='discovery-asset', kind='stimuli', why_local='w', source='s', "
        "obtain='o'))\nimport a_module_that_does_not_exist_here\n")
    for attempt in range(2):            # the second attempt raises the same cause, not 'already declared'
        with pytest.raises(brainscore.LoadError, match='a_module_that_does_not_exist_here'):
            brainscore._plugins._import_plugin(PACKAGE, 'models', 'asset_then_error', brainscore._REGISTRIES)
        assert not dict.__contains__(local.REGISTRY, 'discovery-asset')


def test_an_unreachable_line_of_an_imported_folder_is_refused(fake_package):
    (fake_package / 'half').mkdir()
    (fake_package / 'half' / '__init__.py').write_text(
        "from brainscore import model_registry\nmodel_registry['discovery-ok'] = lambda: 1\n"
        "if False:\n    model_registry['discovery-unreachable'] = lambda: 2\n")
    assert 'discovery-ok' in brainscore.model_registry                   # imports the folder
    with pytest.raises(brainscore.LoadError, match='registered no'):
        'discovery-unreachable' in brainscore.model_registry
    del brainscore.model_registry['discovery-ok']


def test_the_local_assets_answer_get_copy_and_equality_after_reading_every_data_folder(monkeypatch):
    from brainscore.data import local
    calls = []
    monkeypatch.setattr(brainscore._plugins, '_import_plugins', lambda *folders, **kwargs: calls.append(folders))
    for read in (lambda assets: assets.get('x'), lambda assets: assets.copy(), lambda assets: assets == {},
                 lambda assets: assets | {}):
        read(local._Assets())
    assert calls == [('data',)] * 4


def test_the_na_score_states_the_plain_identifier_and_the_registry(monkeypatch):
    class Refusing(_Stated):
        identifier = 'refusing-model'
        in_channels = {'vision:image'}
    monkeypatch.setitem(brainscore.model_registry, 'refusing-model', Refusing)
    monkeypatch.setattr(brainscore, 'load_benchmark', lambda identifier: _Benchmark())
    result = brainscore.score('unified/refusing-model', 'stated-benchmark', check_mem=False)
    assert result.attrs['status'] == 'N/A'
    assert (result.attrs['model_identifier'], result.attrs['subject_source']) == ('refusing-model', 'unified')


def test_a_rolled_back_key_is_not_a_key_deleted_on_purpose(fake_package):
    with pytest.raises(brainscore.LoadError):
        brainscore.model_registry['discovery-partial']
    assert 'discovery-partial' not in brainscore.model_registry._deleted
    brainscore.model_registry._deleted.add('x')
    saved = dict(dict.items(brainscore.model_registry)), dict(brainscore.model_registry._sources)
    brainscore.model_registry.clear()
    assert not brainscore.model_registry._deleted
    dict.update(brainscore.model_registry, saved[0])
    brainscore.model_registry._sources.update(saved[1])
