"""``python -m brainscore.new``: it makes a plugin folder from a template, or refuses and changes nothing."""
from pathlib import Path

import pytest

import brainscore
from brainscore import new

TEMPLATES = Path(__file__).parents[2] / 'templates'           # the copy beside the tests, also when installed
# ``python -m brainscore.new`` reads the templates beside the brainscore package: only a checkout has them, and the
# kind folders of a checkout hold the conftest.py of the offline run. The setup job of GitHub runs these tests.
CHECKOUT = (Path(brainscore.__file__).resolve().parents[1] / 'templates').is_dir()
NEEDS_CHECKOUT = pytest.mark.skipif(not CHECKOUT, reason='needs a checkout of unified (templates beside the '
                                                         'package); the setup job of GitHub runs it')


@pytest.fixture
def package(tmp_path):
    (tmp_path / 'mylab').mkdir()
    (tmp_path / 'mylab' / '__init__.py').touch()
    return tmp_path / 'mylab'


@NEEDS_CHECKOUT
def test_the_command_makes_the_folder_with_the_identifier_and_prints_the_next_steps(package, capsys):
    assert new.main(['metric', 'my-metric', '--package', str(package)]) == 0
    folder = package / 'metrics' / 'my_metric'
    assert (package / 'metrics' / '__init__.py').is_file()
    assert "metric_registry['my-metric'] = MyMetricMetric" in (folder / '__init__.py').read_text()
    assert "load_metric('my-metric')" in (folder / 'test.py').read_text()
    out = capsys.readouterr().out
    assert f'pytest {folder / "test.py"}' in out and 'Fill the TODO places:' in out
    assert '[project.entry-points."brainscore.plugins"]\nmylab = "mylab"' in out
    assert not [path for path in package.rglob('.*') if path.name.endswith('.new')]


@NEEDS_CHECKOUT
def test_the_pyproject_lines_are_not_printed_when_they_are_there(package, capsys):
    (package.parent / 'pyproject.toml').write_text('[project.entry-points."brainscore.plugins"]\nmylab = "mylab"\n')
    new.main(['tool', 'my-tool', '--package', str(package)])
    assert 'brainscore.plugins' not in capsys.readouterr().out


@pytest.mark.parametrize('identifier', ['', '1-model', '_hidden', '---', "dog's", 'back\\slash', 'two\nlines',
                                        'a "quote"', 'with space', 'legacy/my-model', 'unified/my-model', ':a'])
def test_an_identifier_outside_the_rule_is_refused_before_any_write(identifier, package):
    with pytest.raises(SystemExit, match="use only letters, digits and '.', '_', '-', '[+]', ':', and start with a letter"):
        new.make('model', identifier, package=package, templates=TEMPLATES)
    assert list(package.iterdir()) == [package / '__init__.py']


def test_a_keyword_gives_no_valid_folder_name(package):
    with pytest.raises(SystemExit, match='no valid folder name'):
        new.make('model', 'class', package=package, templates=TEMPLATES)


def test_an_identifier_with_a_dot_and_a_plus_makes_a_plugin_that_compiles(package):
    folder = new.make('model', 'my-model+v1.2', package=package, templates=TEMPLATES)
    for path in folder.rglob('*.py'):
        compile(path.read_text(), str(path), 'exec')
    assert "'my-model+v1.2'" in (folder / '__init__.py').read_text()


def test_a_colon_after_the_first_letter_is_kept_in_the_identifier_and_is_an_underscore_in_the_folder(package):
    folder = new.make('model', 'vit_base:in1k', package=package, templates=TEMPLATES)
    assert folder.name == 'vit_base_in1k'
    assert "model_registry['vit_base:in1k']" in (folder / '__init__.py').read_text()
    for path in folder.rglob('*.py'):
        compile(path.read_text(), str(path), 'exec')

def test_a_hidden_folder_of_another_owner_with_the_old_build_name_is_kept(package):
    (package / 'models' / '.abc.new').mkdir(parents=True)
    (package / 'models' / '.abc.new' / 'theirs.txt').write_text('theirs')
    new.make('model', 'abc', package=package, templates=TEMPLATES)
    assert (package / 'models' / '.abc.new' / 'theirs.txt').read_text() == 'theirs'
    assert sorted(path.name for path in (package / 'models').iterdir()) == ['.abc.new', '__init__.py', 'abc']


def test_a_target_made_during_the_build_is_kept_and_refused(package, monkeypatch):
    copy = new.shutil.copytree

    def copy_then_other_command(source, destination, **arguments):
        copy(source, destination, **arguments)
        (package / 'models' / 'abc').mkdir()
        (package / 'models' / 'abc' / 'theirs.py').write_text('theirs')
    monkeypatch.setattr(new.shutil, 'copytree', copy_then_other_command)
    with pytest.raises(SystemExit, match='exists now'):
        new.make('model', 'abc', package=package, templates=TEMPLATES)
    assert [path.name for path in (package / 'models' / 'abc').iterdir()] == ['theirs.py']
    assert sorted(path.name for path in (package / 'models').iterdir()) == ['__init__.py', 'abc']


def test_a_folder_that_exists_is_refused_and_left_as_it_is(package):
    (package / 'tools' / 'my_tool').mkdir(parents=True)
    (package / 'tools' / 'my_tool' / 'mine.py').write_text('mine')
    with pytest.raises(SystemExit, match='exists'):
        new.make('tool', 'my-tool', package=package, templates=TEMPLATES)
    assert [path.name for path in (package / 'tools' / 'my_tool').iterdir()] == ['mine.py']


def test_a_folder_name_of_a_module_beside_it_is_refused(package):
    (package / 'data').mkdir()
    (package / 'data' / 'local.py').write_text('mine')
    with pytest.raises(SystemExit, match='local.py exists: a folder local/ beside it would hide that module'):
        new.make('data', 'local', package=package, templates=TEMPLATES)
    assert sorted(path.name for path in (package / 'data').iterdir()) == ['local.py']


def test_an_identifier_registered_in_brainscore_is_refused(package):
    with pytest.raises(SystemExit, match="'chance-baseline' is taken: chance-baseline in brainscore/models/"):
        new.make('model', 'chance-baseline', package=package, templates=TEMPLATES)


def test_an_identifier_registered_in_a_domain_package_is_refused(package):
    vision = brainscore._plugins._registered('brainscore_vision', 'metrics', 'metric_registry')
    if not vision:
        pytest.skip('brainscore_vision is not installed')
    identifier = sorted(vision)[0]
    with pytest.raises(SystemExit, match=f'in brainscore_vision/metrics/{vision[identifier][0]}'):
        new.make('metric', identifier, package=package, templates=TEMPLATES)


def test_a_stop_during_the_build_leaves_no_folder(package, monkeypatch):
    def refuse(self, target):
        raise OSError('the disk is full')
    monkeypatch.setattr(Path, 'rename', refuse)
    with pytest.raises(OSError, match='the disk is full'):
        new.make('benchmark', 'my-benchmark', package=package, templates=TEMPLATES)
    monkeypatch.undo()
    assert [path.name for path in (package / 'benchmarks').iterdir()] == ['__init__.py']


def test_without_the_templates_of_a_checkout_the_error_says_so(package, tmp_path):
    with pytest.raises(SystemExit, match='needs a checkout of the unified repository'):
        new.make('model', 'my-model', package=package, templates=tmp_path / 'no-templates')


def test_the_data_template_registers_three_identifiers_from_one(package):
    folder = new.make('data', 'my-data', package=package, templates=TEMPLATES)
    text = (folder / '__init__.py').read_text()
    assert all(f"['{key}']" in text for key in ('my-data', 'my-data-stimuli', 'my-data-choices'))


@pytest.mark.parametrize('kind', ['benchmarks', 'metrics', 'data', 'tools', 'capabilities'])
def test_the_offline_run_collects_the_test_of_each_plugin_kind(kind):
    """The test.py of a new plugin of each kind runs in the offline tier, from source and when installed: the
    installed run names it from ``brainscore/<kind>/`` on, as a plugin test."""
    import tomllib
    from brainscore.validation.required_checks import plugin_nodeid
    from brainscore.validation.workspace import SUITES
    folder = f'brainscore/{kind}'
    root = Path(__file__).parents[2]
    assert folder in tomllib.loads((root / 'pyproject.toml').read_text())['tool']['pytest']['ini_options']['testpaths']
    assert folder in SUITES['unified']
    assert plugin_nodeid(f'/site-packages/{folder}/my_plugin/test.py') == f'{folder}/my_plugin/test.py'


@NEEDS_CHECKOUT
def test_each_plugin_kind_folder_of_a_checkout_holds_the_conftest_of_the_offline_run():
    root = Path(brainscore.__file__).resolve().parent
    assert [kind for kind in ('benchmarks', 'metrics', 'data', 'tools', 'capabilities')
            if not (root / kind / 'conftest.py').is_file()] == []


@pytest.mark.parametrize('kind', ['model', 'benchmark', 'metric', 'data', 'tool', 'capability'])
def test_the_links_of_a_new_folder_name_pages_that_exist_and_its_text_says_where_it_is(kind, package):
    """A template name inside the path of a page stays (wrap_your_model.md is not wrap_my_cnn.md), and no text asks
    to copy the folder to the place where the command wrote it."""
    import re
    folder = new.make(kind, 'my-cnn', package=package, templates=TEMPLATES)
    for path in folder.rglob('*'):
        if path.suffix in ('.py', '.md'):
            text = path.read_text()
            assert 'copy this folder' not in text, path
            for page in re.findall(r'docs/[\w/.-]+\.md', text):
                assert (TEMPLATES.parent / page).is_file(), f'{path.name} names {page}, which does not exist'
    if kind == 'model':
        assert 'docs/guides/wrap_your_model.md' in (folder / 'README.md').read_text()
        assert "model_registry['my-cnn']" in (folder / '__init__.py').read_text()


@pytest.mark.parametrize('input, channel, wrapper', [('image', 'vision:image', 'PytorchWrapper'), ('text', 'text', 'TextWrapper'),
                                                     ('audio', 'audio', 'AudioWrapper'), ('video', 'vision:video', 'VideoWrapper')])
def test_a_model_folder_is_made_for_each_input(package, input, channel, wrapper):
    folder = new.make('model', f'my-{input}', package=package, templates=TEMPLATES, input=input)
    assert sorted(path.name for path in folder.iterdir()) == ['README.md', '__init__.py', 'model.py', 'test.py']
    assert f'{wrapper}(' in (folder / 'model.py').read_text() and f"IDENTIFIER = 'my-{input}'" in (folder / 'model.py').read_text()
    assert f"'{channel}' in model.in_channels" in (folder / 'test.py').read_text()


def test_an_input_type_is_for_a_model_only(package):
    with pytest.raises(SystemExit, match='--input is for a model'):
        new.make('benchmark', 'abc', package=package, templates=TEMPLATES, input='text')
    assert not (package / 'benchmarks' / 'abc').exists()
