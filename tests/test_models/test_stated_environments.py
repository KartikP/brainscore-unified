"""A model plugin that needs package versions outside the coordinated environment states its environment.

The statement is the plugin folder's ``requirements.txt`` (what the model code needs; the load checks it) and
``requirements.lock`` (the rest of the environment it ran in, each version with its sha256). The checks here
read the coordinated pin from ``install/v2-constraints.txt`` and stand in other installed versions with
distribution records placed first on ``sys.path``; no weights are read and nothing is installed.
"""
import importlib
from pathlib import Path

import pytest
from packaging.requirements import Requirement

import brainscore
from brainscore import LoadError, model_registry
from brainscore.model_helpers.provenance import ProvenanceSubject, stated_environment

ROOT = Path(brainscore.__file__).parent
CONSTRAINTS = ROOT.parent / 'install' / 'v2-constraints.txt'
PLATFORM_BUILDS = {'torch', 'torchvision', 'torchaudio', 'torchcodec'}


def _lines(path):
    """Requirement lines of a pip file: continuations joined, comments and options dropped."""
    if not path.is_file():
        return []
    text = path.read_text().replace('\\\n', ' ')
    return [line.split('#')[0].strip() for line in text.splitlines() if line.split('#')[0].strip()]


def _name(text):
    return Requirement(text.split(' --')[0]).name.lower().replace('_', '-')


def _pinned():
    return {_name(line): line.split('==')[1] for line in _lines(CONSTRAINTS)}


def _conflicting(folder):
    """The requirements of a plugin folder that exclude the coordinated version of their package."""
    pinned = _pinned()
    found = []
    for line in _lines(folder / 'requirements.txt') + _lines(folder / 'requirements.lock'):
        requirement = Requirement(line.split(' --')[0])
        name = _name(line)
        if name in pinned and not requirement.specifier.contains(pinned[name], prereleases=True):
            found.append(requirement)
    return found


STATED = sorted(folder.name for folder in (ROOT / 'models').iterdir() if _conflicting(folder))


def _stand_in(tmp_path, monkeypatch, versions):
    """Installed versions as stated in ``versions``, found before the real ones."""
    for name, version in versions.items():
        record = tmp_path / f'{name.replace("-", "_")}-{version}.dist-info'
        record.mkdir()
        (record / 'METADATA').write_text(f'Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()


def test_the_omni_plugins_on_other_versions_are_found():
    """The guard sees the plugins it exists for (a plugin may be added; these stay)."""
    assert {'minicpm_o', 'lfm3_omni'} <= set(STATED)


@pytest.mark.parametrize('folder', STATED)
def test_a_conflicting_plugin_states_and_locks_its_environment(folder):
    folder = ROOT / 'models' / folder
    needed = _lines(folder / 'requirements.txt')
    assert needed and all(Requirement(line).specifier for line in needed), \
        f'{folder}/requirements.txt must state a version for each package the model needs'
    locked = _lines(folder / 'requirements.lock')
    assert locked, f'{folder} needs another version of a coordinated package, so it locks its environment'
    for line in locked:
        name = _name(line)
        assert '==' in line and '--hash=sha256:' in line, f'{line.split()[0]}: a lock line has a version and a hash'
        assert '+' not in line.split(' --')[0], f'{line.split()[0]}: a build tag binds the lock to a platform'
        assert name not in PLATFORM_BUILDS, f'{name} is a platform build: state its version in requirements.txt'


@pytest.mark.parametrize('folder', STATED)
def test_a_load_in_the_coordinated_environment_is_refused_before_any_download(folder, tmp_path, monkeypatch):
    conflicting = _conflicting(ROOT / 'models' / folder)
    pinned = _pinned()
    _stand_in(tmp_path, monkeypatch, {requirement.name: pinned[_name(str(requirement))]
                                      for requirement in conflicting})
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    monkeypatch.delenv('USE_FLAGOS', raising=False)
    identifiers = [identifier for identifier, factory in model_registry.items()
                   if getattr(factory, '__module__', '').startswith(f'brainscore.models.{folder}')]
    assert identifiers
    for identifier in identifiers:
        with pytest.raises(LoadError) as refused:
            model_registry[identifier]()
        message = str(refused.value)
        assert str(conflicting[0].specifier).split(',')[0] in message
        assert '--require-hashes' in message and 'requirements.lock' in message


def test_only_the_needed_versions_decide_and_the_record_states_what_is_installed(tmp_path, monkeypatch):
    """A patch difference of a locked dependency does not refuse; the record states the installed version."""
    folder = ROOT / 'models' / 'lfm3_omni'
    _stand_in(tmp_path, monkeypatch, {'transformers': '5.20.2', 'torchaudio': '2.6.0+cu124',
                                      'torchcodec': '0.2.1', 'idna': '3.12'})
    environment = stated_environment(folder)
    assert environment['transformers'] == '5.20.2' and environment['torchaudio'] == '2.6.0+cu124'
    assert environment['idna'] == '3.12'     # the lock says 3.20; it does not decide a load
    assert {'torch', 'tokenizers', 'huggingface_hub'} <= set(environment)


@pytest.mark.integration
def test_a_score_states_the_environment_of_its_subject(tmp_path, monkeypatch):
    from tests.test_model_helpers.test_score_provenance import _Neural, _score, _sentences, _text_model
    folder = ROOT / 'models' / 'minicpm_o'
    _stand_in(tmp_path, monkeypatch, {'transformers': '4.51.0', 'minicpmo-utils': '1.0.7'})
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('RESULTCACHING_DISABLE', '1')
    environment = stated_environment(folder)
    score = _score(ProvenanceSubject(_text_model(batch_size=2), {'environment': environment}),
                   _Neural(_sentences(), {'neural:IT'}))
    (registration,) = [entry['registration'] for entry in score.attrs['provenance'] if 'registration' in entry]
    assert registration['environment']['transformers'] == '4.51.0'
    assert {'torch', 'torchaudio', 'tokenizers', 'minicpmo-utils'} <= set(registration['environment'])
    assert {'torch', 'transformers'} <= set(score.attrs['software'])
