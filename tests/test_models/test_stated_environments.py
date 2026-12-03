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
from brainscore.model_helpers.provenance import (
    ProvenanceSubject, _file_faults, _requirements, stated_environment)

ROOT = Path(brainscore.__file__).parent
CONSTRAINTS = ROOT.parent / 'install' / 'v2-constraints.txt'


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
    """Every package the model needs is locked at one version with hashes, or is a platform build at one version."""
    folder = ROOT / 'models' / folder
    needed, locked = _requirements(folder / 'requirements.txt'), _requirements(folder / 'requirements.lock')
    assert needed and locked
    assert _file_faults(needed, locked) == []


def _folder(tmp_path, needed, locked):
    folder = tmp_path / 'made_up_plugin'
    folder.mkdir()
    (folder / 'requirements.txt').write_text('\n'.join(needed) + '\n')
    (folder / 'requirements.lock').write_text('\n'.join(locked) + '\n')
    return folder


HASH = ' --hash=sha256:' + '0' * 64


@pytest.mark.parametrize('needed, locked, fault', [
    (['transformers'], ['transformers==5.20.2' + HASH], 'version constraint'),
    (['transformers>=5.20.2,<6'], ['tokenizers==0.23.3' + HASH], 'the lock holds no version'),
    (['transformers>=5.20.2,<6'], ['transformers==5.19.0' + HASH], 'the lock holds no version'),
    (['transformers==5.20.2'], ['transformers==5.20.2'], 'sha256'),
    (['transformers==5.20.2'], ['transformers>=5.20.2' + HASH], 'one exact version'),
    (['torchaudio>=2.6'], ['transformers==5.20.2' + HASH], 'one exact version'),
    (['transformers==5.20.2'], ['transformers==5.20.2' + HASH, 'torchaudio==2.6.0' + HASH], 'platform build'),
    (['numpy==2.1.0'], ['numpy==2.1.0' + HASH], 'scoring stack'),
    (['transformers==5.20.2'], ['transformers==5.20.2' + HASH, 'scipy==1.15.0' + HASH], 'scoring stack'),
    (['torch==2.7.0'], ['transformers==5.20.2' + HASH], 'scoring stack'),
])
def test_files_that_resolve_again_or_change_the_scoring_stack_are_refused(tmp_path, needed, locked, fault):
    with pytest.raises(LoadError, match=fault):
        stated_environment(_folder(tmp_path, needed, locked))


def test_a_missing_file_or_a_pip_option_is_refused(tmp_path):
    folder = _folder(tmp_path, ['--index-url https://example.org', 'transformers==5.20.2'],
                     ['transformers==5.20.2' + HASH])
    with pytest.raises(LoadError, match='pip option'):
        stated_environment(folder)
    (folder / 'requirements.lock').unlink()
    with pytest.raises(LoadError, match='missing'):
        stated_environment(folder)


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
        assert 'requirements.txt' not in message      # nothing the lock holds is resolved again


def test_only_the_needed_versions_decide_and_the_record_states_what_is_installed(tmp_path, monkeypatch):
    """A patch difference of a locked dependency does not refuse; the record states it against the lock."""
    folder = ROOT / 'models' / 'lfm3_omni'
    _stand_in(tmp_path, monkeypatch, {'transformers': '5.20.2', 'torchaudio': '2.6.0+cu124',
                                      'torchcodec': '0.2.1', 'idna': '3.12', 'torch': '2.6.0+cu124'})
    record = stated_environment(folder)
    assert record['plugin'] == 'lfm3_omni' and 'transformers<6,>=5.20.2' in record['requirements']
    installed = record['installed']
    assert installed['transformers'] == '5.20.2' and installed['torchaudio'] == '2.6.0+cu124'
    assert {'torch', 'numpy', 'scipy', 'scikit-learn', 'pandas', 'xarray', 'huggingface-hub'} <= set(installed)
    assert record['differs_from_lock']['idna'] == {'locked': '3.20', 'installed': '3.12'}
    assert 'transformers' not in record['differs_from_lock']


def test_a_platform_build_of_another_torch_build_is_refused_with_the_index_of_the_torch(tmp_path, monkeypatch):
    folder = ROOT / 'models' / 'lfm3_omni'
    _stand_in(tmp_path, monkeypatch, {'transformers': '5.20.2', 'torchaudio': '2.6.0+cpu',
                                      'torchcodec': '0.2.1', 'torch': '2.6.0+cu124'})
    with pytest.raises(LoadError) as refused:
        stated_environment(folder)
    message = str(refused.value)
    assert 'built for torch +cu124' in message
    index = '--index-url https://download.pytorch.org/whl/cu124'
    assert f'install --no-deps torchaudio==2.6.0 {index}' in message           # each build in its own step
    assert f'install --no-deps torchcodec==0.2.1 {index}' in message


def test_a_load_with_the_wrong_version_is_refused_before_any_download(tmp_path, monkeypatch):
    """The constraints of requirements.txt are checked at load: a version outside one is refused."""
    folder = ROOT / 'models' / 'lfm3_omni'
    _stand_in(tmp_path, monkeypatch, {'transformers': '6.0.0', 'torchaudio': '2.6.0',
                                      'torchcodec': '0.2.1', 'torch': '2.6.0'})
    with pytest.raises(LoadError, match=r'transformers<6,>=5.20.2 \(installed: 6.0.0\)') as refused:
        stated_environment(folder)
    assert '--index-url' not in str(refused.value)        # torch without a build tag: PyPI (macOS)


def test_a_statement_the_coordinated_environment_satisfies_is_dropped():
    """A plugin states its own environment only while the coordinated pins exclude something it needs: once
    install/v2-constraints.txt satisfies requirements.txt, delete requirements.txt and requirements.lock."""
    stating = sorted(folder.name for folder in (ROOT / 'models').iterdir() if (folder / 'requirements.lock').is_file())
    assert set(stating) == set(STATED), (
        f'{sorted(set(stating) - set(STATED))}: the coordinated environment satisfies requirements.txt; '
        'drop the stated environment (requirements.txt, requirements.lock and the stated_environment call)')


@pytest.mark.integration
def test_a_score_states_the_environment_of_its_subject(tmp_path, monkeypatch):
    from tests.test_model_helpers.test_score_provenance import _Neural, _score, _sentences, _text_model
    folder = ROOT / 'models' / 'minicpm_o'
    _stand_in(tmp_path, monkeypatch, {'transformers': '4.51.0', 'minicpmo-utils': '1.0.7'})
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('RESULTCACHING_DISABLE', '1')
    record = stated_environment(folder)
    score = _score(ProvenanceSubject(_text_model(batch_size=2), {'stated_environment': record}),
                   _Neural(_sentences(), {'neural:IT'}))
    (registration,) = [entry['registration'] for entry in score.attrs['provenance'] if 'registration' in entry]
    stated = registration['stated_environment']
    assert stated['plugin'] == 'minicpm_o' and stated['installed']['transformers'] == '4.51.0'
    assert {'torch', 'minicpmo-utils', 'tokenizers'} <= set(stated['installed'])
    assert set(stated) == {'plugin', 'requirements', 'installed', 'differs_from_lock'}
    assert {'torch', 'transformers'} <= set(score.attrs['software'])
