"""The two registrations of TRIBE v2, with a stand-in program in place of the second process (no weights, no model
environment): the request, the order of the clips, the stated environment, the paths to a benchmark, and what the
folder must never do."""
import ast
import math
import re
import sys
import textwrap
import zlib
from pathlib import Path

import numpy as np
import pytest

import brainscore
from brainscore_core.streaming_helpers import neural_response

FOLDER = Path(__file__).parent
STAND_IN = textwrap.dedent('''
    import json, sys, zlib
    import numpy as np
    request = json.loads(open(sys.argv[1]).read())
    assert request['checkpoint'] == 'facebook/tribev2'
    assert request['revision'] == 'f894e783020944dcd96e5568550afe2aa9743f9f'
    values = np.stack([np.random.default_rng(zlib.crc32(stimulus_id.encode())).standard_normal(20484)
                       for stimulus_id, path in request['clips']]).astype(np.float32)
    np.save(sys.argv[2], values)
    json.dump({'python': 'stand-in', 'revision': request['revision'], 'clips': [path for _, path in request['clips']]},
              open(sys.argv[2].rsplit('.', 1)[0] + '.json', 'w'))
''')


@pytest.fixture
def stand_in(monkeypatch, tmp_path):
    from brainscore.models.tribe_v2 import model
    program = tmp_path / 'stand_in.py'
    program.write_text(STAND_IN)
    monkeypatch.setattr(model, 'PROGRAM', program)
    monkeypatch.setenv('TRIBE_V2_PYTHON', sys.executable)
    monkeypatch.setenv('TRIBE_V2_CACHE', str(tmp_path / 'cache'))


def _clips(ids):
    import pandas as pd
    from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
    stimuli = StimulusSet(pd.DataFrame({'stimulus_id': ids, 'video_path': [f'/clips/{i}.mp4' for i in ids]}))
    stimuli.identifier = 'tribe-v2-test-clips'
    stimuli.stimulus_paths = dict(zip(ids, stimuli['video_path']))
    return stimuli


def test_the_two_registrations_differ_only_in_the_trait():
    direct, fitted = brainscore.load_model('tribe-v2'), brainscore.load_model('tribe-v2-fitted')
    assert direct.traits == {'units:fsaverage5'} and fitted.traits == set()
    for subject in (direct, fitted):
        assert subject.in_channels == {'vision:video'} and subject.out_channels == {'neural:IT', 'neural:cortex'}


def test_both_take_part_in_the_allen2022_fsaverage5_variant_by_clips_and_not_in_its_parent():
    from brainscore_core.compatibility import CompatibilityError, check_compatibility
    variant = brainscore.load_benchmark('Allen2022-fMRI-nsd-cortex-shared515-fsaverage5')
    parent = brainscore.load_benchmark('Allen2022-fMRI-nsd-cortex-shared515')
    for identifier in ('tribe-v2', 'tribe-v2-fitted'):
        subject = brainscore.load_model(identifier)
        assert check_compatibility(subject, variant).consumed_inputs == {'vision:video'}
    with pytest.raises(CompatibilityError):
        check_compatibility(brainscore.load_model('tribe-v2'), parent)
    assert brainscore.score('tribe-v2-fitted', parent, check_mem=False).attrs['status'] == 'N/A'    # images only


@pytest.mark.parametrize('identifier', ['tribe-v2', 'tribe-v2-fitted'])
def test_each_region_asked_gets_the_same_prediction(stand_in, identifier):
    from brainscore_core.streaming_helpers import stimulus_session
    session = stimulus_session(_clips(['a', 'b']), ['neural:IT', 'neural:cortex'])
    brainscore.load_model(identifier).participate(session)
    np.testing.assert_array_equal(session.collect('neural:IT').values, session.collect('neural:cortex').values)


@pytest.mark.parametrize('identifier', ['tribe-v2', 'tribe-v2-fitted'])
def test_the_second_process_answers_each_clip_in_order(stand_in, identifier):
    ids = ['b', 'a', 'c']
    response = neural_response(brainscore.load_model(identifier), _clips(ids), ['neural:IT'])
    assert list(response['stimulus_id'].values) == ids and response.sizes['neuroid'] == 20484
    first = np.random.default_rng(zlib.crc32(b'b')).standard_normal(20484).astype(np.float32)
    np.testing.assert_array_equal(response.transpose('presentation', 'neuroid').values[0], first)


def test_the_request_names_the_pinned_revision_and_the_provenance_states_it(stand_in):
    from brainscore.models.tribe_v2 import model
    assert model.REVISION == 'f894e783020944dcd96e5568550afe2aa9743f9f'
    neural_response(brainscore.load_model('tribe-v2'), _clips(['a']), ['neural:IT'])
    assert model._environment()['revision'] == model.REVISION


@pytest.fixture
def fake_hub(monkeypatch, tmp_path):
    """``snapshot_download`` and ``TribeModel`` as fakes that record their calls: no network, no weights."""
    import types
    calls = {}
    folder = tmp_path / 'snapshot'

    def snapshot_download(repo_id, **kwargs):
        calls['download'] = dict(kwargs, repo_id=repo_id)
        return str(folder)

    class TribeModel:
        @classmethod
        def from_pretrained(cls, checkpoint_dir, **kwargs):
            calls['load'] = dict(kwargs, checkpoint_dir=checkpoint_dir)
            return cls()

        def predict(self, events, verbose):
            segments = [types.SimpleNamespace(timeline=timeline) for timeline in events['timeline']]
            return [np.full(20484, index, dtype=np.float32) for index in range(len(segments))], segments

    monkeypatch.setitem(sys.modules, 'huggingface_hub', types.SimpleNamespace(snapshot_download=snapshot_download))
    monkeypatch.setitem(sys.modules, 'tribev2', types.SimpleNamespace(TribeModel=TribeModel))
    return calls, folder


def _run_predict(tmp_path, **request):
    import json
    from brainscore.models.tribe_v2 import predict
    request_path, output = tmp_path / 'request.json', tmp_path / 'prediction.npy'
    request_path.write_text(json.dumps(dict({'clips': [['a', '/clips/a.mp4'], ['b', '/clips/b.mp4']],
                                             'checkpoint': 'facebook/tribev2', 'cache': str(tmp_path / 'cache')},
                                            **request)))
    predict.main(str(request_path), str(output))
    return np.load(output), json.loads(output.with_suffix('.json').read_text())


def test_the_program_downloads_the_two_files_at_the_revision_and_loads_the_local_folder(fake_hub, tmp_path):
    calls, folder = fake_hub
    revision = 'f894e783020944dcd96e5568550afe2aa9743f9f'
    values, versions = _run_predict(tmp_path, revision=revision)
    assert calls['download'] == {'repo_id': 'facebook/tribev2', 'revision': revision,
                                 'allow_patterns': ['config.yaml', 'best.ckpt'], 'cache_dir': str(tmp_path / 'cache')}
    assert calls['load']['checkpoint_dir'] == str(folder) and calls['load']['checkpoint_name'] == 'best.ckpt'
    assert versions['revision'] == revision and versions['checkpoint'] == 'facebook/tribev2'
    assert values.shape == (2, 20484) and values[1, 0] == 1


@pytest.mark.parametrize('revision', [None, 'main', 'f894e78', 'F894E783020944DCD96E5568550AFE2AA9743F9F'])
def test_the_program_refuses_a_request_with_no_full_revision_before_any_download(fake_hub, tmp_path, revision):
    calls, _ = fake_hub
    with pytest.raises(ValueError, match='full commit of the checkpoint'):
        _run_predict(tmp_path, **({} if revision is None else {'revision': revision}))
    assert calls == {}


def test_without_the_model_environment_the_error_names_the_variable(monkeypatch):
    monkeypatch.delenv('TRIBE_V2_PYTHON', raising=False)
    with pytest.raises(RuntimeError, match='TRIBE_V2_PYTHON'):
        neural_response(brainscore.load_model('tribe-v2'), _clips(['a']), ['neural:IT'])


def test_both_are_scored_on_a_lahner2024_clip_form_and_the_direct_one_is_na_on_a_frame_form(
        stand_in, monkeypatch, tmp_path):
    from tests.lahner_synthetic import install
    install(monkeypatch, tmp_path)
    direct = brainscore.score('tribe-v2', brainscore.load_benchmark('Lahner2024-fMRI-naturalistic'), check_mem=False)
    assert direct.attrs['neural_response']['training_data'].startswith('BOLD Moments')
    assert 'fit' not in direct.attrs and math.isfinite(float(direct))
    assert {'python': 'stand-in'}.items() <= next(entry['environment'] for entry in direct.attrs['provenance']
                                                  if 'environment' in entry).items()
    fitted = brainscore.score('tribe-v2-fitted', brainscore.load_benchmark('Lahner2024-fMRI-naturalistic'),
                              check_mem=False)
    assert 'neural_response' not in fitted.attrs and 'fit' in fitted.attrs
    na = brainscore.score('tribe-v2', brainscore.load_benchmark('Lahner2024-fMRI-naturalistic-multimodal'),
                          check_mem=False)
    assert na.attrs['status'] == 'N/A'


def _called_names(path):
    tree = ast.parse(path.read_text())
    return {node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, 'id', None)
            for node in ast.walk(tree) if isinstance(node, ast.Call)}


def test_the_folder_never_calls_the_transcription_path_and_holds_no_weight_or_token():
    for name in ('model.py', 'predict.py'):
        assert not _called_names(FOLDER / name) & {'get_events_dataframe', 'get_audio_and_text_events',
                                                   'ExtractWordsFromAudio', 'ExtractAudioFromVideo', 'TextToEvents'}
    files = {path.name for path in FOLDER.iterdir() if path.is_file()}
    assert files <= {'__init__.py', 'model.py', 'predict.py', 'test.py', 'README.md', 'model_environment.txt'}
    text = ' '.join((FOLDER / name).read_text() for name in files - {'test.py'})
    text = text.replace("'best.ckpt')", "')", 1)        # the one name of the file in the model repository
    assert not re.search(r'hf_[A-Za-z0-9]{20,}|\.(ckpt|safetensors|pt|bin)\b', text)     # no token, no weight file
    readme = ' '.join((FOLDER / 'README.md').read_text().split())
    assert 'CC BY-NC 4.0' in readme and 'Download them on the machine that scores, for scoring only' in readme
