"""``responds_in``: a function that predicts the units of a brain space becomes a plain subject, driven through
``participate`` (sessions of core, a made-up voxel benchmark and ``score()``). Made-up predictions only."""
import numpy as np
import pandas as pd
import pytest

import brainscore
from brainscore.benchmarks import VoxelBenchmark, region_score
from brainscore.metrics.encoding import held_out_r
from brainscore.model_helpers.direct import responds_in
from brainscore_core.compatibility import ExecutionNotFeasibleError
from brainscore_core.contract import Subject
from brainscore_core.streaming_helpers import neural_response, stimulus_session
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet

pytestmark = pytest.mark.unit

UNITS = 20484
CLIPS = [f'clip_{i:02d}' for i in range(12)]
STATED = dict(identifier='made-up-direct', regions=('IT',), inputs={'vision:video'},
              time='one value for each clip, no delay, chosen on no row', training_data='none')


def _clips(ids=CLIPS):
    stimuli = StimulusSet(pd.DataFrame({'stimulus_id': ids, 'video_path': [f'/clips/{i}.mp4' for i in ids],
                                        'image_path': [f'/frames/{i}.png' for i in ids]}))
    stimuli.identifier = 'made-up-direct-clips'
    stimuli.stimulus_paths = dict(zip(ids, stimuli['video_path']))
    return stimuli


def _values(ids, salt=0):
    return np.stack([np.random.default_rng(int(i[-2:]) + 100 * salt).standard_normal(UNITS) for i in ids]
                    ).astype(np.float32)


seen = []


def _made_up(stimuli):
    seen.append(stimuli)
    return _values(stimuli['stimulus_id'])


made_up = responds_in('fsaverage5', **STATED)(_made_up)


@responds_in('fsaverage5', **dict(STATED, identifier='made-up-heads'), participants=('p1', 'p2'))
def made_up_heads(stimuli):
    return {'p2': _values(stimuli['stimulus_id'], 2), 'p1': _values(stimuli['stimulus_id'], 1)}


def test_the_factory_builds_a_plain_subject_that_states_its_space_as_a_trait():
    subject = made_up()
    assert isinstance(subject, Subject) and subject.identifier == 'made-up-direct'
    assert subject.in_channels == {'vision:video'} and subject.out_channels == {'neural:IT'}
    assert subject.traits == {'units:fsaverage5'}
    assert made_up.__name__ == '_made_up'      # the factory keeps the name of the function


def test_a_group_prediction_names_the_place_of_each_unit_and_sees_only_the_inputs_taken():
    seen.clear()
    response = neural_response(made_up(), _clips(), ['neural:IT'])
    (stimuli,) = seen
    assert list(stimuli.columns) == ['stimulus_id', 'vision:video'] and list(stimuli['stimulus_id']) == CLIPS
    assert list(response['stimulus_id'].values) == CLIPS
    assert response.sizes['neuroid'] == UNITS and 'participant' not in response.coords
    assert list(response['index'].values) == list(range(UNITS)) and set(response['space'].values) == {'fsaverage5'}
    np.testing.assert_array_equal(response.transpose('presentation', 'neuroid').values, _values(CLIPS))
    assert response.attrs['provenance'] == {'space': 'fsaverage5', 'participants': 'group',
                                            'time': STATED['time'], 'training_data': 'none'}


def test_own_heads_name_their_participant_on_each_unit():
    response = neural_response(made_up_heads(), _clips(CLIPS[:3]), ['neural:IT'])
    assert response.sizes['neuroid'] == 2 * UNITS
    assert list(response['participant'].values[[0, UNITS - 1, UNITS]]) == ['p1', 'p1', 'p2']
    np.testing.assert_array_equal(response.transpose('presentation', 'neuroid').values[:, UNITS:],
                                  _values(CLIPS[:3], 2))


@pytest.mark.parametrize('answer, match', [
    (lambda stimuli: _values(stimuli['stimulus_id'])[:, :-1], r'\(3, 20484\); got the shape \(3, 20483\)'),
    (lambda stimuli: np.ones((len(stimuli), UNITS), dtype=int), 'the dtype int'),
    (lambda stimuli: {'p1': _values(stimuli['stimulus_id'])}, 'states the heads')])
def test_a_wrong_form_of_the_prediction_is_refused(answer, match):
    heads = {'participants': ('p1', 'p2')} if 'heads' in match else {}
    subject = responds_in('fsaverage5', **STATED, **heads)(answer)()
    with pytest.raises(ValueError, match=match):
        neural_response(subject, _clips(CLIPS[:3]), ['neural:IT'])


def test_another_region_is_refused_before_the_function_runs():
    seen.clear()
    with pytest.raises(ExecutionNotFeasibleError, match='answers'):
        made_up().participate(stimulus_session(_clips(), ['neural:V4']))
    assert seen == []


@pytest.mark.parametrize('space, stated, match', [
    ('mni152', {}, 'knows the spaces'), ('fsaverage5', {'time': ' '}, 'needs time'),
    ('fsaverage5', {'training_data': None}, 'needs training_data')])
def test_an_unknown_space_or_a_missing_sentence_is_refused_when_the_model_is_written(space, stated, match):
    with pytest.raises(ValueError, match=match):
        responds_in(space, **dict(STATED, **stated))


def _no_fit(features, layers, part):
    raise AssertionError('the direct path never fits')


def _benchmark():
    test = np.arange(len(CLIPS)) >= 6
    target = _values(CLIPS)[:, ::-1][:, :500] + np.random.default_rng(9).standard_normal((len(CLIPS), 500))

    def direct(prediction, part):
        return held_out_r(part['target'][part['test']], prediction[part['test']]), {}

    def value(benchmark, r, part):
        return None, float(np.median(r)), None, {}
    return VoxelBenchmark(
        'made-up-direct-clips', region='IT', participants=('participant-mean',), stimuli=_clips, bibtex='',
        inputs={'vision:video': (lambda stimuli: stimuli, None)}, fit=_no_fit, value=value, stated=lambda *_: {},
        data=lambda participant, stimuli: {'stimulus_id': CLIPS, 'target': target, 'test': test, 'facts': {},
                                           'index': np.arange(UNITS - 1, UNITS - 501, -1)},
        units=lambda r, part: {'r': r, 'counted': np.isfinite(r), 'space': 'fsaverage5', 'index': part['index']},
        unit_rule={'unit_value': 'median'}, direct=direct, space='fsaverage5')


def test_a_decorated_function_is_scored_directly_through_score():
    stated = responds_in('fsaverage5', **STATED, environment=lambda: {'numpy': 'made-up'})(_made_up)
    score = brainscore.score(stated(), _benchmark())
    assert {'numpy': 'made-up'} in [entry.get('environment') for entry in score.attrs['provenance']]
    assert score.attrs['subject_traits'] == ('units:fsaverage5',)
    assert region_score(score) == float(score) and float(score) > 0.5
    assert score.attrs['neural_response']['time'] == STATED['time']
    assert score.attrs['neural_response']['training_data'] == 'none'


def test_a_bare_region_name_is_refused_not_read_as_letters():
    with pytest.raises(TypeError, match="regions=\\('IT',\\)"):
        responds_in('fsaverage5', **dict(STATED, regions='IT'))
