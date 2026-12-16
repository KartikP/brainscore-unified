"""Fidelity tests for the legacy-benchmark facade (Contract Rules v3, rule 11.2).

Each legacy method a vision or language benchmark calls on a candidate is
checked against the legacy behavior it stands in for. A legacy benchmark
reaches a BrainScoreModel only through the facade, which ``score()`` applies;
the model has no legacy methods of its own.
"""
import numpy as np
import pandas as pd
import pytest

from brainscore_core.compatibility import CompatibilityError, ExecutionNotFeasibleError

from brainscore_core.legacy_facade import (
    LegacyBenchmarkFacade,
    repeat_over_time_bins,
)
from brainscore import BrainScoreModel
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
from brainscore_core.streaming_helpers import behavioral_response, neural_response
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
from tests.text_pair_stand_ins import _stimuli
from tests.text_pair_stand_ins import language_pair  # noqa: F401  (fixture)


class _Extractor:
    """Deterministic features: one neuroid per character of the stimulus id."""

    def __init__(self):
        self.calls = []
        self.seen = []

    def __call__(self, stimuli, layers=None, **kwargs):
        self.calls.append(list(stimuli['stimulus_id']))
        self.seen.append(stimuli)
        n = len(stimuli)
        return NeuroidAssembly(
            np.arange(n * 3, dtype=float).reshape(n, 3),
            coords={
                'stimulus_id': ('presentation', list(stimuli['stimulus_id'])),
                'neuroid_id': ('neuroid', np.arange(3)),
                'layer': ('neuroid', [layers[0]] * 3),
            },
            dims=['presentation', 'neuroid'],
        )


def _model(modality='vision'):
    extractor = _Extractor()
    model = BrainScoreModel('facade-test', region_layer_map={'IT': 'layer'},
                            extractor={modality: extractor}, visual_degrees=10)
    return model, extractor


def _facade(model):
    """What score() gives a legacy benchmark for ``model``."""
    return LegacyBenchmarkFacade(model, visual_degrees=model.visual_degrees())


def _images(n=2):
    stimuli = StimulusSet(pd.DataFrame({
        'stimulus_id': [f's{i}' for i in range(n)],
        'image_path': [f'/tmp/s{i}.png' for i in range(n)],
    }))
    stimuli.identifier = f'images-{n}'
    return stimuli


def test_look_at_matches_a_session():
    model, _ = _model()
    facade = _facade(model)
    facade.start_recording('IT', time_bins=[(70, 170)])
    via_legacy = facade.look_at(_images())
    via_session = neural_response(model, _images(), ['neural:IT'], time_bins=[(70, 170)])
    np.testing.assert_array_equal(via_legacy.values, via_session.values)
    assert 'time_bin' not in via_legacy.dims  # one bin: unchanged, as in legacy


def test_several_time_bins_repeat_a_static_response():
    model, _ = _model()
    bins = [(70, 170), (170, 270)]
    facade = _facade(model)
    facade.start_recording('IT', time_bins=bins)
    responses = facade.look_at(_images())
    assert responses.sizes['time_bin'] == 2
    assert list(responses['time_bin_start'].values) == [70, 170]
    assert list(responses['time_bin_end'].values) == [170, 270]
    first, second = responses.isel(time_bin=0), responses.isel(time_bin=1)
    np.testing.assert_array_equal(first.values, second.values)


def test_number_of_trials_alone_does_not_change_deterministic_responses():
    model, _ = _model()
    facade = _facade(model)
    facade.start_recording('IT', time_bins=[(70, 170)])
    once = facade.look_at(_images(), number_of_trials=1)
    many = facade.look_at(_images(), number_of_trials=5)
    np.testing.assert_array_equal(once.values, many.values)


def test_variance_request_fails_instead_of_returning_identical_trials():
    model, extractor = _model()
    facade = _facade(model)
    facade.start_recording('IT', time_bins=[(70, 170)])
    with pytest.raises(CompatibilityError, match='trial-to-trial variance'):  # before any input: N/A
        facade.look_at(_images(), number_of_trials=3, require_variance=True)
    assert extractor.calls == []


def test_visual_degrees_reported():
    model, _ = _model()
    assert model.visual_degrees() == 10


def test_start_behavioral_task_fails_clearly():
    from brainscore_core.compatibility import CompatibilityError
    model, _ = _model('text')
    with pytest.raises(CompatibilityError, match="'reading_times'"):  # before any input: N/A
        _facade(model).start_behavioral_task('reading_times')


def test_digest_text_returns_neural_part_for_a_passage():
    model, extractor = _model('text')
    facade = _facade(model)
    facade.start_neural_recording('IT', 'fMRI')
    result = facade.digest_text(['the quick brown', 'fox jumps'])
    assert set(result) == {'neural'}
    assert result['neural'].sizes['presentation'] == 2
    assert extractor.calls == [[0, 1]]


def test_facade_wraps_a_subject_directly():
    model, _ = _model()
    facade = LegacyBenchmarkFacade(model, visual_degrees=4)
    facade.start_recording('IT', time_bins=[(70, 170)])
    assert facade.identifier == 'facade-test'
    assert facade.visual_degrees() == 4
    assert facade.look_at(_images()).sizes['presentation'] == 2


def test_repeat_over_time_bins_keeps_existing_time_axis():
    model, _ = _model()
    timed = neural_response(model, _images(), ['neural:IT'], time_bins=[(0, 10), (10, 20)])
    assert repeat_over_time_bins(timed, [(0, 10), (10, 20)]) is timed


@pytest.mark.parametrize('time_bins', [
    [(70, 170)],
    np.array([[70, 170]]),
    (70, 170),
    np.array([(70, 170)], dtype=object),
    pd.MultiIndex.from_tuples([(70, 170)]).values,
])
def test_single_time_bin_in_any_benchmark_form_leaves_response_unchanged(time_bins):
    model, _ = _model()
    assert 'time_bin' not in neural_response(model, _images(), ['neural:IT'], time_bins=time_bins).dims


# --- the facade runs any subject through participate ------------------------

from brainscore_core.contract import Subject
from brainscore_core.streaming import StreamEvent
from brainscore_core.supported_data_standards.brainio.assemblies import BehavioralAssembly


class _Recorder(Subject):
    """A participate-only subject: no process, look_at or start_recording."""

    identifier = 'recording-subject'
    in_channels = {'text', 'vision'}
    out_channels = {'neural:IT', 'behavior'}
    required_channels = set()

    def __init__(self):
        self.sessions = []
        self.resets = 0

    def participate(self, session):
        self.sessions.append(session)
        while session.next_input() is not None:
            pass
        n = len(session.stimuli)
        for channel in session.outputs:
            neural = channel.startswith('neural:')
            cls = NeuroidAssembly if neural else BehavioralAssembly
            payload = cls(np.arange(n)[:, None],
                          dims=['presentation', 'neuroid' if neural else 'choice'])
            session.respond(StreamEvent(channel, payload, None))

    def reset(self):
        self.resets += 1


def test_typed_look_at_runs_through_participate():
    model, extractor = _model()
    sessions = []
    original = model.participate
    model.participate = lambda session: (sessions.append(session), original(session))[1]
    facade = _facade(model)
    facade.start_recording('IT', time_bins=[(70, 170)])
    via_legacy = facade.look_at(_images())
    assert len(sessions) == 1
    assert sessions[0].outputs == ('neural:IT',)
    model.participate = original
    via_session = neural_response(model, _images(), ['neural:IT'], time_bins=[(70, 170)])
    np.testing.assert_array_equal(via_legacy.values, via_session.values)


def test_typed_behavioral_look_at_matches_a_behavior_session():
    extractor = _Extractor()
    model = BrainScoreModel('facade-behavior', region_layer_map={'IT': 'layer'},
                            extractor={'vision': extractor},
                            behavioral_readout_layer='layer')
    fitting = StimulusSet(pd.DataFrame({
        'stimulus_id': ['f0', 'f1', 'f2', 'f3'],
        'image_path': ['/tmp/f0.png', '/tmp/f1.png', '/tmp/f2.png', '/tmp/f3.png'],
        'image_label': ['cat', 'dog', 'cat', 'dog'],
    }))
    fitting.identifier = 'fitting'
    facade = _facade(model)
    facade.start_task('probabilities', fitting_stimuli=fitting)
    via_legacy = facade.look_at(_images())
    from brainscore_core.responses import Choice
    from brainscore_core.streaming_helpers import stimulus_session
    session = stimulus_session(_images(), ['behavior:probabilities'],
                               TaskContext(response=Choice(['cat', 'dog']), fitting_stimuli=fitting))
    model.participate(session)
    via_session = session.collect('behavior:probabilities')
    assert isinstance(via_legacy, BehavioralAssembly)
    np.testing.assert_array_equal(via_legacy.values, via_session.values)


# --- applying the facade at the scoring boundary --------------------------


def test_declared_visual_degrees_reads_the_legacy_vision_setting_or_none():
    from brainscore_core.legacy_facade import declared_visual_degrees
    model, _ = _model()
    assert declared_visual_degrees(model) == 10
    assert declared_visual_degrees(_Recorder()) is None


# --- setup once, measure many times ---------------------------------------

from brainscore_core.contract import TaskContext
from brainscore_core.responses import Choice

CHOICE = Choice(['cat', 'dog'])

def _labelled_images(n=4, with_text=False):
    frame = {'stimulus_id': [f'f{i}' for i in range(n)],
             'image_path': [f'/tmp/f{i}.png' for i in range(n)],
             'image_label': ['cat', 'dog'] * (n // 2)}
    if with_text:
        frame['sentence'] = [f'caption {i}' for i in range(n)]
    stimuli = StimulusSet(pd.DataFrame(frame))
    stimuli.identifier = 'fitting-images'
    return stimuli


def _readout_model():
    extractor = _Extractor()
    model = BrainScoreModel('readout', region_layer_map={'IT': 'layer'},
                            extractor={'vision': extractor},
                            behavioral_readout_layer='layer',
                            behavior_map={'behavior:choice': ('readout', 'argmax')})
    return model, extractor


def _fits(extractor):
    """How many times the fitting stimuli were extracted (one per readout fit)."""
    return sum(1 for ids in extractor.calls if ids and str(ids[0]).startswith('f'))


def test_scored_facade_fits_the_readout_once_across_measurements():
    model, extractor = _readout_model()
    facade = LegacyBenchmarkFacade(model, visual_degrees=8)
    facade.start_task('probabilities', fitting_stimuli=_labelled_images())
    facade.look_at(_images())
    facade.look_at(_images())
    assert _fits(extractor) == 1
    facade.start_task('probabilities', fitting_stimuli=_labelled_images())  # a new task
    facade.look_at(_images())
    assert _fits(extractor) == 2


def test_repeated_task_refits_after_a_state_change():
    from brainscore_core.events import PerturbationApplied, Perturbation, Selection, StateChange
    from brainscore_core.streaming_helpers import apply_state_change, behavioral_response
    extractor = _Extractor()
    model = BrainScoreModel(
        'lesioned', region_layer_map={'IT': 'layer'}, extractor={'vision': extractor},
        behavioral_readout_layer='layer',
        behavior_map={'behavior:choice': ('readout', 'argmax')},
        intervention={'lesion': lambda change: (
            PerturbationApplied(handle_id='h', target=change.target,
                                perturbation=change.perturbation),
            lambda: None)})
    task = TaskContext(response=CHOICE, fitting_stimuli=_labelled_images())
    behavioral_response(model, _images(), task)
    behavioral_response(model, _images(), task)
    assert _fits(extractor) == 1
    apply_state_change(model, StateChange(kind='lesion', target=Selection(layer='layer'),
                                          perturbation=Perturbation(kind='zero')))
    behavioral_response(model, _images(), task)
    assert _fits(extractor) == 2  # the model changed under the readout


def test_fitting_stimuli_reach_the_readout_with_declared_inputs_only():
    model, extractor = _readout_model()
    fitting = _labelled_images(with_text=True)
    behavioral_response(model, _images(), TaskContext(response=CHOICE, fitting_stimuli=fitting))
    seen = next(table for table in extractor.seen if 'image_label' in table.columns)
    assert 'sentence' not in seen.columns
    assert list(seen['image_label']) == list(fitting['image_label'])
    assert 'sentence' in fitting.columns  # the benchmark's table is untouched
    assert seen.identifier == fitting.identifier


def test_typed_behavioral_variance_request_fails_before_compute():
    model, extractor = _readout_model()
    facade = _facade(model)
    facade.start_task('probabilities', fitting_stimuli=_labelled_images())
    calls = len(extractor.calls)
    with pytest.raises(CompatibilityError, match='trial-to-trial variance'):  # before any input: N/A
        facade.look_at(_images(), number_of_trials=3, require_variance=True)
    assert len(extractor.calls) == calls


def test_changed_fitting_data_in_the_same_task_object_refits():
    """TaskContext is mutable: a measurement after a change fits again."""
    model, extractor = _readout_model()
    task = TaskContext(response=CHOICE, fitting_stimuli=_labelled_images())
    behavioral_response(model, _images(), task)
    behavioral_response(model, _images(), task)
    assert _fits(extractor) == 1  # unchanged task sent again: no refit
    task.fitting_stimuli = _labelled_images()  # a new table
    task.fitting_stimuli['image_label'] = ['dog', 'cat', 'dog', 'cat']
    behavioral_response(model, _images(), task)
    assert _fits(extractor) == 2
    task.fitting_stimuli['image_label'] = ['cat', 'cat', 'dog', 'dog']  # relabelled in place
    behavioral_response(model, _images(), task)
    assert _fits(extractor) == 3
    behavioral_response(model, _images(), task)  # a measurement on the unchanged task: no refit
    assert _fits(extractor) == 3


def test_an_old_probabilities_answer_keeps_the_column_order_when_the_subject_ignores_an_input():
    """A readout that takes text only: the benchmark's other columns follow the readout's own
    coordinates in the benchmark's order, as on the bare channel."""
    def extract(stimuli, layers, **kwargs):
        ids = list(stimuli['stimulus_id'])
        return NeuroidAssembly(np.array([[2.0, 0.0] if i % 2 == 0 else [0.0, 2.0] for i in range(len(ids))]),
                               dims=['presentation', 'neuroid'],
                               coords={'stimulus_id': ('presentation', ids), 'feature_extra': ('presentation', [4] * len(ids)),
                                       'neuroid_id': ('neuroid', ['n0', 'n1']), 'layer': ('neuroid', ['late'] * 2)})

    def table(prefix):
        stimuli = StimulusSet(pd.DataFrame({'stimulus_id': [f'{prefix}{i}' for i in range(4)],
                                            'image_file_name': ['unused.png'] * 4,
                                            'image_label': ['cat', 'dog'] * 2, 'extra': list('abcd'),
                                            'sentence': ['one', 'two'] * 2}))
        stimuli.identifier = f'ignored-input-{prefix}'
        return stimuli
    model = BrainScoreModel('text-readout', extractor={'text': extract}, behavioral_readout_layer='late',
                            behavior_map={'behavior:choice': ('readout', 'argmax')})
    facade = _facade(model)
    facade.start_task('probabilities', fitting_stimuli=table('f'))
    names = list(facade.look_at(table('s')).indexes['presentation'].names)
    assert names[:2] == ['stimulus_id', 'feature_extra']                   # the readout's own coordinates
    assert names[2:] == ['image_file_name', 'image_label', 'extra', 'sentence']   # then the table's, in order


@pytest.mark.integration
def test_language_reset_clears_real_wrapped_measurements(language_pair):
    _, adapter = language_pair
    adapter.start_recording('language_system')
    adapter.start_task(TaskContext('next_word'))
    adapter.reset()
    assert adapter._legacy.neural_recordings == []
    assert adapter._legacy.behavioral_task is None
    adapter.start_task(TaskContext('next_word'))
    assert isinstance(adapter.process(_stimuli()), BehavioralAssembly)


@pytest.mark.integration
def test_vision_adapter_reset_reaches_real_commitment():
    from brainscore_vision.compat.unified_adapter import VisionModelAdapter
    from brainscore_vision.model_helpers.brain_transformation import ModelCommitment
    from brainscore_vision.model_helpers.brain_transformation.behavior import (
        BehaviorArbiter, LabelBehavior, ProbabilitiesMapping, OddOneOut,
    )
    from brainscore_vision.model_helpers.brain_transformation.neural import LayerMappedModel
    from brainscore_vision.model_helpers.brain_transformation.temporal import TemporalAligned
    legacy = ModelCommitment.__new__(ModelCommitment)
    legacy.do_behavior = True
    legacy.layer_model = TemporalAligned(LayerMappedModel('toy', None, {'IT': 'L'}))
    label = LabelBehavior('toy', None)
    probabilities = ProbabilitiesMapping('toy', None, 'L')
    odd_one_out = OddOneOut('toy', None, 'L')
    label.current_task, label.choice_labels = 'label', ['cat', 'dog']
    probabilities.current_task = 'probabilities'
    probabilities.classifier._scaler = object()
    old_classifier = probabilities.classifier
    odd_one_out.similarity_measure = 'cosine'
    legacy.behavior_model = BehaviorArbiter({
        'label': label, 'probabilities': probabilities, 'odd_one_out': odd_one_out})
    legacy.behavior_model.current_executor = label
    adapter = VisionModelAdapter(legacy)
    adapter.start_recording('IT')
    adapter.reset()
    assert not legacy.do_behavior
    assert legacy.layer_model._time_bins is None
    assert legacy.layer_model._layer_model.recorded_regions == []
    assert legacy.behavior_model.current_executor is None
    assert label.current_task is None and label.choice_labels is None
    assert probabilities.current_task is None
    assert probabilities.classifier is not old_classifier
    assert probabilities.classifier._scaler is None
    assert odd_one_out.current_task is None and odd_one_out.similarity_measure == 'dot'
