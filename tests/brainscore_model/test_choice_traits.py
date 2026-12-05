"""The two choice traits come from the wiring, and a benchmark that lists one decides N/A from
the declarations, before any compute (Contract Rules 5.10, ADR-0088 decision 5)."""
import pytest

import brainscore
from brainscore_core.contract import TaskContext
from brainscore_core.responses import Choice
from brainscore_core.streaming_helpers import stimulus_session
from tests.brainscore_model.test_answer_ownership import _model
from tests.brainscore_model.test_behavior_paths import STIMULI

pytestmark = pytest.mark.unit

BOTH = {'choice:any_labels', 'choice:imagenet_labels'}


@pytest.mark.parametrize('parts, owners, traits', [
    (('reply',), None, BOTH),
    (('answer',), None, BOTH),
    (('likelihood',), {'behavior:choice': ('likelihood', 'softmax_argmax')}, BOTH),
    (('answer',), {'behavior:choice': 'similarity'}, BOTH),
    (('answer', 'behavioral_readout_layer'), {'behavior:choice': 'classifier'}, {'choice:imagenet_labels'}),
    (('behavioral_readout_layer',), {'behavior:choice': ('readout', 'argmax')}, set()),
    (('behavioral_readout_layer',), None, set()),
], ids=['reply', 'answer', 'likelihood', 'similarity', 'classifier', 'stated readout', 'readout, no choice'])
def test_the_owner_of_the_choice_gives_the_choice_traits(parts, owners, traits):
    assert _model(*parts, owners=owners).traits & BOTH == traits


def test_the_memory_trait_stays_with_the_choice_traits():
    from brainscore import BrainScoreModel
    model = BrainScoreModel('remembers', in_channels={'text', 'control'}, reply=lambda prompt: 'cat',
                            memory='trial_history')
    assert BOTH | {'memory:trial_history'} <= model.traits


def test_a_human_rig_that_states_the_choice_declares_both_traits():
    from brainscore.harnesses.human import HumanSubject
    assert HumanSubject('rig', out_channels={'behavior:choice'}).traits & BOTH == BOTH
    assert not HumanSubject('rig').traits & BOTH


class _OwnLabels:
    """A benchmark whose labels are its own choice: it lists choice:any_labels."""
    identifier = 'own-labels'
    required_input_channels = frozenset({'text'})
    requested_output_channels = frozenset({'behavior:choice'})
    required_traits = frozenset({'choice:any_labels'})
    trial_memory = 'none'

    def __call__(self, subject):
        session = stimulus_session(STIMULI, ['behavior:choice'], TaskContext(response=Choice(['real', 'pseudo'])))
        subject.participate(session)
        raise AssertionError('a classifier pair must not run')


def test_a_classifier_on_a_benchmark_that_lists_any_labels_is_na_with_no_call_of_a_part():
    calls = []
    model = _model('answer', 'behavioral_readout_layer', owners={'behavior:choice': 'classifier'}, calls=calls)
    score = brainscore.score(model, _OwnLabels(), check_mem=False)
    assert score.attrs['status'] == 'N/A' and 'choice:any_labels' in score.attrs['reason']
    assert calls == []
