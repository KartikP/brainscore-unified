"""The registered readout-only models give probabilities (stage 2, C3 review Y01), and the
behavior recorder of an experiment records the formats of a readout.

Each registration test runs the shipped builder body of CLIP, random ViT or GPT-2 with only
the network, tokenizer, processor and extractors replaced by stand-ins, then runs a ``Choice``
task with fitting stimuli. The readout gives the probabilities; no part gives the choice (a
stated limit of each registration, ADR-0088).
"""
from types import SimpleNamespace

import numpy as np
import pytest

from brainscore_core.contract import TaskContext
from brainscore_core.responses import Choice
from brainscore.experiments import Experiment, RecordBehavior, TaskProtocol
from tests.brainscore_model.test_behavior_paths import FITTING, STIMULI, _features

pytestmark = pytest.mark.unit


class _Extractor:
    """Stands in for a wrapper: the features of test_behavior_paths."""

    def __init__(self, *args, **kwargs):
        self.identifier = kwargs.get('identifier', 'stand-in')

    def __call__(self, stimuli, layers, **kwargs):
        return _features(stimuli, layers, **kwargs)


def _network(*args, **kwargs):
    # load_state_dict takes the untrained weights; the stand-in keeps none.
    return SimpleNamespace(vision_model=object(), text_model=object(), load_state_dict=lambda state: None)


def _loader(make):
    return SimpleNamespace(from_pretrained=lambda *args, **kwargs: make())


class _CLIPModel:
    """``CLIPModel(config)`` (the untrained null) and ``CLIPModel.from_pretrained`` give a stand-in network."""

    def __new__(cls, *args, **kwargs):
        return _network()

    from_pretrained = staticmethod(_network)


def _clip(monkeypatch, module_name):
    import importlib
    from brainscore.models.clip_vit_b_32 import model as family     # the family's one load and tower
    module = importlib.import_module(module_name)
    monkeypatch.setattr(family, 'CLIPProcessor', _loader(lambda: SimpleNamespace(tokenizer=object())))
    monkeypatch.setattr(family, 'pin_image_processor', lambda processor, name: processor)
    monkeypatch.setattr(family, 'PytorchWrapper', _Extractor)
    monkeypatch.setattr(family, 'CLIPConfig', _loader(object))
    monkeypatch.setattr(family, 'CLIPModel', _CLIPModel)
    monkeypatch.setattr(family, '_random_clip_state', lambda config: {})
    monkeypatch.setattr(family, 'TextWrapper', _Extractor)
    return module


def _gpt2(monkeypatch):
    import brainscore.model_helpers.text_wrapper as text_wrapper
    from brainscore.models.gpt2_small import model as module
    from tests.test_models.test_gpt2_small_answers import gpt2_stand_ins
    gpt2_stand_ins(monkeypatch, lambda: SimpleNamespace(transformer=object()),
                   lambda: SimpleNamespace(eos_token='e', pad_token_id=0))
    monkeypatch.setattr(text_wrapper, 'TextWrapper', _Extractor)
    return module


BUILDERS = {
    'clip-vit-b-32': lambda mp: _clip(mp, 'brainscore.models.clip_vit_b_32.model'),
    'random-vit-b-32': lambda mp: _clip(mp, 'brainscore.models.random_vit_b_32.model'),
    'gpt2-small': _gpt2,
}


@pytest.mark.parametrize('identifier', sorted(BUILDERS))
def test_a_registered_readout_model_gives_probabilities_and_no_choice(identifier, monkeypatch):
    from brainscore_core.streaming_helpers import stimulus_session
    subject = BUILDERS[identifier](monkeypatch).get_model(identifier)
    assert 'behavior:choice' not in subject.out_channels
    assert not {'choice:any_labels', 'choice:imagenet_labels'} & subject.traits
    task = TaskContext(instruction='Which?', response=Choice(['cat', 'dog']), fitting_stimuli=FITTING)
    session = stimulus_session(STIMULI, ['behavior:probabilities'], task)
    subject.participate(session)
    probabilities = session.collect('behavior:probabilities')
    np.testing.assert_array_equal(probabilities.values.argmax(axis=1), [0, 1, 0])
    assert probabilities.attrs['response']['method'] == 'readout'


def _stated_readout():
    """A readout whose registration states the choice by argmax (the API keeps that statement)."""
    from tests.brainscore_model.test_answer_ownership import _model
    return _model('behavioral_readout_layer', owners={'behavior:choice': ('readout', 'argmax')})


def test_the_behavior_recorder_records_the_formats_it_names(tmp_path):
    subject = _stated_readout()
    task = TaskContext(instruction='Which?', response=Choice(['cat', 'dog']), fitting_stimuli=FITTING)
    result = Experiment(subject=subject, protocol=TaskProtocol(STIMULI, task),
                        tools=[RecordBehavior(['choice', 'probabilities'])],
                        output_dir=tmp_path / 'both').run()
    np.testing.assert_array_equal(result.behavior(measure='choice').values, [[1, 0], [0, 1], [1, 0]])
    assert result.behavior(measure='probabilities').values.shape == (3, 2)


def test_the_behavior_recorder_records_the_first_format_by_default(tmp_path):
    subject = _stated_readout()
    task = TaskContext(instruction='Which?', response=Choice(['cat', 'dog']), fitting_stimuli=FITTING)
    experiment = Experiment(subject=subject, protocol=TaskProtocol(STIMULI, task),
                            tools=[RecordBehavior()], output_dir=tmp_path / 'default')
    result = experiment.run()
    assert experiment.protocol.requested_output_channels == {'behavior:choice'}
    np.testing.assert_array_equal(result.behavior().values, [[1, 0], [0, 1], [1, 0]])
    with pytest.raises(LookupError):
        result.behavior(measure='probabilities')


def test_the_behavior_recorder_refuses_a_format_the_task_does_not_name(monkeypatch, tmp_path):
    subject = BUILDERS['gpt2-small'](monkeypatch).get_model('gpt2-small')
    task = TaskContext(instruction='Which?', response=Choice(['cat', 'dog']), fitting_stimuli=FITTING)
    experiment = Experiment(subject=subject, protocol=TaskProtocol(STIMULI, task),
                            tools=[RecordBehavior(['choice', 'rating'])], output_dir=tmp_path / 'refused')
    # The rule and its message are core's (the session's own check), applied before any session.
    with pytest.raises(ValueError, match=r"^\['behavior:rating'\] requested, but the task's response Choice "
                                         r"answers only on \['behavior:choice', 'behavior:probabilities', "
                                         r"'behavior:log_probabilities'\]; ask for those or change the response\.$"):
        experiment.run()
    assert subject._behavioral.readout_classifier is None and subject._behavioral.task is None
