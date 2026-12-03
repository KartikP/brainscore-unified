"""``imagenet_answer``: the network's own ImageNet classifier answers a choice, as brainscore_vision's
``LabelBehavior`` does; through ``participate`` on a tiny network of 1000 outputs."""
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from brainscore import BrainScoreModel
from brainscore.model_helpers.classifier import _synsets, imagenet_answer
from brainscore_core.contract import TaskContext
from brainscore_core.responses import Choice
from brainscore_core.streaming_helpers import stimulus_session

pytestmark = pytest.mark.unit

CAT, DOG = [281, 282, 283, 284, 285, 286], [152, 153, 154]


@pytest.fixture
def pictures(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: False)
    monkeypatch.setenv('RESULTCACHING_DISABLE', '1')
    paths = []
    for name, value in (('dark', 0), ('bright', 255)):
        path = tmp_path / f'{name}.png'
        Image.fromarray(np.full((8, 8, 3), value, np.uint8)).save(path)
        paths.append(str(path))
    return pd.DataFrame({'stimulus_id': ['dark', 'bright'], 'image_path': paths})


def _extractor(outputs=1000):
    """A dark picture gives the largest logits to cat classes, a bright one to dog classes."""
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper
    linear = torch.nn.Linear(192, outputs)
    with torch.no_grad():
        linear.weight.zero_(), linear.bias.zero_()
        linear.bias[[index for index in CAT if index < outputs]] = 5.0
        linear.weight[[index for index in DOG if index < outputs]] = 10.0 / 192
    network = torch.nn.Sequential(torch.nn.Flatten(), linear)

    def load(files):
        return np.stack([np.asarray(Image.open(f), np.float32).transpose(2, 0, 1) / 255 for f in files])
    return PytorchWrapper(network, load, identifier=f'imagenet-answer-net-{outputs}', batch_size=2)


def _subject(extractor):
    return BrainScoreModel('imagenet-answer', extractor={'vision': extractor}, region_layer_map={'IT': '1'},
                           answer=imagenet_answer(extractor), output_inputs={'behavior:choice': {'vision:image'}})


def test_a_choice_among_labels_is_the_label_of_the_largest_mean_class_probability(pictures):
    session = stimulus_session(pictures, ['behavior:choice'], TaskContext(response=Choice(['cat', 'dog'])))
    _subject(_extractor()).participate(session)
    choice = session.collect('behavior:choice')
    assert [choice['choice'].values[row] for row in choice.values.argmax(axis=1)] == ['cat', 'dog']
    assert choice.attrs['response']['method'] == 'generation'


def test_the_1000_synsets_are_answered_by_the_largest_logit(pictures):
    answer = imagenet_answer(_extractor())
    synsets = _synsets()
    assert answer(pictures.iloc[1], None, synsets) == synsets[DOG[0]]
    assert answer(pictures.iloc[0], None, synsets) == synsets[CAT[0]]


def test_a_label_with_no_classes_is_refused_before_any_forward_pass(pictures):
    calls = []
    answer = imagenet_answer(lambda *args, **kwargs: calls.append(args))
    with pytest.raises(ValueError, match="'word' has no ImageNet classes"):
        answer(pictures.iloc[0], None, ['word', 'pseudoword'])
    assert calls == []


def test_a_network_without_1000_outputs_is_refused(pictures):
    with pytest.raises(ValueError, match='has 10 values'):
        imagenet_answer(_extractor(outputs=10))(pictures.iloc[0], None, ['cat', 'dog'])


def test_a_legacy_label_benchmark_gets_the_classifier_labels_through_the_facade(pictures):
    # As Geirhos2021: start_task('label', labels), then look_at a stimulus set that keeps the file
    # name in a column and the file's place in stimulus_paths.
    from brainscore_core.legacy_facade import LegacyBenchmarkFacade
    from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
    stimuli = StimulusSet({'stimulus_id': list(pictures['stimulus_id']),
                           'image_file_name': ['dark.png', 'bright.png']})
    stimuli.stimulus_paths = dict(zip(pictures['stimulus_id'], pictures['image_path']))
    facade = LegacyBenchmarkFacade(_subject(_extractor()), visual_degrees=8)
    facade.start_task('label', ['cat', 'dog'])
    assert list(facade.look_at(stimuli).values[0]) == ['cat', 'dog']
