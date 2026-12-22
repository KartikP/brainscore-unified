"""A model that is put together wrong is refused when it is built, with what to write, not at its first score."""
import numpy as np
import pytest

from brainscore import BrainScoreModel
from brainscore_core.streaming_helpers import neural_response
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet

pytestmark = pytest.mark.unit


class _Extractor:
    def layer_names(self):
        return ['early', 'late']

    def __call__(self, stimuli, layers=None, **_):
        raise AssertionError('no extractor runs in these tests')


@pytest.mark.parametrize('key, meant', [
    ('image', "'vision'"), ('image_path', "'vision'"), ('vision:image', "'vision'"), ('vision:video', "'video'"),
    ('sentence', "'text'"), ('audio_path', "'audio'"), ('picture', None), ('neural', None),
    (('image', 'text'), "'vision'")])
def test_an_extractor_key_that_is_no_input_type_is_refused_with_the_keys(key, meant):
    with pytest.raises(ValueError, match='is not an input type') as refused:
        BrainScoreModel('m', extractor={key: _Extractor()})
    message = str(refused.value)
    assert (f'Use {meant}.' in message) if meant else ('Use ' not in message)
    assert "'vision' (images), 'video' (clips), 'text', 'audio'" in message and 'register_channel()' in message


@pytest.mark.parametrize('key', ['vision', 'video', 'text', 'audio', ('vision', 'text'), 'observation'])
def test_each_input_type_and_each_registered_input_is_a_key(key):
    BrainScoreModel('m', extractor={key: _Extractor()})


def _record(extractor):
    stimuli = StimulusSet({'stimulus_id': ['a', 'b'], 'image_path': ['a.png', 'b.png']})
    stimuli.stimulus_paths, stimuli.identifier = {'a': 'a.png', 'b': 'b.png'}, 'two-images'
    model = BrainScoreModel('m', extractor={'vision': extractor}, region_layer_map={'IT': 'late'})
    return neural_response(model, stimuli, ['neural:IT'])


def test_a_torch_module_that_takes_stimuli_and_layers_is_an_extractor_with_no_layer_names():
    torch = pytest.importorskip('torch')

    class ModuleExtractor(torch.nn.Module):
        identifier = 'module-extractor'

        def forward(self, stimuli, layers):
            return NeuroidAssembly(np.ones((len(stimuli), 3)), dims=['presentation', 'neuroid'], coords={
                'stimulus_id': ('presentation', list(stimuli['stimulus_id'])), 'neuroid_id': ('neuroid', [0, 1, 2]),
                'image_path': ('presentation', list(stimuli['image_path'])), 'layer': ('neuroid', list(layers) * 3)})
    assert _record(ModuleExtractor()).shape == (2, 3)


def test_a_bare_network_is_refused_at_its_first_call_with_the_wrapper_to_use():
    """Only its call shows that it is no extractor, so this one refusal is not made when the model is built."""
    torch = pytest.importorskip('torch')
    for network in (torch.nn.Linear(2, 2), torch.nn.Sequential(torch.nn.Linear(2, 2)), lambda stimuli: None):
        with pytest.raises(TypeError, match=r"does not take layers: .*PytorchWrapper\(identifier=\.\.\., model=network"
                                            r".*as model=\.$") as refused:
            _record(network)
        assert type(network).__name__ in str(refused.value) and isinstance(refused.value.__cause__, TypeError)


def test_an_extractor_that_gives_layers_to_a_network_inside_keeps_its_own_error():
    torch = pytest.importorskip('torch')

    class Inside(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.network = torch.nn.Linear(2, 2)

        def forward(self, stimuli, layers):
            return self.network(stimuli, layers=layers)
    with pytest.raises(TypeError, match=r"unexpected keyword argument 'layers'$"):
        _record(Inside())


def test_an_absent_readout_layer_is_refused_with_close_matches():
    with pytest.raises(ValueError, match=r"^behavioral_readout_layer: 'lat' is not a layer of the extractor of 'm'\. "
                                         r"Close matches: \['late'\]"):
        BrainScoreModel('m', extractor={'vision': _Extractor()}, behavioral_readout_layer='lat')
    BrainScoreModel('m', extractor={'vision': _Extractor()}, behavioral_readout_layer='late')
    # An extractor that cannot list its layers is not judged.
    BrainScoreModel('m', extractor={'vision': lambda stimuli, layers=None: None}, behavioral_readout_layer='lat')


@pytest.mark.parametrize('layer, names', [
    ('lat', r"Close matches: \['late'\]"),
    ('head.pre_logits', r"The nearest layer names: \['(early', 'late|late', 'early)'\] \(2 in all")])
def test_a_registered_model_with_an_absent_readout_layer_gives_a_load_error_with_the_nearest_layers(layer, names):
    import brainscore
    brainscore.model_registry['absent-readout-x7'] = lambda: BrainScoreModel(
        'absent-readout-x7', extractor={'vision': _Extractor()}, behavioral_readout_layer=layer)
    try:
        with pytest.raises(brainscore.LoadError, match=(
                rf"^'absent-readout-x7' can't load: behavioral_readout_layer: '{layer}' is not a layer of the "
                rf"extractor of 'absent-readout-x7'\. {names}")) as refused:
            brainscore.load_model('absent-readout-x7')
    finally:
        del brainscore.model_registry['absent-readout-x7']
    assert isinstance(refused.value.__cause__, ValueError)


def test_the_message_of_an_absent_input_column_names_the_key_that_reads_each_column():
    model = BrainScoreModel('m', region_layer_map={'IT': 'late'}, extractor={'vision': _Extractor()})
    clips = StimulusSet({'stimulus_id': ['a'], 'video_path': ['a.mp4'], 'note': [1]})
    clips.identifier = 'construction-clips'
    with pytest.raises(ValueError, match='says what kind of input it holds') as refused:
        neural_response(model, clips, ['neural:IT'])
    message = str(refused.value)
    reads, others = message.split('Columns this subject reads, by its extractor key: ')[1].split('If your table has')
    assert "'image_path'" in reads and 'video' not in reads         # a vision key reads pictures only
    assert "'video': ['video', 'video_file_name', 'video_path']" in others
    assert "['stimulus_id', 'note']" in message and 'was removed before this list was made' in message
