"""The extractor of a region comes from the wiring: the one whose layers include it.

In a model with several extractor objects, a region names its extractor only
when its layer name is found in extractors of two input families; an extractor
that cannot list its layers counts as having every layer.
"""
import numpy as np
import pytest

from brainscore import BrainScoreModel, LayerSelector, CompositeSelector
from brainscore_core.compatibility import CompatibilityError, check_compatibility
from brainscore_core.streaming_helpers import stimulus_session, neural_response
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
from brainscore.models.qwen36_27b.model import REGION_LAYER_MAP as QWEN36_MAP
from tests.text_pair_stand_ins import _Extractor, _stimuli
from tests.brainscore_model.routing_stand_ins import Extractor, record_regions

pytestmark = pytest.mark.unit

rng = lambda prefix, n: [f'{prefix}.{i}' for i in range(n)]


class Tower:
    """An extractor that lists its layers and answers one value per stimulus."""

    def __init__(self, layers, value=1.0):
        self._layers, self.value, self.calls = list(layers), value, []

    def layer_names(self):
        return list(self._layers)

    def __call__(self, stimuli, layers, **kwargs):
        ids = list(stimuli['stimulus_id'])
        self.calls.append(list(layers))
        return NeuroidAssembly(
            np.full((len(ids), 2 * len(layers)), self.value), dims=['presentation', 'neuroid'],
            coords={'stimulus_id': ('presentation', ids),
                    'neuroid_id': ('neuroid', [f'{l}.{u}' for l in layers for u in range(2)]),
                    'layer': ('neuroid', [l for l in layers for _ in range(2)])})


class Benchmark:
    identifier = 'stand-in'
    trial_memory = 'none'

    def __init__(self, inputs, outputs):
        self.required_input_channels = frozenset(inputs)
        self.requested_output_channels = frozenset(outputs)


# Fakes with the wiring of the registrations (towers list the layer names of the real networks).
QWEN_VISION, QWEN_TEXT = ['merger', *rng('blocks', 32)], ['norm', *rng('layers', 36)]
WAV2VEC2 = [*rng('feature_extractor.conv_layers', 7), *rng('encoder.layers', 12)]
VJEPA1 = ['backbone', *rng('backbone.blocks', 24)]
CLIP_VISION, CLIP_TEXT = rng('encoder.layers', 12), rng('encoder.layers', 12)
QWEN36_VISION, QWEN36_TEXT = ['merger', *rng('blocks', 27)], ['norm', *rng('layers', 64)]
WIRINGS = {
    'qwen2.5-vl-3b': ({'vision': QWEN_VISION, 'text': QWEN_TEXT},
                      {'V1': ('blocks.2', 'vision'), 'IT': ('blocks.28', 'vision'),
                       'language_system': ('layers.28', 'text')}),
    'qwen3.6-27b': ({'vision': QWEN36_VISION, 'video': QWEN36_VISION, 'text': QWEN36_TEXT},
                    {region: (layer, 'text' if region == 'language_system' else 'vision')
                     for region, layer in QWEN36_MAP.items()}),
    'blip2-opt-2.7b': ({'vision': rng('encoder.layers', 39), 'text': rng('layers', 32)},
                       {'V1': ('encoder.layers.4', 'vision'), 'IT': ('encoder.layers.34', 'vision'),
                        'language_system': ('layers.28', 'text')}),
    'qwen2.5-vl-wav2vec2': ({'vision': QWEN_VISION, 'audio': WAV2VEC2},
                            {'V4': ('blocks.14', 'vision'), 'A1': ('encoder.layers.6', 'audio')}),
    'vjepa1-wav2vec2': ({'video': VJEPA1, 'audio': WAV2VEC2},
                        {'IT': ('backbone.blocks.16', 'video'), 'A1': ('encoder.layers.6', 'audio')}),
}


def _model(wiring, named):
    towers, regions = WIRINGS[wiring]
    extractors = {key: Tower(layers) for key, layers in towers.items()}
    return BrainScoreModel(wiring, region_layer_map={
        region: LayerSelector(layer, modality=modality) if named else layer
        for region, (layer, modality) in regions.items()}, extractor=extractors)


@pytest.mark.parametrize('wiring', sorted(WIRINGS))
def test_a_region_without_a_named_extractor_is_declared_as_a_named_one(wiring):
    named, derived = _model(wiring, named=True), _model(wiring, named=False)
    assert derived.output_inputs == named.output_inputs
    assert (derived.in_channels, derived.out_channels) == (named.in_channels, named.out_channels)
    for region in WIRINGS[wiring][1]:
        image = Benchmark({'vision:image'}, {f'neural:{region}'})
        try:
            expected = check_compatibility(named, image).kind
        except CompatibilityError:
            expected = 'na'
        try:
            got = check_compatibility(derived, image).kind
        except CompatibilityError:
            got = 'na'
        assert got == expected


def test_qwen36_image_and_video_wrappers_need_no_name_and_clips_reach_the_video_one():
    image, video, text = Tower(QWEN36_VISION, 1.0), Tower(QWEN36_VISION, 2.0), Tower(QWEN36_TEXT, 3.0)
    model = BrainScoreModel('qwen3.6-27b', region_layer_map=dict(QWEN36_MAP),
                            extractor={'vision': image, 'video': video, 'text': text})
    assert model.output_inputs['neural:IT'] == {'vision:image', 'vision:video'}
    assert model.output_inputs['neural:language_system'] == {'text'}
    clips = StimulusSet({'stimulus_id': ['c0', 'c1'], 'video_path': ['a.mp4', 'b.mp4']})
    clips.identifier = 'clips'
    session = stimulus_session(clips, ['neural:IT'])
    model.participate(session)
    assert np.all(session.collect('neural:IT').values == 2.0)
    assert video.calls == [[QWEN36_MAP['IT']]] and image.calls == [] and text.calls == []


def test_a_layer_name_in_a_vision_and_a_sound_tower_needs_a_named_extractor():
    towers = {'vision': Tower(rng('encoder.layers', 12)), 'audio': Tower(WAV2VEC2)}
    with pytest.raises(ValueError, match=r"\['A1'\].*names its extractor"):
        BrainScoreModel('picture-and-sound', region_layer_map={'A1': 'encoder.layers.6'},
                        extractor=towers)


def test_a_layer_name_in_two_inputs_needs_a_named_extractor():
    towers = {'vision': Tower(CLIP_VISION), 'text': Tower(CLIP_TEXT)}
    with pytest.raises(ValueError, match=r"\['IT'\].*names its extractor"):
        BrainScoreModel('clip-like', region_layer_map={'IT': 'encoder.layers.10'}, extractor=towers)
    model = BrainScoreModel('clip-like', extractor=towers, region_layer_map={
        'IT': LayerSelector('encoder.layers.10', modality='vision'),
        'language_system': LayerSelector('encoder.layers.10', modality='text')})
    assert model.output_inputs == {'neural:IT': frozenset({'vision:image'}),
                                   'neural:language_system': frozenset({'text'})}


def test_an_extractor_that_cannot_list_its_layers_needs_a_named_extractor():
    def unlisted(stimuli, layers):
        raise AssertionError('not run')
    with pytest.raises(ValueError, match='names its extractor'):
        BrainScoreModel('m', region_layer_map={'A1': 'encoder.layers.6'},
                        extractor={'vision': unlisted, 'audio': Tower(WAV2VEC2)})


def test_the_run_records_a_region_from_the_extractor_that_has_its_layer():
    vision, audio = Tower(QWEN_VISION, 1.0), Tower(WAV2VEC2, 2.0)
    model = BrainScoreModel('picture-and-sound', extractor={'vision': vision, 'audio': audio},
                            region_layer_map={'V4': 'blocks.14', 'A1': 'encoder.layers.6'})
    stimuli = StimulusSet({'stimulus_id': ['s0', 's1'], 'image_file_name': ['a.png', 'b.png']})
    stimuli.identifier = 'pictures'
    session = stimulus_session(stimuli, ['neural:V4'])
    model.participate(session)
    recorded = session.collect('neural:V4')
    assert np.all(recorded.values == 1.0)
    assert vision.calls == [['blocks.14']] and audio.calls == []


@pytest.mark.parametrize('composite', [False, True])
def test_shared_layer_names_keep_towers_and_regions_separate(composite):
    def selector(modality):
        if composite:
            return CompositeSelector((('block', (1,)),), modality=modality)
        return LayerSelector(name='block', modality=modality)
    model = BrainScoreModel('two-towers',
        region_layer_map={'IT': selector('vision'), 'language_system': selector('text')},
        extractor={'vision': _Extractor(np.ones((4, 2))),
                   'text': _Extractor(np.full((4, 2), 9.0))})
    stimuli = _stimuli()
    stimuli['image_path'] = ['unused.png'] * 4
    session = stimulus_session(stimuli, ['neural:IT', 'neural:language_system'])
    model.participate(session)
    it, language = session.collect('neural:IT'), session.collect('neural:language_system')
    width = 1 if composite else 2
    assert it.shape == language.shape == (4, width)
    np.testing.assert_array_equal(it.values, 1)
    np.testing.assert_array_equal(language.values, 9)
    # One region alone reads its declared tower even with both inputs.
    np.testing.assert_array_equal(neural_response(model, stimuli, ['neural:language_system']).values, 9)


def test_a_region_routed_to_a_missing_extractor_is_refused_at_construction():
    with pytest.raises(ValueError, match='no extractor'):
        BrainScoreModel(identifier='routes', region_layer_map={'A1': LayerSelector(name='x', modality='audio')},
                        extractor={'vision': Extractor()})


@pytest.mark.parametrize('modality,column', [('vision', 'image_path'), ('text', 'sentence'),
                                           ('audio', 'audio_path'), ('video', 'video_path')])
def test_every_modality_uses_same_extractor_signature(modality, column):
    extractor = Extractor()
    model = BrainScoreModel(identifier='same-api', region_layer_map={'region': 'layer'},
                            extractor={modality: extractor})
    result, = record_regions(model, [column], 'region')
    assert result.sizes['neuroid'] == 4
    assert extractor.calls == [['layer']]


def test_two_towers_with_same_relative_layer_route_by_selector():
    model = BrainScoreModel(identifier='towers', region_layer_map={
        'IT': LayerSelector(name='encoder.1', modality='vision'),
        'language': LayerSelector(name='encoder.1', modality='text'),
    }, extractor={'vision': Extractor(1), 'text': Extractor(2)})
    it, language = record_regions(model, ['image_path', 'sentence'], 'IT', 'language')
    assert it.values.tolist() == [[1] * 4]
    assert language.values.tolist() == [[2] * 4]


def test_variadic_legacy_wrapper_is_normalized_without_identifier_discovery():
    class Wrapper:
        def __call__(self, *args, **kwargs):
            return Extractor()(*args, **kwargs)
    model = BrainScoreModel(identifier='compatibility', extractor={'vision': Wrapper()},
                            region_layer_map={'IT': 'layer'})
    result, = record_regions(model, ['image_path'], 'IT')
    assert result.shape == (1, 4)


def test_external_selector_routing_does_not_require_a_dataclass():
    from brainscore import UnitSelector
    class ExternalSelector(UnitSelector):
        modality = 'text'

        @property
        def layer_path(self):
            return 'custom.layer'
    selector = ExternalSelector()
    model = BrainScoreModel(
        identifier='external',
        region_layer_map={'region': selector},
        extractor={'text': Extractor(), 'vision': Extractor()},
    )
    assert isinstance(model.region_layer_map['region'], ExternalSelector)
    model = BrainScoreModel(identifier='external', region_layer_map=model.region_layer_map,
                            extractor={'text': Extractor(), 'vision': Extractor()})
    assert model.output_inputs == {'neural:region': frozenset({'text'})}
    result, = record_regions(model, ['sentence'], 'region')
    assert result.shape == (1, 4)
