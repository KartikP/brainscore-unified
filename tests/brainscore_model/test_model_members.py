"""The public members of ``BrainScoreModel`` (decision sheet 1, group E).

Four internals are private (``detect_modalities``, ``check_session_support``, ``region_layer_selectors``,
``MODALITY_PRIORITY``); ``region_layer_map`` is a declaration fixed at construction (no setter);
``visual_degrees()`` stays, the legacy facade reads it.
"""
import numpy as np
import pytest

from brainscore import BrainScoreModel, CompositeSelector, FunctionalSelection
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet

pytestmark = pytest.mark.unit


@pytest.mark.parametrize('name', ['detect_modalities', 'check_session_support', 'region_layer_selectors',
                                  'MODALITY_PRIORITY'])
def test_an_internal_is_not_a_public_member(name):
    assert name not in vars(BrainScoreModel)


def test_the_region_layer_map_is_fixed_at_construction():
    model = BrainScoreModel('m', extractor={'vision': lambda stimuli, layers: None},
                            region_layer_map={'IT': 'layer4'})
    with pytest.raises(AttributeError):
        model.region_layer_map = {'IT': 'layer9'}
    assert dict(model.region_layer_map) == {'IT': 'layer4'}
    assert model.visual_degrees() == 8


def test_a_model_region_that_keeps_a_unit_subset_selects_original_units():
    """A subset recording of a model carries the original unit addresses; a subset with none is refused
    from the region's entry in the public ``region_layer_map`` (``test_unit_selection``)."""
    labels = ['word'] * 4 + ['nonword'] * 4
    stimuli = StimulusSet({'stimulus_id': [f's{i}' for i in range(8)], 'sentence': [f'w{i}' for i in range(8)],
                           'label': labels})
    stimuli.identifier = 'model-members-localizer'

    def extractor(stimuli, layers):
        ids = list(stimuli['stimulus_id'])
        return NeuroidAssembly(np.random.RandomState(0).rand(len(ids), 6),
                               coords={'stimulus_id': ('presentation', ids),
                                       'stimulus_index': ('presentation', list(range(len(ids)))),
                                       'neuroid_id': ('neuroid', list(range(6))), 'layer': ('neuroid', ['enc.5'] * 6)},
                               dims=['presentation', 'neuroid'])

    model = BrainScoreModel('m', extractor={'text': extractor},
                            region_layer_map={'VWFA': CompositeSelector((('enc.5', (4, 1)),))})
    selection = FunctionalSelection('VWFA', stimuli, (['word'], ['nonword']), n_units=1).resolve(model)
    assert selection.metadata['unit_population'] == [4, 1] and set(selection.indices) <= {4, 1}
