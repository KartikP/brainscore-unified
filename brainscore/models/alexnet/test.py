import pytest


def test_the_regions_are_those_of_brainscore_vision_and_cortex_spans_the_depth():
    from brainscore.models.alexnet.model import CORTEX_LAYERS, REGION_LAYER_MAP, region_layers
    assert REGION_LAYER_MAP == {'V1': 'features.2', 'V2': 'features.7', 'V4': 'features.7', 'IT': 'features.12'}
    assert region_layers()['cortex'].layer_paths == CORTEX_LAYERS and len(CORTEX_LAYERS) == 7
    assert set(REGION_LAYER_MAP.values()) <= set(CORTEX_LAYERS)


@pytest.mark.slow
def test_has_identifier_and_takes_pictures():
    from brainscore import load_model
    model = load_model('alexnet')
    assert model.identifier == 'alexnet' and 'vision:image' in model.in_channels
    assert {'neural:V1', 'neural:IT', 'neural:cortex'} <= set(model.out_channels)
