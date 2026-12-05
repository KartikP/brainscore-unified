import pytest


def test_the_regions_are_those_of_brainscore_vision_and_cortex_names_every_layer():
    from brainscore.models.efficientnet_b2_imagenet_full.model import LAYERS, REGION_LAYER_MAP
    assert {region: REGION_LAYER_MAP[region] for region in ('V1', 'V2', 'V4', 'IT')} == {'V1': 'features.4.0.block.3.0', 'V2': 'features.4.0.block.3.0', 'V4': 'features.4.0.block.3.0', 'IT': 'features.6.0.block.3.0'}
    assert list(REGION_LAYER_MAP['cortex'].layer_paths) == LAYERS and len(LAYERS) == 25


@pytest.mark.slow
def test_has_identifier_and_takes_pictures():
    from brainscore import load_model
    model = load_model('efficientnet_b2_imagenet_full')
    assert model.identifier == 'efficientnet_b2_imagenet_full' and 'vision:image' in model.in_channels
    assert {'neural:V1', 'neural:V2', 'neural:V4', 'neural:IT', 'neural:cortex'} <= set(model.out_channels)
