import pytest


def test_the_regions_are_those_of_brainscore_vision_and_cortex_names_every_layer():
    from brainscore.models.resnet50_ewconplus_wzc.model import LAYERS, REGION_LAYER_MAP
    assert {region: REGION_LAYER_MAP[region] for region in ('V1', 'V2', 'V4', 'IT')} == {
        'V1': 'layer1.0',
        'V2': 'layer3.1',
        'V4': 'layer3.0',
        'IT': 'layer4.0'}
    assert list(REGION_LAYER_MAP['cortex'].layer_paths) == LAYERS and len(LAYERS) == 16


@pytest.mark.slow
def test_has_identifier_and_takes_pictures():
    from brainscore import load_model
    model = load_model('resnet50_ewconplus_wzc')
    assert model.identifier == 'resnet50_ewconplus_wzc' and 'vision:image' in model.in_channels
    assert {'neural:V1', 'neural:V2', 'neural:V4', 'neural:IT', 'neural:cortex'} <= set(model.out_channels)
