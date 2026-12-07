import pytest


def test_the_regions_are_those_of_brainscore_vision_and_cortex_names_every_layer():
    from brainscore.models.resnet50_moclr8deg.model import LAYERS, REGION_LAYER_MAP
    assert {region: REGION_LAYER_MAP[region] for region in ('V1', 'V2', 'V4', 'IT')} == {
        'V1': 'layer2.3',
        'V2': 'layer3.2',
        'V4': 'layer3.0',
        'IT': 'layer4.1'}
    assert list(REGION_LAYER_MAP['cortex'].layer_paths) == LAYERS and len(LAYERS) == 16


@pytest.mark.slow
def test_has_identifier_and_takes_pictures():
    from brainscore import load_model
    model = load_model('resnet50-moclr8deg')
    assert model.identifier == 'resnet50-moclr8deg' and 'vision:image' in model.in_channels
    assert {'neural:V1', 'neural:V2', 'neural:V4', 'neural:IT', 'neural:cortex'} <= set(model.out_channels)
