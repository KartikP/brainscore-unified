import pytest


def test_the_regions_are_those_of_brainscore_vision_and_cortex_names_every_layer():
    from brainscore.models.advprop_efficientnet_b7.model import LAYERS, REGION_LAYER_MAP
    assert {region: REGION_LAYER_MAP[region] for region in ('V1', 'V2', 'V4', 'IT')} == {
        'V1': '_blocks.14',
        'V2': '_blocks.24',
        'V4': '_blocks.11',
        'IT': '_blocks.38'}
    assert list(REGION_LAYER_MAP['cortex'].layer_paths) == LAYERS and len(LAYERS) == 28


@pytest.mark.slow
def test_has_identifier_and_takes_pictures():
    from brainscore import load_model
    model = load_model('AdvProp_efficientnet-b7')
    assert model.identifier == 'AdvProp_efficientnet-b7' and 'vision:image' in model.in_channels
    assert {'neural:V1', 'neural:V2', 'neural:V4', 'neural:IT', 'neural:cortex'} <= set(model.out_channels)
