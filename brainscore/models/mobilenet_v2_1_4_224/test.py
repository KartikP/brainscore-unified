import pytest


def test_the_regions_are_those_of_brainscore_vision_and_cortex_names_every_layer():
    from brainscore.models.mobilenet_v2_1_4_224.model import LAYERS, REGION_LAYER_MAP
    assert {region: REGION_LAYER_MAP[region] for region in ('V1', 'V2', 'V4', 'IT')} == {
        'V1': 'mobilenet_v2.layer.3',
        'V2': 'mobilenet_v2.layer.6',
        'V4': 'mobilenet_v2.layer.6',
        'IT': 'mobilenet_v2.layer.12'}
    assert list(REGION_LAYER_MAP['cortex'].layer_paths) == LAYERS and len(LAYERS) == 18


@pytest.mark.slow
def test_has_identifier_and_takes_pictures():
    from brainscore import load_model
    model = load_model('mobilenet_v2_1_4_224')
    assert model.identifier == 'mobilenet_v2_1_4_224' and 'vision:image' in model.in_channels
    assert {'neural:V1', 'neural:V2', 'neural:V4', 'neural:IT', 'neural:cortex'} <= set(model.out_channels)
