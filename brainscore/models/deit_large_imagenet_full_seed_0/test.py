import pytest


def test_the_regions_are_those_of_brainscore_vision_and_cortex_names_every_layer():
    from brainscore.models.deit_large_imagenet_full_seed_0.model import LAYERS, REGION_LAYER_MAP
    assert {region: REGION_LAYER_MAP[region] for region in ('V1', 'V2', 'V4', 'IT')} == {'V1': 'blocks.4.norm1', 'V2': 'blocks.9.norm1', 'V4': 'blocks.9.norm1', 'IT': 'blocks.20.norm2'}
    assert list(REGION_LAYER_MAP['cortex'].layer_paths) == LAYERS and len(LAYERS) == 24


@pytest.mark.slow
def test_has_identifier_and_takes_pictures():
    from brainscore import load_model
    model = load_model('deit_large_imagenet_full_seed-0')
    assert model.identifier == 'deit_large_imagenet_full_seed-0' and 'vision:image' in model.in_channels
    assert {'neural:V1', 'neural:V2', 'neural:V4', 'neural:IT', 'neural:cortex'} <= set(model.out_channels)
