import pytest


def test_the_regions_are_those_of_brainscore_vision_and_cortex_names_every_layer():
    from brainscore.models.vit_l_32_imagenet1k.model import LAYERS, REGION_LAYER_MAP
    assert {region: REGION_LAYER_MAP[region] for region in ('V1', 'V2', 'V4', 'IT')} == {
        'V1': 'transformer.blocks.2.pwff.fc2',
        'V2': 'transformer.blocks.16.pwff.fc2',
        'V4': 'transformer.blocks.0.pwff.fc2',
        'IT': 'transformer.blocks.6.pwff.fc2'}
    assert list(REGION_LAYER_MAP['cortex'].layer_paths) == LAYERS and len(LAYERS) == 24


@pytest.mark.slow
def test_has_identifier_and_takes_pictures():
    from brainscore import load_model
    model = load_model('ViT_L_32_imagenet1k')
    assert model.identifier == 'ViT_L_32_imagenet1k' and 'vision:image' in model.in_channels
    assert {'neural:V1', 'neural:V2', 'neural:V4', 'neural:IT', 'neural:cortex'} <= set(model.out_channels)
