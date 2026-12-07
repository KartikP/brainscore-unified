import pytest


def test_the_regions_are_those_of_brainscore_vision_and_cortex_names_every_layer():
    from brainscore.models.convnext_xlarge_fb_in22k_ft_in1k.model import LAYERS, REGION_LAYER_MAP
    assert {region: REGION_LAYER_MAP[region] for region in ('V1', 'V2', 'V4', 'IT')} == {
        'V1': 'stages.2.blocks.2.mlp.act',
        'V2': 'stages.2.blocks.15.norm',
        'V4': 'stages.2.blocks.0.conv_dw',
        'IT': 'stages.2.blocks.1.conv_dw'}
    assert list(REGION_LAYER_MAP['cortex'].layer_paths) == LAYERS and len(LAYERS) == 36


@pytest.mark.slow
def test_has_identifier_and_takes_pictures():
    from brainscore import load_model
    model = load_model('convnext_xlarge:fb_in22k_ft_in1k')
    assert model.identifier == 'convnext_xlarge:fb_in22k_ft_in1k' and 'vision:image' in model.in_channels
    assert {'neural:V1', 'neural:V2', 'neural:V4', 'neural:IT', 'neural:cortex'} <= set(model.out_channels)
