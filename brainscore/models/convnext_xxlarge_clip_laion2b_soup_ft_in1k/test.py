import pytest


def test_the_regions_are_those_of_brainscore_vision_and_cortex_names_every_layer():
    from brainscore.models.convnext_xxlarge_clip_laion2b_soup_ft_in1k.model import LAYERS, REGION_LAYER_MAP
    assert {region: REGION_LAYER_MAP[region] for region in ('V1', 'V2', 'V4', 'IT')} == {'V1': 'stages.2.blocks.1.mlp.fc2', 'V2': 'stages.2.blocks.2', 'V4': 'stages.2.blocks.0.mlp.fc1', 'IT': 'stages.2.blocks.2.conv_dw'}
    assert list(REGION_LAYER_MAP['cortex'].layer_paths) == LAYERS and len(LAYERS) == 40


@pytest.mark.slow
def test_has_identifier_and_takes_pictures():
    from brainscore import load_model
    model = load_model('convnext_xxlarge:clip_laion2b_soup_ft_in1k')
    assert model.identifier == 'convnext_xxlarge:clip_laion2b_soup_ft_in1k' and 'vision:image' in model.in_channels
    assert {'neural:V1', 'neural:V2', 'neural:V4', 'neural:IT', 'neural:cortex'} <= set(model.out_channels)
