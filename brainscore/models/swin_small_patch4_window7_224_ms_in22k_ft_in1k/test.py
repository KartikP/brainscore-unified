import pytest


def test_the_regions_are_those_of_brainscore_vision_and_cortex_names_every_layer():
    from brainscore.models.swin_small_patch4_window7_224_ms_in22k_ft_in1k.model import LAYERS, REGION_LAYER_MAP
    assert {region: REGION_LAYER_MAP[region] for region in ('V1', 'V2', 'V4', 'IT')} == {
        'V1': 'layers.2.downsample.reduction',
        'V2': 'layers.2.blocks.6',
        'V4': 'layers.2.downsample.reduction',
        'IT': 'layers.3.blocks.0.norm2'}
    assert list(REGION_LAYER_MAP['cortex'].layer_paths) == LAYERS and len(LAYERS) == 24


@pytest.mark.slow
def test_has_identifier_and_takes_pictures():
    from brainscore import load_model
    model = load_model('swin_small_patch4_window7_224:ms_in22k_ft_in1k')
    assert model.identifier == 'swin_small_patch4_window7_224:ms_in22k_ft_in1k' and 'vision:image' in model.in_channels
    assert {'neural:V1', 'neural:V2', 'neural:V4', 'neural:IT', 'neural:cortex'} <= set(model.out_channels)


def test_each_cortex_layer_is_the_mlp_hidden_layer_of_a_block_with_no_weights():
    timm = pytest.importorskip('timm')
    import torch
    from brainscore.models.swin_small_patch4_window7_224_ms_in22k_ft_in1k.model import LAYERS
    with torch.device('meta'):
        network = timm.create_model('swin_small_patch4_window7_224.ms_in22k_ft_in1k', pretrained=False)
    modules = dict(network.named_modules())
    assert all(layer.endswith('.mlp.act') and layer in modules for layer in LAYERS)
