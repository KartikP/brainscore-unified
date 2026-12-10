import pytest


def test_the_regions_are_those_of_brainscore_vision_and_cortex_names_every_layer():
    from brainscore.models.vit_huge_patch14_clip_224_laion2b_ft_in12k_in1k.model import LAYERS, REGION_LAYER_MAP
    assert {region: REGION_LAYER_MAP[region] for region in ('V1', 'V2', 'V4', 'IT')} == {'V1': 'blocks.7.attn.qkv', 'V2': 'blocks.7.attn', 'V4': 'blocks.6.attn.qkv', 'IT': 'blocks.11.attn'}
    assert list(REGION_LAYER_MAP['cortex'].layer_paths) == LAYERS and len(LAYERS) == 32


@pytest.mark.slow
def test_has_identifier_and_takes_pictures():
    from brainscore import load_model
    model = load_model('vit_huge_patch14_clip_224:laion2b_ft_in12k_in1k')
    assert model.identifier == 'vit_huge_patch14_clip_224:laion2b_ft_in12k_in1k' and 'vision:image' in model.in_channels
    assert {'neural:V1', 'neural:V2', 'neural:V4', 'neural:IT', 'neural:cortex'} <= set(model.out_channels)


def test_each_cortex_layer_is_the_mlp_hidden_layer_of_a_block_with_no_weights():
    timm = pytest.importorskip('timm')
    import torch
    from brainscore.models.vit_huge_patch14_clip_224_laion2b_ft_in12k_in1k.model import LAYERS
    with torch.device('meta'):
        network = timm.create_model('vit_huge_patch14_clip_224.laion2b_ft_in12k_in1k', pretrained=False)
    modules = dict(network.named_modules())
    assert all(layer.endswith('.mlp.act') and layer[:-len('.mlp.act')] in modules for layer in LAYERS)
    assert all(layer in modules for layer in LAYERS)
