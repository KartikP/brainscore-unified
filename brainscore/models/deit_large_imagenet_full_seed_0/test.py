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


def test_each_cortex_layer_is_the_mlp_hidden_layer_of_a_block_with_no_weights():
    timm = pytest.importorskip('timm')
    import torch
    from brainscore.models.deit_large_imagenet_full_seed_0.model import LAYERS
    with torch.device('meta'):
        network = timm.create_model('deit3_large_patch16_224', pretrained=False)
    modules = dict(network.named_modules())
    assert all(layer.endswith('.mlp.act') and layer[:-len('.mlp.act')] in modules for layer in LAYERS)
    assert all(layer in modules for layer in LAYERS)
