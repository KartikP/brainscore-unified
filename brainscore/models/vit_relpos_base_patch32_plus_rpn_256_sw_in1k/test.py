import pytest


def test_the_regions_are_those_of_brainscore_vision_and_cortex_names_every_layer():
    from brainscore.models.vit_relpos_base_patch32_plus_rpn_256_sw_in1k.model import LAYERS, REGION_LAYER_MAP
    assert {region: REGION_LAYER_MAP[region] for region in ('V1', 'V2', 'V4', 'IT')} == {'V1': 'blocks.3.norm1', 'V2': 'blocks.6.norm1', 'V4': 'blocks.3.norm1', 'IT': 'blocks.8.norm1'}
    assert list(REGION_LAYER_MAP['cortex'].layer_paths) == LAYERS and len(LAYERS) == 12


@pytest.mark.slow
def test_has_identifier_and_takes_pictures():
    from brainscore import load_model
    model = load_model('vit_relpos_base_patch32_plus_rpn_256:sw_in1k')
    assert model.identifier == 'vit_relpos_base_patch32_plus_rpn_256:sw_in1k' and 'vision:image' in model.in_channels
    assert {'neural:V1', 'neural:V2', 'neural:V4', 'neural:IT', 'neural:cortex'} <= set(model.out_channels)


def test_each_cortex_layer_is_the_mlp_hidden_layer_of_a_block_with_no_weights():
    timm = pytest.importorskip('timm')
    import torch
    from brainscore.models.vit_relpos_base_patch32_plus_rpn_256_sw_in1k.model import LAYERS
    with torch.device('meta'):
        network = timm.create_model('vit_relpos_base_patch32_plus_rpn_256.sw_in1k', pretrained=False)
    modules = dict(network.named_modules())
    assert all(layer.endswith('.mlp.act') and layer[:-len('.mlp.act')] in modules for layer in LAYERS)
    assert all(layer in modules for layer in LAYERS)
