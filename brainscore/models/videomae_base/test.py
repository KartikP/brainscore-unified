import pytest
from brainscore import load_model


def test_has_identifier():
    model = load_model('videomae-base')
    assert model.identifier == 'videomae-base'


def test_cortex_takes_every_encoder_block():
    from brainscore.models.videomae_base.model import CORTEX_LAYERS, region_layers
    assert region_layers()['cortex'].layer_paths == CORTEX_LAYERS


def test_each_cortex_layer_is_the_mlp_hidden_layer_of_a_block_with_no_weights():
    transformers = pytest.importorskip('transformers')
    import torch
    from brainscore.models.videomae_base.model import CORTEX_LAYERS
    with torch.device('meta'):
        network = transformers.VideoMAEModel(transformers.VideoMAEConfig())      # VideoMAE base
    modules = dict(network.named_modules())
    assert all(layer.endswith('.intermediate.intermediate_act_fn') and layer in modules for layer in CORTEX_LAYERS)
