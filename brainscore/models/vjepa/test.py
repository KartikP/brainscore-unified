import pytest
from brainscore import load_model


def test_has_identifier():
    model = load_model('vjepa2-vitl')
    assert model.identifier == 'vjepa2-vitl'


def test_cortex_takes_every_second_of_the_24_encoder_blocks():
    from brainscore.models.vjepa.model import CORTEX_LAYERS, region_layers
    assert region_layers()['cortex'].layer_paths == CORTEX_LAYERS and len(CORTEX_LAYERS) == 12
    assert CORTEX_LAYERS[-1] == 'encoder.layer.23.mlp.activation'


def test_each_cortex_layer_is_the_mlp_hidden_layer_of_a_block_with_no_weights():
    transformers = pytest.importorskip('transformers')
    import torch
    from brainscore.models.vjepa.model import CORTEX_LAYERS
    with torch.device('meta'):      # the 24 blocks of the ViT-L encoder
        network = transformers.VJEPA2Model(transformers.VJEPA2Config(num_hidden_layers=24))
    modules = dict(network.named_modules())
    assert all(layer.endswith('.mlp.activation') and layer in modules for layer in CORTEX_LAYERS)
