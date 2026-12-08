import pytest
from brainscore import load_model


def test_has_identifier():
    model = load_model('random-wav2vec2-base')
    assert model.identifier == 'random-wav2vec2-base'


def test_cortex_takes_the_12_encoder_layers():
    from brainscore.models.random_wav2vec2.model import CORTEX_LAYERS, region_layers
    assert region_layers()['cortex'].layer_paths == CORTEX_LAYERS and len(CORTEX_LAYERS) == 12


def test_each_cortex_layer_is_the_mlp_hidden_layer_of_an_encoder_layer_with_no_weights():
    transformers = pytest.importorskip('transformers')
    import torch
    from brainscore.models.random_wav2vec2.model import CORTEX_LAYERS
    with torch.device('meta'):
        network = transformers.Wav2Vec2Model(transformers.Wav2Vec2Config())      # wav2vec2-base
    modules = dict(network.named_modules())
    assert all(layer.endswith('.feed_forward.intermediate_act_fn') and layer in modules for layer in CORTEX_LAYERS)
