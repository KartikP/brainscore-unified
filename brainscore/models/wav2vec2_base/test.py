import pytest


def test_cortex_takes_the_12_encoder_layers_and_a1_is_kept():
    from brainscore.models.wav2vec2_base.model import CORTEX_LAYERS, region_layers
    regions = region_layers()
    assert regions['cortex'].layer_paths == CORTEX_LAYERS and len(CORTEX_LAYERS) == 12
    assert regions['A1'] == 'encoder.layers.6'


@pytest.mark.slow
def test_it_takes_sound_only_and_answers_the_mario_cortex_benchmark():
    from brainscore import load_benchmark, load_model
    model, benchmark = load_model('wav2vec2-base'), load_benchmark('Paugam2025-fMRI-mario-cortex')
    assert model.in_channels == {'audio'} and 'neural:cortex' in model.out_channels
    assert 'audio' in benchmark.required_input_channels


def test_each_cortex_layer_is_the_mlp_hidden_layer_of_an_encoder_layer_with_no_weights():
    transformers = pytest.importorskip('transformers')
    import torch
    from brainscore.models.wav2vec2_base.model import CORTEX_LAYERS
    with torch.device('meta'):
        network = transformers.Wav2Vec2Model(transformers.Wav2Vec2Config())      # wav2vec2-base
    modules = dict(network.named_modules())
    assert all(layer.endswith('.feed_forward.intermediate_act_fn') and layer in modules for layer in CORTEX_LAYERS)
