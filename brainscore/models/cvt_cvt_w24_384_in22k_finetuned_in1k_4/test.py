import pytest


def test_the_regions_are_those_of_brainscore_vision_and_cortex_names_every_layer():
    from brainscore.models.cvt_cvt_w24_384_in22k_finetuned_in1k_4.model import LAYERS, REGION_LAYER_MAP
    assert {region: REGION_LAYER_MAP[region] for region in ('V1', 'V2', 'V4', 'IT')} == {
        'V1': 'cvt.encoder.stages.2.layers.0',
        'V2': 'cvt.encoder.stages.2.layers.0',
        'V4': 'cvt.encoder.stages.2.layers.0',
        'IT': 'cvt.encoder.stages.2.layers.3'}
    assert list(REGION_LAYER_MAP['cortex'].layer_paths) == LAYERS and len(LAYERS) == 24


@pytest.mark.slow
def test_has_identifier_and_takes_pictures():
    from brainscore import load_model
    model = load_model('cvt_cvt-w24-384-in22k_finetuned-in1k_4')
    assert model.identifier == 'cvt_cvt-w24-384-in22k_finetuned-in1k_4' and 'vision:image' in model.in_channels
    assert {'neural:V1', 'neural:V2', 'neural:V4', 'neural:IT', 'neural:cortex'} <= set(model.out_channels)


def test_each_cortex_layer_is_the_mlp_hidden_layer_of_a_block_with_no_weights():
    transformers = pytest.importorskip('transformers')
    import torch
    from brainscore.models.cvt_cvt_w24_384_in22k_finetuned_in1k_4.model import LAYERS
    with torch.device('meta'):
        network = transformers.CvtForImageClassification(transformers.CvtConfig(depth=[2, 2, 20]))
    modules = dict(network.named_modules())
    assert all(layer.endswith('.intermediate.activation') and layer in modules for layer in LAYERS)
