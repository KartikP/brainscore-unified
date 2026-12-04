import pytest


def test_the_regions_are_those_of_brainscore_vision_and_cortex_names_every_layer():
    from brainscore.models.mobilenet_v2_1_4_224.model import LAYERS, REGION_LAYER_MAP
    assert {region: REGION_LAYER_MAP[region] for region in ('V1', 'V2', 'V4', 'IT')} == {
        'V1': 'mobilenet_v2.layer.3',
        'V2': 'mobilenet_v2.layer.6',
        'V4': 'mobilenet_v2.layer.6',
        'IT': 'mobilenet_v2.layer.12'}
    assert list(REGION_LAYER_MAP['cortex'].layer_paths) == LAYERS and len(LAYERS) == 18


def test_the_classifier_and_the_logits_give_the_1000_imagenet_classes(monkeypatch, tmp_path):
    # A narrow network with random weights in place of the checkpoint: 1001 outputs, class 0 the background.
    import numpy as np
    from PIL import Image
    from transformers import MobileNetV2Config, MobileNetV2ForImageClassification

    from brainscore.models.mobilenet_v2_1_4_224.model import get_model
    network = MobileNetV2ForImageClassification(MobileNetV2Config(num_labels=1001, depth_multiplier=0.35))
    monkeypatch.setattr(MobileNetV2ForImageClassification, 'from_pretrained', lambda *args, **kwargs: network)
    monkeypatch.setenv('RESULTCACHING_DISABLE', '1')
    picture = tmp_path / 'picture.png'
    Image.fromarray(np.zeros((224, 224, 3), np.uint8)).save(picture)
    extractor = get_model()
    logits = extractor([str(picture)], layers=['logits'])
    assert logits.sizes['neuroid'] == 1000
    np.testing.assert_array_equal(logits.values, extractor([str(picture)], layers=['classifier']).values)


@pytest.mark.slow
def test_has_identifier_and_takes_pictures():
    from brainscore import load_model
    model = load_model('mobilenet_v2_1_4_224')
    assert model.identifier == 'mobilenet_v2_1_4_224' and 'vision:image' in model.in_channels
    assert {'neural:V1', 'neural:V2', 'neural:V4', 'neural:IT', 'neural:cortex'} <= set(model.out_channels)
