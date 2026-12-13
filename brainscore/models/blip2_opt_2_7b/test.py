import pytest
from brainscore import load_model
from tests.model_stand_ins import StandInExtractor, assert_nsd_takes_the_image_only, layer_of, pictures


def test_has_identifier():
    model = load_model('blip2-opt-2.7b')
    assert model.identifier == 'blip2-opt-2.7b'


def _stand_in_blip2(monkeypatch):
    """The family module with a tiny network and stand-in extractors: no weights are loaded."""
    import torch
    from types import SimpleNamespace
    from . import model as family
    network = torch.nn.Module()
    network.vision_model = torch.nn.Linear(1, 1)
    network.language_model = torch.nn.Module()
    network.language_model.model = torch.nn.Module()
    network.language_model.model.decoder = torch.nn.Linear(1, 1)
    monkeypatch.setattr(family, 'load_blip2', lambda identifier: (network, SimpleNamespace(tokenizer=None)))
    monkeypatch.setattr(family, 'picture_extractor', lambda model, processor, identifier, backbone_id=None:
                        StandInExtractor(identifier, [f'encoder.layers.{i}{part}' for i in range(39)
                                                       for part in ('', '.mlp.activation_fn')]))
    monkeypatch.setattr(family, 'TextWrapper', lambda identifier, **kwargs:
                        StandInExtractor(identifier, [f'layers.{i}' for i in range(32)]))
    return family


def test_cortex_names_every_fourth_vision_block_and_a_session_answers_it(monkeypatch, tmp_path):
    import numpy as np
    from brainscore_core.streaming_helpers import neural_response
    family = _stand_in_blip2(monkeypatch)
    expected = tuple(f'encoder.layers.{i}.mlp.activation_fn' for i in (3, 7, 11, 15, 19, 23, 27, 31, 35))
    assert family.CORTEX_LAYERS == expected
    subject = family.get_model('blip2-opt-2.7b')
    assert subject.region_layer_map['cortex'].layer_paths == expected
    assert subject.region_layer_map['cortex'].modality == 'vision'
    assert {r: layer_of(subject.region_layer_map[r]) for r in family.REGION_LAYER_MAP} == family.REGION_LAYER_MAP
    assert 'neural:cortex' in subject.out_channels
    response = neural_response(subject, pictures(tmp_path, 'blip2'), ['neural:cortex'])
    assert list(dict.fromkeys(np.asarray(response['layer'].values).astype(str))) == list(expected)
    assert response.sizes['presentation'] == 3
    assert_nsd_takes_the_image_only(subject)


def test_each_cortex_layer_is_the_mlp_hidden_layer_of_a_vision_block_with_no_weights():
    transformers = pytest.importorskip('transformers')
    import torch
    from .model import CORTEX_LAYERS
    with torch.device('meta'):      # the 39 blocks of the ViT-G of BLIP-2
        network = transformers.Blip2VisionModel(transformers.Blip2VisionConfig(num_hidden_layers=39))
    modules = dict(network.named_modules())
    assert all(layer.endswith('.mlp.activation_fn') and layer in modules for layer in CORTEX_LAYERS)
