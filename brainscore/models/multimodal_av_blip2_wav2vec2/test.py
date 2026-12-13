from brainscore import load_model
from tests.model_stand_ins import (StandInExtractor, UncalledExtractor, assert_nsd_takes_the_image_only,
                                   layer_of, pictures)


def test_has_identifier():
    model = load_model('blip2-wav2vec2')
    assert model.identifier == 'blip2-wav2vec2'


def test_cortex_names_the_vision_blocks_of_blip2_and_a_session_answers_it(monkeypatch, tmp_path):
    import numpy as np
    import torch
    from brainscore_core.streaming_helpers import neural_response
    import brainscore.models._shared as shared
    from brainscore.models.blip2_opt_2_7b import model as blip2
    from . import model as family
    monkeypatch.setattr(blip2, 'load_blip2', lambda identifier: (torch.nn.Linear(1, 1), None))
    monkeypatch.setattr(blip2, 'picture_extractor', lambda model, processor, identifier, backbone_id=None:
                        StandInExtractor(identifier, [f'encoder.layers.{i}{part}' for i in range(39)
                                                       for part in ('', '.mlp.activation_fn')]))
    # The text extractor and the answering parts read the network; the stand-in has none, and cortex needs neither.
    monkeypatch.setattr(blip2, 'text_extractor', lambda model, processor, identifier:
                        UncalledExtractor(f'{identifier}-text', [family.REGION_LAYER_MAP['language_system']]))
    monkeypatch.setattr(blip2, 'answering_parts', lambda model, processor: dict.fromkeys(
        ('answer', 'reply', 'likelihood'), lambda *args, **kwargs: None))
    monkeypatch.setattr(shared, 'build_audio_wrapper', lambda identifier, random_init=False: (
        UncalledExtractor(f'{identifier}-audio', [f'encoder.layers.{i}' for i in range(12)]), None))
    subject = family.get_model('blip2-wav2vec2')
    assert subject.region_layer_map['cortex'].layer_paths == blip2.CORTEX_LAYERS
    assert subject.region_layer_map['cortex'].modality == 'vision'
    assert {r: layer_of(subject.region_layer_map[r]) for r in family.REGION_LAYER_MAP} == family.REGION_LAYER_MAP
    response = neural_response(subject, pictures(tmp_path, 'blip2-wav2vec2'), ['neural:cortex'])
    assert list(dict.fromkeys(np.asarray(response['layer'].values).astype(str))) == list(blip2.CORTEX_LAYERS)
    assert response.sizes['presentation'] == 3
    assert_nsd_takes_the_image_only(subject)
