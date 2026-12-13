from brainscore import load_model
from tests.model_stand_ins import (StandInExtractor, UncalledExtractor, assert_nsd_takes_the_image_only,
                                   layer_of, pictures)


def test_has_identifier():
    model = load_model('qwen2.5-vl-wav2vec2')
    assert model.identifier == 'qwen2.5-vl-wav2vec2'


def test_cortex_names_the_vision_blocks_of_qwen_and_a_session_answers_it(monkeypatch, tmp_path):
    import numpy as np
    import torch
    from brainscore_core.streaming_helpers import neural_response
    from brainscore.models import _shared
    from brainscore.models.qwen25_vl_3b import model as qwen
    from . import model as family
    monkeypatch.setattr(qwen, 'load_qwen', lambda identifier, size: (torch.nn.Linear(1, 1), None, {}))
    monkeypatch.setattr(qwen, 'picture_extractor', lambda model, processor, identifier:
                        StandInExtractor(f'{identifier}-vision', [f'blocks.{i}{part}' for i in range(32)
                                                                   for part in ('', '.mlp.hidden')]))
    # The text extractor and the answering parts read the network; the stand-in has none, and cortex needs neither.
    monkeypatch.setattr(qwen, 'text_extractor', lambda model, processor, identifier:
                        UncalledExtractor(f'{identifier}-text', [family.LANGUAGE_LAYER]))
    monkeypatch.setattr(qwen, 'answering_parts', lambda model, processor: dict.fromkeys(
        ('answer', 'reply', 'likelihood'), lambda *args, **kwargs: None))
    monkeypatch.setattr(_shared, 'build_audio_wrapper', lambda identifier, random_init=False: (
        UncalledExtractor(f'{identifier}-audio', [f'encoder.layers.{i}' for i in range(12)]), None))
    subject = family.get_model('qwen2.5-vl-wav2vec2')
    assert subject.region_layer_map['cortex'].layer_paths == qwen.CORTEX_LAYERS
    assert subject.region_layer_map['cortex'].modality == 'vision'
    assert {r: layer_of(subject.region_layer_map[r]) for r in family.REGION_LAYER_MAP} == family.REGION_LAYER_MAP
    response = neural_response(subject, pictures(tmp_path, 'qwen'), ['neural:cortex'])
    assert list(dict.fromkeys(np.asarray(response['layer'].values).astype(str))) == list(qwen.CORTEX_LAYERS)
    assert response.sizes['presentation'] == 3
    assert_nsd_takes_the_image_only(subject)
