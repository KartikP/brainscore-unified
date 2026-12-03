from brainscore import load_model


def test_has_identifier():
    model = load_model('qwen2.5-vl-wav2vec2')
    assert model.identifier == 'qwen2.5-vl-wav2vec2'


def test_cortex_names_the_vision_blocks_of_qwen_and_a_session_answers_it(monkeypatch, tmp_path):
    import numpy as np
    import torch
    from brainscore_core.streaming_helpers import neural_response
    from brainscore.models import _shared
    from brainscore.models.qwen25_vl_3b import model as qwen
    from brainscore.models.qwen25_vl_3b.test import _StandInExtractor, _pictures
    from . import model as family
    monkeypatch.setattr(qwen, 'load_qwen', lambda identifier, size: (torch.nn.Linear(1, 1), None, {}))
    monkeypatch.setattr(qwen, 'picture_extractor', lambda model, processor, identifier:
                        _StandInExtractor(f'{identifier}-vision', [f'blocks.{i}' for i in range(32)]))
    monkeypatch.setattr(_shared, 'build_audio_wrapper', lambda identifier, random_init=False: (
        _StandInExtractor(f'{identifier}-audio', [f'encoder.layers.{i}' for i in range(12)]), None))
    subject = family.get_model('qwen2.5-vl-wav2vec2')
    assert subject.region_layer_selectors['cortex'].layer_paths == qwen.CORTEX_LAYERS
    assert subject.region_layer_selectors['cortex'].modality == 'vision'
    assert {r: s.layer_path for r, s in subject.region_layer_selectors.items()
            if r in family.REGION_LAYER_MAP} == family.REGION_LAYER_MAP
    response = neural_response(subject, _pictures(tmp_path), ['neural:cortex'])
    assert list(dict.fromkeys(np.asarray(response['layer'].values).astype(str))) == list(qwen.CORTEX_LAYERS)
    assert response.sizes['presentation'] == 3
