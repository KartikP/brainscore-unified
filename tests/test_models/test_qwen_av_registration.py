"""The Qwen A+V registration builds its vision tower on the Qwen vision encoder."""
from unittest.mock import MagicMock, patch

import pytest
import torch


def test_qwen_av_registration_builds_its_vision_tower():
    pytest.importorskip('transformers')
    import transformers
    from brainscore.models.multimodal_av_qwen_wav2vec2 import model as reg

    qwen = MagicMock()
    visual = torch.nn.Module()
    visual.blocks = torch.nn.ModuleList(torch.nn.Linear(2, 2) for _ in range(32))  # model.visual.blocks.{0-31}
    for block in visual.blocks:         # the MLP part to which the family's load adds its hidden module
        block.mlp = torch.nn.Module()
    qwen.model.visual = visual
    qwen.to.return_value = qwen                         # the family's load puts the model on one device
    audio = MagicMock()
    audio.layer_names.return_value = ['encoder.layers.6']
    text = MagicMock()
    text.layer_names.return_value = ['layers.28']
    with patch('brainscore.model_helpers.downloads.hf_preflight', return_value={}), \
            patch.object(transformers.Qwen2_5_VLForConditionalGeneration,
                         'from_pretrained', return_value=qwen), \
            patch.object(transformers.AutoProcessor, 'from_pretrained',
                         return_value=MagicMock()), \
            patch('brainscore.models.qwen25_vl_3b.model.pin_image_processor',
                  side_effect=lambda p, *a, **k: p), \
            patch('brainscore.models._shared.build_audio_wrapper',
                  return_value=(audio, None)), \
            patch('brainscore.models.qwen25_vl_3b.model.text_extractor', return_value=text), \
            patch('brainscore.models.qwen25_vl_3b.model.answering_parts',
                  return_value={'answer': lambda *a, **k: None, 'reply': lambda prompt: '',
                                'likelihood': lambda *a, **k: {}}):
        model = reg.get_model('qwen2.5-vl-wav2vec2')
    vision = model.extractor['vision']
    assert model.identifier == 'qwen2.5-vl-wav2vec2'
    assert vision.identifier == 'qwen2.5-vl-wav2vec2-vision'
    assert vision._model is visual
