"""A transformers model loaded with ``from_pretrained`` has an activation cache key in each wrapper family.

``from_pretrained`` puts a ``torch.dtype`` on the model config and on each nested config. On
transformers 5 a config is a dataclass, so the key reads that field itself (on 4 it reads
``to_dict()``, which holds a string). A refused key only logs a warning and extracts again, so
the values do not show it: this file asks for the key. Each model is made from a tiny config,
saved to a temporary folder and loaded from it (no download); a model built directly from a
config keeps ``dtype=None`` and would not show the defect.
"""
import functools

import numpy as np
import pytest
import torch

transformers = pytest.importorskip('transformers')

from brainscore_core.extraction_cache import extraction_fingerprint, file_inputs  # noqa: E402
from brainscore.model_helpers.extractors import cache_signature  # noqa: E402

TINY = dict(hidden_size=8, intermediate_size=16, num_hidden_layers=1, num_attention_heads=2)


@pytest.fixture(autouse=True)
def _store_on(tmp_path, monkeypatch):
    # The key is computed only when the store is on; no entry is read or written here.
    monkeypatch.setenv('RESULTCACHING_DISABLE', '0')
    monkeypatch.setenv('RESULTCACHING_HOME', str(tmp_path / 'store'))
    monkeypatch.chdir(tmp_path)


def _loaded(model, folder, **kwargs):
    """``model`` saved to ``folder`` and loaded from it, as ``from_pretrained`` loads a checkpoint."""
    model.save_pretrained(folder)
    return type(model).from_pretrained(folder, **kwargs).eval()


def _tokenizer():
    tokenizers = pytest.importorskip('tokenizers')
    vocab = {'[PAD]': 0, '[UNK]': 1, 'the': 2, 'cat': 3, 'sat': 4}
    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab=vocab, unk_token='[UNK]'))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    return transformers.PreTrainedTokenizerFast(tokenizer_object=backend, unk_token='[UNK]', pad_token='[PAD]',
                                                model_max_length=16)


def _unified_key(wrapper):
    """The key of a unified wrapper, as its ``_cached`` asks for it."""
    stored = f'_from_{wrapper._INPUTS}_stored'
    inputs = ['the cat sat'] if wrapper._INPUTS == 'texts' else file_inputs([])
    return cache_signature(wrapper, stored, inputs, 'stimuli')


def _vision_key(wrapper):
    """The key of a vision ``PytorchWrapper``, as ``ActivationsExtractorHelper.from_paths`` asks for it."""
    return extraction_fingerprint({'configuration': wrapper._extractor.cache_config(), 'inputs': file_inputs([])},
                                  cache_identifier=f'{type(wrapper._extractor).__name__}/identifier=key')


def _frames(frames, processor):
    return processor(list(frames), return_tensors='pt')['pixel_values']


def text(folder):
    from brainscore.model_helpers.text_wrapper import TextWrapper
    model = transformers.GPT2LMHeadModel(transformers.GPT2Config(n_embd=8, n_layer=1, n_head=2, vocab_size=8,
                                                                 n_positions=16))
    return _unified_key(TextWrapper(_loaded(model, folder), _tokenizer(), identifier='key-text', device='cpu'))


def audio(folder):
    from brainscore.model_helpers.audio_wrapper import AudioWrapper
    config = transformers.Wav2Vec2Config(**TINY, conv_dim=(8,), conv_stride=(5,), conv_kernel=(10,),
                                         num_conv_pos_embeddings=4, num_conv_pos_embedding_groups=2)
    return _unified_key(AudioWrapper(_loaded(transformers.Wav2Vec2Model(config), folder),
                                     transformers.Wav2Vec2FeatureExtractor(), identifier='key-audio', device='cpu'))


def video(folder):
    from brainscore.model_helpers.video_wrapper import VideoWrapper
    config = transformers.VideoMAEConfig(**TINY, image_size=8, patch_size=4, num_frames=2, tubelet_size=2)
    processor = transformers.VideoMAEImageProcessor(size={'shortest_edge': 8}, crop_size={'height': 8, 'width': 8})
    return _unified_key(VideoWrapper(_loaded(transformers.VideoMAEModel(config), folder),
                                     functools.partial(_frames, processor=processor), identifier='key-video',
                                     num_frames=2, device='cpu'))


def vlm_vision(folder):
    from brainscore.model_helpers.vlm_vision_wrapper import VLMVisionWrapper
    model = transformers.SiglipVisionModel(transformers.SiglipVisionConfig(**TINY, image_size=8, patch_size=4))
    return _unified_key(VLMVisionWrapper(_loaded(model, folder), transformers.SiglipImageProcessor(),
                                         identifier='key-vlm', device='cpu'))


def vision(folder):
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper
    from brainscore.models._hf_image import hf_image_preprocessing
    model = transformers.CLIPVisionModel(transformers.CLIPVisionConfig(**TINY, image_size=8, patch_size=4))
    return _vision_key(PytorchWrapper(identifier='key-vision', model=_loaded(model, folder),
                                      preprocessing=hf_image_preprocessing(transformers.CLIPImageProcessor())))


FAMILIES = {'text': text, 'audio': audio, 'video': video, 'vlm_vision': vlm_vision, 'vision': vision}


@pytest.mark.parametrize('family', sorted(FAMILIES))
def test_a_loaded_transformers_model_has_a_key(family, tmp_path):
    torch.manual_seed(0)
    assert FAMILIES[family](tmp_path / family) is not None


def _blip2(folder, dtype):
    config = transformers.Blip2Config(
        vision_config=dict(TINY, image_size=8, patch_size=4),
        qformer_config=dict(TINY, encoder_hidden_size=8),
        text_config=dict(model_type='opt', hidden_size=8, ffn_dim=16, num_hidden_layers=1, num_attention_heads=2,
                         vocab_size=8, word_embed_proj_dim=8, max_position_embeddings=16),
        num_query_tokens=2)
    torch.manual_seed(0)
    model = _loaded(transformers.Blip2ForConditionalGeneration(config), folder, dtype=dtype)
    processor = transformers.Blip2Processor(transformers.BlipImageProcessor(size={'height': 8, 'width': 8}),
                                            _tokenizer(), num_query_tokens=2)
    return model, processor


def test_the_parts_of_blip2_have_a_key_for_each_dtype(tmp_path):
    """BLIP-2's picture and text extractors, built by the family's own functions from a float16 load:
    the vision model and the OPT decoder hold the nested configs, each with its torch.dtype."""
    from brainscore.models.blip2_opt_2_7b.model import picture_extractor, text_extractor
    keys = {}
    for dtype in (torch.float16, torch.float32):
        model, processor = _blip2(tmp_path / str(dtype), dtype)
        assert {model.config.vision_config.dtype, model.config.text_config.dtype} == {dtype}
        keys[dtype] = (_vision_key(picture_extractor(model, processor, 'key-blip2')),
                       _unified_key(text_extractor(model, processor, 'key-blip2')))
        assert None not in keys[dtype]
    assert keys[torch.float16][0] != keys[torch.float32][0]
    assert keys[torch.float16][1] != keys[torch.float32][1]
