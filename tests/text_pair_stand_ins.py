"""Stand-ins of the text tests: four short sentences, an extractor of fixed values, and a tiny GPT-2 model
as a native ``BrainScoreModel`` and as a legacy language subject behind its adapter. No weights, datasets or
network."""
import functools

import numpy as np
import pytest
import torch

from brainscore import BrainScoreModel
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet


def _stimuli():
    stimuli = StimulusSet({
        'stimulus_id': ['s0', 's1', 's2', 's3'],
        'sentence': ['the cat', 'the dog', 'cat sat', 'dog ran'],
        'image_label': ['real', 'real', 'pseudo', 'pseudo'],
    })
    stimuli.identifier = 'umi-review-synthetic'
    return stimuli


class _Extractor:
    identifier = 'synthetic-extractor'

    def __init__(self, values):
        self.values = values

    def __call__(self, stimuli, layers):
        values = self.values() if callable(self.values) else self.values
        blocks = [np.asarray(values)[:len(stimuli)] for _ in layers]
        width = blocks[0].shape[1]
        return NeuroidAssembly(np.concatenate(blocks, axis=1),
            dims=['presentation', 'neuroid'], coords={
                **{k: ('presentation', list(stimuli[k])) for k in stimuli.columns},
                'layer': ('neuroid', [layer for layer in layers for _ in range(width)]),
                'neuroid_id': ('neuroid', [f'{layer}.{i}' for layer in layers for i in range(width)]),
            })


@pytest.fixture
def language_pair(monkeypatch):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, GPT2Config, GPT2LMHeadModel
    from brainscore.model_helpers.text_wrapper import TextWrapper
    from brainscore_language.model_helpers.huggingface import HuggingfaceSubject
    from brainscore_language.compat.unified_adapter import LanguageModelAdapter

    vocab = {'[PAD]': 0, '[UNK]': 1, 'the': 2, 'cat': 3, 'dog': 4, 'sat': 5, 'ran': 6}
    tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token='[UNK]'))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token='[UNK]',
                                       pad_token='[PAD]', model_max_length=64)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        net = GPT2LMHeadModel(GPT2Config(vocab_size=7, n_positions=64, n_embd=8,
                                       n_layer=1, n_head=2)).eval()
    monkeypatch.setattr('brainscore.model_helpers.device.select_device', lambda device=None: 'cpu')
    monkeypatch.setattr(torch.backends.mps, 'is_available', functools.cache(lambda: False))
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    wrapper = TextWrapper(net, tokenizer, identifier='tiny-new', max_length=64)
    legacy = HuggingfaceSubject('tiny-legacy', {'language_system': 'transformer.h.0'},
                               model=net, tokenizer=tokenizer)
    native = BrainScoreModel('tiny-new', region_layer_map={'language_system': 'transformer.h.0'},
                             extractor={'text': wrapper})
    adapter = LanguageModelAdapter(legacy)
    yield native, adapter
    native.reset()
    adapter.reset()
