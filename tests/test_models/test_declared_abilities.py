"""A registration wires each input and output that its model supports (Contract Rule 2.6).

Each check builds a registered model with stand-in towers (no weights), runs the newly wired ability through
``participate``, shows that an existing region still receives only its own input, and that a session the new
part cannot serve is refused before any tower runs (rule 2.4).
"""
from unittest.mock import MagicMock

import numpy as np
import pytest

from brainscore_core.streaming_helpers import neural_response
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet

pytestmark = pytest.mark.unit


class Tower:
    """A stand-in extractor: its layer names; each call is logged and answers ones."""

    def __init__(self, name, layers, log):
        self.name, self._layers, self.log = name, list(layers), log

    def layer_names(self):
        return list(self._layers)

    def __call__(self, stimuli, layers, **_):
        self.log.append((self.name, tuple(layers)))
        ids = list(stimuli['stimulus_id'])
        return NeuroidAssembly(np.ones((len(ids), len(layers))), dims=['presentation', 'neuroid'], coords={
            'stimulus_id': ('presentation', ids), 'stimulus_path': ('presentation', ids),
            'neuroid_id': ('neuroid', list(layers)), 'layer': ('neuroid', list(layers))})


def sentences():
    table = StimulusSet({'stimulus_id': ['t0', 't1'], 'sentence': ['a real word', 'blick']})
    table.identifier = 'made-up-sentences'
    return table


def pictures(tmp_path):
    paths = [tmp_path / f'p{i}.png' for i in range(2)]
    for path in paths:
        path.write_bytes(b'')
    table = StimulusSet({'stimulus_id': ['p0', 'p1'], 'image_file_name': [str(p) for p in paths]})
    table.identifier = 'made-up-pictures'
    table.stimulus_paths = dict(zip(table['stimulus_id'], table['image_file_name']))
    return table


# --- A5: the CLIP pairs record the language system from CLIP's text tower ---------------------------------------

CLIP_PAIRS = ['clip-wav2vec2', 'random-clip-wav2vec2', 'clip-random-wav2vec2', 'random-clip-random-wav2vec2']


def _clip_pair(identifier, monkeypatch, log):
    from brainscore.models.clip_vit_b_32 import model as family
    from brainscore.models.multimodal_av_clip_wav2vec2 import model as registration
    built = {}

    def text_extractor(clip_model, clip_processor, identifier):
        built['text'] = (clip_model, identifier)
        return Tower('text', [f'encoder.layers.{i}' for i in range(12)], log)

    monkeypatch.setattr(family, 'load_clip', lambda random_init=False: (MagicMock(name='clip'), MagicMock()))
    monkeypatch.setattr(family, 'picture_extractor',
                        lambda *a, **k: Tower('vision', [f'encoder.layers.{i}' for i in range(12)], log))
    monkeypatch.setattr(family, 'text_extractor', text_extractor)
    monkeypatch.setattr(registration, 'build_audio_wrapper',
                        lambda *a, **k: (Tower('audio', [f'encoder.layers.{i}' for i in range(12)], log), None))
    return registration.get_model(identifier), built


@pytest.mark.parametrize('identifier', CLIP_PAIRS)
def test_a_clip_pair_records_the_language_system_from_its_text_tower(identifier, monkeypatch, tmp_path):
    from brainscore.models.clip_vit_b_32.model import REGION_LAYER_MAP as CLIP
    log = []
    subject, built = _clip_pair(identifier, monkeypatch, log)
    assert 'text' in subject.in_channels and 'neural:language_system' in subject.out_channels
    assert built['text'][1] == f'{identifier}-text'          # its own store name, as its picture tower has
    neural_response(subject, sentences(), ['neural:language_system'])
    assert log == [('text', (CLIP['language_system'],))]
    log.clear()
    neural_response(subject, pictures(tmp_path), ['neural:IT'])    # a picture region still sees only the picture
    assert log == [('vision', (CLIP['IT'],))]


def test_a_clip_pair_refuses_a_picture_region_on_sentences_before_any_tower(monkeypatch):
    log = []
    subject, _ = _clip_pair('clip-wav2vec2', monkeypatch, log)
    with pytest.raises(Exception):
        neural_response(subject, sentences(), ['neural:IT'])
    assert log == []

