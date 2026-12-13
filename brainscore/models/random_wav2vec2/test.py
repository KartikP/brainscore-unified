import pytest
from brainscore import load_model


def test_has_identifier():
    model = load_model('random-wav2vec2-base')
    assert model.identifier == 'random-wav2vec2-base'


def test_get_model_builds_a_random_sound_tower_with_the_regions_of_the_trained_model(monkeypatch):
    from brainscore.models.random_wav2vec2 import model
    from brainscore.models.wav2vec2_base.model import region_layers
    calls = []

    class _Tower:
        identifier = 'stand-in'

        def __call__(self, stimuli, layers=None):
            raise RuntimeError('no compute')

    def build(identifier, random_init=False):
        calls.append((identifier, random_init))
        return _Tower(), None
    monkeypatch.setattr(model, 'build_audio_wrapper', build)
    subject = model.get_model('random-wav2vec2-base')
    assert calls == [('random-wav2vec2-base', True)]
    assert repr(dict(subject.region_layer_map)) == repr(region_layers())
