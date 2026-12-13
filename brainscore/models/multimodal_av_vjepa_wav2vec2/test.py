"""The load of each registered identifier is checked by the generic plugin suite
(``brainscore/model_helpers/generic_plugin_tests.py``)."""
import socket

import pytest

from tests.model_stand_ins import Tower, media


@pytest.mark.parametrize('identifier', ['vjepa-wav2vec2', 'clip-wav2vec2', 'random-clip-wav2vec2'])
def test_a_wrong_identifier_is_refused_before_any_tower(identifier, monkeypatch):
    from .model import get_model

    def no_network(*args, **kwargs):
        raise OSError('the network is blocked in this check')
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    monkeypatch.setattr(socket.socket, 'connect', no_network)
    with pytest.raises(ValueError, match='list_models'):
        get_model(identifier)


def _fused(video_steps=3, audio_steps=5):
    from .model import fused_model
    video = Tower([f'backbone.blocks.{i}.mlp.act' for i in range(24)], video_steps)
    audio = Tower([f'encoder.layers.{i}.feed_forward.intermediate_act_fn' for i in range(12)], audio_steps)
    return fused_model('made-up-fused', video, audio), video, audio


def test_cortex_is_recorded_from_both_towers_in_one_session(tmp_path):
    import numpy as np
    from brainscore_core.streaming_helpers import neural_response
    from .model import CORTEX_LAYERS
    subject, video, audio = _fused()
    response = neural_response(subject, media(tmp_path), ['neural:cortex'])
    layers = list(dict.fromkeys(np.asarray(response['layer'].values).astype(str)))
    assert layers == list(CORTEX_LAYERS) and len(layers) == 12
    assert {layer.partition('/')[0] for layer in layers} == {'video', 'audio'}
    assert video.calls == 1 and audio.calls == 1
    values = np.asarray(response.transpose('presentation', 'neuroid').values)
    # each tower's time bins are averaged: row r, steps 0..S-1 -> r + (S - 1) / 2, times the layer's place
    first_audio = np.asarray(response['layer'].values).astype(str) == 'audio/encoder.layers.1.feed_forward.intermediate_act_fn'
    assert np.allclose(values[:, first_audio], (np.arange(3)[:, None] + 2.0) * 2)
    first_video = np.asarray(response['layer'].values).astype(str) == 'video/backbone.blocks.3.mlp.act'
    assert np.allclose(values[:, first_video], (np.arange(3)[:, None] + 1.0) * 4)


def test_the_mario_cortex_benchmark_runs_it_and_a_benchmark_without_the_sound_is_not_applicable():
    import numpy as np
    import brainscore
    from brainscore_core.compatibility import check_compatibility
    from brainscore.benchmarks.paugam2025.benchmark import Paugam2025Mario
    subject, video, audio = _fused()
    mario = Paugam2025Mario(('sub-01',), identifier='Paugam2025-fMRI-mario-cortex', root='/nothing-packaged-here')
    assert check_compatibility(subject, mario).consumed_inputs == {'vision:video', 'audio'}
    assert subject.in_channels >= {'vision:video', 'audio'} and 'neural:cortex' in subject.out_channels

    offers = Paugam2025Mario(('sub-01',), identifier='made-up-no-sound', root='/nothing-packaged-here')
    offers.required_input_channels = frozenset({'vision:video', 'vision:image'})    # no sound
    score = brainscore.score(subject, offers, check_mem=False)
    assert np.isnan(float(score)) and video.calls == 0 and audio.calls == 0
