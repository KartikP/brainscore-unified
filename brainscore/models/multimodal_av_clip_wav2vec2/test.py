"""The load of each registered identifier is checked by the generic plugin suite
(``brainscore/model_helpers/generic_plugin_tests.py``)."""
import socket

import pytest

from tests.model_stand_ins import (StandInExtractor, UncalledExtractor, Tower,
                                   assert_nsd_takes_the_image_only, layer_of, media, pictures)


@pytest.mark.parametrize('identifier', ['clip-wav2vec', 'vjepa1-wav2vec2', 'random-vjepa1-wav2vec2'])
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
    video = Tower([f'model.encoder.layers.{i}.mlp.activation_fn' for i in range(12)], video_steps)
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
    first_video = np.asarray(response['layer'].values).astype(str) == 'video/model.encoder.layers.1.mlp.activation_fn'
    assert np.allclose(values[:, first_video], (np.arange(3)[:, None] + 1.0) * 2)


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


def test_the_frames_of_a_clip_become_one_step_their_mean():
    import numpy as np
    from .model import FRAMES, frame_mean
    output = np.arange(2 * FRAMES * 3 * 2, dtype=np.float32).reshape(2 * FRAMES, 3, 2)
    step = frame_mean(output)
    assert step.shape == (2, 1, 6)
    assert np.allclose(step[1, 0], output[FRAMES:].reshape(FRAMES, 6).mean(0))


@pytest.mark.parametrize('identifier', ['clip-wav2vec2', 'random-clip-wav2vec2', 'clip-random-wav2vec2',
                                        'random-clip-random-wav2vec2'])
def test_cortex_names_every_clip_vision_block_and_a_session_answers_it(monkeypatch, tmp_path, identifier):
    import numpy as np
    from brainscore_core.streaming_helpers import neural_response
    from brainscore.models.clip_vit_b_32.model import CORTEX_LAYERS as VISION_CORTEX_LAYERS
    from . import model as family
    monkeypatch.setattr(family, '_build_clip_towers', lambda identifier, random_init=False: (
        StandInExtractor(f'{identifier}-vision', [f'encoder.layers.{i}{part}' for i in range(12)
                                                   for part in ('', '.mlp.activation_fn')]),
        UncalledExtractor(f'{identifier}-text', ['encoder.layers.10'])))
    monkeypatch.setattr(family, 'build_audio_wrapper', lambda identifier, random_init=False: (
        UncalledExtractor(f'{identifier}-audio', [f'encoder.layers.{i}' for i in range(12)]), None))
    subject = family.get_model(identifier)
    expected = tuple(f'encoder.layers.{i}.mlp.activation_fn' for i in range(12))
    assert VISION_CORTEX_LAYERS == expected
    assert subject.region_layer_map['cortex'].layer_paths == expected
    assert subject.region_layer_map['cortex'].modality == 'vision'
    # The built map: the regions of clip-vit-b-32, A1 of the audio tower, then cortex.
    assert list(subject.region_layer_map) == ['V1', 'V2', 'V4', 'IT', 'language_system', 'A1', 'cortex']
    assert {r: layer_of(subject.region_layer_map[r]) for r in list(subject.region_layer_map)[:-1]} == {
        'V1': 'encoder.layers.1', 'V2': 'encoder.layers.3', 'V4': 'encoder.layers.6', 'IT': 'encoder.layers.10',
        'language_system': 'encoder.layers.10', 'A1': 'encoder.layers.6'}
    response = neural_response(subject, pictures(tmp_path, 'clip-wav2vec2'), ['neural:cortex'])
    assert list(dict.fromkeys(np.asarray(response['layer'].values).astype(str))) == list(expected)
    assert response.sizes['presentation'] == 3
    assert_nsd_takes_the_image_only(subject)
