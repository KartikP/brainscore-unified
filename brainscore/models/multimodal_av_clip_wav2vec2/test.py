"""The load of each registered identifier is checked by the generic plugin suite
(``brainscore/model_helpers/generic_plugin_tests.py``)."""
import socket

import pytest


@pytest.mark.parametrize('identifier', ['clip-wav2vec', 'vjepa1-wav2vec2', 'random-vjepa1-wav2vec2'])
def test_a_wrong_identifier_is_refused_before_any_tower(identifier, monkeypatch):
    from .model import get_model

    def no_network(*args, **kwargs):
        raise OSError('the network is blocked in this check')
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    monkeypatch.setattr(socket.socket, 'connect', no_network)
    with pytest.raises(ValueError, match='list_models'):
        get_model(identifier)


class _Tower:
    """A made-up tower: each layer answers, at each of ``steps`` time bins, the row number plus the step,
    on 4 units scaled by the layer's place."""

    def __init__(self, layers, steps):
        self._layers, self._steps = list(layers), steps
        self.calls = 0

    def layer_names(self):
        return list(self._layers)

    def __call__(self, stimuli, layers):
        from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
        import numpy as np
        self.calls += 1
        rows = np.arange(len(stimuli))[:, None, None] + np.arange(self._steps)[None, :, None]
        values = np.concatenate([rows * np.ones((1, 1, 4)) * (self._layers.index(layer) + 1)
                                 for layer in layers], axis=2)
        return NeuroidAssembly(values, dims=['presentation', 'time_bin', 'neuroid'], coords={
            'stimulus_id': ('presentation', list(stimuli['stimulus_id'])),
            'path': ('presentation', list(stimuli['stimulus_id'])),
            'time_bin_idx': ('time_bin', list(range(self._steps))),
            'layer': ('neuroid', [layer for layer in layers for _ in range(4)]),
            'neuroid_id': ('neuroid', [f'{layer}.{u}' for layer in layers for u in range(4)])})


def _fused(video_steps=3, audio_steps=5):
    from .model import fused_model
    video = _Tower([f'model.encoder.layers.{i}.mlp.activation_fn' for i in range(12)], video_steps)
    audio = _Tower([f'encoder.layers.{i}.feed_forward.intermediate_act_fn' for i in range(12)], audio_steps)
    return fused_model('made-up-fused', video, audio), video, audio


def _media(tmp_path, n=3):
    from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
    rows = []
    for i in range(n):
        paths = {f'{kind}_path': tmp_path / f'tr-{i}.{suffix}'
                 for kind, suffix in (('video', 'mp4'), ('image', 'png'), ('audio', 'wav'))}
        for path in paths.values():
            path.write_bytes(b'')
        rows.append({'stimulus_id': f'tr-{i}', **{k: str(v) for k, v in paths.items()}})
    table = StimulusSet(rows)
    table.identifier = f'made-up-media-{n}'
    table.stimulus_paths = dict(zip(table['stimulus_id'], table['image_path']))
    return table


def test_cortex_is_recorded_from_both_towers_in_one_session(tmp_path):
    import numpy as np
    from brainscore_core.streaming_helpers import neural_response
    from .model import CORTEX_LAYERS
    subject, video, audio = _fused()
    response = neural_response(subject, _media(tmp_path), ['neural:cortex'])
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


class _StandInExtractor:
    """Stands in for a wrapper over ``layers``: two units per layer asked, from the stimulus number and the
    layer's place."""

    def __init__(self, identifier, layers):
        self.identifier, self._layers = identifier, list(layers)

    def layer_names(self):
        return list(self._layers)

    def __call__(self, stimuli, layers, **kwargs):
        import numpy as np
        from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
        ids = list(stimuli['stimulus_id'])
        values = np.array([[index + place, -index - place] for index in range(len(ids))
                           for place in range(len(layers))], dtype=float).reshape(len(ids), -1)
        return NeuroidAssembly(values, dims=['presentation', 'neuroid'], coords={
            'stimulus_id': ('presentation', ids),
            'neuroid_id': ('neuroid', [f'{layer}.{u}' for layer in layers for u in range(2)]),
            'layer': ('neuroid', [layer for layer in layers for _ in range(2)])})


class _UncalledExtractor(_StandInExtractor):
    """An audio stand-in that fails when it is called: ``cortex`` must not reach the audio part."""

    def __call__(self, stimuli, layers, **kwargs):
        raise AssertionError(f'the audio extractor was called for {layers}')


def _pictures(tmp_path, n=3):
    import numpy as np
    import pandas as pd
    from PIL import Image
    from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
    rows = []
    for index in range(n):
        path = tmp_path / f'picture{index}.png'
        Image.fromarray(np.random.RandomState(index).randint(0, 255, (8, 8, 3), dtype=np.uint8)).save(path)
        rows.append({'stimulus_id': f'picture{index}', 'image_file_name': str(path)})
    stimuli = StimulusSet(pd.DataFrame(rows))
    stimuli.identifier = f'clip-wav2vec2-cortex-pictures-{n}'
    stimuli.stimulus_paths = {row['stimulus_id']: row['image_file_name'] for row in rows}
    return stimuli


@pytest.mark.parametrize('identifier', ['clip-wav2vec2', 'random-clip-wav2vec2', 'clip-random-wav2vec2',
                                        'random-clip-random-wav2vec2'])
def test_cortex_names_every_clip_vision_block_and_a_session_answers_it(monkeypatch, tmp_path, identifier):
    import numpy as np
    from brainscore_core.streaming_helpers import neural_response
    from brainscore.models.clip_vit_b_32.model import CORTEX_LAYERS as VISION_CORTEX_LAYERS
    from . import model as family
    monkeypatch.setattr(family, '_build_clip_towers', lambda identifier, random_init=False: (
        _StandInExtractor(f'{identifier}-vision', [f'encoder.layers.{i}{part}' for i in range(12)
                                                   for part in ('', '.mlp.activation_fn')]),
        _UncalledExtractor(f'{identifier}-text', ['encoder.layers.10'])))
    monkeypatch.setattr(family, 'build_audio_wrapper', lambda identifier, random_init=False: (
        _UncalledExtractor(f'{identifier}-audio', [f'encoder.layers.{i}' for i in range(12)]), None))
    subject = family.get_model(identifier)
    expected = tuple(f'encoder.layers.{i}.mlp.activation_fn' for i in range(12))
    assert VISION_CORTEX_LAYERS == expected
    assert subject.region_layer_map['cortex'].layer_paths == expected
    assert subject.region_layer_map['cortex'].modality == 'vision'
    # The built map: the regions of clip-vit-b-32, A1 of the audio tower, then cortex.
    assert list(subject.region_layer_map) == ['V1', 'V2', 'V4', 'IT', 'language_system', 'A1', 'cortex']
    assert {r: _layer(subject.region_layer_map[r]) for r in list(subject.region_layer_map)[:-1]} == {
        'V1': 'encoder.layers.1', 'V2': 'encoder.layers.3', 'V4': 'encoder.layers.6', 'IT': 'encoder.layers.10',
        'language_system': 'encoder.layers.10', 'A1': 'encoder.layers.6'}
    response = neural_response(subject, _pictures(tmp_path), ['neural:cortex'])
    assert list(dict.fromkeys(np.asarray(response['layer'].values).astype(str))) == list(expected)
    assert response.sizes['presentation'] == 3
    _assert_nsd_takes_the_image_only(subject)


def _assert_nsd_takes_the_image_only(subject):
    """``neural:cortex`` needs the image only, and the NSD pre-flight (both forms) consumes the image only."""
    from brainscore_core.compatibility import check_compatibility
    from brainscore.benchmarks.allen2022.benchmark import Allen2022Cortex
    assert subject.output_inputs['neural:cortex'] == frozenset({'vision:image'})
    for identifier, n_images in (('Allen2022-fMRI-nsd-cortex-shared515', 515),
                                 ('Allen2022-fMRI-nsd-cortex-shared1000', 1000)):
        match = check_compatibility(subject, Allen2022Cortex(identifier=identifier, root='/nothing-packaged-here',
                                                             n_images=n_images))
        assert match.consumed_inputs == {'vision:image'} and match.kind == 'full'


def _layer(value):
    """The layer of a ``region_layer_map`` entry: a layer name, or a selector's ``layer_path``."""
    return value if isinstance(value, str) else value.layer_path
