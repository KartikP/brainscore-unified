"""Shared stand-in extractors and stimulus fixtures for offline model-plugin tests."""


class StandInExtractor:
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


class UncalledExtractor(StandInExtractor):
    """An audio or text stand-in that fails when it is called: ``cortex`` must not reach it."""

    def __call__(self, stimuli, layers, **kwargs):
        raise AssertionError(f'the audio extractor was called for {layers}')


def cortex_pictures(tmp_path, identifier_prefix, n=3):
    """Small synthetic RGB pictures with ``stimuli.identifier = f'{identifier_prefix}-cortex-pictures-{n}'``."""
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
    stimuli.identifier = f'{identifier_prefix}-cortex-pictures-{n}'
    stimuli.stimulus_paths = {row['stimulus_id']: row['image_file_name'] for row in rows}
    return stimuli


def assert_nsd_takes_the_image_only(subject):
    """``neural:cortex`` needs the image only, and the NSD pre-flight (both forms) consumes the image only."""
    from brainscore_core.compatibility import check_compatibility
    from brainscore.benchmarks.allen2022.benchmark import Allen2022Cortex
    assert subject.output_inputs['neural:cortex'] == frozenset({'vision:image'})
    for identifier, n_images in (('Allen2022-fMRI-nsd-cortex-shared515', 515),
                                 ('Allen2022-fMRI-nsd-cortex-shared1000', 1000)):
        match = check_compatibility(subject, Allen2022Cortex(identifier=identifier, root='/nothing-packaged-here',
                                                             n_images=n_images))
        assert match.consumed_inputs == {'vision:image'} and match.kind == 'full'


class StandInTower:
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


def make_fused_pair(fused_factory, video_layers, audio_layers, video_steps=3, audio_steps=5):
    """Build a fused audio-visual subject from two ``StandInTower`` instances."""
    video = StandInTower(video_layers, video_steps)
    audio = StandInTower(audio_layers, audio_steps)
    return fused_factory('made-up-fused', video, audio), video, audio


def make_media_stimuli(tmp_path, n=3):
    """Small synthetic multimodal media StimulusSet with video, image, and audio paths."""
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
