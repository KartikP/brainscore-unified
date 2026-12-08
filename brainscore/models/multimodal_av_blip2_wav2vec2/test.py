from brainscore import load_model


def test_has_identifier():
    model = load_model('blip2-wav2vec2')
    assert model.identifier == 'blip2-wav2vec2'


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
    stimuli.identifier = f'blip2-wav2vec2-cortex-pictures-{n}'
    stimuli.stimulus_paths = {row['stimulus_id']: row['image_file_name'] for row in rows}
    return stimuli


def test_cortex_names_the_vision_blocks_of_blip2_and_a_session_answers_it(monkeypatch, tmp_path):
    import numpy as np
    import torch
    from brainscore_core.streaming_helpers import neural_response
    from brainscore.models.blip2_opt_2_7b import model as blip2
    from . import model as family
    monkeypatch.setattr(blip2, 'load_blip2', lambda identifier: (torch.nn.Linear(1, 1), None))
    monkeypatch.setattr(blip2, 'picture_extractor', lambda model, processor, identifier, backbone_id=None:
                        _StandInExtractor(identifier, [f'encoder.layers.{i}{part}' for i in range(39)
                                                       for part in ('', '.mlp.activation_fn')]))
    # The text extractor and the answering parts read the network; the stand-in has none, and cortex needs neither.
    monkeypatch.setattr(blip2, 'text_extractor', lambda model, processor, identifier:
                        _UncalledExtractor(f'{identifier}-text', [family.REGION_LAYER_MAP['language_system']]))
    monkeypatch.setattr(blip2, 'answering_parts', lambda model, processor: dict.fromkeys(
        ('answer', 'reply', 'likelihood'), lambda *args, **kwargs: None))
    monkeypatch.setattr(family, 'build_audio_wrapper', lambda identifier, random_init=False: (
        _UncalledExtractor(f'{identifier}-audio', [f'encoder.layers.{i}' for i in range(12)]), None))
    subject = family.get_model('blip2-wav2vec2')
    assert subject.region_layer_map['cortex'].layer_paths == blip2.CORTEX_LAYERS
    assert subject.region_layer_map['cortex'].modality == 'vision'
    assert {r: _layer(subject.region_layer_map[r]) for r in family.REGION_LAYER_MAP} == family.REGION_LAYER_MAP
    response = neural_response(subject, _pictures(tmp_path), ['neural:cortex'])
    assert list(dict.fromkeys(np.asarray(response['layer'].values).astype(str))) == list(blip2.CORTEX_LAYERS)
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
