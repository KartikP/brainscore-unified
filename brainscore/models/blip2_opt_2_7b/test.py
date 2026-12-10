import pytest
from brainscore import load_model


def test_has_identifier():
    model = load_model('blip2-opt-2.7b')
    assert model.identifier == 'blip2-opt-2.7b'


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


def _stand_in_blip2(monkeypatch):
    """The family module with a tiny network and stand-in extractors: no weights are loaded."""
    import torch
    from types import SimpleNamespace
    from . import model as family
    network = torch.nn.Module()
    network.vision_model = torch.nn.Linear(1, 1)
    network.language_model = torch.nn.Module()
    network.language_model.model = torch.nn.Module()
    network.language_model.model.decoder = torch.nn.Linear(1, 1)
    monkeypatch.setattr(family, 'load_blip2', lambda identifier: (network, SimpleNamespace(tokenizer=None)))
    monkeypatch.setattr(family, 'picture_extractor', lambda model, processor, identifier, backbone_id=None:
                        _StandInExtractor(identifier, [f'encoder.layers.{i}{part}' for i in range(39)
                                                       for part in ('', '.mlp.activation_fn')]))
    monkeypatch.setattr(family, 'TextWrapper', lambda identifier, **kwargs:
                        _StandInExtractor(identifier, [f'layers.{i}' for i in range(32)]))
    return family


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
    stimuli.identifier = f'blip2-cortex-pictures-{n}'
    stimuli.stimulus_paths = {row['stimulus_id']: row['image_file_name'] for row in rows}
    return stimuli


def test_cortex_names_every_fourth_vision_block_and_a_session_answers_it(monkeypatch, tmp_path):
    import numpy as np
    from brainscore_core.streaming_helpers import neural_response
    family = _stand_in_blip2(monkeypatch)
    expected = tuple(f'encoder.layers.{i}.mlp.activation_fn' for i in (3, 7, 11, 15, 19, 23, 27, 31, 35))
    assert family.CORTEX_LAYERS == expected
    subject = family.get_model('blip2-opt-2.7b')
    assert subject.region_layer_map['cortex'].layer_paths == expected
    assert subject.region_layer_map['cortex'].modality == 'vision'
    assert {r: _layer(subject.region_layer_map[r]) for r in family.REGION_LAYER_MAP} == family.REGION_LAYER_MAP
    assert 'neural:cortex' in subject.out_channels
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


def test_each_cortex_layer_is_the_mlp_hidden_layer_of_a_vision_block_with_no_weights():
    transformers = pytest.importorskip('transformers')
    import torch
    from .model import CORTEX_LAYERS
    with torch.device('meta'):      # the 39 blocks of the ViT-G of BLIP-2
        network = transformers.Blip2VisionModel(transformers.Blip2VisionConfig(num_hidden_layers=39))
    modules = dict(network.named_modules())
    assert all(layer.endswith('.mlp.activation_fn') and layer in modules for layer in CORTEX_LAYERS)
