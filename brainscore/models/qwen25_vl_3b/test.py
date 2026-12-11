from pathlib import Path

import pytest

from brainscore import load_model
from brainscore_core.plugin_management.parse_plugin_changes import get_plugin_ids

HERE = Path(__file__).parent


@pytest.mark.parametrize('identifier', get_plugin_ids('models', [HERE.name], str(HERE.parents[1])))
def test_has_identifier(identifier):
    model = load_model(identifier)
    assert model.identifier == identifier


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


@pytest.fixture
def stand_ins(monkeypatch):
    """The family module with a tiny network and stand-in extractors: no weights are loaded."""
    import torch
    from types import SimpleNamespace
    from brainscore.model_helpers import text_wrapper
    from . import model as family
    network = torch.nn.Module()
    network.model = torch.nn.Module()
    network.model.visual = torch.nn.Module()
    network.model.visual.blocks = torch.nn.ModuleList(torch.nn.Linear(1, 1) for _ in range(32))
    network.model.language_model = torch.nn.Module()
    network.model.language_model.layers = torch.nn.ModuleList(torch.nn.Linear(1, 1) for _ in range(36))
    monkeypatch.setattr(family, 'load_qwen', lambda identifier, size: (network, SimpleNamespace(tokenizer=None), {}))
    monkeypatch.setattr(family, '_bf16_provenance', lambda model, processor, download: {})
    monkeypatch.setattr(family, 'picture_extractor', lambda model, processor, identifier:
                        _StandInExtractor(f'{identifier}-vision', [f'blocks.{i}{part}' for i in range(32)
                                                                   for part in ('', '.mlp.hidden')]))
    monkeypatch.setattr(text_wrapper, 'TextWrapper', lambda identifier, **kwargs:
                        _StandInExtractor(identifier, [f'layers.{i}' for i in range(36)]))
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
    stimuli.identifier = f'qwen-cortex-pictures-{n}'
    stimuli.stimulus_paths = {row['stimulus_id']: row['image_file_name'] for row in rows}
    return stimuli


@pytest.mark.parametrize('identifier', ['qwen2.5-vl-3b', 'qwen2.5-vl-3b-vwfa', 'qwen2.5-vl-3b-bf16',
                                        'qwen2.5-vl-7b', 'qwen2.5-vl-7b-vwfa'])
def test_cortex_names_every_third_vision_block_and_a_session_answers_it(stand_ins, tmp_path, identifier):
    import numpy as np
    from brainscore_core.streaming_helpers import neural_response
    expected = tuple(f'blocks.{i}.mlp.hidden' for i in (2, 5, 8, 11, 14, 17, 20, 23, 26, 29))
    assert stand_ins.CORTEX_LAYERS == expected
    subject = stand_ins.get_model(identifier)
    layers = subject.region_layer_map         # also declared by the provenance wrapper of the bf16 registration
    assert layers['cortex'].layer_paths == expected and layers['cortex'].modality == 'vision'
    assert {region: layers[region] for region in ('V1', 'V2', 'V4', 'IT')} == {
        region: stand_ins.REGION_LAYER_MAP[region] for region in ('V1', 'V2', 'V4', 'IT')}
    assert layers['language_system'].layer_path == stand_ins.SIZES[identifier.split('-vwfa')[0].replace(
        '-bf16', '')][2]
    assert layers.get('VWFA') == (stand_ins.VWFA_LAYER if identifier.endswith('-vwfa') else None)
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


def test_the_hidden_module_of_the_gated_mlp_keeps_every_value_and_runs_once():
    torch = pytest.importorskip('torch')
    import copy
    from types import SimpleNamespace
    modeling = pytest.importorskip('transformers.models.qwen2_5_vl.modeling_qwen2_5_vl')
    from .model import add_mlp_hidden_modules
    torch.manual_seed(0)
    mlp = modeling.Qwen2_5_VLMLP(SimpleNamespace(hidden_size=8, intermediate_size=16, hidden_act='silu'), bias=True)
    x = torch.randn(5, 8)
    with torch.no_grad():
        before = mlp(x)
        add_mlp_hidden_modules(SimpleNamespace(blocks=[SimpleNamespace(mlp=mlp)]))
        seen = []
        mlp.hidden.register_forward_hook(lambda module, inputs, output: seen.append(output.clone()))
        after = mlp(x)
        assert len(seen) == 1                             # the hidden layer runs once per input
        copied = copy.deepcopy(mlp)
        mlp.up_proj.weight.add_(1.0)
        assert torch.equal(copied(x), before)             # a deep copy computes with its own modules
    assert torch.equal(before, after)
    assert torch.equal(seen[0], torch.nn.functional.silu(copied.gate_proj(x)) * copied.up_proj(x))   # the product
