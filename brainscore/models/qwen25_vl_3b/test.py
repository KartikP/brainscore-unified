from pathlib import Path

import pytest

from brainscore import load_model
from brainscore_core.plugin_management.parse_plugin_changes import get_plugin_ids
from tests.model_stand_ins import StandInExtractor, assert_nsd_takes_the_image_only, pictures

HERE = Path(__file__).parent


@pytest.mark.parametrize('identifier', get_plugin_ids('models', [HERE.name], str(HERE.parents[1])))
def test_has_identifier(identifier):
    model = load_model(identifier)
    assert model.identifier == identifier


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
                        StandInExtractor(f'{identifier}-vision', [f'blocks.{i}{part}' for i in range(32)
                                                                   for part in ('', '.mlp.hidden')]))
    monkeypatch.setattr(text_wrapper, 'TextWrapper', lambda identifier, **kwargs:
                        StandInExtractor(identifier, [f'layers.{i}' for i in range(36)]))
    return family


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
    response = neural_response(subject, pictures(tmp_path, 'qwen'), ['neural:cortex'])
    assert list(dict.fromkeys(np.asarray(response['layer'].values).astype(str))) == list(expected)
    assert response.sizes['presentation'] == 3
    assert_nsd_takes_the_image_only(subject)
