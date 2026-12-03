import pytest


def test_the_regions_are_those_of_brainscore_vision_and_cortex_names_every_layer():
    from brainscore.models.hmax.model import LAYERS, REGION_LAYER_MAP
    assert {region: REGION_LAYER_MAP[region] for region in ('V1', 'V2', 'V4', 'IT')} == {
        'V1': 'c2_7',
        'V2': 'c2_3',
        'V4': 'c2_0',
        'IT': 'c2_2'}
    assert list(REGION_LAYER_MAP['cortex'].layer_paths) == LAYERS and len(LAYERS) == 40


@pytest.mark.slow
def test_has_identifier_and_takes_pictures():
    from brainscore import load_model
    model = load_model('hmax')
    assert model.identifier == 'hmax' and 'vision:image' in model.in_channels
    assert {'neural:V1', 'neural:V2', 'neural:V4', 'neural:IT', 'neural:cortex'} <= set(model.out_channels)


def test_the_extractor_gives_numpy_for_the_list_output_of_an_s2_unit():
    import numpy as np
    import torch
    from brainscore.models.hmax.helpers.pytorch import PytorchWrapper
    output = [torch.ones(2, 3, 5, 5), torch.ones(2, 3, 4, 4)]  # one S2 unit: one map for each C1 scale
    result = PytorchWrapper._tensor_to_numpy(output)
    assert isinstance(result, np.ndarray) and result.shape == (2, 6, 4, 4)
