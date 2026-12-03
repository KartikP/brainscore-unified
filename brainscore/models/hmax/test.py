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


def test_an_s2_unit_is_read_as_one_tensor_of_its_maps_cropped_to_the_smallest():
    import torch
    from brainscore.models.hmax.helpers.joined import JoinScales
    maps = [torch.arange(2 * 3 * 5 * 5, dtype=torch.float32).reshape(2, 3, 5, 5), torch.ones(2, 3, 4, 4)]
    joined = JoinScales()(maps)
    assert joined.shape == (2, 6, 4, 4)
    assert torch.equal(joined[:, :3], maps[0][:, :, :4, :4]) and torch.equal(joined[:, 3:], maps[1])
