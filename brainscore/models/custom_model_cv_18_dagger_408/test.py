import pytest


def test_the_regions_are_those_of_brainscore_vision_and_cortex_names_every_layer():
    from brainscore.models.custom_model_cv_18_dagger_408.model import LAYERS, REGION_LAYER_MAP
    assert {region: REGION_LAYER_MAP[region] for region in ('V1', 'V2', 'V4', 'IT')} == {
        'V1': 'blocks.1.blocks.1.4.norm2',
        'V2': 'blocks.1.blocks.1.4.norm2',
        'V4': 'blocks.1.blocks.1.4.norm2',
        'IT': 'blocks.1.blocks.1.4.norm2'}
    assert list(REGION_LAYER_MAP['cortex'].layer_paths) == LAYERS and len(LAYERS) == 21


@pytest.mark.slow
def test_has_identifier_and_takes_pictures():
    from brainscore import load_model
    model = load_model('custom_model_cv_18_dagger_408')
    assert model.identifier == 'custom_model_cv_18_dagger_408' and 'vision:image' in model.in_channels
    assert {'neural:V1', 'neural:V2', 'neural:V4', 'neural:IT', 'neural:cortex'} <= set(model.out_channels)
