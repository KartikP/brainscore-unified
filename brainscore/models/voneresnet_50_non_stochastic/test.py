import pytest


def test_the_regions_are_those_of_brainscore_vision_and_cortex_names_every_layer():
    from brainscore.models.voneresnet_50_non_stochastic.model import LAYERS, REGION_LAYER_MAP
    assert {region: REGION_LAYER_MAP[region] for region in ('V1', 'V2', 'V4', 'IT')} == {
        'V1': 'vone_block',
        'V2': 'model.layer3.1',
        'V4': 'model.layer2.1',
        'IT': 'model.layer4.0'}
    assert list(REGION_LAYER_MAP['cortex'].layer_paths) == LAYERS and len(LAYERS) == 17


def test_without_the_vonenet_package_the_error_names_the_install_command(monkeypatch):
    import sys

    from brainscore.models.voneresnet_50_non_stochastic.model import get_model
    monkeypatch.setitem(sys.modules, 'vonenet', None)       # an import of it fails, installed or not
    with pytest.raises(ModuleNotFoundError, match=r'pip install "vonenet @ git\+https://github.com/dicarlolab/vonenet@[0-9a-f]{40}"'):
        get_model()


@pytest.mark.slow
def test_has_identifier_and_takes_pictures():
    from brainscore import load_model
    model = load_model('voneresnet-50-non_stochastic')
    assert model.identifier == 'voneresnet-50-non_stochastic' and 'vision:image' in model.in_channels
    assert {'neural:V1', 'neural:V2', 'neural:V4', 'neural:IT', 'neural:cortex'} <= set(model.out_channels)
