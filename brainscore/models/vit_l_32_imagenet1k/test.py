import pytest


def test_the_regions_are_those_of_brainscore_vision_and_cortex_names_every_layer():
    from brainscore.models.vit_l_32_imagenet1k.model import LAYERS, REGION_LAYER_MAP
    assert {region: REGION_LAYER_MAP[region] for region in ('V1', 'V2', 'V4', 'IT')} == {
        'V1': 'transformer.blocks.2.pwff.fc2',
        'V2': 'transformer.blocks.16.pwff.fc2',
        'V4': 'transformer.blocks.0.pwff.fc2',
        'IT': 'transformer.blocks.6.pwff.fc2'}
    assert list(REGION_LAYER_MAP['cortex'].layer_paths) == LAYERS and len(LAYERS) == 24


@pytest.mark.slow
def test_has_identifier_and_takes_pictures():
    from brainscore import load_model
    model = load_model('ViT_L_32_imagenet1k')
    assert model.identifier == 'ViT_L_32_imagenet1k' and 'vision:image' in model.in_channels
    assert {'neural:V1', 'neural:V2', 'neural:V4', 'neural:IT', 'neural:cortex'} <= set(model.out_channels)


def test_each_cortex_layer_is_the_gelu_of_a_block_with_its_units_and_no_weights():
    torch = pytest.importorskip('torch')
    vit = pytest.importorskip('pytorch_pretrained_vit')
    from brainscore.models.vit_l_32_imagenet1k.model import LAYERS, add_activation_modules
    with torch.device('meta'):
        network = vit.ViT('L_32_imagenet1k', pretrained=False)
    add_activation_modules(network)
    shapes = {}
    for name in LAYERS:
        network.get_submodule(name).register_forward_hook(
            lambda module, inputs, output, name=name: shapes.__setitem__(name, tuple(output.shape)))
    with torch.no_grad():
        network.eval()(torch.zeros(1, 3, 384, 384, device='meta'))
    assert {shapes[name] for name in LAYERS} == {(1, 145, 4096)}


@pytest.mark.slow
def test_the_gelu_modules_keep_every_value_of_the_network():
    import copy
    torch = pytest.importorskip('torch')
    vit = pytest.importorskip('pytorch_pretrained_vit')
    from brainscore.models.vit_l_32_imagenet1k.model import add_activation_modules
    torch.manual_seed(0)
    network = vit.ViT('L_32_imagenet1k', pretrained=False).eval()
    images = torch.randn(2, 3, 384, 384)
    with torch.no_grad():
        before = network(images)
        add_activation_modules(network)
        after = network(images)
        copied = copy.deepcopy(network)
        for parameter in network.parameters():      # the original changes; the copy computes with its own modules
            parameter.add_(1.0)
        assert torch.equal(copied(images), before)
    assert torch.equal(before, after)


def test_a_deep_copy_of_a_feed_forward_part_computes_with_its_own_modules():
    torch = pytest.importorskip('torch')
    import copy
    from types import SimpleNamespace
    from brainscore.models.vit_l_32_imagenet1k.model import add_activation_modules
    torch.manual_seed(0)
    part = torch.nn.Module()
    part.fc1, part.fc2 = torch.nn.Linear(4, 8), torch.nn.Linear(8, 4)
    network = SimpleNamespace(transformer=SimpleNamespace(blocks=[SimpleNamespace(pwff=part)]))
    add_activation_modules(network)
    x = torch.randn(2, 4)
    with torch.no_grad():
        expected = torch.nn.functional.gelu(part.fc1(x)) @ part.fc2.weight.T + part.fc2.bias
        copied = copy.deepcopy(part)
        part.fc1.weight.add_(1.0)
        assert torch.equal(copied(x), expected) and not torch.equal(part(x), expected)
