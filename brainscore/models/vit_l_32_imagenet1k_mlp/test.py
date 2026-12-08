import pytest

FOLDER = 'vit_l_32_imagenet1k_mlp'
IDENTIFIERS = {'ViT_L_32_imagenet1k-mlp-output', 'ViT_L_32_imagenet1k-mlp-hidden'}


def test_the_regions_are_those_of_the_base_model_and_cortex_names_the_mlp_layers():
    from brainscore.models.vit_l_32_imagenet1k.model import REGION_LAYER_MAP as BASE
    from brainscore.models.vit_l_32_imagenet1k_mlp.model import HIDDEN_LAYERS, OUTPUT_LAYERS, region_layer_map
    for layers, last in ((OUTPUT_LAYERS, 'transformer.blocks.23.pwff.fc2'),
                         (HIDDEN_LAYERS, 'transformer.blocks.23.pwff.act')):
        regions = region_layer_map(layers)
        assert {region: regions[region] for region in ('V1', 'V2', 'V4', 'IT')} == {
            region: BASE[region] for region in ('V1', 'V2', 'V4', 'IT')}
        assert list(regions['cortex'].layer_paths) == layers and len(layers) == 24 and layers[-1] == last


def test_this_folder_registers_both_variants_on_literal_lines():
    import brainscore
    registered = brainscore._registered('brainscore', 'models', 'model_registry')
    assert {identifier for identifier, folders in registered.items() if FOLDER in folders} == IDENTIFIERS


def test_the_layers_exist_and_have_their_units_with_no_weights():
    torch = pytest.importorskip('torch')
    vit = pytest.importorskip('pytorch_pretrained_vit')
    from brainscore.models.vit_l_32_imagenet1k_mlp.model import HIDDEN_LAYERS, OUTPUT_LAYERS, add_activation_modules
    with torch.device('meta'):
        model = vit.ViT('L_32_imagenet1k', pretrained=False)
    add_activation_modules(model)
    shapes = {}
    for name in OUTPUT_LAYERS + HIDDEN_LAYERS:
        model.get_submodule(name).register_forward_hook(
            lambda module, inputs, output, name=name: shapes.__setitem__(name, tuple(output.shape)))
    with torch.no_grad():
        model.eval()(torch.zeros(1, 3, 384, 384, device='meta'))
    assert {shapes[name] for name in OUTPUT_LAYERS} == {(1, 145, 1024)}
    assert {shapes[name] for name in HIDDEN_LAYERS} == {(1, 145, 4096)}


@pytest.mark.slow
def test_the_hidden_variant_keeps_every_value_of_the_base_model():
    torch = pytest.importorskip('torch')
    vit = pytest.importorskip('pytorch_pretrained_vit')
    from brainscore.models.vit_l_32_imagenet1k_mlp.model import add_activation_modules
    torch.manual_seed(0)
    model = vit.ViT('L_32_imagenet1k', pretrained=False).eval()
    images = torch.randn(2, 3, 384, 384)
    with torch.no_grad():
        before = model(images)
        add_activation_modules(model)
        after = model(images)
    assert torch.equal(before, after)


@pytest.mark.slow
@pytest.mark.parametrize('identifier', sorted(IDENTIFIERS))
def test_has_identifier_and_takes_pictures(identifier):
    from brainscore import load_model
    model = load_model(identifier)
    assert model.identifier == identifier and 'vision:image' in model.in_channels
    assert {'neural:V1', 'neural:V2', 'neural:V4', 'neural:IT', 'neural:cortex'} <= set(model.out_channels)
