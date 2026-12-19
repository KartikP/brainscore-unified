import functools

from brainscore import CompositeSelector, rowwise

BIBTEX = """"""

# The output of each residual block over the full depth (3, 4, 6, 3 blocks).
LAYERS = ([f'layer1.{i}' for i in range(3)] + [f'layer2.{i}' for i in range(4)] +
          [f'layer3.{i}' for i in range(6)] + [f'layer4.{i}' for i in range(3)])

# The four regions as brainscore_vision committed them for this network, and cortex: every layer above.
REGION_LAYER_MAP = {
    'V1': 'layer2.1',
    'V2': 'layer3.0',
    'V4': 'layer2.2',
    'IT': 'layer4.0',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
BEHAVIORAL_READOUT_LAYER = 'avgpool'


def get_model():
    # The heavy packages are imported here: __init__.py imports this file, and a registration loads none.
    import antialiased_cnns
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper, load_preprocess_images

    model = antialiased_cnns.resnet50(pretrained=True)
    preprocessing = rowwise(functools.partial(load_preprocess_images, image_size=224))
    wrapper = PytorchWrapper(identifier='antialiased-r50', model=model, preprocessing=preprocessing)
    wrapper.independent_layers = True
    wrapper.image_size = 224
    return wrapper
