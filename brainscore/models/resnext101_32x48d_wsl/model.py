import functools

from brainscore import CompositeSelector

BIBTEX = """x"""

# The output of each residual block over the full depth (3, 4, 23, 3 blocks; 33 in all, so every block).
LAYERS = [f'layer{stage + 1}.{block}' for stage, count in enumerate([3, 4, 23, 3]) for block in range(count)]

# The four regions as brainscore_vision committed them for this network, and cortex: every layer above.
# The region layers are ReLU modules that run three times in a block; the extractor keeps the last call.
REGION_LAYER_MAP = {
    'V1': 'layer2.2.relu',
    'V2': 'layer3.0.relu',
    'V4': 'layer2.0.relu',
    'IT': 'layer3.20.relu',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
BEHAVIORAL_READOUT_LAYER = 'avgpool'


def get_model():
    # The heavy packages are imported here: __init__.py imports this file, and a registration loads none.
    import torch.hub
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper, load_preprocess_images

    model = torch.hub.load('facebookresearch/WSL-Images', 'resnext101_32x48d_wsl')
    preprocessing = functools.partial(load_preprocess_images, image_size=224)
    wrapper = PytorchWrapper(identifier='resnext101_32x48d_wsl', model=model, preprocessing=preprocessing,
                             batch_size=4)
    # Each layer has the same values recorded alone or with others: PytorchWrapper runs the network in eval
    # mode with no gradient on every call, and nothing in the network keeps a state between calls.
    wrapper.independent_layers = True
    wrapper.image_size = 224
    return wrapper
