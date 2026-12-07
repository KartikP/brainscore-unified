import functools

from brainscore import CompositeSelector

BIBTEX = """"""

# The output of each residual block over the full depth (3, 4, 6, 3 blocks).
LAYERS = ([f'layer1.{i}' for i in range(3)] + [f'layer2.{i}' for i in range(4)] +
          [f'layer3.{i}' for i in range(6)] + [f'layer4.{i}' for i in range(3)])

# The four regions as brainscore_vision committed them for this network, and cortex: every layer above.
REGION_LAYER_MAP = {
    'V1': 'layer3.0.downsample.0',
    'V2': 'layer4.0.downsample.0',
    'V4': 'layer3.0.downsample.0',
    'IT': 'layer4.0.downsample.0',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
BEHAVIORAL_READOUT_LAYER = 'avgpool'


def get_model():
    # The heavy packages are imported here: __init__.py imports this file, and a registration loads none.
    import torch
    import torchvision.models
    from brainscore_core.supported_data_standards.brainio.s3 import load_weight_file
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper, load_preprocess_images

    model = torchvision.models.resnet50()
    weights_path = load_weight_file(bucket="brainscore-storage", folder_name="brainscore-vision/models",
                                    relative_path="resnet-50-robust/ImageNet.pt",
                                    version_id="null",
                                    sha1="cc6e4441abc8ad6d2f4da5db84836e544bfb53fd")
    checkpoint = torch.load(weights_path, map_location=torch.device('cpu'))
    # Remove the attacker weights and the two weights of the input normalization.
    weights = checkpoint['model']
    weights = {k[len('module.model.'):]: v for k, v in weights.items() if 'attacker' not in k}
    weights = {k: weights[k] for k in list(weights.keys())[2:]}
    model.load_state_dict(weights)
    preprocessing = functools.partial(load_preprocess_images, image_size=224)
    # The brainscore_vision plugin names its extractor 'resnet50'; the two share one activation store.
    wrapper = PytorchWrapper(identifier='resnet50', model=model, preprocessing=preprocessing)
    # Each layer has the same values recorded alone or with others: PytorchWrapper runs the network in eval
    # mode with no gradient on every call, and nothing in the network keeps a state between calls.
    wrapper.independent_layers = True
    wrapper.image_size = 224
    return wrapper
