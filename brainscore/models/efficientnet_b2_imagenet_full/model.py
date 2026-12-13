from brainscore import CompositeSelector

BIBTEX = """"""

# The stem, the output of each of the 23 inverted-residual blocks, and the last convolution stage.
LAYERS = [
    'features.0',
    'features.1.0',
    'features.1.1',
    'features.2.0',
    'features.2.1',
    'features.2.2',
    'features.3.0',
    'features.3.1',
    'features.3.2',
    'features.4.0',
    'features.4.1',
    'features.4.2',
    'features.4.3',
    'features.5.0',
    'features.5.1',
    'features.5.2',
    'features.5.3',
    'features.6.0',
    'features.6.1',
    'features.6.2',
    'features.6.3',
    'features.6.4',
    'features.7.0',
    'features.7.1',
    'features.8',
]

# The four regions as brainscore_vision committed them for this network, and cortex: every layer above.
REGION_LAYER_MAP = {
    'V1': 'features.4.0.block.3.0',
    'V2': 'features.4.0.block.3.0',
    'V4': 'features.4.0.block.3.0',
    'IT': 'features.6.0.block.3.0',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
BEHAVIORAL_READOUT_LAYER = 'avgpool'


def get_model():
    # The heavy packages are imported here: __init__.py imports this file, and a registration loads none.
    import torchvision.models
    from brainscore.models._scaling import scaling_extractor

    # As the legacy plugin scaling_models: no pretrained weights, then the checkpoint of the scaling study.
    return scaling_extractor(
        'efficientnet_b2_imagenet_full',
        lambda: torchvision.models.efficientnet_b2(weights=None),
        'https://epfl-neuroailab-scalinglaws.s3.eu-north-1.amazonaws.com/checkpoints/efficientnet_b2_imagenet_full/ep100.pt',
        'efficientnet_b2_imagenet_full_ep100.pt',
        resize_size=288, crop_size=288)
