from brainscore import CompositeSelector

BIBTEX = """"""

# The output of every 2nd of the 50 residual blocks (3, 8, 36, 3), from the first, and the last block:
# 26 layers (the rule: at most 40, every k-th block with the smallest such k).
_BLOCKS = [f'layer{stage + 1}.{block}' for stage, depth in enumerate((3, 8, 36, 3)) for block in range(depth)]
LAYERS = _BLOCKS[::2] + _BLOCKS[-1:]

# The four regions as brainscore_vision committed them for this network, and cortex: every layer above.
REGION_LAYER_MAP = {
    'V1': 'layer1.0.bn1',
    'V2': 'layer3.3.bn3',
    'V4': 'layer3.0.bn3',
    'IT': 'layer3.34.bn3',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
BEHAVIORAL_READOUT_LAYER = 'avgpool'


def get_model():
    # The heavy packages are imported here: __init__.py imports this file, and a registration loads none.
    import torchvision.models
    from brainscore.models._scaling import scaling_extractor

    # As the legacy plugin scaling_models: no pretrained weights, then the checkpoint of the scaling study.
    return scaling_extractor(
        'resnet152_imagenet_full',
        lambda: torchvision.models.resnet152(weights=None),
        'https://epfl-neuroailab-scalinglaws.s3.eu-north-1.amazonaws.com/checkpoints/resnet152_imagenet_full/ep100.pt',
        'resnet152_imagenet_full_ep100.pt')
