from brainscore import CompositeSelector
from brainscore.models._shared import _build_scaling_wrapper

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

    return _build_scaling_wrapper(
        identifier='resnet152_imagenet_full',
        model=torchvision.models.resnet152(weights=None),
        url='https://epfl-neuroailab-scalinglaws.s3.eu-north-1.amazonaws.com/checkpoints/resnet152_imagenet_full/ep100.pt',
        file_name='resnet152_imagenet_full_ep100.pt',
        state_key='model',
        resize_size=256,
        crop_size=224,
    )
