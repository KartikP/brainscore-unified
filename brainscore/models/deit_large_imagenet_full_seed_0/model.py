from brainscore import CompositeSelector
from brainscore.models._shared import _build_scaling_wrapper

BIBTEX = """"""

# The output of each of the 24 transformer blocks.
LAYERS = [
    'blocks.0',
    'blocks.1',
    'blocks.2',
    'blocks.3',
    'blocks.4',
    'blocks.5',
    'blocks.6',
    'blocks.7',
    'blocks.8',
    'blocks.9',
    'blocks.10',
    'blocks.11',
    'blocks.12',
    'blocks.13',
    'blocks.14',
    'blocks.15',
    'blocks.16',
    'blocks.17',
    'blocks.18',
    'blocks.19',
    'blocks.20',
    'blocks.21',
    'blocks.22',
    'blocks.23',
]

# The four regions as brainscore_vision committed them for this network, and cortex: every layer above.
REGION_LAYER_MAP = {
    'V1': 'blocks.4.norm1',
    'V2': 'blocks.9.norm1',
    'V4': 'blocks.9.norm1',
    'IT': 'blocks.20.norm2',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
BEHAVIORAL_READOUT_LAYER = 'fc_norm'


def get_model():
    # The heavy packages are imported here: __init__.py imports this file, and a registration loads none.
    import timm

    return _build_scaling_wrapper(
        identifier='deit_large_imagenet_full_seed-0',
        model=timm.create_model('deit3_large_patch16_224', pretrained=False, num_classes=1000),
        url='https://epfl-neuroailab-scalinglaws.s3.eu-north-1.amazonaws.com/checkpoints/deit_large_imagenet_full_seed-0/ep300.pt',
        file_name='deit_large_imagenet_full_seed-0_ep300.pt',
        state_key='model_ema_state_dict',
        resize_size=256,
        crop_size=224,
    )
