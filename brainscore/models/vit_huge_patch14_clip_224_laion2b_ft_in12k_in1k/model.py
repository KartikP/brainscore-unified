import functools

from brainscore import CompositeSelector

BIBTEX = """"""

# The output of each of the 32 transformer blocks.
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
    'blocks.24',
    'blocks.25',
    'blocks.26',
    'blocks.27',
    'blocks.28',
    'blocks.29',
    'blocks.30',
    'blocks.31',
]

# The four regions as brainscore_vision committed them for this network, and cortex: every layer above.
REGION_LAYER_MAP = {
    'V1': 'blocks.7.attn.qkv',
    'V2': 'blocks.7.attn',
    'V4': 'blocks.6.attn.qkv',
    'IT': 'blocks.11.attn',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
BEHAVIORAL_READOUT_LAYER = 'fc_norm'


def get_model():
    # The heavy packages are imported here: __init__.py imports this file, and a registration loads none.
    import timm
    import timm.data
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper

    # As the legacy plugin timm_models: the pretrained timm weights and the evaluation transform of timm.
    model = timm.create_model('vit_huge_patch14_clip_224.laion2b_ft_in12k_in1k', pretrained=True)
    data_config = timm.data.resolve_model_data_config(model)
    transforms = timm.data.create_transform(**data_config, is_training=False)
    preprocessing = functools.partial(_load_preprocess_images, transforms=transforms)
    wrapper = PytorchWrapper(identifier='vit_huge_patch14_clip_224:laion2b_ft_in12k_in1k', model=model, preprocessing=preprocessing)
    # Each layer has the same values recorded alone or with others: PytorchWrapper runs the network in eval
    # mode with no gradient on every call, and nothing in the network keeps a state between calls.
    wrapper.independent_layers = True
    return wrapper


def _load_preprocess_images(image_filepaths, transforms):
    import numpy as np
    from PIL import Image

    images = [transforms(Image.open(path).convert('RGB')) for path in image_filepaths]
    return np.stack([np.array(image) for image in images])
