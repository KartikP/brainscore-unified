import functools

from brainscore import CompositeSelector

BIBTEX = """"""

# The output of each of the 40 ConvNeXt blocks of the four stages.
LAYERS = [
    'stages.0.blocks.0',
    'stages.0.blocks.1',
    'stages.0.blocks.2',
    'stages.1.blocks.0',
    'stages.1.blocks.1',
    'stages.1.blocks.2',
    'stages.1.blocks.3',
    'stages.2.blocks.0',
    'stages.2.blocks.1',
    'stages.2.blocks.2',
    'stages.2.blocks.3',
    'stages.2.blocks.4',
    'stages.2.blocks.5',
    'stages.2.blocks.6',
    'stages.2.blocks.7',
    'stages.2.blocks.8',
    'stages.2.blocks.9',
    'stages.2.blocks.10',
    'stages.2.blocks.11',
    'stages.2.blocks.12',
    'stages.2.blocks.13',
    'stages.2.blocks.14',
    'stages.2.blocks.15',
    'stages.2.blocks.16',
    'stages.2.blocks.17',
    'stages.2.blocks.18',
    'stages.2.blocks.19',
    'stages.2.blocks.20',
    'stages.2.blocks.21',
    'stages.2.blocks.22',
    'stages.2.blocks.23',
    'stages.2.blocks.24',
    'stages.2.blocks.25',
    'stages.2.blocks.26',
    'stages.2.blocks.27',
    'stages.2.blocks.28',
    'stages.2.blocks.29',
    'stages.3.blocks.0',
    'stages.3.blocks.1',
    'stages.3.blocks.2',
]

# The four regions as brainscore_vision committed them for this network, and cortex: every layer above.
REGION_LAYER_MAP = {
    'V1': 'stages.2.blocks.1.mlp.fc2',
    'V2': 'stages.2.blocks.2',
    'V4': 'stages.2.blocks.0.mlp.fc1',
    'IT': 'stages.2.blocks.2.conv_dw',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
BEHAVIORAL_READOUT_LAYER = 'head.pre_logits'


def get_model():
    # The heavy packages are imported here: __init__.py imports this file, and a registration loads none.
    import timm
    import timm.data
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper

    # As the legacy plugin timm_models: the pretrained timm weights and the evaluation transform of timm.
    model = timm.create_model('convnext_xxlarge.clip_laion2b_soup_ft_in1k', pretrained=True)
    data_config = timm.data.resolve_model_data_config(model)
    transforms = timm.data.create_transform(**data_config, is_training=False)
    preprocessing = functools.partial(_load_preprocess_images, transforms=transforms)
    wrapper = PytorchWrapper(identifier='convnext_xxlarge:clip_laion2b_soup_ft_in1k', model=model, preprocessing=preprocessing)
    # Each layer has the same values recorded alone or with others: PytorchWrapper runs the network in eval
    # mode with no gradient on every call, and nothing in the network keeps a state between calls.
    wrapper.independent_layers = True
    return wrapper


def _load_preprocess_images(image_filepaths, transforms):
    import numpy as np
    from PIL import Image

    images = [transforms(Image.open(path).convert('RGB')) for path in image_filepaths]
    return np.stack([np.array(image) for image in images])
