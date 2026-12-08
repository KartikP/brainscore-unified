import functools

from brainscore import CompositeSelector

BIBTEX = """"""

# The MLP hidden layer of each transformer block (``mlp.act``: the output of the activation of the block's
# feed-forward part; owner, 2026-12-08) (the convolution stem before the blocks is one patch embedding).
LAYERS = [f'blocks.{block}.mlp.act' for block in range(12)]

# The four regions as brainscore_vision committed them for this network, and cortex: every layer above.
REGION_LAYER_MAP = {
    'V1': 'blocks.1',
    'V2': 'blocks.3',
    'V4': 'blocks.1',
    'IT': 'blocks.5',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
BEHAVIORAL_READOUT_LAYER = 'fc_norm'


def get_model():
    # The heavy packages are imported here: __init__.py imports this file, and a registration loads none.
    import timm
    import timm.data
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper

    # As the legacy plugin timm_models: the pretrained timm weights and the evaluation transform of timm.
    model = timm.create_model('vit_tiny_r_s16_p8_384.augreg_in21k_ft_in1k', pretrained=True)
    data_config = timm.data.resolve_model_data_config(model)
    transforms = timm.data.create_transform(**data_config, is_training=False)
    preprocessing = functools.partial(_load_preprocess_images, transforms=transforms)
    wrapper = PytorchWrapper(identifier='vit_tiny_r_s16_p8_384:augreg_in21k_ft_in1k', model=model, preprocessing=preprocessing)
    wrapper.independent_layers = True
    return wrapper


def _load_preprocess_images(image_filepaths, transforms):
    import numpy as np
    from PIL import Image

    images = [transforms(Image.open(path).convert('RGB')) for path in image_filepaths]
    return np.stack([np.array(image) for image in images])
