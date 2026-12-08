import functools

from brainscore import CompositeSelector

BIBTEX = """"""

# The MLP hidden layer of each of the 24 Swin blocks of the four stages (depths 2, 2, 18, 2), first to last
# (``mlp.act``: the output of the activation of the block's feed-forward part; owner, 2026-12-08).
LAYERS = [f'layers.{stage}.blocks.{block}.mlp.act' for stage, depth in enumerate((2, 2, 18, 2)) for block in range(depth)]

# The four regions as brainscore_vision committed them for this network, and cortex: every layer above.
REGION_LAYER_MAP = {
    'V1': 'layers.2.downsample.reduction',
    'V2': 'layers.2.blocks.6',
    'V4': 'layers.2.downsample.reduction',
    'IT': 'layers.3.blocks.0.norm2',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
BEHAVIORAL_READOUT_LAYER = 'head.global_pool'


def get_model():
    # The heavy packages are imported here: __init__.py imports this file, and a registration loads none.
    import timm
    import timm.data
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper

    # As the legacy plugin timm_models: the pretrained timm weights and the evaluation transform of timm.
    model = timm.create_model('swin_small_patch4_window7_224.ms_in22k_ft_in1k', pretrained=True)
    data_config = timm.data.resolve_model_data_config(model)
    transforms = timm.data.create_transform(**data_config, is_training=False)
    preprocessing = functools.partial(_load_preprocess_images, transforms=transforms)
    wrapper = PytorchWrapper(identifier='swin_small_patch4_window7_224:ms_in22k_ft_in1k', model=model, preprocessing=preprocessing)
    wrapper.independent_layers = True
    return wrapper


def _load_preprocess_images(image_filepaths, transforms):
    import numpy as np
    from PIL import Image

    images = [transforms(Image.open(path).convert('RGB')) for path in image_filepaths]
    return np.stack([np.array(image) for image in images])
