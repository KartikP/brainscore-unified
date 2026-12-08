import functools

from brainscore import CompositeSelector

BIBTEX = """"""

# The output of each of the 36 ConvNeXt blocks of the four stages (depths 3, 3, 27, 3), first to last.
LAYERS = [f'stages.{stage}.blocks.{block}' for stage, depth in enumerate((3, 3, 27, 3)) for block in range(depth)]

# The four regions as brainscore_vision committed them for this network, and cortex: every layer above.
REGION_LAYER_MAP = {
    'V1': 'stages.2.blocks.2.mlp.act',
    'V2': 'stages.2.blocks.15.norm',
    'V4': 'stages.2.blocks.0.conv_dw',
    'IT': 'stages.2.blocks.1.conv_dw',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
BEHAVIORAL_READOUT_LAYER = 'head.pre_logits'


def get_model():
    # The heavy packages are imported here: __init__.py imports this file, and a registration loads none.
    import timm
    import timm.data
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper

    # As the legacy plugin timm_models: the pretrained timm weights and the evaluation transform of timm.
    model = timm.create_model('convnext_xlarge.fb_in22k_ft_in1k', pretrained=True)
    data_config = timm.data.resolve_model_data_config(model)
    transforms = timm.data.create_transform(**data_config, is_training=False)
    preprocessing = functools.partial(_load_preprocess_images, transforms=transforms)
    wrapper = PytorchWrapper(identifier='convnext_xlarge:fb_in22k_ft_in1k', model=model, preprocessing=preprocessing)
    wrapper.independent_layers = True
    return wrapper


def _load_preprocess_images(image_filepaths, transforms):
    import numpy as np
    from PIL import Image

    images = [transforms(Image.open(path).convert('RGB')) for path in image_filepaths]
    return np.stack([np.array(image) for image in images])
