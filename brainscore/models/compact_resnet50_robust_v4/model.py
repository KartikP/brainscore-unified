import functools

from brainscore import CompositeSelector, rowwise

BIBTEX = """@article{cowley2023compact,
    title={Compact deep neural network models of visual cortex},
    author={Cowley, Benjamin R and Stan, Patricia L and Pillow, Jonathan W and Smith, Matthew A},
    journal={bioRxiv},
    pages={2023--11},
    year={2023},
    publisher={Cold Spring Harbor Laboratory}
    }"""

# Each of the five convolution stages after its nonlinearity, the mixing stage and the spatial pooling stage
# (the 88 output units, the model of V4 neurons, not a classifier): 7 layers, all the network has.
LAYERS = ['layer0_act', 'layer1_act', 'layer2_act', 'layer3_act', 'layer4_act', 'mixing_stage',
          'spatial_pool_stage']

# The four regions as brainscore_vision committed them for this network, and cortex: every layer above.
REGION_LAYER_MAP = {
    'V1': 'layer2_act',
    'V2': 'spatial_pool_stage',
    'V4': 'spatial_pool_stage',
    'IT': 'spatial_pool_stage',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
BEHAVIORAL_READOUT_LAYER = 'spatial_pool_stage'


def get_model():
    # The heavy packages are imported here: __init__.py imports this file, and a registration loads none.
    import torch
    from brainscore_core.supported_data_standards.brainio.s3 import load_file
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper
    from .helpers.compact import CompactModel

    file_path = load_file(bucket="brainscore-storage", folder_name="brainscore-vision/models/user_718/",
                          relative_path="compact_ResNet50_robust_V4_50filters.pt",
                          version_id="HR8jQoPvvZpUOjDGCNU_FKDaBl_8kjtF")
    state_dict = torch.load(file_path, map_location='cpu')
    # The brainscore_vision plugin sets the process default to float64 at import, so its network is float64.
    # Here only this network is float64; the weights go into float64 parameters, as there.
    model = CompactModel().double()
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    preprocessing = rowwise(functools.partial(_load_preprocess_images_float64, image_size=224))
    wrapper = PytorchWrapper(identifier='compact_resnet50_robust_V4', model=model, preprocessing=preprocessing)
    wrapper.independent_layers = True
    wrapper.image_size = 224
    return wrapper


def _load_preprocess_images_float64(image_filepaths, image_size):
    """The shared image preparation, run in float64 as under the float64 default of the brainscore_vision plugin
    (its ToTensor and Normalize take the default type)."""
    import torch
    from brainscore_vision.model_helpers.activations.pytorch import load_preprocess_images

    # ponytail: process-wide default for the length of one call; another thread that makes tensors meanwhile
    # also gets float64. Write a float64 preparation of its own if this runs in threads.
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        return load_preprocess_images(image_filepaths, image_size=image_size)
    finally:
        torch.set_default_dtype(default)
