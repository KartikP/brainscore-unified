import functools

from brainscore import CompositeSelector, rowwise

BIBTEX = """"""

# The output of each residual block over the full depth (3, 4, 6, 3 blocks).
LAYERS = ([f'layer1.{i}' for i in range(3)] + [f'layer2.{i}' for i in range(4)] +
          [f'layer3.{i}' for i in range(6)] + [f'layer4.{i}' for i in range(3)])

# The four regions as brainscore_vision committed them for this network, and cortex: every layer above.
REGION_LAYER_MAP = {
    'V1': 'layer1.0',
    'V2': 'layer3.1',
    'V4': 'layer3.0',
    'IT': 'layer4.0',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
BEHAVIORAL_READOUT_LAYER = 'fc'


def get_model():
    # The heavy packages are imported here: __init__.py imports this file, and a registration loads none.
    import torch
    from brainscore_core.supported_data_standards.brainio.s3 import load_weight_file
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper, load_preprocess_images
    from brainscore.models._resnet50_8deg import resnet50

    model = resnet50(attn_pool=True)
    weights_path = load_weight_file(bucket="brainscore-storage", folder_name="brainscore-vision/models",
                                    relative_path="resnet50-VITO-8deg-cc/resnet50_vito_linear_sdattn.pth",
                                    version_id="null",
                                    sha1="2103a1941017fdb5f58ac77e5587e7a73cd96bd8")
    # strict=False as in the brainscore_vision plugin: a module the file does not hold keeps its random start.
    model.load_state_dict(torch.load(weights_path, map_location='cpu'), strict=False)
    model.eval()
    preprocessing = rowwise(functools.partial(load_preprocess_images, image_size=224))
    wrapper = PytorchWrapper(identifier='resnet50-VITO-8deg-cc', model=model, preprocessing=preprocessing)
    wrapper.independent_layers = True
    return wrapper
