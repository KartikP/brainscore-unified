import functools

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
    import torch
    import torchvision.models
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper

    # As the legacy plugin scaling_models: no pretrained weights, then the checkpoint of the scaling study.
    model = torchvision.models.resnet152(weights=None)
    state_dict = torch.hub.load_state_dict_from_url(
        'https://epfl-neuroailab-scalinglaws.s3.eu-north-1.amazonaws.com/checkpoints/resnet152_imagenet_full/ep100.pt',
        check_hash=True,
        file_name='resnet152_imagenet_full_ep100.pt',
        map_location='cpu',
    )
    state_dict = state_dict['state']['model']
    state_dict = {key.replace('module.', ''): value for key, value in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)
    preprocessing = functools.partial(_load_preprocess_images, resize_size=256, crop_size=224)
    wrapper = PytorchWrapper(identifier='resnet152_imagenet_full', model=model, preprocessing=preprocessing)
    wrapper.independent_layers = True
    return wrapper


def _load_preprocess_images(image_filepaths, resize_size, crop_size):
    import albumentations as A
    import numpy as np
    from albumentations.pytorch import ToTensorV2
    from PIL import Image

    # interpolation=1 (bilinear) for every model: the legacy helper get_interpolation_mode returns 1 for any
    # name (its test `"linear" or ...` is always true), so the scaling checkpoints were scored this way.
    transforms = A.Compose([
        A.Resize(resize_size, resize_size, p=1.0, interpolation=1),
        A.CenterCrop(crop_size, crop_size, p=1.0),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])
    images = [np.array(Image.open(path).convert('RGB')) for path in image_filepaths]
    return np.stack([transforms(image=image)['image'] for image in images])
