import functools

from brainscore import CompositeSelector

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
    import torch
    import timm
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper

    # As the legacy plugin scaling_models: no pretrained weights, then the checkpoint of the scaling study.
    model = timm.create_model('deit3_large_patch16_224', pretrained=False, num_classes=1000)
    state_dict = torch.hub.load_state_dict_from_url(
        'https://epfl-neuroailab-scalinglaws.s3.eu-north-1.amazonaws.com/checkpoints/deit_large_imagenet_full_seed-0/ep300.pt',
        check_hash=True,
        file_name='deit_large_imagenet_full_seed-0_ep300.pt',
        map_location='cpu',
    )
    state_dict = state_dict['state']['model_ema_state_dict']
    state_dict = {key.replace('module.', ''): value for key, value in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)
    preprocessing = functools.partial(_load_preprocess_images, resize_size=256, crop_size=224)
    wrapper = PytorchWrapper(identifier='deit_large_imagenet_full_seed-0', model=model, preprocessing=preprocessing)
    # Each layer has the same values recorded alone or with others: PytorchWrapper runs the network in eval
    # mode with no gradient on every call, and nothing in the network keeps a state between calls.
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
