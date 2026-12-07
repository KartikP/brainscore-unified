import functools

from brainscore import CompositeSelector

BIBTEX = """"""

# The output of each of the 36 CNBlocks of the four stages (the downsampling layers between them are left out).
LAYERS = [
    'features.1.0',
    'features.1.1',
    'features.1.2',
    'features.3.0',
    'features.3.1',
    'features.3.2',
    'features.5.0',
    'features.5.1',
    'features.5.2',
    'features.5.3',
    'features.5.4',
    'features.5.5',
    'features.5.6',
    'features.5.7',
    'features.5.8',
    'features.5.9',
    'features.5.10',
    'features.5.11',
    'features.5.12',
    'features.5.13',
    'features.5.14',
    'features.5.15',
    'features.5.16',
    'features.5.17',
    'features.5.18',
    'features.5.19',
    'features.5.20',
    'features.5.21',
    'features.5.22',
    'features.5.23',
    'features.5.24',
    'features.5.25',
    'features.5.26',
    'features.7.0',
    'features.7.1',
    'features.7.2',
]

# The four regions as brainscore_vision committed them for this network, and cortex: every layer above.
REGION_LAYER_MAP = {
    'V1': 'features.4.0',
    'V2': 'features.5.7.block.0',
    'V4': 'features.4.0',
    'IT': 'features.5.11.block.0',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
BEHAVIORAL_READOUT_LAYER = 'classifier.1'


def get_model():
    # The heavy packages are imported here: __init__.py imports this file, and a registration loads none.
    import torch
    import torchvision.models
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper

    # As the legacy plugin scaling_models: no pretrained weights, then the checkpoint of the scaling study.
    model = torchvision.models.convnext_base(weights=None)
    state_dict = torch.hub.load_state_dict_from_url(
        'https://epfl-neuroailab-scalinglaws.s3.eu-north-1.amazonaws.com/checkpoints/convnext_base_imagenet_full_seed-0/ep300.pt',
        check_hash=True,
        file_name='convnext_base_imagenet_full_seed-0_ep300.pt',
        map_location='cpu',
    )
    state_dict = state_dict['state']['model_ema_state_dict']
    state_dict = {key.replace('module.', ''): value for key, value in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)
    preprocessing = functools.partial(_load_preprocess_images, resize_size=256, crop_size=224)
    wrapper = PytorchWrapper(identifier='convnext_base_imagenet_full_seed-0', model=model, preprocessing=preprocessing)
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
