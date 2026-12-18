"""The picture extractor of a scaling-study plugin: a network with no pretrained weights, the checkpoint of the
scaling study, and the albumentations preprocessing of the legacy plugin scaling_models. A plugin's ``get_model``
names its network, its checkpoint and its identifier only.

The heavy packages are imported inside the functions: a registration loads none.
"""


def scaling_extractor(identifier, build_network, url, file_name, state_key='model', resize_size=256, crop_size=224):
    """The ``PytorchWrapper`` of ``build_network()`` with the weights of the checkpoint at ``url``
    (``state['state'][state_key]``, the ``module.`` prefix removed)."""
    import functools

    import torch
    from brainscore import rowwise
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper

    model = build_network()
    state_dict = torch.hub.load_state_dict_from_url(
        url,
        check_hash=True,
        file_name=file_name,
        map_location='cpu',
    )
    state_dict = state_dict['state'][state_key]
    state_dict = {key.replace('module.', ''): value for key, value in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)
    preprocessing = rowwise(functools.partial(_load_preprocess_images, resize_size=resize_size, crop_size=crop_size))
    wrapper = PytorchWrapper(identifier=identifier, model=model, preprocessing=preprocessing)
    wrapper.independent_layers = True
    return wrapper


# The name and the code of this loader are part of the activation cache key of each scaling plugin: a rename or an
# edit changes those keys. Its bytecode also depends on the imports at the top of this module: import nothing there.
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
