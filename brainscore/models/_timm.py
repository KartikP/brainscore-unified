"""The picture extractor of a timm plugin: the pretrained timm weights and the evaluation transform of timm, as the
legacy plugin timm_models builds them. A plugin's ``get_model`` names its timm model and its identifier only.

The heavy packages are imported inside the functions: a registration loads none.
"""


def timm_extractor(timm_name, identifier):
    import functools

    import timm
    from brainscore import rowwise
    import timm.data
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper

    model = timm.create_model(timm_name, pretrained=True)
    data_config = timm.data.resolve_model_data_config(model)
    transforms = timm.data.create_transform(**data_config, is_training=False)
    preprocessing = rowwise(functools.partial(_load_preprocess_images, transforms=transforms))
    wrapper = PytorchWrapper(identifier=identifier, model=model, preprocessing=preprocessing)
    wrapper.independent_layers = True
    return wrapper


# The name and the code of this loader are part of the activation cache key of each timm plugin: a rename or an
# edit changes those keys. Its bytecode also depends on the imports at the top of this module: import no name
# here that the loader uses (numpy as np, Image).
def _load_preprocess_images(image_filepaths, transforms):
    import numpy as np
    from PIL import Image

    images = [transforms(Image.open(path).convert('RGB')) for path in image_filepaths]
    return np.stack([np.array(image) for image in images])
