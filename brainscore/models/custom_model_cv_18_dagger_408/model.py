import functools

from brainscore import CompositeSelector

BIBTEX = """"""

INPUT_SIZE = 256
BATCH_SIZE = 64

# The output of each transformer block of both branches in each of the three multi-scale blocks
# (1 + 6 per multi-scale block); the multi-scale block itself returns a list, not one tensor.
LAYERS = [f'blocks.{stage}.blocks.{branch}.{block}'
          for stage in range(3) for branch, depth in ((0, 1), (1, 6)) for block in range(depth)]

# The four regions as brainscore_vision committed them for this network, and cortex: every layer above.
REGION_LAYER_MAP = {
    'V1': 'blocks.1.blocks.1.4.norm2',
    'V2': 'blocks.1.blocks.1.4.norm2',
    'V4': 'blocks.1.blocks.1.4.norm2',
    'IT': 'blocks.1.blocks.1.4.norm2',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
# The last (and only) layer of the legacy layer list.
BEHAVIORAL_READOUT_LAYER = 'blocks.1.blocks.1.4.norm2'


def preprocess_images(images, image_size, **kwargs):
    import numpy as np
    preprocess = torchvision_preprocess_input(image_size, **kwargs)
    images = [preprocess(image) for image in images]
    images = np.concatenate(images)
    return images


def torchvision_preprocess_input(image_size, **kwargs):
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.CenterCrop((image_size, image_size)),
        torchvision_preprocess(**kwargs),
    ])


def torchvision_preprocess(normalize_mean=(0.485, 0.456, 0.406), normalize_std=(0.229, 0.224, 0.225)):
    from torchvision import transforms
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=normalize_mean, std=normalize_std),
        lambda img: img.unsqueeze(0)
    ])


def load_preprocess_custom_model(image_filepaths, image_size, **kwargs):
    from brainscore_vision.model_helpers.activations.pytorch import load_images
    images = load_images(image_filepaths)
    images = preprocess_images(images, image_size=image_size, **kwargs)
    return images


def get_model():
    # The heavy packages are imported here: __init__.py imports this file, and a registration loads none.
    import ssl
    import torch
    from timm.models import create_model
    from brainscore_core.supported_data_standards.brainio.s3 import load_weight_file
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper

    model = create_model('crossvit_18_dagger_408', pretrained=False)
    # No certificate check for this one download, as in the brainscore_vision plugin.
    checked = ssl._create_default_https_context
    ssl._create_default_https_context = ssl._create_unverified_context
    try:
        weights_path = load_weight_file(bucket="brainscore-storage", folder_name="brainscore-vision/models",
                                        relative_path="custom_model_cv_18_dagger_408/crossvit_18_dagger_408_adv_finetuned_epoch5.pt",
                                        version_id="null",
                                        sha1="c769518485e352d5a2e6f3e588d6208cbad71b69")
    finally:
        ssl._create_default_https_context = checked
    checkpoint = torch.load(weights_path, map_location=torch.device('cpu'))
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    model.eval()
    preprocessing = functools.partial(load_preprocess_custom_model, image_size=224)
    wrapper = PytorchWrapper(identifier='custom_model_cv_18_dagger_408', model=model,
                             preprocessing=preprocessing, batch_size=BATCH_SIZE)
    # Each layer has the same values recorded alone or with others: PytorchWrapper runs the network in eval
    # mode with no gradient on every call, and nothing in the network keeps a state between calls.
    wrapper.independent_layers = True
    wrapper.image_size = 224
    return wrapper
