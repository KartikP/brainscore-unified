import functools

from brainscore import CompositeSelector
from brainscore.models._shared import _torchvision_normalize

BIBTEX = ''

# The output of each transformer layer of the three stages (depths 2, 2 and 20), first to last.
LAYERS = ([f'cvt.encoder.stages.0.layers.{i}' for i in range(2)]
          + [f'cvt.encoder.stages.1.layers.{i}' for i in range(2)]
          + [f'cvt.encoder.stages.2.layers.{i}' for i in range(20)])

# The four regions as brainscore_vision committed them for this network, and cortex: every layer above.
REGION_LAYER_MAP = {
    'V1': 'cvt.encoder.stages.2.layers.0',
    'V2': 'cvt.encoder.stages.2.layers.0',
    'V4': 'cvt.encoder.stages.2.layers.0',
    'IT': 'cvt.encoder.stages.2.layers.3',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
# The last layer of the legacy layer list.
BEHAVIORAL_READOUT_LAYER = 'layernorm'


def get_model():
    # The heavy packages are imported here: __init__.py imports this file, and a registration loads none.
    from transformers import CvtForImageClassification
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper

    # https://huggingface.co/models?sort=downloads&search=cvt
    image_size = 384
    model = CvtForImageClassification.from_pretrained('microsoft/cvt-w24-384-22k')
    # The torchvision preprocessing (standard ImageNet normalization), not the HuggingFace processor.
    preprocessing = functools.partial(load_preprocess_images, image_size=image_size)
    # Batches of 8 images: at 384 pixels the first stage needs about 0.25 GB of attention for each image, and
    # the default batch of 64 does not fit a 24 GB GPU. The batch size does not change a value.
    wrapper = PytorchWrapper(identifier='cvt_cvt-w24-384-in22k_finetuned-in1k_4', model=model,
                             preprocessing=preprocessing, batch_size=8)
    wrapper.independent_layers = True
    wrapper.image_size = image_size
    return wrapper


def load_preprocess_images(image_filepaths, image_size, **kwargs):
    # Copied from the brainscore_vision plugin: a PIL resize to the square size, then the
    # torchvision resize and ImageNet normalization.
    from torchvision import transforms
    from brainscore_vision.model_helpers.activations.pytorch import load_images
    images = [image.resize((image_size, image_size)) for image in load_images(image_filepaths)]
    return _torchvision_normalize(images, [transforms.Resize((image_size, image_size))], **kwargs)
