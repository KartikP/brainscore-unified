import functools

from brainscore import CompositeSelector, rowwise
# The preprocessing of the other CvT plugin: the same function, so the same cache key.
from brainscore.models.cvt_cvt_13_224_in1k_4_lucyv4.model import load_preprocess_images

BIBTEX = ''

# The MLP hidden layer of each transformer layer of the three stages (depths 2, 2 and 20), first to last
# (``intermediate.activation``: the output of the activation of the layer's feed-forward part; owner, 2026-12-08).
LAYERS = ([f'cvt.encoder.stages.0.layers.{i}.intermediate.activation' for i in range(2)]
          + [f'cvt.encoder.stages.1.layers.{i}.intermediate.activation' for i in range(2)]
          + [f'cvt.encoder.stages.2.layers.{i}.intermediate.activation' for i in range(20)])
# Limit: on StLaurent2026-fMRI-things-cortex the memory check refuses this model on every machine (owner, 2026-12-08):
# the widest cortex layer (the MLP hidden layer of a stage-0 or stage-1 layer, 7,077,888 units per image) is multiplied
# whole in float64 at 4,320 images, about 489 GB (16 bytes per value).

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
    import torch
    from transformers import CvtForImageClassification
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper

    # https://huggingface.co/models?sort=downloads&search=cvt
    image_size = 384
    # float32 named: transformers 5 loads the checkpoint dtype by default, 4.57 loads float32.
    model = CvtForImageClassification.from_pretrained('microsoft/cvt-w24-384-22k', dtype=torch.float32)
    # The torchvision preprocessing (standard ImageNet normalization), not the HuggingFace processor.
    preprocessing = rowwise(functools.partial(load_preprocess_images, processor=None, image_size=image_size))
    # Batches of 8 images: at 384 pixels the first stage needs about 0.25 GB of attention for each image, and
    # the default batch of 64 does not fit a 24 GB GPU. The batch size does not change a value.
    wrapper = PytorchWrapper(identifier='cvt_cvt-w24-384-in22k_finetuned-in1k_4', model=model,
                             preprocessing=preprocessing, batch_size=8)
    wrapper.independent_layers = True
    wrapper.image_size = image_size
    return wrapper
