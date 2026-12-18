import functools

from brainscore import CompositeSelector, rowwise

BIBTEX = """@article{DBLP:journals/corr/abs-1807-11164,
  title = {ShuffleNet {V2:} Practical Guidelines for Efficient {CNN} Architecture Design},
  author = {Ningning Ma, Xiangyu Zhang, Hai{-}Tao Zheng and Jian Sun},
  journal = {CoRR},
  volume = {abs/1807.11164},
  year = {2018},
  url = {http://arxiv.org/abs/1807.11164}
}"""

# The stem block, each of the 16 shuffle units of the three stages (4, 8, 4), and the last 1x1 convolution.
LAYERS = (['conv1'] + [f'stage2.{i}' for i in range(4)] + [f'stage3.{i}' for i in range(8)] +
          [f'stage4.{i}' for i in range(4)] + ['conv5'])

# The four regions as brainscore_vision committed them for this network, and cortex: every layer above.
REGION_LAYER_MAP = {
    'V1': 'stage3',
    'V2': 'stage3',
    'V4': 'stage3',
    'IT': 'stage4',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
BEHAVIORAL_READOUT_LAYER = 'fc'


def get_model():
    # The heavy packages are imported here: __init__.py imports this file, and a registration loads none.
    import torchvision.models
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper, load_preprocess_images

    # IMAGENET1K_V1 is the weight set of the old argument pretrained=True of the brainscore_vision plugin.
    model = torchvision.models.shufflenet_v2_x1_0(weights='IMAGENET1K_V1')
    preprocessing = rowwise(functools.partial(load_preprocess_images, image_size=224))
    wrapper = PytorchWrapper(identifier='shufflenet_v2_x1_0', model=model, preprocessing=preprocessing)
    wrapper.independent_layers = True
    wrapper.image_size = 224
    return wrapper
