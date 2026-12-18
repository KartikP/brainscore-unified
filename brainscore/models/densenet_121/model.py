import functools

from brainscore import CompositeSelector, rowwise

BIBTEX = """@article{DBLP:journals/corr/HuangLW16a,
  author       = {Gao Huang and
                  Zhuang Liu and
                  Kilian Q. Weinberger},
  title        = {Densely Connected Convolutional Networks},
  journal      = {CoRR},
  volume       = {abs/1608.06993},
  year         = {2016},
  url          = {http://arxiv.org/abs/1608.06993}
}"""

# The stem (after its pooling), each of the four dense blocks and the three transitions between them.
# A dense block returns all its feature maps; one dense layer inside it returns only its 32 new maps.
LAYERS = ['features.pool0', 'features.denseblock1', 'features.transition1', 'features.denseblock2',
          'features.transition2', 'features.denseblock3', 'features.transition3', 'features.denseblock4']

# The four regions as brainscore_vision committed them for this network, and cortex: every layer above.
REGION_LAYER_MAP = {
    'V1': 'features.transition1.pool',
    'V2': 'features.transition2.pool',
    'V4': 'features.transition1.pool',
    'IT': 'features.transition3.pool',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
BEHAVIORAL_READOUT_LAYER = 'features.norm5'


def get_model():
    # The heavy packages are imported here: __init__.py imports this file, and a registration loads none.
    import torchvision.models
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper, load_preprocess_images

    model = torchvision.models.densenet121(weights='DEFAULT')
    preprocessing = rowwise(functools.partial(load_preprocess_images, image_size=224))
    wrapper = PytorchWrapper(identifier='densenet-121', model=model, preprocessing=preprocessing)
    wrapper.independent_layers = True
    wrapper.image_size = 224
    return wrapper
