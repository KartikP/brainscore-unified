import functools

from brainscore import CompositeSelector

BIBTEX = """@incollection{NIPS2012_4824,
                  title = {ImageNet Classification with Deep Convolutional Neural Networks},
                  author = {Alex Krizhevsky and Sutskever, Ilya and Hinton, Geoffrey E},
                  booktitle = {Advances in Neural Information Processing Systems 25},
                  editor = {F. Pereira and C. J. C. Burges and L. Bottou and K. Q. Weinberger},
                  pages = {1097--1105},
                  year = {2012},
                  publisher = {Curran Associates, Inc.},
                  url = {http://papers.nips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks.pdf}
                  }"""

# The output of each of the five convolution stages and of the two hidden dense stages.
LAYERS = ['features.2', 'features.5', 'features.7', 'features.9', 'features.12',
          'classifier.2', 'classifier.5']

# The four regions as brainscore_vision committed them for this network, and cortex: every layer above.
REGION_LAYER_MAP = {
    'V1': 'features.2',
    'V2': 'features.7',
    'V4': 'features.7',
    'IT': 'features.12',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
BEHAVIORAL_READOUT_LAYER = 'classifier.5'


def get_model():
    # The heavy packages are imported here: __init__.py imports this file, and a registration loads none.
    import torchvision.models
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper, load_preprocess_images

    model = torchvision.models.alexnet(weights='IMAGENET1K_V1')
    preprocessing = functools.partial(load_preprocess_images, image_size=224)
    wrapper = PytorchWrapper(identifier='alexnet', model=model, preprocessing=preprocessing)
    # Each layer has the same values recorded alone or with others: PytorchWrapper runs the network in eval
    # mode with no gradient on every call, and nothing in the network keeps a state between calls.
    wrapper.independent_layers = True
    wrapper.image_size = 224
    return wrapper
