import functools

from brainscore import CompositeSelector

BIBTEX = """@article{geirhos2018imagenet,
  title={ImageNet-trained CNNs are biased towards texture; increasing shape bias improves accuracy and robustness},
  author={Geirhos, Robert and Rubisch, Patricia and Michaelis, Claudio and Bethge, Matthias and Wichmann, Felix A and Brendel, Wieland},
  journal={arXiv preprint arXiv:1811.12231},
  year={2018}
}"""

MODEL_URL = ('https://bitbucket.org/robert_geirhos/texture-vs-shape-pretrained-models/raw/'
             '0008049cd10f74a944c6d5e90d4639927f8620ae/alexnet_train_60_epochs_lr0.001-b4aa5238.pth.tar')

# Each of the five convolution stages after its nonlinearity, the three pooling outputs, and the two hidden dense
# stages after their nonlinearity.
LAYERS = ['features.module.1', 'features.module.2', 'features.module.4', 'features.module.5', 'features.module.7',
          'features.module.9', 'features.module.11', 'features.module.12', 'classifier.2', 'classifier.5']

# The four regions as brainscore_vision committed them for this network, and cortex: every layer above.
REGION_LAYER_MAP = {
    'V1': 'features.module.2',
    'V2': 'features.module.5',
    'V4': 'features.module.7',
    'IT': 'features.module.12',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
BEHAVIORAL_READOUT_LAYER = 'classifier.5'


def get_model():
    # The heavy packages are imported here: __init__.py imports this file, and a registration loads none.
    import torch
    import torchvision.models
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper, load_preprocess_images

    model = torchvision.models.alexnet(weights=None)
    # The checkpoint was saved with the features in DataParallel: the names start with 'features.module.'.
    model.features = torch.nn.DataParallel(model.features)
    checkpoint = torch.hub.load_state_dict_from_url(MODEL_URL, map_location='cpu')
    model.load_state_dict(checkpoint['state_dict'])
    preprocessing = functools.partial(load_preprocess_images, image_size=224)
    wrapper = PytorchWrapper(identifier='AlexNet_SIN', model=model, preprocessing=preprocessing)
    # Each layer has the same values recorded alone or with others: PytorchWrapper runs the network in eval
    # mode with no gradient on every call, and nothing in the network keeps a state between calls.
    wrapper.independent_layers = True
    wrapper.image_size = 224
    return wrapper
