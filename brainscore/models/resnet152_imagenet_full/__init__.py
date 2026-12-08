from brainscore import model_registry
from .._shared import imagenet_classifier
from .model import BEHAVIORAL_READOUT_LAYER, REGION_LAYER_MAP, get_model

model_registry['resnet152_imagenet_full'] = lambda: imagenet_classifier(
    'resnet152_imagenet_full', get_model(), REGION_LAYER_MAP, BEHAVIORAL_READOUT_LAYER)
