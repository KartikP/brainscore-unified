from brainscore import model_registry
from .._shared import imagenet_classifier
from .model import BEHAVIORAL_READOUT_LAYER, REGION_LAYER_MAP, get_model

model_registry['resnet50_ewconplus_wzc'] = lambda: imagenet_classifier(
    'resnet50_ewconplus_wzc', get_model(), REGION_LAYER_MAP, BEHAVIORAL_READOUT_LAYER)
