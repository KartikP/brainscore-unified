from brainscore import model_registry
from .._shared import imagenet_classifier
from .model import BEHAVIORAL_READOUT_LAYER, REGION_LAYER_MAP, get_model

model_registry['resnet50-VITO-8deg-cc'] = lambda: imagenet_classifier(
    'resnet50-VITO-8deg-cc', get_model(), REGION_LAYER_MAP, BEHAVIORAL_READOUT_LAYER)
