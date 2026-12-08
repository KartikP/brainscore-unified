from brainscore import model_registry
from .._shared import imagenet_classifier
from .model import BEHAVIORAL_READOUT_LAYER, REGION_LAYER_MAP, get_model

model_registry['AdvProp_efficientnet-b7'] = lambda: imagenet_classifier(
    'AdvProp_efficientnet-b7', get_model(), REGION_LAYER_MAP, BEHAVIORAL_READOUT_LAYER)
