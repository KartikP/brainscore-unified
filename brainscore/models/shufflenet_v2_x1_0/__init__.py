from brainscore import model_registry
from .._shared import imagenet_classifier
from .model import BEHAVIORAL_READOUT_LAYER, REGION_LAYER_MAP, get_model

model_registry['shufflenet_v2_x1_0'] = lambda: imagenet_classifier(
    'shufflenet_v2_x1_0', get_model(), REGION_LAYER_MAP, BEHAVIORAL_READOUT_LAYER)
