from brainscore import model_registry
from .._shared import imagenet_classifier
from .model import BEHAVIORAL_READOUT_LAYER, REGION_LAYER_MAP, get_model

model_registry['pnasnet_large_halfPrecision'] = lambda: imagenet_classifier(
    'pnasnet_large_halfPrecision', get_model(), REGION_LAYER_MAP, BEHAVIORAL_READOUT_LAYER)
