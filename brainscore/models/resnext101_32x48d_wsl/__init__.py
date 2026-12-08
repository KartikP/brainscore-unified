from brainscore import model_registry
from .._shared import imagenet_classifier
from .model import BEHAVIORAL_READOUT_LAYER, REGION_LAYER_MAP, get_model

model_registry['resnext101_32x48d_wsl'] = lambda: imagenet_classifier(
    'resnext101_32x48d_wsl', get_model(), REGION_LAYER_MAP, BEHAVIORAL_READOUT_LAYER)
