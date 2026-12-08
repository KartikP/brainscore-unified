from brainscore import model_registry
from .._shared import imagenet_classifier
from .model import BEHAVIORAL_READOUT_LAYER, REGION_LAYER_MAP, get_model

model_registry['voneresnet-50-non_stochastic'] = lambda: imagenet_classifier(
    'voneresnet-50-non_stochastic', get_model(), REGION_LAYER_MAP, BEHAVIORAL_READOUT_LAYER)
