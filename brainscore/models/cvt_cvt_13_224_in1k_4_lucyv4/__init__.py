from brainscore import model_registry
from .._shared import imagenet_classifier
from .model import BEHAVIORAL_READOUT_LAYER, REGION_LAYER_MAP, get_model

model_registry['cvt_cvt-13-224-in1k_4_LucyV4'] = lambda: imagenet_classifier(
    'cvt_cvt-13-224-in1k_4_LucyV4', get_model(), REGION_LAYER_MAP, BEHAVIORAL_READOUT_LAYER)
