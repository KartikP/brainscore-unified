from brainscore import model_registry
from .._shared import imagenet_classifier
from .model import BEHAVIORAL_READOUT_LAYER, REGION_LAYER_MAP, get_model

model_registry['custom_model_cv_18_dagger_408'] = lambda: imagenet_classifier(
    'custom_model_cv_18_dagger_408', get_model(), REGION_LAYER_MAP, BEHAVIORAL_READOUT_LAYER)
