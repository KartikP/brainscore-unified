from brainscore import model_registry
from .._shared import imagenet_classifier
from .model import BEHAVIORAL_READOUT_LAYER, REGION_LAYER_MAP, get_model

model_registry['convnext_base:clip_laiona_augreg_ft_in1k_384'] = lambda: imagenet_classifier(
    'convnext_base:clip_laiona_augreg_ft_in1k_384', get_model(), REGION_LAYER_MAP, BEHAVIORAL_READOUT_LAYER)
