from brainscore import model_registry
from .._shared import imagenet_classifier
from .model import BEHAVIORAL_READOUT_LAYER, REGION_LAYER_MAP, get_model

model_registry['vit_tiny_r_s16_p8_384:augreg_in21k_ft_in1k'] = lambda: imagenet_classifier(
    'vit_tiny_r_s16_p8_384:augreg_in21k_ft_in1k', get_model(), REGION_LAYER_MAP, BEHAVIORAL_READOUT_LAYER)
