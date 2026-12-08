from brainscore import model_registry
from .._shared import imagenet_classifier
from .model import BEHAVIORAL_READOUT_LAYER, REGION_LAYER_MAP, get_model

model_registry['vit_relpos_base_patch32_plus_rpn_256:sw_in1k'] = lambda: imagenet_classifier(
    'vit_relpos_base_patch32_plus_rpn_256:sw_in1k', get_model(), REGION_LAYER_MAP, BEHAVIORAL_READOUT_LAYER)
