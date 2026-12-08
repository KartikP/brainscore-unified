from brainscore import model_registry
from .._shared import imagenet_classifier
from .model import BEHAVIORAL_READOUT_LAYER, REGION_LAYER_MAP, get_model

model_registry['swin_small_patch4_window7_224:ms_in22k_ft_in1k'] = lambda: imagenet_classifier(
    'swin_small_patch4_window7_224:ms_in22k_ft_in1k', get_model(), REGION_LAYER_MAP, BEHAVIORAL_READOUT_LAYER)
