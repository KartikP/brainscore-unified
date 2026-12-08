from brainscore import model_registry
from .._shared import imagenet_classifier
from .model import BEHAVIORAL_READOUT_LAYER, REGION_LAYER_MAP, get_model

model_registry['vit_huge_patch14_clip_224:laion2b_ft_in12k_in1k'] = lambda: imagenet_classifier(
    'vit_huge_patch14_clip_224:laion2b_ft_in12k_in1k', get_model(), REGION_LAYER_MAP, BEHAVIORAL_READOUT_LAYER)
