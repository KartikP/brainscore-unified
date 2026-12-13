from brainscore import BrainScoreModel, model_registry
from brainscore.model_helpers.classifier import build_imagenet_answer
from .model import BEHAVIORAL_READOUT_LAYER, REGION_LAYER_MAP, get_model

model_registry['vit_huge_patch14_clip_224:laion2b_ft_in12k_in1k'] = lambda: BrainScoreModel(
    identifier='vit_huge_patch14_clip_224:laion2b_ft_in12k_in1k',
    extractor={'vision': (extractor := get_model())},
    region_layer_map=REGION_LAYER_MAP,
    behavioral_readout_layer=BEHAVIORAL_READOUT_LAYER,
    answer=build_imagenet_answer(extractor),
    behavior_map={'behavior:choice': 'classifier'},
    output_inputs={'behavior:choice': {'vision:image'}})
