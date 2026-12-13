from brainscore import BrainScoreModel, model_registry
from brainscore.model_helpers.classifier import build_imagenet_answer
from .model import BEHAVIORAL_READOUT_LAYER, REGION_LAYER_MAP, get_model

model_registry['swin_small_patch4_window7_224:ms_in22k_ft_in1k'] = lambda: BrainScoreModel(
    identifier='swin_small_patch4_window7_224:ms_in22k_ft_in1k',
    extractor={'vision': (extractor := get_model())},
    region_layer_map=REGION_LAYER_MAP,
    behavioral_readout_layer=BEHAVIORAL_READOUT_LAYER,
    answer=build_imagenet_answer(extractor),
    behavior_map={'behavior:choice': 'classifier'},
    output_inputs={'behavior:choice': {'vision:image'}})
