from brainscore import BrainScoreModel, model_registry
from brainscore.model_helpers.classifier import build_imagenet_answer
from .model import BEHAVIORAL_READOUT_LAYER, REGION_LAYER_MAP, get_model

model_registry['cvt_cvt-w24-384-in22k_finetuned-in1k_4'] = lambda: BrainScoreModel(
    identifier='cvt_cvt-w24-384-in22k_finetuned-in1k_4',
    extractor={'vision': (extractor := get_model())},
    region_layer_map=REGION_LAYER_MAP,
    behavioral_readout_layer=BEHAVIORAL_READOUT_LAYER,
    answer=build_imagenet_answer(extractor),
    behavior_map={'behavior:choice': 'classifier'},
    output_inputs={'behavior:choice': {'vision:image'}})
