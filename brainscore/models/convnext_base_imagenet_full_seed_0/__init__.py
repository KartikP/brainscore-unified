from brainscore import BrainScoreModel, model_registry
from brainscore.model_helpers.classifier import imagenet_answer
from .model import BEHAVIORAL_READOUT_LAYER, REGION_LAYER_MAP, get_model

model_registry['convnext_base_imagenet_full_seed-0'] = lambda: BrainScoreModel(
    identifier='convnext_base_imagenet_full_seed-0',
    extractor={'vision': (extractor := get_model())},
    region_layer_map=REGION_LAYER_MAP,
    behavioral_readout_layer=BEHAVIORAL_READOUT_LAYER,
    # The network's own ImageNet classifier answers a choice (as LabelBehavior of brainscore_vision).
    answer=imagenet_answer(extractor),
    output_inputs={'behavior:choice': {'vision:image'}})
