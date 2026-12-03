from brainscore import BrainScoreModel, model_registry
from .model import BEHAVIORAL_READOUT_LAYER, REGION_LAYER_MAP, get_model

model_registry['convnext_base_imagenet_full_seed-0'] = lambda: BrainScoreModel(
    identifier='convnext_base_imagenet_full_seed-0',
    extractor={'vision': get_model()},
    region_layer_map=REGION_LAYER_MAP,
    behavioral_readout_layer=BEHAVIORAL_READOUT_LAYER,
    # The readout derives the choice from its probabilities by argmax.
    answer_owners={'behavior:choice': ('readout', 'argmax')})
