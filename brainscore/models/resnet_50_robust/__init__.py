from brainscore import BrainScoreModel, model_registry
from .model import BEHAVIORAL_READOUT_LAYER, REGION_LAYER_MAP, get_model

model_registry['resnet-50-robust'] = lambda: BrainScoreModel(
    identifier='resnet-50-robust',
    extractor={'vision': get_model()},
    region_layer_map=REGION_LAYER_MAP,
    behavioral_readout_layer=BEHAVIORAL_READOUT_LAYER,
    # The readout derives the choice from its probabilities by argmax.
    answer_owners={'behavior:choice': ('readout', 'argmax')})
