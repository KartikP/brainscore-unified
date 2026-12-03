from brainscore import BrainScoreModel, model_registry
from .model import BEHAVIORAL_READOUT_LAYER, REGION_LAYER_MAP, get_model

model_registry['vit_relpos_base_patch32_plus_rpn_256:sw_in1k'] = lambda: BrainScoreModel(
    identifier='vit_relpos_base_patch32_plus_rpn_256:sw_in1k',
    extractor={'vision': get_model()},
    region_layer_map=REGION_LAYER_MAP,
    behavioral_readout_layer=BEHAVIORAL_READOUT_LAYER,
    # The readout derives the choice from its probabilities by argmax.
    answer_owners={'behavior:choice': ('readout', 'argmax')})
