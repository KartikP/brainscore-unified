from brainscore import BrainScoreModel, model_registry
from .model import BEHAVIORAL_READOUT_LAYER, REGION_LAYER_MAP, get_model

model_registry['compact_resnet50_robust_V4'] = lambda: BrainScoreModel(
    identifier='compact_resnet50_robust_V4',
    extractor={'vision': get_model()},
    region_layer_map=REGION_LAYER_MAP,
    behavioral_readout_layer=BEHAVIORAL_READOUT_LAYER)
