from brainscore import model_registry


def _alexnet():
    # model.py is imported here, not at the top: every plugin folder is imported with brainscore.
    from brainscore import BrainScoreModel
    from .model import BEHAVIORAL_READOUT_LAYER, REGION_LAYER_MAP, get_model
    return BrainScoreModel(
        identifier='alexnet',
        extractor={'vision': get_model()},
        region_layer_map=REGION_LAYER_MAP,
        behavioral_readout_layer=BEHAVIORAL_READOUT_LAYER,
        # The readout derives the choice from its probabilities by argmax.
        answer_owners={'behavior:choice': ('readout', 'argmax')})


model_registry['alexnet'] = _alexnet
