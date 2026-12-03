"""AlexNet (Krizhevsky et al. 2012) with the torchvision ImageNet weights.

The network, its weights and its image preparation are those of the brainscore_vision model ``alexnet``.
The layers are stated here: the four regions as brainscore_vision committed them, and ``cortex``.
"""
from brainscore import BrainScoreModel, CompositeSelector

# The map of the brainscore_vision model (its region_layer_map file).
REGION_LAYER_MAP = {'V1': 'features.2', 'V2': 'features.7', 'V4': 'features.7', 'IT': 'features.12'}
# The region cortex: the output of each of the five convolution stages and of the two hidden dense stages.
CORTEX_LAYERS = ('features.2', 'features.5', 'features.7', 'features.9', 'features.12',
                 'classifier.2', 'classifier.5')
BEHAVIORAL_READOUT_LAYER = 'classifier.5'       # the last listed layer, as brainscore_vision takes it


def region_layers() -> dict:
    return {**REGION_LAYER_MAP, 'cortex': CompositeSelector(tuple((layer, None) for layer in CORTEX_LAYERS))}


def get_model(identifier: str) -> BrainScoreModel:
    assert identifier == 'alexnet'
    from brainscore_vision.models.alexnet.model import get_model as picture_extractor
    extractor = picture_extractor()
    return BrainScoreModel(identifier=identifier, model=extractor._model, region_layer_map=region_layers(),
                           extractor={'vision': extractor}, behavioral_readout_layer=BEHAVIORAL_READOUT_LAYER,
                           # The readout derives the choice from its probabilities by argmax.
                           answer_owners={'behavior:choice': ('readout', 'argmax')})
