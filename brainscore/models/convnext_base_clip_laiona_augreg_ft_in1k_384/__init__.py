from brainscore import BrainScoreModel, model_registry
from brainscore.model_helpers.classifier import build_imagenet_answer
from .model import BEHAVIORAL_READOUT_LAYER, REGION_LAYER_MAP, get_model

model_registry['convnext_base:clip_laiona_augreg_ft_in1k_384'] = lambda: BrainScoreModel(
    identifier='convnext_base:clip_laiona_augreg_ft_in1k_384',
    extractor={'vision': (extractor := get_model())},
    region_layer_map=REGION_LAYER_MAP,
    behavioral_readout_layer=BEHAVIORAL_READOUT_LAYER,
    # The network's own ImageNet classifier answers a choice (as LabelBehavior of brainscore_vision).
    # Limit: the classifier answers every choice, also in a task with fitting stimuli. It declares
    # choice:imagenet_labels only, so a benchmark that lists choice:any_labels is N/A for it; on another
    # benchmark it refuses labels with no ImageNet classes (see brainscore/model_helpers/classifier.py).
    answer=build_imagenet_answer(extractor),
    behavior_map={'behavior:choice': 'classifier'},
    output_inputs={'behavior:choice': {'vision:image'}})
