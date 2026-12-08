from brainscore import BrainScoreModel, model_registry
from brainscore.model_helpers.classifier import imagenet_answer
from .model import BEHAVIORAL_READOUT_LAYER, HIDDEN_LAYERS, OUTPUT_LAYERS, get_model, region_layer_map


def _load(identifier: str, layers) -> BrainScoreModel:
    # As vit_large_patch14_clip_224:openai_ft_in1k (its registration states the limit of the classifier answer), with
    # other cortex layers.
    extractor = get_model(identifier)
    return BrainScoreModel(
        identifier=identifier,
        extractor={'vision': extractor},
        region_layer_map=region_layer_map(layers),
        behavioral_readout_layer=BEHAVIORAL_READOUT_LAYER,
        answer=imagenet_answer(extractor),
        behavior_map={'behavior:choice': 'classifier'},
        output_inputs={'behavior:choice': {'vision:image'}})


model_registry['vit_large_patch14_clip_224:openai_ft_in1k-mlp-output'] = lambda: _load(
    'vit_large_patch14_clip_224:openai_ft_in1k-mlp-output', OUTPUT_LAYERS)
model_registry['vit_large_patch14_clip_224:openai_ft_in1k-mlp-hidden'] = lambda: _load(
    'vit_large_patch14_clip_224:openai_ft_in1k-mlp-hidden', HIDDEN_LAYERS)
