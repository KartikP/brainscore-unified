"""
Null-control model: randomly-initialized CLIP ViT-B/32.

Same architecture as the pretrained CLIP we register in clip_vit_b_32/,
but with freshly random weights. Never trained on anything. Used as a
sanity-check baseline: a logistic readout trained on 400 stimuli should
only do as well as random-feature regression allows, which for a balanced
binary task approaches 0.5 (chance). Any benchmark that gives this model
a non-chance score is either leaky (label leak into stimulus metadata)
or the logistic readout alone is over-expressive on the training set.

Deterministic seed so re-runs are reproducible.
"""

from brainscore import BrainScoreModel
from brainscore.models.clip_vit_b_32.model import load_clip, picture_extractor, region_layers, text_extractor


def get_model(identifier: str) -> BrainScoreModel:
    assert identifier == 'random-vit-b-32'

    # Same architecture as CLIP ViT-B/32 but untrained (``load_clip(random_init=True)``);
    # the processor is reused: its preprocessing is not learned.
    clip_model, clip_processor = load_clip(random_init=True)
    vision_wrapper = picture_extractor(clip_model, clip_processor, identifier)

    text_wrapper = text_extractor(clip_model, clip_processor, f'{identifier}-text')

    return BrainScoreModel(
        identifier=identifier,
        model=clip_model,
        # language_system is recorded from the text tower, every other region from
        # the vision tower: the towers each layer path is relative to.
        region_layer_map=region_layers(),
        extractor={
            'vision': vision_wrapper,
            'text': text_wrapper,
        },
        behavioral_readout_layer='encoder.layers.10',
        # Limit: no part gives behavior:choice; the fitted readout gives only probabilities and ratings. The
        # _readout variants of a choice benchmark read the model's layer for the region that the benchmark
        # names; this model is the null model there.
    )
