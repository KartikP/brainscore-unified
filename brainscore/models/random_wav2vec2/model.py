"""Random-init Wav2Vec2-base — null control for audio multimodal scoring.

Same architecture as Wav2Vec2-base from facebook/wav2vec2-base, but
weights are initialized from the model's default constructor (random)
with a fixed seed instead of loading the pretrained checkpoint. Pairs
with the existing ``random-vit-b-32`` for vision so multimodal
scoring has a complete null floor across both towers.

Use case: any multimodal benchmark should score this against the same
subject as a sanity check. If banded ridge can extract
positive signal from random-init Wav2Vec2 features, that's evidence
the framework is overfitting via α-tuning rather than detecting real
audio contribution.
"""

from brainscore import BrainScoreModel
from brainscore.models._shared import build_audio_wrapper
# The regions of the trained wav2vec2-base: A1 and cortex (one band for each of the 12 encoder layers).
from brainscore.models.wav2vec2_base.model import CORTEX_LAYERS, region_layers  # noqa: F401  (CORTEX_LAYERS: test.py)


def get_model(identifier: str) -> BrainScoreModel:
    assert identifier == 'random-wav2vec2-base'
    audio_wrapper, _ = build_audio_wrapper(identifier, random_init=True)
    return BrainScoreModel(
        identifier=identifier,
        region_layer_map=region_layers(),
        extractor={
            'audio': audio_wrapper,
        },
    )
