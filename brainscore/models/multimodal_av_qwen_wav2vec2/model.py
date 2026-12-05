"""Qwen2.5-VL-3B (vision tower, language model and its answering parts) + Wav2Vec2-base (audio tower).

Qwen-VL uses VLMVisionWrapper for its flattened-patch input layout
(rather than PytorchWrapper). The multimodal benchmark routes its
'vision' modality through frame-aggregation: extract N frames per
clip, run Qwen-VL on each, mean-pool over frames.

Single registration only. See blip2-wav2vec2 docstring for why we
skip null variants on these two heavy VLMs (CLIP and V-JEPA combos
already cover the four signal/null permutations).
"""
from brainscore import BrainScoreModel


REGION_LAYER_MAP = {
    'V1': 'blocks.2',
    'V2': 'blocks.6',
    'V4': 'blocks.14',
    'IT': 'blocks.28',
    'A1': 'encoder.layers.6',
}
# The language region of qwen2.5-vl-3b: relative to the language model, reached from text and from a picture in an
# answering pass (rule 2.5); the text extractor records it.
LANGUAGE_LAYER = 'layers.28'


# The behavior outputs that the answering parts give.
ANSWERED = ('behavior', 'behavior:choice', 'behavior:rating', 'behavior:text', 'behavior:probabilities',
            'behavior:log_probabilities', 'behavior:rt')

def get_model(identifier: str) -> BrainScoreModel:
    assert identifier == 'qwen2.5-vl-wav2vec2'
    from brainscore.models._shared import build_audio_wrapper
    from brainscore.models.qwen25_vl_3b.model import (CORTEX, answering_parts, load_qwen, picture_extractor,
                                                     text_extractor)
    from brainscore.selection import LayerSelector

    # The picture extractor of qwen2.5-vl-3b: the same load and the same wrapper.
    qwen_model, qwen_processor, _ = load_qwen(identifier, 'qwen2.5-vl-3b')
    vision_wrapper = picture_extractor(qwen_model, qwen_processor, identifier)
    audio_wrapper, _ = build_audio_wrapper(identifier, random_init=False)
    answering = answering_parts(qwen_model, qwen_processor)

    # Limit: no closed-loop acts: neither the grid game's act (motor) nor a screen act (motor:key,
    # motor:pointer) is wired in this pair registration, although qwen2.5-vl-3b wires both for the same
    # checkpoint; a benchmark that asks for one is N/A.
    return BrainScoreModel(
        identifier=identifier,
        model=qwen_model,
        # cortex: the vision blocks of ``qwen2.5-vl-3b``, no audio layer (the same layers, the same values).
        region_layer_map=dict(REGION_LAYER_MAP, cortex=CORTEX,
                              language_system=LayerSelector(name=LANGUAGE_LAYER, modality=('text', 'vision'))),
        # Limit: clips (vision:video) are left out, as in qwen2.5-vl-3b: a clip extractor is chosen before the
        # picture extractor when a table brings both, so it would change what IT records on
        # Lahner2024-fMRI-naturalistic-multimodal; the owner decides that change.
        extractor={
            'vision': vision_wrapper,
            'text': text_extractor(qwen_model, qwen_processor, identifier),
            'audio': audio_wrapper,
        },
        # The answering parts of qwen2.5-vl-3b. Limit: no fitted readout (a Brain-Score tool, not a part of the
        # network), so the probabilities come from the likelihood's softmax.
        answer=answering['answer'],
        reply=answering['reply'],
        likelihood=answering['likelihood'],
        answer_owners={'behavior:rating': 'generation', 'behavior:probabilities': ('likelihood', 'softmax')},
        # The answering parts read the picture and the text, not the sound. The instruction is not listed:
        # it is not a stimulus, so a benchmark that sends only sound and an instruction is N/A (rule 5.2).
        output_inputs={output: {'vision:image', 'text'} for output in ANSWERED},
    )
