"""SmolVLM2 Video Instruct (256M, 2.2B): a SigLIP vision part, a pixel-shuffle projector, a SmolLM2 language model.

The 256M is the smallest model of the set. Layout: the vision part takes whole pictures as
``(B, C, H, W)``, so ``PytorchWrapper`` with ``LayerPCA(1000)`` records it. Image
splitting is off: each picture is one input, resized to the processor's square
``max_image_size``. The subject takes no clips (no clip extractor fits this layout), and
its vision regions are recorded from pictures alone, not during a written answer
(``PytorchWrapper`` has no live recording).

Regions come from the depth hypothesis over each part's blocks (no layer search).
"""
from brainscore.model_helpers.vlm import build_vlm_subject

# identifier: (Hub identifier, download_gb); the Hub files are float32
SIZES = {
    'smolvlm2-256m': ('HuggingFaceTB/SmolVLM2-256M-Video-Instruct', 1.0),
    'smolvlm2-2.2b': ('HuggingFaceTB/SmolVLM2-2.2B-Instruct', 9.0),   # 2.25B x 4 bytes
}


def get_model(identifier: str):
    hf_id, download_gb = SIZES[identifier]
    return build_vlm_subject(
        identifier, hf_id, 'SmolVLMForConditionalGeneration',
        vision=('model.vision_model', 'encoder.layers'),  # module, then its block list
        language=('model.text_model', 'layers'),
        dtype='bfloat16',
        download_gb=download_gb,
        image_processor_kwargs={'do_image_splitting': False},  # one whole image per picture
        probabilities='readout',                          # fitted on the task's fitting stimuli
    )
