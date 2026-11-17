"""InternVL3 in the Hugging Face format (1B, 8B, 14B): an InternViT vision part, a projector, a Qwen2.5 language model.

Layout: the vision part takes whole pictures as ``(B, C, H, W)``, so ``PytorchWrapper`` with
``LayerPCA(1000)`` records it. Cropping to patches is off: each picture is one input. No clip
extractor fits this layout, and the subject has no intervention part (the vision layers are
recorded as PCA components). Not gated.

Regions come from the depth hypothesis over each part's blocks (no layer search).
"""
from brainscore.model_helpers.vlm import build_vlm_subject

# identifier: (Hub identifier, download_gb)
SIZES = {
    'internvl3-1b': ('OpenGVLab/InternVL3-1B-hf', 1.9),
    'internvl3-8b': ('OpenGVLab/InternVL3-8B-hf', 15.9),
    'internvl3-14b': ('OpenGVLab/InternVL3-14B-hf', 30.2),
}


def get_model(identifier: str):
    hf_id, download_gb = SIZES[identifier]
    return build_vlm_subject(
        identifier, hf_id, 'InternVLForConditionalGeneration',
        vision=('model.vision_tower', 'encoder.layer'),   # module, then its block list
        language=('model.language_model', 'layers'),
        dtype='bfloat16',
        download_gb=download_gb,
        image_processor_kwargs={'crop_to_patches': False},  # one whole image per picture
        probabilities='readout',                          # fitted on the task's fitting stimuli
    )
