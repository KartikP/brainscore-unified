"""Gemma 3 instruction-tuned (4B, 12B, 27B): a SigLIP vision part, a projector, a Gemma 3 language model.

The checkpoints are gated on the Hub: accept the Gemma terms and log in before the download.
Layout: the vision part takes whole pictures as ``(B, C, H, W)``, so ``PytorchWrapper`` with
``LayerPCA(1000)`` records it. Pan and scan is off: each picture is one input. No clip
extractor fits this layout, and the subject has no intervention part (the vision layers are
recorded as PCA components).

Regions come from the depth hypothesis over each part's blocks (no layer search).
"""
from brainscore.model_helpers.vlm import build_vlm_subject

# identifier: (Hub identifier, download_gb, device_map)
SIZES = {
    'gemma-3-4b': ('google/gemma-3-4b-it', 8.6, None),
    'gemma-3-12b': ('google/gemma-3-12b-it', 24.4, None),
    'gemma-3-27b': ('google/gemma-3-27b-it', 54.9, 'auto'),
}


def get_model(identifier: str):
    hf_id, download_gb, device_map = SIZES[identifier]
    return build_vlm_subject(
        identifier, hf_id, 'Gemma3ForConditionalGeneration',
        vision=('model.vision_tower', 'vision_model.encoder.layers'),  # module, then its block list
        language=('model.language_model', 'layers'),
        dtype='bfloat16',
        download_gb=download_gb,
        device_map=device_map,                            # 'auto' spreads a large model over the GPUs
        image_processor_kwargs={'do_pan_and_scan': False},  # one whole image per picture
        probabilities='readout',                          # fitted on the task's fitting stimuli
    )
