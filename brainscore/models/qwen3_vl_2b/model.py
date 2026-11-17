"""Qwen3-VL Instruct (2B, 4B, 8B, 32B, 30B-A3B): a vision part, a patch merger, a Qwen3 causal language model.

Layout: the vision part takes the processor's flattened patches (``image_grid_thw``),
so ``VLMVisionWrapper`` records pictures and ``VLMVideoWrapper`` records clips through
the same blocks. The language model also receives vision features from several vision
depths (deepstack); the depth hypothesis does not model this. The 30B-A3B has a
mixture-of-experts language model (3B of its 31B weights are active for a token).

Regions come from the depth hypothesis over each part's blocks (no layer search).
The weights load in bfloat16 (Qwen in float16 overflows in its last vision block).
"""
from brainscore.model_helpers.vlm import build_vlm_subject

# identifier: (Hub identifier, class, download_gb, device_map)
SIZES = {
    'qwen3-vl-2b': ('Qwen/Qwen3-VL-2B-Instruct', 'Qwen3VLForConditionalGeneration', 4.3, None),
    'qwen3-vl-4b': ('Qwen/Qwen3-VL-4B-Instruct', 'Qwen3VLForConditionalGeneration', 8.9, None),
    'qwen3-vl-8b': ('Qwen/Qwen3-VL-8B-Instruct', 'Qwen3VLForConditionalGeneration', 17.5, None),
    'qwen3-vl-32b': ('Qwen/Qwen3-VL-32B-Instruct', 'Qwen3VLForConditionalGeneration', 66.7, 'auto'),
    'qwen3-vl-30b-a3b': ('Qwen/Qwen3-VL-30B-A3B-Instruct', 'Qwen3VLMoeForConditionalGeneration', 62.1, 'auto'),
}


def get_model(identifier: str):
    hf_id, model_class, download_gb, device_map = SIZES[identifier]
    return build_vlm_subject(
        identifier, hf_id, model_class,
        vision=('model.visual', 'blocks'),                # module, then its block list
        language=('model.language_model', 'layers'),
        dtype='bfloat16',
        download_gb=download_gb,
        device_map=device_map,                            # 'auto' spreads a large model over the GPUs
        video=True,                                       # the processor takes clips natively
        probabilities='readout',                          # fitted on the task's fitting stimuli
    )
