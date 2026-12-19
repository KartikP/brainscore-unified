"""
VideoMAE base registered as a BrainScoreModel — first native-temporal
video model in the unified interface.

VideoMAE (Tong et al., NeurIPS 2022) is a masked-autoencoder pretrained
on Kinetics-400 videos. It takes a ``(B, T=16, C=3, H=224, W=224)``
tensor, tubelet-embeds (tubelet_size=2 → 8 temporal steps × 14×14 spatial
patches = 8 × 196 = 1568 tokens per video), and processes the result
through a 12-layer transformer encoder.

This is the first unified-interface model that uses ``VideoWrapper``
instead of ``PytorchWrapper`` / ``VLMVisionWrapper`` / ``TextWrapper``.
On Lahner2024 it takes whole clips, where an image model sees frames
sampled from each clip (the frame route).

Architecture details:
    - Input: (B, 16, 3, 224, 224) video tensor, normalized per VideoMAE
      processor
    - Encoder: 12 transformer layers, hidden_size=768, 12 heads
    - Hook output at encoder.layer.{N}: (B, 1568, 768) — temporal and
      spatial tokens interleaved (8 temporal × 196 spatial)
    - Post-hook reshape: (B, 1568, 768) → (B, 8, 196, 768) → mean over
      spatial → (B, 8, 768) per-time-step features

Region-to-layer mapping follows the CLIP convention — map brain regions
to encoder layers spread through the network depth. These are placeholder
choices; Layer Mapping Explorer would select empirically.
"""

import functools
from typing import List

import numpy as np
import torch

from brainscore import BrainScoreModel, rowwise
from brainscore.model_helpers.video_wrapper import tubelet_spatial_mean


REGION_LAYER_MAP = {
    'V1': 'encoder.layer.2',
    'V2': 'encoder.layer.4',
    'V4': 'encoder.layer.7',
    'IT': 'encoder.layer.11',
}
# ``cortex`` (the whole-cortex benchmarks): the MLP hidden layer of every encoder block, one band each, as the CLIP
# registrations (``intermediate.intermediate_act_fn``: the output of the activation of the block's feed-forward part;
# owner, 2026-12-08).
CORTEX_LAYERS = tuple(f'encoder.layer.{i}.intermediate.intermediate_act_fn' for i in range(12))


def region_layers() -> dict:
    from brainscore.selection import CompositeSelector
    return {**REGION_LAYER_MAP, 'cortex': CompositeSelector(tuple((layer, None) for layer in CORTEX_LAYERS))}

# VideoMAE base config: 16 input frames, tubelet_size=2 → 8 temporal steps,
# 224×224 image with patch_size=16 → 14×14 = 196 spatial patches per tubelet
NUM_INPUT_FRAMES = 16
NUM_TEMPORAL_STEPS = NUM_INPUT_FRAMES // 2  # tubelet_size=2
NUM_SPATIAL_PATCHES = (224 // 16) ** 2  # 14*14 = 196


def _make_preprocessing(processor):
    """Return a preprocessing callable compatible with VideoWrapper.

    Takes a list of HxWx3 RGB numpy frames, returns a (T, C, H, W) tensor
    ready for VideoMAE. The processor handles resizing to 224x224 and
    normalization with the VideoMAE-specific mean/std.
    """
    @rowwise
    def preprocess(frames: List[np.ndarray]):
        # processor.__call__ expects a list of frames for one video OR a
        # list-of-lists for a batch. We pass a single-video list and get
        # back a pixel_values of shape (1, T, C, H, W); drop batch dim.
        out = processor(list(frames), return_tensors='pt')
        return out['pixel_values'][0]  # (T, C, H, W)
    return preprocess


# VideoMAE tokens are all spatial patches at time 0, then time 1, ...
_videomae_post_hook = functools.partial(tubelet_spatial_mean, temporal_steps=NUM_TEMPORAL_STEPS,
                                        spatial_patches=NUM_SPATIAL_PATCHES)


def get_model(identifier: str) -> BrainScoreModel:
    assert identifier == 'videomae-base'

    from transformers import AutoImageProcessor, VideoMAEModel
    from brainscore.model_helpers.video_wrapper import VideoWrapper

    videomae = VideoMAEModel.from_pretrained(
        'MCG-NJU/videomae-base',
        torch_dtype=torch.float32,  # FP32 is fine for 86M params
    )
    # Pin the image-processor implementation (see brainscore_core.hf_compat): the PIL one, through the
    # auto class. On transformers 5 the class VideoMAEImageProcessor is the torchvision one and ignores
    # use_fast; on 4.57 the auto class gives that same class, the only one there.
    processor = AutoImageProcessor.from_pretrained('MCG-NJU/videomae-base', use_fast=False)

    preprocessing = _make_preprocessing(processor)

    video_wrapper = VideoWrapper(
        model=videomae,
        preprocessing=preprocessing,
        identifier=identifier,
        num_frames=NUM_INPUT_FRAMES,
        post_hook_fn=_videomae_post_hook,
        batch_size=4,  # 4 videos per forward — fits on A10G 24GB
    )

    return BrainScoreModel(
        identifier=identifier,
        model=videomae,
        region_layer_map=region_layers(),
        extractor={
            'video': video_wrapper,
        },
    )
