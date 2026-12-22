"""TODO: one-line description of the model and what it can be scored on.

A model that takes video clips. It is ONE BrainScoreModel construction; the optional parts are those of the image template
(``answer``, ``reply``, ``policy``, ``intervention``: docs/class_map.md).

**This file runs as-is.** It registers a small network with random weights, so the whole path works offline. Swap in
your real backbone a piece at a time and keep the tests green. The random weights are scaffolding, not a scientific
claim: a real registration loads pretrained weights here.
"""
from brainscore import BrainScoreModel

IDENTIFIER = 'your-model'


def preprocess(frames):
    """The frames of one clip (arrays of height, width, RGB) -> a tensor (time, channel, height, width).
    TODO: the preprocessing that your network was trained with."""
    import numpy as np
    import torch
    from PIL import Image
    images = [np.asarray(Image.fromarray(frame).resize((32, 32)), np.float32) / 255 for frame in frames]
    return torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2)


def get_model() -> BrainScoreModel:
    # Heavy imports stay inside get_model: __init__.py imports this file, and a registration loads none.
    import torch.nn as nn
    from brainscore.model_helpers.video_wrapper import VideoWrapper

    class Backbone(nn.Module):
        """TODO: your network. It gets (batch, time, channel, height, width)."""

        def __init__(self):
            super().__init__()
            self.frame = nn.Sequential(nn.Conv2d(3, 8, kernel_size=8, stride=8), nn.ReLU(), nn.Flatten())
            self.encoder = nn.Linear(8 * 4 * 4, 16)       # <- recorded below: (batch, time, features)

        def forward(self, clips):
            batch, time = clips.shape[:2]
            return self.encoder(self.frame(clips.flatten(0, 1)).reshape(batch, time, -1))

    backbone = Backbone().eval()
    # The wrapper reads a layer as (batch, time, features). For a layer that mixes time and space in one
    # dimension (VideoMAE and other transformers), give post_hook_fn=, which reshapes it.
    video_extractor = VideoWrapper(
        model=backbone, preprocessing=preprocess, identifier=IDENTIFIER,
        num_frames=8)                  # TODO: the frames for each clip, or target_fps= for a rate

    return BrainScoreModel(
        identifier=IDENTIFIER,
        model=backbone,
        region_layer_map={'IT': 'encoder'},   # brain region -> layer to record. TODO: yours.
        extractor={'video': video_extractor},
    )
