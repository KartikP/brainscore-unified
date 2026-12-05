"""HMAX with one recordable tensor for each S2 unit. Only get_model() imports this file.

An S2 unit gives a list (one map for each C1 scale), and the shared extractor records one tensor for each module.
Each S2 unit gets a child ``joined`` that receives the list after the forward pass and returns one tensor: every map
cropped to the smallest shape, stacked, and the scale and patch axes merged, as the extractor of the
brainscore_vision plugin did. The C2 units still receive the list, so the outputs of the network do not change.
"""
import torch
from torch import nn

from .hmax import HMAX


class JoinScales(nn.Module):
    def forward(self, maps):
        smallest = [min(m.shape[axis] for m in maps) for axis in range(maps[0].dim())]
        stacked = torch.stack([m[tuple(slice(0, size) for size in smallest)] for m in maps], 1)
        return stacked.reshape(stacked.shape[0], -1, *stacked.shape[3:])


class HMAXJoinedS2(HMAX):
    def __init__(self, universal_patch_set, s2_act='gaussian'):
        super().__init__(universal_patch_set, s2_act=s2_act)
        for s2 in self.s2_units:
            s2.add_module('joined', JoinScales())

    def run_all_layers(self, img):
        s1_outputs, c1_outputs, s2_outputs, c2_outputs = super().run_all_layers(img)
        for s2, maps in zip(self.s2_units, s2_outputs):
            s2.joined(maps)
        return s1_outputs, c1_outputs, s2_outputs, c2_outputs
