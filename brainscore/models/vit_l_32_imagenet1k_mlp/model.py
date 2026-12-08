from brainscore import CompositeSelector
from brainscore.models.vit_l_32_imagenet1k.model import BEHAVIORAL_READOUT_LAYER, REGION_LAYER_MAP
from brainscore.models.vit_l_32_imagenet1k.model import get_model as get_base_model

# Two variants of ViT_L_32_imagenet1k that differ from it only in the cortex layers. The base model gives cortex
# the output of each of its 24 blocks (the residual stream). Per image: 145 tokens (144 patches and the class token).
# The MLP output of each block, before it joins the residual stream: 145 x 1,024 = 148,480 units a layer.
OUTPUT_LAYERS = [f'transformer.blocks.{i}.pwff.fc2' for i in range(24)]
# The MLP hidden layer of each block, after the GELU: 145 x 4,096 = 593,920 units a layer.
HIDDEN_LAYERS = [f'transformer.blocks.{i}.pwff.act' for i in range(24)]


def region_layer_map(layers) -> dict:
    """The four regions of the base model, and cortex: every layer of ``layers``."""
    return {**REGION_LAYER_MAP, 'cortex': CompositeSelector(tuple((layer, None) for layer in layers))}


def add_activation_modules(model) -> None:
    """Give each block's feed-forward part its GELU as a module ``act``, so that a hook can record the hidden layer.

    pytorch_pretrained_vit applies the GELU as a function (``fc2(F.gelu(fc1(x)))``); ``torch.nn.GELU()`` calls the
    same function with the same arguments, so every value of the model stays the same."""
    import torch
    for block in model.transformer.blocks:
        feed_forward = block.pwff
        feed_forward.act = torch.nn.GELU()
        feed_forward.forward = lambda x, part=feed_forward: part.fc2(part.act(part.fc1(x)))


def get_model(identifier: str, hidden: bool):
    """The base plugin's extractor (weights and preprocessing) under ``identifier``; with ``hidden``, the GELU of
    each block is a module (``add_activation_modules``)."""
    wrapper = get_base_model()
    wrapper.identifier = identifier
    if hidden:
        add_activation_modules(wrapper._model)
    return wrapper
